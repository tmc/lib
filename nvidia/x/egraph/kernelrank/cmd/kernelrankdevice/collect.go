package main

import (
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

//go:embed kernels.cu
var kernelSource string

// warmups is the number of untimed rounds before the samples.
const warmups = 2

// errNoDevice reports that there is no CUDA device to collect on.
var errNoDevice = errors.New("no CUDA device")

// options are what the collector cannot read from the device.
type options struct {
	id         string // prefix of decision and experiment IDs
	samples    int    // timed samples per arm
	l2Bytes    int64  // L2 capacity; 0 leaves it unrecorded
	driver     string // kernel driver version, as the operator read it
	contention string // what else could use the device during the run
	rawName    string // name of the raw sample log, as samples cite it
}

// A unit is the kernel source compiled at one unroll factor.
type unit struct {
	mod       *cuda.Module
	sourceSHA string
	cubinSHA  string
	cubinSize int
	info      map[string]cudaoccupancy.KernelResourceInfo
}

// A record is what every decision of a run states about the run.
type record struct {
	dev      kernelrank.Device
	compiler string
	flags    string
	units    map[int]*unit
	opt      options
}

// A rig is an open device with the suite's buffers and compiled units.
type rig struct {
	dev    *cuda.Device
	stream *cuda.Stream
	buf    buffers
	rec    record
	raw    *rawLog
	order  int
	closer []func() error
}

// A rawLog is the capture the corpus cites: one JSON object per line,
// written as the samples are taken.
type rawLog struct {
	w     io.Writer
	lines int
}

// A rawSample is one line of the raw log: one timed sample of one arm.
type rawSample struct {
	Experiment string    `json:"experiment"`
	Arm        string    `json:"arm"`
	Null       bool      `json:"null"`
	Warmup     bool      `json:"warmup"`
	Sample     int       `json:"sample"`
	Order      int       `json:"order"`
	Kernel     string    `json:"kernel"`
	Launches   int       `json:"launches"`
	Grid       uint32    `json:"grid"`
	Block      uint32    `json:"block"`
	SumNs      int64     `json:"kernel_sum_ns"`
	SpanNs     int64     `json:"device_span_ns"`
	Stamps     []uint64  `json:"stamps"`
	CubinSHA   string    `json:"cubin_sha256"`
	SourceSHA  string    `json:"source_sha256"`
	Time       time.Time `json:"host_time"`
}

// write appends v as one line and returns the line's number and digest.
func (l *rawLog) write(v any) (line int, sha string, err error) {
	b, err := json.Marshal(v)
	if err != nil {
		return 0, "", err
	}
	if _, err := l.w.Write(append(b, '\n')); err != nil {
		return 0, "", fmt.Errorf("write raw log: %w", err)
	}
	l.lines++
	return l.lines, fmt.Sprintf("%x", sha256.Sum256(b)), nil
}

// A timing is one retained sample of an arm at both boundaries.
type timing struct {
	sum, span int64
	capture   string
	sha       string
}

// collect runs the suite on the first CUDA device, writes every sample
// to raw as it is taken and returns the decisions. It returns an error
// wrapping errNoDevice when there is no device to run on.
func collect(raw io.Writer, opt options) ([]kernelrank.Decision, error) {
	if opt.samples < 10 {
		return nil, fmt.Errorf("%d samples per candidate, want at least 10", opt.samples)
	}
	r, err := newRig(raw, opt)
	if err != nil {
		return nil, err
	}
	defer r.close()
	sms, err := r.dev.MultiprocessorCount()
	if err != nil {
		return nil, fmt.Errorf("read SM count: %w", err)
	}
	var out []kernelrank.Decision
	for _, e := range suite(sms) {
		ds, err := r.measure(e)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", e.id, err)
		}
		out = append(out, ds...)
	}
	return out, nil
}

func newRig(raw io.Writer, opt options) (*rig, error) {
	if err := driver.Load(""); err != nil {
		return nil, fmt.Errorf("%w: load driver: %v", errNoDevice, err)
	}
	if err := cuda.Init(); err != nil {
		return nil, fmt.Errorf("initialize driver: %w", err)
	}
	if n, err := cuda.DeviceCount(); err != nil || n == 0 {
		return nil, fmt.Errorf("%w: %d devices: %v", errNoDevice, n, err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return nil, fmt.Errorf("open device 0: %w", err)
	}
	r := &rig{dev: dev, rec: record{units: make(map[int]*unit), opt: opt}, raw: &rawLog{w: raw}}
	ok := false
	defer func() {
		if !ok {
			r.close()
		}
	}()
	name, err := dev.Name()
	if err != nil {
		return nil, fmt.Errorf("read device name: %w", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("read compute capability: %w", err)
	}
	mem, err := dev.TotalMem()
	if err != nil {
		return nil, fmt.Errorf("read device memory: %w", err)
	}
	api, err := driver.DriverGetVersion()
	if err != nil {
		return nil, fmt.Errorf("read driver version: %w", err)
	}
	nvMajor, nvMinor, err := nvrtc.Version()
	if err != nil {
		return nil, fmt.Errorf("read compiler version: %w", err)
	}
	r.rec.compiler = fmt.Sprintf("NVRTC %d.%d", nvMajor, nvMinor)
	d := kernelrank.Device{Product: name, Arch: fmt.Sprintf("sm_%d%d", major, minor), Marking: kernelrank.Retained,
		Driver: strings.TrimPrefix(fmt.Sprintf("%s; cuda driver api %d", opt.driver, api), "; "),
		Facts: map[string]kernelrank.Fact{
			kernelrank.FactMemoryBytes: {Value: float64(mem), Basis: kernelrank.Probed, Note: "cuDeviceTotalMem when the corpus was collected"},
		}}
	if opt.l2Bytes > 0 {
		d.Facts[kernelrank.FactL2Bytes] = kernelrank.Fact{Value: float64(opt.l2Bytes), Basis: kernelrank.Unverified,
			Note: "stated on the collector's command line; not probed"}
	}
	if r.stream, err = dev.NewStream(); err != nil {
		return nil, fmt.Errorf("create stream: %w", err)
	}
	r.closer = append(r.closer, r.stream.Close)
	if r.buf.a, err = alloc(r, lenA, float32(1)); err != nil {
		return nil, err
	}
	if r.buf.b, err = alloc(r, lenB, float32(2)); err != nil {
		return nil, err
	}
	if r.buf.c, err = alloc(r, lenC, float32(0)); err != nil {
		return nil, err
	}
	if r.buf.stamps, err = alloc(r, 2*maxLaunches, uint64(0)); err != nil {
		return nil, err
	}
	for _, e := range suite(1) {
		for _, a := range e.arms {
			if err := r.compile(max(1, a.unroll)); err != nil {
				return nil, err
			}
		}
	}
	units := make(map[string]any)
	for u, c := range r.rec.units {
		units[fmt.Sprintf("unroll=%d", u)] = map[string]any{"source_sha256": c.sourceSHA, "cubin_sha256": c.cubinSHA, "cubin_bytes": c.cubinSize}
	}
	r.rec.dev = d
	header := map[string]any{"device": d, "compiler": r.rec.compiler, "flags": r.rec.flags, "units": units}
	if _, _, err := r.raw.write(map[string]any{"header": header}); err != nil {
		return nil, err
	}
	ok = true
	return r, nil
}

func (r *rig) close() {
	for _, f := range slices.Backward(r.closer) {
		r.dev.WithContext(f)
	}
	r.closer = nil
}

// alloc returns a device slice of n elements, each set to v.
func alloc[T any](r *rig, n int, v T) (cudamem.Slice[T], error) {
	s, err := cudamem.Alloc[T](r.dev, n)
	if err != nil {
		return s, fmt.Errorf("allocate %d elements: %w", n, err)
	}
	r.closer = append(r.closer, s.Free)
	if err := s.CopyFromHost(slices.Repeat([]T{v}, n)); err != nil {
		return s, fmt.Errorf("fill %d elements: %w", n, err)
	}
	return s, nil
}

// unitSource returns the kernel source at one unroll factor.
func unitSource(unroll int) string {
	return strings.ReplaceAll(kernelSource, "#pragma unroll UNROLL", fmt.Sprintf("#pragma unroll %d", unroll))
}

// compile compiles and loads the kernel source at one unroll factor,
// bypassing every compile cache, and reads each kernel's resources from
// the cubin.
func (r *rig) compile(unroll int) error {
	if r.rec.units[unroll] != nil {
		return nil
	}
	src := unitSource(unroll)
	compiled, err := nvrtcx.Compile(src, nvrtcx.WithDeviceArch(r.dev), nvrtcx.WithNoCache())
	if err != nil {
		return fmt.Errorf("compile unroll=%d: %w", unroll, err)
	}
	flags, _ := compiled.CompilerOptions()
	r.rec.flags = strings.Join(flags, " ")
	cubin := compiled.CUBIN()
	infos, err := cudaoccupancy.ReadKernelInfoBytes(cubin)
	if err != nil {
		return fmt.Errorf("read cubin unroll=%d: %w", unroll, err)
	}
	u := &unit{sourceSHA: fmt.Sprintf("%x", sha256.Sum256([]byte(src))), cubinSHA: fmt.Sprintf("%x", sha256.Sum256(cubin)),
		cubinSize: len(cubin), info: make(map[string]cudaoccupancy.KernelResourceInfo)}
	for _, k := range infos {
		u.info[k.Name] = k
	}
	if u.mod, err = compiled.LoadModule(r.dev); err != nil {
		return fmt.Errorf("load unroll=%d: %w", unroll, err)
	}
	r.closer = append(r.closer, u.mod.Close)
	r.rec.units[unroll] = u
	return nil
}

// run takes one sample of a: it launches the arm's kernels on one stream
// without waiting between them, then reads the stamps each left. It
// returns the sum of the launches' durations, the span from the first
// entry to the last exit, and the stamps.
func (r *rig) run(a arm) (sum, span int64, stamps []uint64, err error) {
	u := r.rec.units[max(1, a.unroll)]
	fn, err := u.mod.Function(a.kernel)
	if err != nil {
		return 0, 0, nil, fmt.Errorf("find kernel %s: %w", a.kernel, err)
	}
	stamps = make([]uint64, 2*a.count)
	for i := range a.count {
		stamps[2*i] = math.MaxUint64
	}
	dev := r.buf.stamps.Slice(0, len(stamps))
	if err := dev.CopyFromHost(stamps); err != nil {
		return 0, 0, nil, fmt.Errorf("reset stamps: %w", err)
	}
	for i := range a.count {
		args := append(a.args(&r.buf, i), dev.Slice(2*i, 2*i+2))
		if err := cudalaunch.OwnedKernel(fn).Grid(a.grid, 1, 1).Block(a.block, 1, 1).On(r.stream).Launch(args...); err != nil {
			return 0, 0, nil, fmt.Errorf("launch %s: %w", a.kernel, err)
		}
	}
	if err := r.stream.Synchronize(context.Background()); err != nil {
		return 0, 0, nil, fmt.Errorf("synchronize: %w", err)
	}
	if err := dev.CopyToHost(stamps); err != nil {
		return 0, 0, nil, fmt.Errorf("read stamps: %w", err)
	}
	for i := range a.count {
		in, out := stamps[2*i], stamps[2*i+1]
		if in == math.MaxUint64 || out <= in || (i > 0 && in < stamps[2*i-1]) {
			return 0, 0, nil, fmt.Errorf("launch %d of %s left stamps %d, %d", i, a.kernel, in, out)
		}
		sum += int64(out - in)
	}
	return sum, int64(stamps[len(stamps)-1] - stamps[0]), stamps, nil
}

// check runs a once over poisoned output and verifies what it wrote.
func (r *rig) check(a arm) error {
	out := a.out(&r.buf)
	ends := []cudamem.Slice[float32]{out.Slice(0, 1), out.Slice(out.Len()-1, out.Len())}
	for _, s := range ends {
		if err := s.CopyFromHost([]float32{-1}); err != nil {
			return fmt.Errorf("poison output: %w", err)
		}
	}
	if _, _, _, err := r.run(a); err != nil {
		return err
	}
	for _, s := range ends {
		got := make([]float32, 1)
		if err := s.CopyToHost(got); err != nil {
			return fmt.Errorf("read output: %w", err)
		}
		if got[0] != a.want {
			return fmt.Errorf("%s computed %v, want %v", a.name, got[0], a.want)
		}
	}
	return nil
}

// measure times every arm of e and a repeat of the first arm as an A/A
// null. A round runs each arm once; rounds alternate direction so that no
// arm always follows the same neighbour.
func (r *rig) measure(e experiment) ([]kernelrank.Decision, error) {
	opt := r.rec.opt
	null := len(e.arms)
	arms := append(slices.Clone(e.arms), e.arms[0])
	for _, a := range e.arms {
		if err := r.check(a); err != nil {
			return nil, err
		}
	}
	times := make([][]timing, len(arms))
	for round := range warmups + opt.samples {
		order := make([]int, len(arms))
		for i := range order {
			order[i] = i
		}
		if round%2 == 1 {
			slices.Reverse(order)
		}
		for _, i := range order {
			a := arms[i]
			sum, span, stamps, err := r.run(a)
			if err != nil {
				return nil, err
			}
			u := r.rec.units[max(1, a.unroll)]
			line, sha, err := r.raw.write(rawSample{Experiment: e.id, Arm: a.name, Null: i == null, Warmup: round < warmups,
				Sample: round - warmups, Order: r.order, Kernel: a.kernel, Launches: a.count, Grid: a.grid, Block: a.block,
				SumNs: sum, SpanNs: span, Stamps: stamps, CubinSHA: u.cubinSHA, SourceSHA: u.sourceSHA, Time: time.Now().UTC()})
			if err != nil {
				return nil, err
			}
			r.order++
			if round >= warmups {
				times[i] = append(times[i], timing{sum, span, fmt.Sprintf("%s:%d", filepath.Base(opt.rawName), line), sha})
			}
		}
	}
	kinds := []string{kernelrank.KernelSum}
	if e.span {
		kinds = append(kinds, kernelrank.DeviceSpan)
	}
	var out []kernelrank.Decision
	for _, kind := range kinds {
		d, err := r.rec.decision(e, kind, times)
		if err != nil {
			return nil, err
		}
		out = append(out, d)
	}
	return out, nil
}

// decision builds the record of e at one boundary from its timings; the
// last row of times is the null arm.
func (r record) decision(e experiment, kind string, times [][]timing) (kernelrank.Decision, error) {
	opt := r.opt
	ns := func(t timing) int64 {
		if kind == kernelrank.DeviceSpan {
			return t.span
		}
		return t.sum
	}
	d := kernelrank.Decision{
		Schema: kernelrank.Schema, ID: opt.id + "/" + e.id + "/" + strings.ReplaceAll(kind, "_", "-"), Experiment: opt.id + "/" + e.id,
		Workload:  kernelrank.Workload{Label: e.label, Shapes: e.shapes, Unmodelled: e.unmodelled},
		Device:    r.dev,
		Toolchain: kernelrank.Toolchain{Compiler: r.compiler, Flags: r.flags, Profiler: "none: %globaltimer read inside each kernel", Marking: kernelrank.Retained},
		Boundary: kernelrank.Boundary{Kind: kernelrank.KernelSum, Marking: kernelrank.Retained,
			Method: "per launch, latest block exit minus earliest block entry by %globaltimer read in the kernel; summed over the sample's launches"},
		Provenance: kernelrank.Provenance{Custody: kernelrank.Local, Interleaved: true,
			Source:     "raw sample log " + filepath.Base(opt.rawName) + ", written by kernelrankdevice beside this corpus: a sample's capture is a line of it and the digest is that line's; kernel source nvidia/x/egraph/kernelrank/cmd/kernelrankdevice/kernels.cu",
			Commit:     commit(),
			Date:       time.Now().UTC().Format(time.DateOnly),
			Contention: opt.contention,
			Note:       fmt.Sprintf("%d untimed rounds, then %d rounds of every candidate in alternating direction; the control is candidate %s run again as an arm of its own in every round", warmups, opt.samples, e.arms[0].name),
		},
	}
	if kind == kernelrank.DeviceSpan {
		d.Boundary = kernelrank.Boundary{Kind: kernelrank.DeviceSpan, SubmitGaps: true, Marking: kernelrank.Retained,
			Method: "latest block exit of the sample's last launch minus earliest block entry of its first, by %globaltimer read in the kernels; launches queued on one stream without a host wait between them"}
	}
	d.Control = &kernelrank.Control{Kernel: e.arms[0].kernel}
	for _, t := range times[len(e.arms)] {
		d.Control.Ns = append(d.Control.Ns, ns(t))
	}
	for i, a := range e.arms {
		u := r.units[max(1, a.unroll)]
		info, ok := u.info[a.kernel]
		if !ok || info.RegisterAllocation != cudaoccupancy.RegisterAllocationPresent {
			return d, fmt.Errorf("no compiled resources for %s", a.kernel)
		}
		reg, shared, frame := info.Registers, info.SharedMemBytes, info.FrameSizeBytes
		c := kernelrank.Candidate{Name: a.name, Split: kernelrank.Fit, Work: a.work, SourceSHA256: u.sourceSHA,
			Launches: []kernelrank.Launch{{Kernel: a.kernel, Count: a.count, Grid: [3]uint32{a.grid, 1, 1}, Block: [3]uint32{a.block, 1, 1},
				Registers: &reg, StaticShared: &shared, FrameBytes: &frame}}}
		if i%2 == 1 {
			c.Split = kernelrank.HeldOut
		}
		for _, t := range times[i] {
			c.Samples = append(c.Samples, kernelrank.Sample{Ns: ns(t), Marking: kernelrank.Retained, Capture: t.capture, CaptureSHA256: t.sha})
		}
		d.Candidates = append(d.Candidates, c)
	}
	// Nobody asked the device how many blocks an SM held, and no stall
	// profile was taken: the record says so.
	d.Provenance.Waived = d.Missing()
	return d, d.Validate()
}

// commit returns the revision the collector was built from.
func commit() string {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return ""
	}
	var rev, dirty string
	for _, s := range info.Settings {
		switch s.Key {
		case "vcs.revision":
			rev = s.Value
		case "vcs.modified":
			if s.Value == "true" {
				dirty = " with uncommitted changes"
			}
		}
	}
	return rev + dirty
}
