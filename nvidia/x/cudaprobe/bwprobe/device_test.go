package bwprobe_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/bwprobe"
	"github.com/tmc/lib/nvidia/x/cudaprobe/smtopology"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// Environment of the device test. TestDevice reads all but childEnv,
// which names the job file of a TestChild process it starts.
const (
	outEnv       = "BWPROBE_OUT"       // new directory for facts.json, samples.jsonl, record.json
	processesEnv = "BWPROBE_PROCESSES" // fresh processes, default 12
	windowEnv    = "BWPROBE_WINDOW_MS" // timed window per launch, default 20
	unitsEnv     = "BWPROBE_UNITS"     // most pool units, default 6
	commitEnv    = "BWPROBE_COMMIT"    // revision of this code in the repository, for the record
	childEnv     = "BWPROBE_CHILD"
)

const (
	leadNS   = 2_000_000 // from the first block's start to the window
	maxTries = 3         // runs of one arm before it is given up as discarded
	dramL2s  = 4         // each DRAM buffer is this many times the L2 size
	l2Frac   = 8         // each L2 buffer is the L2 size over this
)

// Facts is what the probe read from the device before measuring.
type Facts struct {
	Index              int    `json:"index"`
	Device             string `json:"device"`
	Compute            string `json:"compute"`
	SMs                int    `json:"sms"`
	L2Bytes            int    `json:"l2_bytes"`
	CUDADriver         int    `json:"cuda_driver"`
	KernelDriver       string `json:"kernel_driver"`
	NVRTC              string `json:"nvrtc"`
	GreenMin           int    `json:"min_sm_partition_size"`
	GreenAlign         int    `json:"sm_coscheduled_alignment"`
	Granule            int    `json:"granule"`
	Groups             int    `json:"groups"`
	IgnoreCoscheduling bool   `json:"ignore_coscheduling"`
}

// A job is the work of one child process.
type job struct {
	Mode     string // "facts", "run", "check", "owned", "mix", "shapefacts", "shape", "wmixfacts" or "wmix"
	Dir      string
	Out      string
	Process  int
	WindowNS uint64
	Facts    Facts
	Arms     []bwprobe.Arm
}

func envInt(t *testing.T, name string, def int) int {
	s := os.Getenv(name)
	if s == "" {
		return def
	}
	n, err := strconv.Atoi(s)
	if err != nil || n <= 0 {
		t.Fatalf("%s=%q: want a positive count", name, s)
	}
	return n
}

// otherCompute returns how many compute processes the driver lists, or -1
// if nvidia-smi cannot say. The parent holds no context when it asks.
func otherCompute() int {
	out, err := exec.Command("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader").Output()
	if err != nil {
		return -1
	}
	n := 0
	for _, line := range strings.Split(string(out), "\n") {
		if strings.TrimSpace(line) != "" {
			n++
		}
	}
	return n
}

// TestDevice runs the probe on a CUDA device. Every sample comes from a
// child process; the test reduces what the children wrote into a record.
func TestDevice(t *testing.T) {
	dir := os.Getenv(outEnv)
	if dir == "" || os.Getenv(childEnv) != "" {
		t.Skipf("set %s to a new directory to run the probe on a CUDA device", outEnv)
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	processes := envInt(t, processesEnv, 12)
	window := uint64(envInt(t, windowEnv, 20)) * 1_000_000
	date := time.Now().UTC().Truncate(time.Second)
	factsPath := filepath.Join(dir, "facts.json")
	if log, err := child(t, dir, job{Mode: "facts", Dir: dir, Out: factsPath}); err != nil {
		t.Fatalf("facts: %v\n%s", err, log)
	} else if strings.Contains(log, "--- SKIP") {
		os.RemoveAll(dir)
		t.Skipf("no device:\n%s", log)
	}
	data, err := os.ReadFile(factsPath)
	if err != nil {
		t.Fatal(err)
	}
	var f Facts
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	// Pools are built from units of whole driver groups, as few groups
	// per unit as keep the units at or under the most asked for.
	unit := f.Granule * ((f.Groups + envInt(t, unitsEnv, 6) - 1) / envInt(t, unitsEnv, 6))
	units := f.Granule * f.Groups / unit
	t.Logf("%s, compute %s, %d SMs, L2 %d bytes, CUDA driver %d, kernel driver %s, NVRTC %s; driver split: %d groups of %d (ignore coscheduling %v); pools: %d units of %d SMs",
		f.Device, f.Compute, f.SMs, f.L2Bytes, f.CUDADriver, f.KernelDriver, f.NVRTC, f.Groups, f.Granule, f.IgnoreCoscheduling, units, unit)
	arms, err := bwprobe.Plan(f.SMs, unit, units)
	if err != nil {
		t.Fatal(err)
	}
	others := otherCompute()
	samplesPath := filepath.Join(dir, "samples.jsonl")
	log, err := bwprobe.Create(samplesPath)
	if err != nil {
		t.Fatal(err)
	}
	var all []bwprobe.Sample
	out := filepath.Join(dir, "child.jsonl")
	start := time.Now()
	for p := range processes {
		if clog, err := child(t, dir, job{Mode: "run", Dir: dir, Out: out, Process: p, WindowNS: window, Facts: f, Arms: arms}); err != nil {
			t.Fatalf("process %d: %v\n%s", p, err, clog)
		}
		fh, err := os.Open(out)
		if err != nil {
			t.Fatalf("process %d wrote no samples: %v", p, err)
		}
		got, err := bwprobe.ReadSamples(fh)
		fh.Close()
		os.Remove(out)
		if err != nil {
			t.Fatal(err)
		}
		for _, x := range got {
			if err := log.Write(x); err != nil {
				t.Fatal(err)
			}
		}
		all = append(all, got...)
		t.Logf("process %d: %d samples, %v", p, len(got), time.Since(start).Round(time.Second))
	}
	if err := log.Close(); err != nil {
		t.Fatal(err)
	}
	others = max(others, otherCompute())
	raw, err := os.ReadFile(samplesPath)
	if err != nil {
		t.Fatal(err)
	}

	rec := bwprobe.Record{
		Version: bwprobe.RecordVersion, Scope: bwprobe.Scope,
		Device: bwprobe.Device{Name: f.Device, ComputeCapability: f.Compute, SMs: f.SMs, L2Bytes: f.L2Bytes},
		Conditions: bwprobe.Conditions{CUDADriver: f.CUDADriver, KernelDriver: f.KernelDriver, NVRTC: f.NVRTC,
			Platform: runtime.GOOS + "/" + runtime.GOARCH, Processes: processes, Reps: 2,
			LeadNS: leadNS, WindowNS: int64(window), OtherComputeProcesses: others},
		Green: bwprobe.Green{Granule: f.Granule, Groups: f.Groups, Unit: unit, IgnoreCoscheduling: f.IgnoreCoscheduling,
			Pools: fmt.Sprintf("each pool is a whole number of units of %d SMs and is a contiguous run of the groups of %d SMs that cuDevSmResourceSplitByCount returns (flag ignore SM coscheduling), combined by cudagreen.Open in the driver's order; ", unit, f.Granule) +
				"pools were not chosen along instruction-cache sharing groups or any other measured SM topology, and sms_seen records which SMs each launch ran on"},
		Method: fmt.Sprintf("every arm runs twice in each fresh process, in mirrored order (forward then backward, or the reverse in odd processes); "+
			"a launch is one block of %d threads per SM it may use and works for a window of %d ns that opens %d ns after its first block starts; "+
			"rates are counted chunks over the device span of the counted chunks; a value is the median over processes of each process's mean; "+
			"a pair launches both kernels, on two streams of two green contexts, before waiting on either; "+
			"a run is discarded and retried up to %d times if a block started after the window opened, moved, counted nothing, or ran on an SM the arm does not allow; "+
			"the kernels are compiled once per run at run time by the NVRTC the conditions name, and every process loads that one CUBIN",
			bwprobe.Threads, window, leadNS, maxTries),
		Works: []bwprobe.WorkSpec{
			{Work: bwprobe.WorkDRAM, Kernel: bwprobe.CopyKernel, RateUnit: bwprobe.BytesPerSecond, WorkingSetBytes: 2 * dramBytes(f),
				Method: fmt.Sprintf("copy %d-byte chunks of a buffer of %d times the L2 size to another of the same size with ld.global.cg and st.global.cg; each side of a pair has its own buffers", bwprobe.ChunkBytes, dramL2s)},
			{Work: bwprobe.WorkL2, Kernel: bwprobe.CopyKernel, RateUnit: bwprobe.BytesPerSecond, WorkingSetBytes: 2 * l2Bytes(f),
				Method: fmt.Sprintf("the same copy over two buffers of 1/%d of the L2 size", l2Frac)},
			{Work: bwprobe.WorkFMA, Kernel: bwprobe.FMAKernel, RateUnit: bwprobe.FLOPPerSecond,
				Method: "fp32 multiply-adds on registers, eight independent chains per thread; no memory traffic but the block's result"},
		},
		NotMeasured: []string{
			"more than two concurrent launches",
			"stages that share SMs",
			"read-only and write-only traffic apart",
			"L2 residency of the L2 copy's buffers while the DRAM copy streams: its rate says what it got, not why",
			"which physical SMs each green context held, beyond that the two of a pair were disjoint",
			"any other device",
		},
		Provenance: bwprobe.Provenance{Commit: os.Getenv(commitEnv), Date: date, Raw: "samples.jsonl",
			RawSHA256: fmt.Sprintf("%x", sha256.Sum256(raw)), SourceSHA256: bwprobe.SourceSHA256()},
	}
	for _, x := range all {
		if x.CubinSHA256 != "" {
			rec.Provenance.CubinSHA256 = x.CubinSHA256
			break
		}
	}
	cubin, err := os.ReadFile(filepath.Join(dir, "bwprobe.cubin"))
	if err != nil {
		t.Fatal(err)
	}
	for i := range rec.Works {
		if rec.Works[i].CodeBytes, err = smtopology.CodeBytes(cubin, rec.Works[i].Kernel); err != nil {
			t.Fatal(err)
		}
	}
	rec.Alone, rec.Pairs, rec.Streams, rec.AA = bwprobe.Reduce(all)
	t.Logf("%d samples in all, %d discarded; other compute processes: %d", len(all), countDiscards(all), others)
	logTable(t, rec)
	enc, err := rec.Encode()
	if err != nil {
		data, _ := json.MarshalIndent(rec, "", "\t")
		os.WriteFile(filepath.Join(dir, "record.invalid.json"), data, 0o644)
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "record.json"), enc, 0o644); err != nil {
		t.Fatal(err)
	}
}

func countDiscards(all []bwprobe.Sample) int {
	n := 0
	for _, x := range all {
		if x.Discard != "" {
			n++
		}
	}
	return n
}

func logTable(t *testing.T, r bwprobe.Record) {
	var b strings.Builder
	gb := func(s bwprobe.Spread) string {
		return fmt.Sprintf("%.1f [%.1f, %.1f]", s.Median/1e9, s.Min/1e9, s.Max/1e9)
	}
	for _, a := range r.Alone {
		fmt.Fprintf(&b, "alone %-5s %-4s %3d SMs: %s G/s (n %d, %d discarded)\n", a.Restrict, a.Work, a.SMs, gb(a.Rate), a.N, a.Discards)
	}
	for _, p := range r.Pairs {
		fmt.Fprintf(&b, "pair %s %2d + %s %2d: a %s G/s (%.3f of alone), b %s G/s (%.3f of alone)",
			p.A.Work, p.A.SMs, p.B.Work, p.B.SMs, gb(p.A.Rate), p.A.OfAlone.Median, gb(p.B.Rate), p.B.OfAlone.Median)
		if p.Sum != nil {
			fmt.Fprintf(&b, ", sum %s G/s", gb(*p.Sum))
		}
		if p.OfUnion != nil {
			fmt.Fprintf(&b, " (%.3f of union alone)", p.OfUnion.Median)
		}
		fmt.Fprintf(&b, "; overlap %.3f; n %d, %d discarded\n", p.Overlap.Median, p.N, p.Discards)
	}
	for _, x := range r.Streams {
		fmt.Fprintf(&b, "streams %d:", x.Launches)
		for _, sh := range x.Shares {
			fmt.Fprintf(&b, " %d SMs %s (%.3f of alone)", sh.SMs, gb(sh.Rate), sh.OfAlone.Median)
		}
		fmt.Fprintf(&b, "; total %s G/s; overlap %.3f; n %d, %d discarded\n", gb(x.Total), x.Overlap.Median, x.N, x.Discards)
	}
	fmt.Fprintf(&b, "A/A %s over %s: %.4f [%.4f, %.4f], n %d\n", r.AA.Arm, r.AA.Of, r.AA.Ratio.Median, r.AA.Ratio.Min, r.AA.Ratio.Max, r.AA.N)
	t.Logf("rates in 1e9 units per second, median [min, max] over processes:\n%s", b.String())
}

func dramBytes(f Facts) int64 {
	return int64(dramL2s*f.L2Bytes) / bwprobe.ChunkBytes * bwprobe.ChunkBytes
}

func l2Bytes(f Facts) int64 {
	return int64(f.L2Bytes/l2Frac) / bwprobe.ChunkBytes * bwprobe.ChunkBytes
}

// child runs TestChild on j in a new process and returns its output.
func child(t *testing.T, dir string, j job) (string, error) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(j)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "job.json")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	defer os.Remove(path)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe, "-test.run=^TestChild$", "-test.v")
	cmd.Env = append(os.Environ(), childEnv+"="+path)
	b, err := cmd.CombinedOutput()
	if err == nil && !bytes.Contains(b, []byte("--- PASS")) && !bytes.Contains(b, []byte("--- SKIP")) {
		err = fmt.Errorf("child did not pass")
	}
	return string(b), err
}

// TestChild is one process of TestDevice.
func TestChild(t *testing.T) {
	path := os.Getenv(childEnv)
	if path == "" {
		t.Skip("runs only as a child of TestDevice")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var j job
	if err := json.Unmarshal(data, &j); err != nil {
		t.Fatal(err)
	}
	dev := cudatest.Require(t)
	defer dev.Close()
	switch j.Mode {
	case "facts":
		data, err := json.MarshalIndent(readFacts(t, dev), "", "\t")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(j.Out, append(data, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	case "run":
		runJob(t, dev, j)
	case "check":
		runCheck(t, dev, j)
	case "owned":
		runOwned(t, dev, j)
	case "mix":
		runMix(t, dev, j)
	case "shapefacts":
		data, err := json.MarshalIndent(shapeFacts(t, dev, j), "", "\t")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(j.Out, append(data, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	case "shape":
		runShape(t, dev, j)
	case "wmixfacts":
		data, err := json.MarshalIndent(wmixFacts(t, dev, j), "", "\t")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(j.Out, append(data, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	case "wmix":
		runWMix(t, dev, j)
	default:
		t.Fatalf("unknown mode %q", j.Mode)
	}
}

var moduleVersion = regexp.MustCompile(`\b\d+\.\d+(\.\d+)+\b`)

func readFacts(t *testing.T, dev *cuda.Device) Facts {
	f := Facts{Index: dev.Ordinal()}
	var err error
	if f.Device, err = dev.Name(); err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	f.Compute = fmt.Sprintf("%d.%d", major, minor)
	if f.SMs, err = dev.MultiprocessorCount(); err != nil {
		t.Fatal(err)
	}
	if f.L2Bytes, err = dev.Attribute(driver.DevAttrL2CacheSize); err != nil {
		t.Fatal(err)
	}
	if f.CUDADriver, err = driver.DriverGetVersion(); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile("/proc/driver/nvidia/version"); err == nil {
		line, _, _ := strings.Cut(string(b), "\n")
		f.KernelDriver = moduleVersion.FindString(line)
	}
	a, b, err := nvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	f.NVRTC = fmt.Sprintf("%d.%d", a, b)
	if err := cudagreen.Supported(); err != nil {
		t.Fatalf("green contexts: %v", err)
	}
	err = dev.WithContext(func() error {
		_, g, err := cudagreen.DeviceGranularity(dev.Raw())
		if err != nil {
			return err
		}
		f.GreenMin, f.GreenAlign = g.Min, g.Alignment
		// Splitting each SM apart from the hierarchy covers more of the
		// device; the probe launches no clusters, which is what the
		// hierarchy guards.
		g.IgnoreCoscheduling = true
		if g, err = cudagreen.DeviceSplit(dev.Raw(), g); err != nil {
			return err
		}
		f.Granule, f.Groups, f.IgnoreCoscheduling = g.Granule(), g.Groups, g.IgnoreCoscheduling
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return f
}

// A rig holds what every run of a child needs.
type rig struct {
	t        *testing.T
	dev      *cuda.Device
	job      job
	sms      int
	copyFn   driver.Function
	fmaFn    driver.Function
	sha      string
	stream   *cuda.Stream
	dram     [][2]cudamem.Slice[uint32] // per part of an arm: src, dst
	l2       [2]cudamem.Slice[uint32]   // src, dst
	out      []cudamem.Slice[uint64]    // per part of an arm
	ctl      cudamem.Slice[uint64]
	zero     []uint64
	green    map[string]*cudagreen.Partitions  // by the SMs of each part of an arm
	verified map[*cudagreen.Partitions][][]int // SMs each partition's probe saw
	log      *bwprobe.Log
}

func alloc[T any](r *rig, n int) cudamem.Slice[T] {
	s, err := cudamem.Alloc[T](r.dev, n)
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(s.Free) })
	return s
}

// filled allocates words 32-bit words and writes them, so that the memory
// is there to be read.
func filled(r *rig, words int64) cudamem.Slice[uint32] {
	s := alloc[uint32](r, int(words))
	if err := r.dev.WithContext(func() error { return s.Ptr().MemsetD32(1, uint(words)) }); err != nil {
		r.t.Fatal(err)
	}
	return s
}

func runJob(t *testing.T, dev *cuda.Device, j job) {
	f := j.Facts
	r := &rig{t: t, dev: dev, job: j, sms: f.SMs, zero: make([]uint64, f.SMs*bwprobe.OutWords),
		green:    make(map[string]*cudagreen.Partitions),
		verified: make(map[*cudagreen.Partitions][][]int)}
	r.module()
	var err error
	if r.stream, err = dev.NewStream(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(r.stream.Close) })
	parts := 0
	for _, a := range j.Arms {
		parts = max(parts, len(a.Parts))
	}
	r.dram = make([][2]cudamem.Slice[uint32], parts)
	r.out = make([]cudamem.Slice[uint64], parts)
	for i := range parts {
		for k := range 2 {
			r.dram[i][k] = filled(r, dramBytes(f)/4)
		}
		r.out[i] = alloc[uint64](r, len(r.zero))
	}
	for k := range 2 {
		r.l2[k] = filled(r, l2Bytes(f)/4)
	}
	r.ctl = alloc[uint64](r, 1)
	r.openGreen()
	if r.log, err = bwprobe.Create(j.Out); err != nil {
		t.Fatal(err)
	}
	defer r.log.Close()

	// One untimed run of every pair and streams arm warms the kernels,
	// the buffers and the green contexts.
	for _, a := range j.Arms {
		if a.Kind == bwprobe.KindPair || a.Kind == bwprobe.KindStreams {
			r.run(a)
		}
	}
	order := bwprobe.Order(j.Arms, j.Process)
	for i, a := range order {
		for try := range maxTries {
			x := r.run(a)
			x.Process, x.Rep, x.Try = j.Process, i/len(j.Arms), try
			if err := r.log.Write(x); err != nil {
				t.Fatal(err)
			}
			if x.Discard == "" {
				break
			}
		}
	}
}

// module loads the kernels, compiling the CUBIN if no earlier process left
// it in the job's directory, so every process runs the same machine code.
func (r *rig) module() {
	path := filepath.Join(r.job.Dir, "bwprobe.cubin")
	cubin, err := os.ReadFile(path)
	if err != nil {
		c, err := nvrtcx.Compile(bwprobe.Source(), nvrtcx.WithDeviceArch(r.dev), nvrtcx.WithNoCache(), nvrtcx.WithNoLineInfo())
		if err != nil {
			r.t.Fatal(err)
		}
		cubin = c.CUBIN()
		if err := os.WriteFile(path+".tmp", cubin, 0o644); err != nil {
			r.t.Fatal(err)
		}
		if err := os.Rename(path+".tmp", path); err != nil {
			r.t.Fatal(err)
		}
	}
	r.sha = fmt.Sprintf("%x", sha256.Sum256(cubin))
	var mod driver.Module
	err = r.dev.WithContext(func() error {
		var err error
		if mod, err = driver.ModuleLoadData(cubin); err != nil {
			return err
		}
		if r.copyFn, err = mod.Function(bwprobe.CopyKernel); err != nil {
			return err
		}
		r.fmaFn, err = mod.Function(bwprobe.FMAKernel)
		return err
	})
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(mod.Close) })
}

// openGreen opens the green contexts every arm needs and runs the
// partition probe on each, keeping the SMs it saw.
func (r *rig) openGreen() {
	f := r.job.Facts
	g := cudagreen.Granularity{Min: f.GreenMin, Alignment: f.GreenAlign, Groups: f.Groups, IgnoreCoscheduling: f.IgnoreCoscheduling}
	arch := "sm_" + strings.ReplaceAll(f.Compute, ".", "")
	open := func(sms ...int) *cudagreen.Partitions {
		var specs []cudagreen.Spec
		for i, n := range sms {
			specs = append(specs, cudagreen.Spec{Role: cudagreen.Role(i % 4), MinSMs: n, Fraction: float64(n) / float64(f.SMs)})
		}
		plan, err := cudagreen.ComputePlan(arch, f.SMs, g, specs)
		if err != nil {
			r.t.Fatalf("plan of %v SMs: %v", sms, err)
		}
		for i, n := range sms {
			if plan.Partitions[i].SMs != n {
				r.t.Fatalf("plan of %v SMs gave partition %d %d SMs", sms, i, plan.Partitions[i].SMs)
			}
		}
		var p *cudagreen.Partitions
		err = r.dev.WithContext(func() error {
			var err error
			if p, err = cudagreen.Open(r.dev.Raw(), plan); err != nil {
				return err
			}
			for i := range sms {
				s, err := p.Verify(i)
				if err != nil {
					return fmt.Errorf("partition %d: %w", i, err)
				}
				sms := make([]int, len(s.SMs))
				for k, sm := range s.SMs {
					sms[k] = int(sm)
				}
				r.verified[p] = append(r.verified[p], sms)
			}
			return nil
		})
		if err != nil {
			r.t.Fatalf("open %v SMs: %v", sms, err)
		}
		r.t.Cleanup(func() { r.dev.WithContext(p.Close) })
		r.t.Logf("green %v SMs: %v", sms, r.verified[p])
		return p
	}
	for _, a := range r.job.Arms {
		if a.Parts[0].Restrict != bwprobe.ByGreen {
			continue
		}
		sms := poolSMs(a)
		if key := fmt.Sprint(sms); r.green[key] == nil {
			r.green[key] = open(sms...)
		}
	}
}

// poolSMs returns the SMs of each part of arm a, in order.
func poolSMs(a bwprobe.Arm) []int {
	var sms []int
	for _, p := range a.Parts {
		sms = append(sms, p.SMs)
	}
	return sms
}

// run runs arm a once and returns its sample.
func (r *rig) run(a bwprobe.Arm) bwprobe.Sample {
	r.t.Helper()
	f := r.job.Facts
	x := bwprobe.Sample{Probe: "bw", Arm: a.Name, Kind: a.Kind, WindowNS: r.job.WindowNS, CubinSHA256: r.sha,
		Driver: fmt.Sprintf("cuda %d; kernel module %s", f.CUDADriver, f.KernelDriver), Toolkit: "nvrtc " + f.NVRTC}
	type launch struct {
		fn       driver.Function
		src, dst driver.DevicePtr
		chunks   uint64
		stream   driver.Stream
		allowed  []int // SMs the launch may run on; nil for any
	}
	ls := make([]launch, len(a.Parts))
	for i, p := range a.Parts {
		l := &ls[i]
		switch p.Work {
		case bwprobe.WorkDRAM:
			l.fn, l.src, l.dst, l.chunks = r.copyFn, r.dram[i][0].Ptr(), r.dram[i][1].Ptr(), uint64(dramBytes(f)/bwprobe.ChunkBytes)
		case bwprobe.WorkL2:
			l.fn, l.src, l.dst, l.chunks = r.copyFn, r.l2[0].Ptr(), r.l2[1].Ptr(), uint64(l2Bytes(f)/bwprobe.ChunkBytes)
		case bwprobe.WorkFMA:
			l.fn, l.src, l.dst, l.chunks = r.fmaFn, r.l2[0].Ptr(), r.l2[0].Ptr(), 1
		default:
			r.t.Fatalf("unknown work %q", p.Work)
		}
		if p.Restrict == bwprobe.ByGrid {
			l.stream = r.stream.Raw()
		} else {
			g := r.green[fmt.Sprint(poolSMs(a))]
			l.stream, l.allowed = g.Stream(i), r.verified[g][i]
		}
	}
	words := make([][]uint64, len(ls))
	err := r.dev.WithContext(func() error {
		if err := r.ctl.CopyFromHost([]uint64{0}); err != nil {
			return err
		}
		for i := range ls {
			if err := r.out[i].CopyFromHost(r.zero); err != nil {
				return err
			}
		}
		ctl, lead, window := r.ctl.Ptr(), uint64(leadNS), r.job.WindowNS
		for i := range ls {
			l := &ls[i]
			out := r.out[i].Ptr()
			args := []unsafe.Pointer{unsafe.Pointer(&l.src), unsafe.Pointer(&l.dst), unsafe.Pointer(&l.chunks),
				unsafe.Pointer(&ctl), unsafe.Pointer(&lead), unsafe.Pointer(&window), unsafe.Pointer(&out)}
			grid := driver.Dim3{X: uint32(a.Parts[i].SMs), Y: 1, Z: 1}
			if err := l.fn.LaunchKernel(grid, driver.Dim3{X: bwprobe.Threads, Y: 1, Z: 1}, 0, l.stream, args); err != nil {
				return fmt.Errorf("launch %s part %d: %w", a.Name, i, err)
			}
		}
		for i := range ls {
			if err := ls[i].stream.Synchronize(); err != nil {
				return err
			}
		}
		for i := range ls {
			words[i] = make([]uint64, a.Parts[i].SMs*bwprobe.OutWords)
			got := make([]uint64, len(r.zero))
			if err := r.out[i].CopyToHost(got); err != nil {
				return err
			}
			copy(words[i], got)
		}
		return nil
	})
	if err != nil {
		r.t.Fatal(err)
	}
	var dec []bwprobe.Launch
	for i, p := range a.Parts {
		l, why := bwprobe.Decode(words[i], r.job.WindowNS)
		per, unit := bwprobe.PerUnit(p.Work)
		x.Parts = append(x.Parts, bwprobe.Measured{Part: p, Rate: l.Rate(per), Unit: unit, SMsSeen: l.SMs, Chunks: l.Units, SpanNS: l.Span()})
		if why == "" && len(l.SMs) != p.SMs {
			why = bwprobe.DiscardPlacement
		}
		if why == "" && ls[i].allowed != nil {
			for _, sm := range l.SMs {
				if !slices.Contains(ls[i].allowed, sm) {
					why = bwprobe.DiscardPlacement
				}
			}
		}
		if x.Discard == "" {
			x.Discard = why
		}
		dec = append(dec, l)
	}
	for i := 1; x.Discard == "" && i < len(dec); i++ {
		for _, other := range dec[:i] {
			switch {
			case dec[i].Deadline != other.Deadline:
				x.Discard = bwprobe.DiscardDeadline
			case !bwprobe.Disjoint(dec[i], other):
				x.Discard = bwprobe.DiscardPlacement
			}
		}
	}
	if x.Discard == "" {
		x.Overlap = bwprobe.Overlap(r.job.WindowNS, dec...)
	}
	if x.Discard != "" {
		for i := range x.Parts {
			x.Parts[i].Rate = 0
		}
	}
	return x
}
