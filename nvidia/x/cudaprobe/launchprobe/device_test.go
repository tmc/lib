package launchprobe_test

import (
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/icacheprobe"
	"github.com/tmc/lib/nvidia/x/cudaprobe/launchprobe"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

var (
	outDir   = flag.String("launchprobe.out", "", "directory for the device test's JSONL; files must not exist")
	pass     = flag.Int("launchprobe.pass", 0, "index of this process among the run's processes")
	armsFlag = flag.String("launchprobe.arms", "", "regular expression selecting arms; all when empty")
	pieces   = flag.Int("launchprobe.pieces", 16, "pieces per chain")
	bigKB    = flag.Int("launchprobe.kb", 100, "machine code of a large code block, in KB")
)

const (
	warmups = 2
	maxSpin = 1 << 24
	threads = 64
)

// An arm is one way to run the chain.
type arm struct {
	mode string // stream, hostsync, spdl-early, graph, gpdl-late, gpdl-early, gpdl-flag, persist-free, persist-barrier
	grid string // all: one block per SM; half: one per two SMs
	fit  string // fill: a block takes the most shared memory a block may; light: none
	code string // small, bigsame, bigalt
	span int    // microseconds per piece
	null bool
}

func (a arm) name() string {
	return fmt.Sprintf("%s/%s/%s/%s/%d", a.mode, a.grid, a.fit, a.code, a.span)
}

// flags returns the kernel flags of the arm's mode and whether its
// kernels after the first are launched with programmatic stream
// serialization.
func (a arm) flags() (flags uint32, pdl bool) {
	switch a.mode {
	case "gpdl-late":
		return launchprobe.TriggerLate | launchprobe.GridWait, true
	case "gpdl-early", "spdl-early":
		return launchprobe.TriggerEarly | launchprobe.GridWait, true
	case "gpdl-flag":
		return launchprobe.TriggerEarly | launchprobe.FlagWait | launchprobe.Signal, true
	case "persist-barrier":
		flags = launchprobe.FlagWait | launchprobe.Signal
	}
	if a.code == "bigsame" {
		flags |= launchprobe.SameCode
	}
	return flags, false
}

// arms returns the arms of the probe: every mode at the base
// configuration, then one part varied at a time.
func arms() []arm {
	base := arm{grid: "all", fit: "fill", code: "small", span: 80}
	with := func(a arm, modes ...string) []arm {
		var out []arm
		for _, m := range modes {
			a.mode = m
			out = append(out, a)
			if m == "stream" {
				a.null = true
				out = append(out, a)
				a.null = false
			}
		}
		return out
	}
	vary := func(f func(*arm)) arm {
		a := base
		f(&a)
		return a
	}
	return slices.Concat(
		with(base, "stream", "hostsync", "spdl-early", "graph", "gpdl-late", "gpdl-early", "gpdl-flag", "persist-free", "persist-barrier"),
		with(vary(func(a *arm) { a.span = 160 }), "stream"),
		with(vary(func(a *arm) { a.span = 20 }), "stream", "hostsync", "graph", "gpdl-late", "gpdl-flag", "persist-barrier"),
		with(vary(func(a *arm) { a.span = 320 }), "stream", "hostsync", "graph", "gpdl-late", "gpdl-flag", "persist-barrier"),
		with(vary(func(a *arm) { a.grid = "half" }), "stream", "graph", "gpdl-late", "gpdl-early", "gpdl-flag"),
		with(vary(func(a *arm) { a.fit = "light" }), "stream", "graph", "gpdl-early", "gpdl-flag"),
		with(vary(func(a *arm) { a.code = "bigsame" }), "stream", "graph", "gpdl-late", "persist-barrier"),
		with(vary(func(a *arm) { a.code = "bigalt" }), "stream", "graph", "gpdl-late", "gpdl-flag", "persist-barrier"),
	)
}

// A module is one compilation of the probe's kernels.
type module struct {
	a, b, persist driver.Function
	layerBytes    int // machine code of one layer kernel
	persistBytes  int
	sha           string
}

// A rig is a device with what every chain needs.
type rig struct {
	t      *testing.T
	dev    *cuda.Device
	stream *cuda.Stream
	sms    int
	fill   int // shared memory of a filling block
	driver string
	nvrtc  string
	out    *os.File
	smOut  *os.File
	order  int
	stamps cudamem.Slice[uint64]
	done   cudamem.Slice[uint32]
	sink   cudamem.Slice[uint32]
	zero   []uint64
	host   []uint64
}

func newRig(t *testing.T) *rig {
	dev := cudatest.Require(t)
	r := &rig{t: t, dev: dev}
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	if r.sms, err = dev.MultiprocessorCount(); err != nil {
		t.Fatal(err)
	}
	if r.fill, err = dev.Attribute(driver.DevAttrMaxSharedMemoryPerBlockOptin); err != nil {
		t.Fatal(err)
	}
	perSM, err := dev.Attribute(driver.DevAttrMaxSharedMemoryPerMultiprocessor)
	if err != nil {
		t.Fatal(err)
	}
	v, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := nvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	r.driver, r.nvrtc = fmt.Sprintf("cuda driver api %d", v), fmt.Sprintf("nvrtc %d.%d", major, minor)
	t.Logf("device: %s, %d SMs, %s, %s; shared memory %d per block, %d per SM", name, r.sms, r.driver, r.nvrtc, r.fill, perSM)
	if 2*r.fill <= perSM {
		t.Logf("two filling blocks fit one SM: the fill arms do not hold an SM to one block")
	}
	if r.stream, err = dev.NewStream(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(r.stream.Close) })
	n := *pieces * r.sms * launchprobe.Words
	r.stamps, r.done, r.sink = alloc[uint64](r, n), alloc[uint32](r, *pieces+1), alloc[uint32](r, r.sms)
	r.zero, r.host = make([]uint64, n), make([]uint64, n)
	if *outDir != "" {
		r.out = r.create(fmt.Sprintf("n9-%02d.jsonl", *pass))
		r.smOut = r.create(fmt.Sprintf("n9-sm-%02d.jsonl", *pass))
	}
	return r
}

func (r *rig) create(name string) *os.File {
	f, err := os.OpenFile(filepath.Join(*outDir, name), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() {
		if err := f.Close(); err != nil {
			r.t.Error(err)
		}
	})
	return f
}

func alloc[T any](r *rig, n int) cudamem.Slice[T] {
	r.t.Helper()
	s, err := cudamem.Alloc[T](r.dev, n)
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(s.Free) })
	return s
}

// compile compiles the kernels with code blocks of stmts statements.
func (r *rig) compile(stmts int) module {
	r.t.Helper()
	compiled, err := nvrtcx.Compile(launchprobe.Source(stmts), nvrtcx.WithDeviceArch(r.dev), nvrtcx.WithNoCache())
	if err != nil {
		r.t.Fatal(err)
	}
	cubin := compiled.CUBIN()
	mod, err := compiled.Load(r.dev)
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(mod.Close) })
	m := module{sha: fmt.Sprintf("%x", sha256.Sum256(cubin))}
	for _, k := range []struct {
		name string
		fn   *driver.Function
		n    *int
	}{
		{launchprobe.LayerA, &m.a, &m.layerBytes},
		{launchprobe.LayerB, &m.b, new(int)},
		{launchprobe.Persist, &m.persist, &m.persistBytes},
	} {
		if *k.fn, err = mod.Function(k.name); err != nil {
			r.t.Fatal(err)
		}
		if *k.n, err = icacheprobe.CodeBytes(cubin, k.name); err != nil {
			r.t.Fatal(err)
		}
	}
	return m
}

// A chain is an arm ready to run.
type chain struct {
	arm   arm
	mod   module
	grid  int
	run   func() error // enqueue the whole chain on the stream
	edges int          // programmatic edges of the arm's graph
	n     int          // samples written
}

func (r *rig) launcher(fn driver.Function, c *chain, pdl bool) *cudalaunch.Launcher {
	shared := 0
	if c.arm.fit == "fill" {
		shared = r.fill
	}
	l := cudalaunch.Kernel(fn).Grid(uint32(c.grid), 1, 1).Block(threads, 1, 1).SharedMem(uint32(shared)).On(r.stream)
	if err := l.PrepareSharedMem(r.dev); err != nil {
		r.t.Fatal(err)
	}
	if pdl {
		l = l.WithProgrammaticStreamSerialization(true)
	}
	return l
}

// build prepares a's chain: its launchers and, for a graph mode, its
// instantiated graph.
func (r *rig) build(a arm, mod module) *chain {
	r.t.Helper()
	c := &chain{arm: a, mod: mod, grid: r.sms}
	if a.grid == "half" {
		c.grid = r.sms / 2
	}
	flags, pdl := a.flags()
	span := uint32(a.span * 1000)
	if a.mode == "persist-free" || a.mode == "persist-barrier" {
		l := r.launcher(mod.persist, c, false)
		c.run = func() error {
			return l.Launch(r.stamps, r.done, r.sink, uint32(*pieces), span, flags, uint32(maxSpin))
		}
		return c
	}
	launchers := make([]*cudalaunch.Launcher, *pieces)
	for i := range launchers {
		fn := mod.a
		if a.code == "bigalt" && i%2 == 1 {
			fn = mod.b
		}
		launchers[i] = r.launcher(fn, c, pdl && i > 0)
	}
	each := func() error {
		for i, l := range launchers {
			if err := l.Launch(r.stamps, r.done, r.sink, uint32(i), span, flags, uint32(maxSpin)); err != nil {
				return fmt.Errorf("launch piece %d: %w", i, err)
			}
		}
		return nil
	}
	switch a.mode {
	case "stream", "spdl-early":
		c.run = each
		return c
	case "hostsync":
		// The host waits for each piece before it launches the next.
		c.run = func() error {
			for i, l := range launchers {
				if err := l.Launch(r.stamps, r.done, r.sink, uint32(i), span, flags, uint32(maxSpin)); err != nil {
					return fmt.Errorf("launch piece %d: %w", i, err)
				}
				if err := r.stream.Synchronize(nil); err != nil {
					return fmt.Errorf("wait for piece %d: %w", i, err)
				}
			}
			return nil
		}
		return c
	}
	var lerr error
	g, err := cudagraph.Capture(r.stream, func() { lerr = each() })
	if g != nil {
		r.t.Cleanup(func() { g.Destroy() })
	}
	if err != nil || lerr != nil {
		r.t.Fatalf("%s: capture: %v %v", a.name(), err, lerr)
	}
	if c.edges, err = g.ProgrammaticEdges(); err != nil {
		r.t.Fatalf("%s: %v", a.name(), err)
	}
	exec, err := g.Instantiate()
	if exec != nil {
		r.t.Cleanup(func() { exec.Destroy() })
	}
	if err != nil {
		r.t.Fatalf("%s: %v", a.name(), err)
	}
	c.run = func() error { return exec.Launch(r.stream) }
	return c
}

// once runs c's chain once and reduces its stamps.
func (r *rig) once(c *chain) (launchprobe.Chain, error) {
	n := *pieces * c.grid * launchprobe.Words
	if err := r.stamps.CopyFromHost(r.zero); err != nil {
		return launchprobe.Chain{}, err
	}
	done := make([]uint32, *pieces+1)
	done[0] = uint32(c.grid)
	if err := r.done.CopyFromHost(done); err != nil {
		return launchprobe.Chain{}, err
	}
	if err := c.run(); err != nil {
		return launchprobe.Chain{}, err
	}
	if err := r.stream.Synchronize(nil); err != nil {
		return launchprobe.Chain{}, err
	}
	if err := r.stamps.CopyToHost(r.host); err != nil {
		return launchprobe.Chain{}, err
	}
	return launchprobe.Analyze(r.host[:n], *pieces, c.grid)
}

// write writes one line per metric of ch, and one per SM with a landing.
func (r *rig) write(c *chain, ch launchprobe.Chain) {
	r.t.Helper()
	var land []float64
	bySM := make(map[int][]float64)
	for _, l := range ch.Landings {
		land = append(land, l.NS)
		bySM[l.SM] = append(bySM[l.SM], l.NS)
	}
	bytes := c.mod.layerBytes
	if c.arm.mode == "persist-free" || c.arm.mode == "persist-barrier" {
		bytes = c.mod.persistBytes
	}
	note := fmt.Sprintf("pieces=%d grid=%d gap_min=%.0f gap_max=%.0f early=%d moved=%d sms=%d shared=%d polls=%d pedges=%d",
		*pieces, c.grid, slices.Min(ch.Gaps), slices.Max(ch.Gaps), ch.Early, ch.Moved, ch.SMs, ch.Shared, ch.Polls, c.edges)
	metrics := []struct {
		name string
		ns   float64
		unit string
	}{
		{"gap", launchprobe.Median(ch.Gaps), "device ns per boundary, median over the chain's boundaries"},
		{"gapmax", slices.Max(ch.Gaps), "device ns, largest boundary gap of the chain"},
		{"idle", ch.Idle(), "device ns per chain, span less sum of pieces"},
		{"span", ch.Span, "device ns per chain"},
		{"sum", ch.Sum, "device ns per chain, sum of pieces"},
		{"over", ch.Span - float64(*pieces*c.arm.span*1000), "device ns per chain, span less pieces times the set span"},
		{"work", ch.Work, "device ns per piece and block, spin only"},
		{"code", ch.Code, "device ns per piece and block, code block only"},
		{"wait", ch.Wait, "device ns per piece and block, landing to start"},
		{"stagger", ch.Stagger, "device ns per piece, first start to last start"},
		{"ahead", ch.Ahead, "device ns per block, landing to the previous piece's last end"},
	}
	if len(land) > 0 {
		metrics = append(metrics, struct {
			name string
			ns   float64
			unit string
		}{"land", launchprobe.Median(land), "device ns per SM and boundary, previous block's end to next block's landing"})
	}
	r.t.Logf("%-40s null=%-5v sample=%d gap=%.0f idle=%.0f span=%.0f ahead=%.0f landings=%d land=%.0f  %s",
		c.arm.name(), c.arm.null, c.n, launchprobe.Median(ch.Gaps), ch.Idle(), ch.Span, ch.Ahead, len(land), launchprobe.Median(land), note)
	if r.out != nil {
		for _, m := range metrics {
			r.line(r.out, launchprobe.Sample{
				Probe: "N9", Arm: m.name + ":" + c.arm.name(), Null: c.arm.null, Sample: c.n, Order: r.order,
				NS: m.ns, Unit: m.unit, SMs: r.sms, CodeBytes: bytes, CubinSHA256: c.mod.sha,
				Driver: r.driver, Toolkit: r.nvrtc, Note: note,
			})
		}
		if !c.arm.null {
			for _, sm := range slices.Sorted(func(yield func(int) bool) {
				for sm := range bySM {
					if !yield(sm) {
						return
					}
				}
			}) {
				r.line(r.smOut, launchprobe.SMSample{
					Run: *pass*2 + c.n, SMID: sm, Metric: "land:" + c.arm.name(), NS: launchprobe.Median(bySM[sm]),
				})
			}
		}
	}
	r.order++
	c.n++
}

func (r *rig) line(f *os.File, v any) {
	r.t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		r.t.Fatal(err)
	}
	if _, err := f.Write(append(b, '\n')); err != nil {
		r.t.Fatal(err)
	}
}

// TestN9Device runs every arm's chain in ABBA order, after two untimed
// chains of each, and writes one sample per chain and metric. It skips
// without a device.
func TestN9Device(t *testing.T) {
	list := arms()
	if *armsFlag != "" {
		re, err := regexp.Compile(*armsFlag)
		if err != nil {
			t.Fatal(err)
		}
		list = slices.DeleteFunc(list, func(a arm) bool { return !re.MatchString(a.name()) })
	}
	if len(list) == 0 {
		t.Fatal("no arms selected")
	}
	r := newRig(t)
	small := r.compile(0)
	var big module
	if slices.ContainsFunc(list, func(a arm) bool { return a.code != "small" }) {
		const cal = 500
		per := float64(r.compile(cal).layerBytes-small.layerBytes) / cal
		stmts := int(float64(*bigKB) * 1024 / per)
		big = r.compile(stmts)
		t.Logf("code: %.2f bytes per statement; %d statements: layer %d bytes, persistent kernel %d bytes; small layer %d bytes",
			per, stmts, big.layerBytes, big.persistBytes, small.layerBytes)
	}
	var chains []*chain
	for _, a := range list {
		mod := small
		if a.code != "small" {
			mod = big
		}
		c := r.build(a, mod)
		_, pdl := a.flags()
		if pdl && a.mode != "spdl-early" && c.edges != *pieces-1 {
			t.Errorf("%s: graph has %d programmatic edges, want %d; arm dropped", a.name(), c.edges, *pieces-1)
			continue
		}
		for range warmups {
			if _, err := r.once(c); err != nil {
				t.Fatalf("%s: warmup: %v", a.name(), err)
			}
		}
		chains = append(chains, c)
	}
	back := slices.Clone(chains)
	slices.Reverse(back)
	for _, c := range slices.Concat(chains, back) {
		ch, err := r.once(c)
		if err != nil {
			t.Errorf("%s: %v", c.arm.name(), err)
			continue
		}
		r.write(c, ch)
	}
}
