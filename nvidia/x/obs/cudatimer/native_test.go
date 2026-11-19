package cudatimer

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

// Probe sizes, fixed in PREREG.md.
const (
	stepReads     = 4096
	stepWarps     = 4    // per block, one block per SM
	stepGapCycles = 4096 // control: a spin longer than the tick
	tearThreads   = 1024 // 32 readers per SM
	tearSeconds   = 2.5  // window length at the 3,003 MHz max clock
	tearLead      = 800 * time.Millisecond
	tearDelay     = 8000 // cycles between LO and HI in the delayed control
	rateNS        = 1_000_000_000
	ratePeriod    = 1_000_000 // series sample period, ns
	rateSeries    = 2048
	releases      = 64
	lateCycles    = 20000
	pingRounds    = 32
	maxGHz        = 3.003
)

// stdint is the part of stdint.h a device compile needs.
const stdint = `#pragma once
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef int int32_t;
`

// device is the native gate's state: one context, one loaded cubin.
type device struct {
	t      *testing.T
	dev    driver.Device
	mod    driver.Module
	sms    int
	dyn    uint32 // dynamic shared memory that fits one block per SM
	stream driver.Stream
}

func (d *device) attr(a driver.DeviceAttribute) int {
	d.t.Helper()
	v, err := d.dev.Attribute(a)
	if err != nil {
		d.t.Fatal(err)
	}
	return int(v)
}

func (d *device) alloc(n int) driver.DevicePtr {
	d.t.Helper()
	p, err := driver.MemAllocBytes(uint(8 * n))
	if err != nil {
		d.t.Fatal(err)
	}
	d.t.Cleanup(func() { p.Free() })
	d.zero(p, 8*n)
	return p
}

// zero clears n bytes at p on d.stream, ordered before the launches
// that follow it. A cuMemsetD8 would run on the legacy stream, which a
// non-blocking stream does not wait for, so a kernel could start on the
// values a reset was meant to clear.
func (d *device) zero(p driver.DevicePtr, n int) {
	d.t.Helper()
	if err := p.MemsetD8Async(0, uint(n), d.stream); err != nil {
		d.t.Fatal(err)
	}
}

// checkResetOrder is the control for zero: a fresh buffer is cleared and
// a one-read probe then stores the time in it, so a clear that ran after
// the probe leaves 0. A cuMemsetD8 in zero lands after the probe in most
// of these rounds on a GB10.
func checkResetOrder(d *device) {
	t := d.t
	for i := range 8 {
		rows, err := driver.MemAllocBytes(uint(8 * d.sms * tearThreads / 32 * TearRow))
		if err != nil {
			t.Fatal(err)
		}
		probe, err := driver.MemAllocBytes(8 * stepReads)
		if err != nil {
			t.Fatal(err)
		}
		d.zero(rows, 8*d.sms*tearThreads/32*TearRow)
		d.zero(probe, 8*stepReads)
		d.launch("timer_steps", 1, 32, 0, probe, uint32(1), uint32(0), uint32(0))
		g := d.read(probe, 1)[0]
		rows.Free()
		probe.Free()
		if g == 0 {
			t.Fatalf("control: round %d: a buffer reset ran after the launch that follows it", i)
		}
	}
}

func (d *device) read(p driver.DevicePtr, n int) []uint64 {
	d.t.Helper()
	v := make([]uint64, n)
	if err := p.CopyToHost(v); err != nil {
		d.t.Fatal(err)
	}
	return v
}

// launch runs kernel name and waits for it.
func (d *device) launch(name string, grid, block, dyn uint32, args ...any) {
	d.t.Helper()
	if err := d.run(name, grid, block, dyn, false, args...); err != nil {
		d.t.Fatal(err)
	}
}

// launchTogether runs kernel name, whose blocks wait for each other, so
// that every block is resident at once: it refuses a grid larger than
// the device can hold and launches cooperatively, which schedules all
// blocks together or fails, rather than leaving some to start only after
// others have finished.
func (d *device) launchTogether(name string, grid, block, dyn uint32, args ...any) error {
	return d.run(name, grid, block, dyn, true, args...)
}

func (d *device) run(name string, grid, block, dyn uint32, together bool, args ...any) error {
	f, err := d.mod.Function(name)
	if err != nil {
		return err
	}
	if dyn > 0 {
		if err := f.SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, int32(dyn)); err != nil {
			return fmt.Errorf("%s: dynamic shared memory %d: %w", name, dyn, err)
		}
	}
	ptrs := make([]unsafe.Pointer, len(args))
	for i, a := range args {
		switch a := a.(type) {
		case driver.DevicePtr:
			ptrs[i] = unsafe.Pointer(&a)
		case uint64:
			ptrs[i] = unsafe.Pointer(&a)
		case uint32:
			ptrs[i] = unsafe.Pointer(&a)
		default:
			return fmt.Errorf("%s: argument %d has type %T", name, i, a)
		}
	}
	g, b := driver.Dim3{X: grid, Y: 1, Z: 1}, driver.Dim3{X: block, Y: 1, Z: 1}
	if together {
		if v, err := d.dev.Attribute(driver.DevAttrCooperativeLaunch); err != nil || v == 0 {
			return fmt.Errorf("%s: device cannot launch cooperatively (%d, %v)", name, v, err)
		}
		perSM, err := f.MaxActiveBlocksPerMultiprocessorWithFlags(int32(block), uint(dyn), 0)
		if err != nil {
			return fmt.Errorf("%s: occupancy: %w", name, err)
		}
		if err := coresident(name, int(grid), int(perSM), d.sms); err != nil {
			return err
		}
		err = f.LaunchCooperativeKernel(g, b, dyn, d.stream, ptrs)
		if err != nil {
			return fmt.Errorf("%s: cooperative launch: %w", name, err)
		}
	} else if err := f.LaunchKernel(g, b, dyn, d.stream, ptrs); err != nil {
		return fmt.Errorf("%s: launch: %w", name, err)
	}
	if err := d.stream.Synchronize(); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	return nil
}

// coresident reports whether grid blocks fit on the device at once, at
// perSM resident blocks per SM on sms SMs.
func coresident(name string, grid, perSM, sms int) error {
	if c := perSM * sms; grid > c {
		return fmt.Errorf("%s: grid of %d blocks exceeds the %d that can be resident at once (%d per SM x %d SMs)", name, grid, c, perSM, sms)
	}
	return nil
}

// report is what one native run writes, alongside its ledger rows.
type report struct {
	Start          time.Time           `json:"start"`
	Lock           string              `json:"gpu_lock_held"`
	Label          string              `json:"gpu_lock_label"`
	Arch           string              `json:"arch"`
	SMs            int                 `json:"sms"`
	NVRTC          string              `json:"nvrtc"`
	CubinSHA       string              `json:"cubin_sha256"`
	Loops          map[string][]string `json:"loop_reads"` // timer reads of each kernel's loops
	Steps          map[string]stepOut  `json:"steps"`
	Nanos          []nanosOut          `json:"nanos"`
	Oversubscribed string              `json:"oversubscribed_release"`
	Unit           unitOut             `json:"unit"`
	Tears          map[string]tearOut  `json:"tears"`
	Rate           []rateOut           `json:"rate"`
	Release        map[string]relOut   `json:"release"`
	Ping           map[string]pingOut  `json:"ping"`
	Ledger         []claim             `json:"-"`
}

type stepOut struct {
	Readers, Deltas, Zero, Backward int
	MinNonzero, GCD, Align          uint64
	Tick                            uint64
	TickErr                         string      `json:",omitempty"`
	Top                             [][2]uint64 // most common steps: size, count
}

type nanosOut struct {
	Arm              string
	DeviceNS, HostNS uint64
	Ratio            float64
}

type unitOut struct {
	Launches          int
	HostSpanNS        int64
	DeviceSpanNS      uint64
	Rate, Uncertainty float64 // endpoints
	SlopeRate         float64 // least squares over all launches
	MaxHalfBracketNS  int64
}

type tearOut struct {
	Kernel string
	TearSummary
	WrapHostLead string   // how far into the window the wrap was predicted
	FirstTorn    []uint64 `json:",omitempty"` // window of the first torn reader
}

type rateOut struct {
	Arm             string
	GHz             float64 // ikettrace.SummarizeClock
	RateBlocks, SMs int
	MinBlockGHz     float64
	MaxBlockGHz     float64
	SeriesN         int
	SeriesMedianGHz float64
	SeriesMinGHz    float64
	SeriesMaxGHz    float64
	NVMLN           int
	NVMLMedianMHz   float64
	NVMLMinMHz      float64
	NVMLMaxMHz      float64
	Ratio           float64 // GHz / (NVML median / 1000)
}

type relOut struct {
	Late                    int // block that waited, or -1
	LateCycles              uint64
	Releases, Blocks, SMs   int
	SpreadMedian, SpreadMax float64
	FloorMedian, FloorMax   float64
	LateByNS                float64 `json:",omitempty"`
}

type pingOut struct {
	Slow                   int
	Blocks, SMs            int
	Peers                  []pingPeer
	Contain0               int
	MaxAbsOffset, MaxBound float64
	MedianRTT              float64
}

type pingPeer struct {
	Block, SM int
	Offset
}

// A claim is a ledger row in cuda-autodiscovery's Claim JSON.
type claim struct {
	Hypothesis struct {
		ID       string            `json:"id"`
		Subject  string            `json:"subject"`
		Property string            `json:"property"`
		Params   map[string]string `json:"params,omitempty"`
	} `json:"hypothesis"`
	Outcome  string     `json:"outcome"`
	Label    string     `json:"label"`
	Value    string     `json:"value"`
	Evidence []evidence `json:"evidence"`
	Time     time.Time  `json:"time"`
}

type evidence struct {
	Oracle  string `json:"oracle"`
	Outcome string `json:"outcome"`
	Basis   string `json:"basis"`
	Value   string `json:"value"`
	Detail  string `json:"detail"`
}

func (r *report) record(id, property string, ok bool, value, detail string) {
	var c claim
	c.Hypothesis.ID = "timer/" + id
	c.Hypothesis.Subject = r.Arch + " " + id
	c.Hypothesis.Property = property
	c.Outcome, c.Label = "refuted", "MEASURED"
	if ok {
		c.Outcome = "confirmed"
	}
	c.Value = value
	c.Evidence = []evidence{{Oracle: "cudatimer-native", Outcome: c.Outcome, Basis: "measured", Value: value, Detail: detail}}
	c.Time = time.Now().UTC()
	r.Ledger = append(r.Ledger, c)
}

// TestNative runs every probe on device 0 and writes report.json and
// ledger.jsonl to $CUDATIMER_OUT (or a temporary directory). It checks
// the SASS of the cubin it loads and fails if a control does not fire;
// a refuted hypothesis is a result, recorded, not a failure.
func TestNative(t *testing.T) {
	if os.Getenv("CUDATIMER_NATIVE") != "1" {
		t.Skip("set CUDATIMER_NATIVE=1 to probe the timers of device 0")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate without an inherited gpu lock: %v", err)
	}
	out := os.Getenv("CUDATIMER_OUT")
	if out == "" {
		out = t.TempDir()
	}
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	if err := driver.Init(0); err != nil {
		t.Fatal(err)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		t.Fatal(err)
	}
	ctx, err := dev.PrimaryCtxRetain()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.PrimaryCtxRelease() })
	if err := ctx.SetCurrent(); err != nil {
		t.Fatal(err)
	}
	d := &device{t: t, dev: dev}
	major, minor := d.attr(driver.DevAttrComputeCapabilityMajor), d.attr(driver.DevAttrComputeCapabilityMinor)
	d.sms = d.attr(driver.DevAttrMultiprocessorCount)
	perSM, optin := d.attr(driver.DevAttrMaxSharedMemoryPerMultiprocessor), d.attr(driver.DevAttrMaxSharedMemoryPerBlockOptin)
	if want := perSM/2 + 1024; want <= optin {
		d.dyn = uint32(want)
	}
	r := &report{
		Start: time.Now().UTC(), Lock: os.Getenv("GPU_LOCK_HELD"), Label: os.Getenv("GPU_LOCK_LABEL"),
		Arch: fmt.Sprintf("sm_%d%da", major, minor), SMs: d.sms,
		Steps: map[string]stepOut{}, Tears: map[string]tearOut{}, Release: map[string]relOut{}, Ping: map[string]pingOut{},
	}
	t.Logf("%s, %d SMs, %d B shared per SM, %d B opt-in; one-block-per-SM dynamic shared %d", r.Arch, d.sms, perSM, optin, d.dyn)

	cm, err := nvrtc.Compile(Source,
		nvrtc.WithName("cudatimer.cu"),
		nvrtc.WithHeader("cudaphase.h", ikettrace.PhaseHeader),
		nvrtc.WithHeader("stdint.h", stdint), // cudaphase.h includes it; NVRTC has none
		nvrtc.WithPhysicalArch(major, minor, "a"),
		nvrtc.WithNoCache(),
	)
	if err != nil {
		t.Fatalf("nvrtc: %v", err)
	}
	cubin := cm.CUBIN()
	r.NVRTC = os.Getenv("NVRTC_LIB_PATH")
	r.CubinSHA = fmt.Sprintf("%x", sha256.Sum256(cubin))
	if err := os.WriteFile(filepath.Join(out, "cudatimer.cubin"), cubin, 0o644); err != nil {
		t.Fatal(err)
	}
	r.Loops = checkSASS(t, cubin, out)
	if d.mod, err = driver.ModuleLoadData(cubin); err != nil {
		t.Fatalf("load cubin: %v", err)
	}
	t.Cleanup(func() { d.mod.Close() })
	if d.stream, err = driver.NewStream(driver.StreamNonBlocking); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.stream.Close() })

	write := func() {
		b, _ := json.MarshalIndent(r, "", "  ")
		os.WriteFile(filepath.Join(out, "report.json"), b, 0o644)
		var l []byte
		for _, c := range r.Ledger {
			b, _ := json.Marshal(c)
			l = append(append(l, b...), '\n')
		}
		os.WriteFile(filepath.Join(out, "ledger.jsonl"), l, 0o644)
	}
	defer write()

	checkResetOrder(d)
	tick := probeSteps(d, r)
	probeRate(d, r)
	probeUnit(d, r)
	probeRelease(d, r)
	probePing(d, r, tick)
	probeTears(d, r)
	var c claim
	c.Hypothesis.ID, c.Hypothesis.Subject, c.Hypothesis.Property = "timer/globaltimer/cross-gpu", r.Arch+" %globaltimer", "agrees across GPUs and over NVLink"
	c.Outcome, c.Label, c.Value, c.Time = "inconclusive", "UNVERIFIED", "not testable on one GB10", time.Now().UTC()
	c.Evidence = []evidence{}
	r.Ledger = append(r.Ledger, c)
}

// timerOperand matches the special register an S2R-family instruction reads.
var timerOperand = regexp.MustCompile(`SR_(GLOBALTIMER|CLOCK)(LO|HI)`)

// loopReads returns, for each loop of fn, its timer reads in address order,
// as SR name and width: "GLOBALTIMERLO.64" for a 64-bit pair read.
func loopReads(fn *sass.Function) ([][]string, error) {
	g, err := sass.NewCFG(fn)
	if err != nil {
		return nil, err
	}
	var all [][]string
	for _, l := range g.Loops() {
		var reads []string
		for _, b := range l.Blocks {
			for _, in := range g.Blocks[b].Instructions {
				m := timerOperand.FindStringSubmatch(in.Operands)
				if m == nil || !strings.Contains(in.Opcode, "S2") {
					continue
				}
				w := ".64"
				if strings.HasSuffix(in.Opcode, ".32") || in.Opcode == "S2R" || in.Opcode == "S2UR" {
					w = ".32"
				}
				reads = append(reads, m[1]+m[2]+w)
			}
		}
		all = append(all, reads)
	}
	return all, nil
}

// sassWant is, per kernel, a sequence that some loop's timer reads must
// contain contiguously once 64-bit clock reads (loop exits, spins) are
// dropped; reads that must appear in no loop are listed in forbid.
var sassWant = map[string]struct{ want, forbid []string }{
	"timer_tear_gt64":       {[]string{"GLOBALTIMERLO.64"}, []string{"GLOBALTIMERHI.32", "GLOBALTIMERLO.32"}},
	"timer_tear_gtsplit":    {[]string{"GLOBALTIMERLO.32", "GLOBALTIMERHI.32"}, []string{"GLOBALTIMERLO.64"}},
	"timer_tear_gtretry":    {[]string{"GLOBALTIMERHI.32", "GLOBALTIMERLO.32", "GLOBALTIMERHI.32"}, []string{"GLOBALTIMERLO.64"}},
	"timer_tear_gtdelayed":  {[]string{"GLOBALTIMERLO.32", "GLOBALTIMERHI.32"}, []string{"GLOBALTIMERLO.64"}},
	"timer_tear_clocksplit": {[]string{"CLOCKLO.32", "CLOCKHI.32"}, []string{"GLOBALTIMERLO.64"}},
	"timer_tear_clock64":    {[]string{"CLOCKLO.64"}, []string{"CLOCKLO.32", "CLOCKHI.32", "GLOBALTIMERLO.64"}},
	"timer_steps":           {[]string{"GLOBALTIMERLO.64"}, []string{"GLOBALTIMERLO.32"}},
}

func checkSASS(t *testing.T, cubin []byte, out string) map[string][]string {
	t.Helper()
	res, err := sass.Disassembler{Path: os.Getenv("NVDISASM")}.Disassemble(context.Background(), cubin, sass.Options{})
	if err != nil {
		t.Fatalf("nvdisasm: %v\n%s", err, res.Stderr)
	}
	os.WriteFile(filepath.Join(out, "cudatimer.sass"), res.Stdout, 0o644)
	dis, err := sass.Parse(strings.NewReader(string(res.Stdout)))
	if err != nil {
		t.Fatal(err)
	}
	loops := map[string][]string{}
	for name := range sassWant {
		fn := dis.Function(name)
		if fn == nil {
			t.Errorf("SASS gate: no function %s", name)
			continue
		}
		ls, err := loopReads(fn)
		if err != nil {
			t.Errorf("SASS gate: %s: %v", name, err)
			continue
		}
		for i, reads := range ls {
			loops[fmt.Sprintf("%s/%d", name, i)] = reads
		}
		if err := judgeLoops(name, ls); err != nil {
			t.Errorf("SASS gate: %v", err)
		}
	}
	return loops
}

// judgeLoops checks one kernel's loop reads against sassWant: no loop
// may hold a forbidden read, and some loop must hold the wanted reads
// contiguously once 64-bit clock reads (loop exits, spins) are dropped,
// unless the 64-bit clock read is what is wanted.
func judgeLoops(name string, loops [][]string) error {
	w, ok := sassWant[name]
	if !ok {
		return fmt.Errorf("%s: no expectation", name)
	}
	found := false
	for i, reads := range loops {
		var kept []string
		for _, r := range reads {
			if slices.Contains(w.forbid, r) {
				return fmt.Errorf("%s: loop %d reads %s: %v", name, i, r, reads)
			}
			if r != "CLOCKLO.64" || slices.Contains(w.want, r) {
				kept = append(kept, r)
			}
		}
		found = found || containsRun(kept, w.want)
	}
	if !found {
		return fmt.Errorf("%s: no loop reads %v; loops %v", name, w.want, loops)
	}
	return nil
}

func containsRun(s, run []string) bool {
	for i := 0; i+len(run) <= len(s); i++ {
		if slices.Equal(s[i:i+len(run)], run) {
			return true
		}
	}
	return false
}

// probeSteps measures the tick (H1) and returns it, or 0 if unresolved.
func probeSteps(d *device, r *report) uint64 {
	t := d.t
	readers := d.sms * stepWarps
	buf := d.alloc(readers * stepReads)
	run := func(name string, source, gap uint32) stepOut {
		d.launch("timer_steps", uint32(d.sms), 32*stepWarps, d.dyn, buf, uint32(stepReads), source, gap)
		v := d.read(buf, readers*stepReads)
		var s Steps
		for rd := range slices.Chunk(v, stepReads) {
			s.Add(rd)
		}
		o := stepOut{Readers: s.Readers, Deltas: s.Deltas, Zero: s.Zero, Backward: s.Backward, MinNonzero: s.MinNonzero, GCD: s.GCD, Align: s.Align}
		var err error
		if o.Tick, err = s.Tick(); err != nil {
			o.TickErr = err.Error()
		}
		for k, n := range s.Hist {
			o.Top = append(o.Top, [2]uint64{k, uint64(n)})
		}
		slices.SortFunc(o.Top, func(a, b [2]uint64) int { return int(b[1]) - int(a[1]) })
		o.Top = o.Top[:min(len(o.Top), 12)]
		r.Steps[name] = o
		t.Logf("steps %s: %+v", name, o)
		return o
	}
	gt := run("globaltimer", 0, 0)
	clk := run("clock64", 1, 0)
	gap := run("globaltimer-gap", 0, stepGapCycles)

	// Controls: clock64 never repeats, so its tick is unresolved; with a
	// spin longer than the tick the timer never repeats either.
	if clk.Zero != 0 || clk.TickErr == "" {
		t.Errorf("control: clock64 steps %+v resolved a tick", clk)
	}
	if gap.Zero != 0 {
		t.Errorf("control: %d of %d globaltimer reads repeated across a %d-cycle spin", gap.Zero, gap.Deltas, stepGapCycles)
	}
	tick := gt.Tick
	pow2 := tick != 0 && tick&(tick-1) == 0
	agree := tick != 0 && gt.Align%tick == 0 && gap.GCD%tick == 0
	r.record("globaltimer/tick", "smallest step, GCD of steps and value alignment agree on a power-of-two tick", pow2 && agree,
		fmt.Sprintf("%d ns", tick),
		fmt.Sprintf("readers %d, steps %d, zero %d, min %d, gcd %d, align %d, gap-run gcd %d, err %q", gt.Readers, gt.Deltas, gt.Zero, gt.MinNonzero, gt.GCD, gt.Align, gap.GCD, gt.TickErr))
	return tick
}

// sampleNVML reads the SM clock every 10 ms until stop is closed.
func sampleNVML(t *testing.T, stop <-chan struct{}) func() []float64 {
	var (
		mu sync.Mutex
		v  []float64
		wg sync.WaitGroup
	)
	dev, err := nvml.NewDeviceByIndex(0)
	if err != nil {
		t.Fatalf("nvml device: %v", err)
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		tk := time.NewTicker(10 * time.Millisecond)
		defer tk.Stop()
		for {
			select {
			case <-stop:
				return
			case <-tk.C:
				if mhz, err := dev.ClockInfo(nvml.ClockSm); err == nil {
					mu.Lock()
					v = append(v, float64(mhz))
					mu.Unlock()
				}
			}
		}
	}()
	return func() []float64 {
		wg.Wait()
		mu.Lock()
		defer mu.Unlock()
		return v
	}
}

// probeRate measures the SM clock against globaltimer and NVML (H4), and
// globaltimer against the host's monotonic clock (H2), in ABBA order.
func probeRate(d *device, r *report) {
	t := d.t
	if err := nvml.Init(); err != nil {
		t.Fatalf("nvml: %v", err)
	}
	defer nvml.Shutdown()
	rows := d.alloc(d.sms * 16)
	series := d.alloc(2 * rateSeries)
	sink := d.alloc(1)
	for _, arm := range []string{"idle", "load", "load", "idle"} {
		grid, block, load := uint32(1), uint32(32), uint32(0)
		if arm == "load" {
			grid, block, load = uint32(d.sms), 1024, 1
		}
		d.zero(rows, 8*d.sms*16)
		d.zero(series, 16*rateSeries)
		stop := make(chan struct{})
		nv := sampleNVML(t, stop)
		h0 := time.Now()
		d.launch("timer_rate", grid, block, 0, rows, series, uint32(rateSeries), uint64(ratePeriod), uint64(rateNS), load, sink)
		host := time.Since(h0)
		close(stop)
		mhz := nv()
		buf := d.read(rows, d.sms*16)
		sum, err := ikettrace.SummarizeClock(arm, buf[:int(grid)*16], 16, []ikettrace.Phase{{Name: "run", From: 0, To: 3}}, 10,
			ikettrace.PhaseClock{Start: 0, End: 3, TimerStart: 8, TimerEnd: 9, SMEnd: 11})
		if err != nil {
			t.Fatalf("%s: %v", arm, err)
		}
		o := rateOut{Arm: arm, GHz: sum.GHz, RateBlocks: sum.RateBlocks, SMs: sum.SMs, MinBlockGHz: math.Inf(1)}
		for b := range int(grid) {
			row := buf[b*16:]
			g := float64(row[3]-row[0]) / float64(row[9]-row[8])
			o.MinBlockGHz, o.MaxBlockGHz = min(o.MinBlockGHz, g), max(o.MaxBlockGHz, g)
		}
		ghz := SeriesGHz(d.read(series, 2*rateSeries))
		o.SeriesN, o.SeriesMedianGHz = len(ghz), Median(ghz)
		if len(ghz) > 0 {
			o.SeriesMinGHz, o.SeriesMaxGHz = slices.Min(ghz), slices.Max(ghz)
		}
		o.NVMLN, o.NVMLMedianMHz = len(mhz), Median(mhz)
		if len(mhz) > 0 {
			o.NVMLMinMHz, o.NVMLMaxMHz = slices.Min(mhz), slices.Max(mhz)
		}
		o.Ratio = o.GHz / (o.NVMLMedianMHz / 1000)
		r.Rate = append(r.Rate, o)
		dev := buf[9] - buf[8]
		n := nanosOut{Arm: arm, DeviceNS: dev, HostNS: uint64(host.Nanoseconds()), Ratio: float64(dev) / float64(host.Nanoseconds())}
		r.Nanos = append(r.Nanos, n)
		t.Logf("rate %+v; nanos %+v", o, n)
	}
	okRate, okNS, okSM := true, true, true
	var detail, nsDetail []string
	for i, o := range r.Rate {
		okRate = okRate && o.Ratio >= 0.98 && o.Ratio <= 1.02 && o.SeriesN >= 32
		if o.Arm == "load" {
			okSM = okSM && o.MaxBlockGHz/o.MinBlockGHz <= 1.01
		}
		detail = append(detail, fmt.Sprintf("%s %.4f GHz (blocks %.4f-%.4f, series n=%d median %.4f) vs NVML median %.0f MHz n=%d (%.0f-%.0f): ratio %.4f",
			o.Arm, o.GHz, o.MinBlockGHz, o.MaxBlockGHz, o.SeriesN, o.SeriesMedianGHz, o.NVMLMedianMHz, o.NVMLN, o.NVMLMinMHz, o.NVMLMaxMHz, o.Ratio))
		n := r.Nanos[i]
		okNS = okNS && n.Ratio >= 0.998 && n.Ratio <= 1.0
		nsDetail = append(nsDetail, fmt.Sprintf("%s device %d ns / host %d ns = %.6f", n.Arm, n.DeviceNS, n.HostNS, n.Ratio))
	}
	r.record("clock/rate", "SM cycles per globaltimer ns equal the NVML SM clock within 2%", okRate, fmt.Sprintf("%.4f", r.Rate[1].Ratio), strings.Join(detail, "; "))
	r.record("clock/per-sm-rate", "under load every SM's clock runs within 1% of the others", okSM, fmt.Sprintf("%.4f-%.4f GHz", r.Rate[1].MinBlockGHz, r.Rate[1].MaxBlockGHz), strings.Join(detail, "; "))
	r.record("globaltimer/unit-bracket", "a 1 s globaltimer spin fits in its host launch bracket (device/host span in [0.998, 1])", okNS, fmt.Sprintf("%.6f", r.Nanos[0].Ratio), strings.Join(nsDetail, "; "))
}

// Unit probe sizes (PREREG amendment 1).
const (
	unitLaunches = 40
	unitPeriod   = 125 * time.Millisecond
)

// probeUnit compares globaltimer with the host's monotonic clock over
// about 5 s of one-read launches (H2'): the launch latency appears only
// in the two endpoint brackets, not in the span.
func probeUnit(d *device, r *report) {
	t := d.t
	buf := d.alloc(1)
	var host []float64
	var dev []uint64
	var halfFirst, halfLast, halfMax int64
	t0 := time.Now()
	for i := range unitLaunches {
		time.Sleep(time.Until(t0.Add(time.Duration(i) * unitPeriod)))
		h0 := time.Now()
		d.launch("timer_steps", 1, 32, 0, buf, uint32(1), uint32(0), uint32(0))
		h1 := time.Now()
		half := h1.Sub(h0).Nanoseconds() / 2
		host = append(host, float64(h0.Sub(t0).Nanoseconds()+half))
		dev = append(dev, d.read(buf, 1)[0])
		if i == 0 {
			halfFirst = half
		}
		halfLast, halfMax = half, max(halfMax, half)
	}
	n := len(host)
	hs := host[n-1] - host[0]
	ds := dev[n-1] - dev[0]
	o := unitOut{Launches: n, HostSpanNS: int64(hs), DeviceSpanNS: ds, Rate: float64(ds) / hs,
		Uncertainty: float64(halfFirst+halfLast+32) / hs, MaxHalfBracketNS: halfMax}
	var mx, my float64
	for i := range n {
		mx += host[i]
		my += float64(dev[i] - dev[0])
	}
	mx, my = mx/float64(n), my/float64(n)
	var sxy, sxx float64
	for i := range n {
		x, y := host[i]-mx, float64(dev[i]-dev[0])-my
		sxy += x * y
		sxx += x * x
	}
	o.SlopeRate = sxy / sxx
	r.Unit = o
	t.Logf("unit %+v", o)
	ok := math.Abs(o.Rate-1) <= 1e-4 && math.Abs(o.Rate-1) <= o.Uncertainty+50e-6
	r.record("globaltimer/unit", "globaltimer advances one count per host CLOCK_MONOTONIC nanosecond within 100 ppm", ok,
		fmt.Sprintf("%.7f +- %.7f", o.Rate, o.Uncertainty),
		fmt.Sprintf("%d launches over %d host ns: device %d ns; endpoint rate %.7f +- %.7f, least-squares %.7f, max half bracket %d ns",
			n, o.HostSpanNS, ds, o.Rate, o.Uncertainty, o.SlopeRate, halfMax))
}

// probeRelease measures first reads after a flag release (H5a), with and
// without one block made late.
func probeRelease(d *device, r *report) {
	t := d.t
	blocks := d.sms
	buf := d.alloc(releases * blocks * ReleaseRow)
	words := d.alloc(2) // arrive, flag
	errw := d.alloc(1)
	run := func(name string, late uint32, cycles uint64) relOut {
		d.zero(buf, 8*releases*blocks*ReleaseRow)
		d.zero(words, 16)
		if err := d.launchTogether("timer_release", uint32(blocks), 64, d.dyn, buf, words, words+4, uint32(releases), late, cycles, errw); err != nil {
			t.Fatal(err)
		}
		if e := d.read(errw, 1)[0]; e != 0 {
			t.Fatalf("release %s: spin timed out (%#x)", name, e)
		}
		rs, err := DecodeReleases(d.read(buf, releases*blocks*ReleaseRow), blocks)
		if err != nil {
			t.Fatalf("release %s: %v", name, err)
		}
		s := SummarizeReleases(rs)
		o := relOut{Late: int(int32(late)), LateCycles: cycles, Releases: s.Releases, Blocks: blocks, SMs: s.SMs,
			SpreadMedian: Median(s.Spread), SpreadMax: slices.Max(s.Spread), FloorMedian: Median(s.Floor), FloorMax: slices.Max(s.Floor)}
		if int(late) < blocks {
			o.LateByNS = s.LateBy(int(late))
		}
		r.Release[name] = o
		t.Logf("release %s: %+v", name, o)
		return o
	}
	// Control: one block more than fits at once must be refused, not
	// launched to spin until some time out.
	f, err := d.mod.Function("timer_release")
	if err != nil {
		t.Fatal(err)
	}
	if err := f.SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, int32(d.dyn)); err != nil {
		t.Fatal(err)
	}
	perSM, err := f.MaxActiveBlocksPerMultiprocessorWithFlags(64, uint(d.dyn), 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("timer_release: %d resident blocks per SM", perSM)
	d.zero(words, 16)
	d.zero(errw, 8)
	over := int(perSM)*d.sms + 1
	big := d.alloc(releases * over * ReleaseRow)
	err = d.launchTogether("timer_release", uint32(over), 64, d.dyn, big, words, words+4, uint32(releases), ^uint32(0), uint64(0), errw)
	r.Oversubscribed = fmt.Sprint(err)
	if err == nil || !strings.Contains(err.Error(), "exceeds") {
		t.Fatalf("control: oversubscribed release grid of %d: err %v (device err word %#x), want refused", over, err, d.read(errw, 1)[0])
	}
	t.Logf("oversubscribed release refused: %v", err)
	base := run("base", ^uint32(0), 0)
	late := run("late", 5, lateCycles)
	ghz := r.Rate[0].GHz
	want := lateCycles / ghz
	if late.LateByNS < 0.8*want || late.LateByNS > 1.3*want {
		t.Errorf("control: block 5 late by %.0f ns, want about %.0f (%d cycles at %.3f GHz)", late.LateByNS, want, lateCycles, ghz)
	}
	if base.SMs != d.sms {
		t.Errorf("release: %d distinct SMs of %d", base.SMs, d.sms)
	}
	ok := base.SMs == d.sms && base.SpreadMedian <= 2000 && base.SpreadMedian <= base.FloorMedian+1000
	r.record("globaltimer/cross-sm-release", "first reads after a global-memory flag release agree across SMs (median spread <= 2 us and <= intra-SM floor + 1 us)", ok,
		fmt.Sprintf("median spread %.0f ns", base.SpreadMedian),
		fmt.Sprintf("%d releases, %d/%d SMs, spread median %.0f max %.0f ns, floor median %.0f max %.0f ns; control block 5 +%d cycles late by %.0f ns (want ~%.0f)",
			base.Releases, base.SMs, d.sms, base.SpreadMedian, base.SpreadMax, base.FloorMedian, base.FloorMax, uint64(lateCycles), late.LateByNS, want))
}

// probePing estimates each SM's timer offset from SM 0's (H5b).
func probePing(d *device, r *report, tick uint64) {
	t := d.t
	blocks := d.sms
	rows := d.alloc(blocks * pingRounds * PingRow)
	mail := d.alloc(2 * blocks)
	errw := d.alloc(1)
	run := func(name string, slow uint32, cycles uint64) pingOut {
		d.zero(rows, 8*blocks*pingRounds*PingRow)
		d.zero(mail, 16*blocks)
		if err := d.launchTogether("timer_pingpong", uint32(blocks), 32, d.dyn, rows, mail, uint32(pingRounds), slow, cycles, errw); err != nil {
			t.Fatal(err)
		}
		if e := d.read(errw, 1)[0]; e != 0 {
			t.Fatalf("ping %s: spin timed out (%#x)", name, e)
		}
		ex, sm, err := DecodePings(d.read(rows, blocks*pingRounds*PingRow), blocks, pingRounds)
		if err != nil {
			t.Fatal(err)
		}
		o := pingOut{Slow: int(int32(slow)), Blocks: blocks}
		seen := map[int]bool{sm[0]: true}
		var rtts []float64
		for k := 1; k < blocks; k++ {
			off, err := EstimateOffset(ex[k], tick)
			if err != nil {
				t.Fatalf("ping %s block %d: %v", name, k, err)
			}
			seen[sm[k]] = true
			o.Peers = append(o.Peers, pingPeer{Block: k, SM: sm[k], Offset: off})
			if off.Contains(0) {
				o.Contain0++
			}
			o.MaxAbsOffset = max(o.MaxAbsOffset, math.Abs(off.Offset))
			o.MaxBound = max(o.MaxBound, off.Bound)
			rtts = append(rtts, float64(off.RTT))
		}
		o.SMs = len(seen)
		o.MedianRTT = Median(rtts)
		r.Ping[name] = o
		t.Logf("ping %s: %d/%d contain 0, max |offset| %.0f, max bound %.0f, median rtt %.0f, %d SMs", name, o.Contain0, blocks-1, o.MaxAbsOffset, o.MaxBound, o.MedianRTT, o.SMs)
		return o
	}
	base := run("base", ^uint32(0), 0)
	slow := run("slow", 1, lateCycles)
	// Control: the slow peer's round trip grows by its wait, and its
	// estimate moves by about half of it.
	want := lateCycles / r.Rate[0].GHz
	b1, s1 := base.Peers[0].Offset, slow.Peers[0].Offset
	if grow := float64(s1.RTT) - float64(b1.RTT); grow < 0.8*want || grow > 1.3*want {
		t.Errorf("control: slow peer's round trip grew %.0f ns, want about %.0f", grow, want)
	}
	if shift := b1.Offset - s1.Offset; shift < 0.3*want || shift > 0.7*want {
		t.Errorf("control: slow peer's offset moved %.0f ns, want about %.0f", shift, want/2)
	}
	ok := base.SMs == d.sms && base.Contain0 == blocks-1
	var worst pingPeer
	for _, p := range base.Peers {
		if math.Abs(p.Offset.Offset)-p.Bound > math.Abs(worst.Offset.Offset)-worst.Bound || worst.Rounds == 0 {
			worst = p
		}
	}
	r.record("globaltimer/cross-sm-offset", "every SM's NTP offset interval from SM-of-block-0 contains 0", ok,
		fmt.Sprintf("%d/%d contain 0, max |offset| %.0f ns, max bound %.0f ns", base.Contain0, blocks-1, base.MaxAbsOffset, base.MaxBound),
		fmt.Sprintf("%d rounds per peer, %d/%d SMs, tick %d, median rtt %.0f ns, worst peer block %d SM %d offset %.0f +- %.0f; control +%d cycles: rtt %d->%d, offset %.0f->%.0f",
			pingRounds, base.SMs, d.sms, tick, base.MedianRTT, worst.Block, worst.SM, worst.Offset.Offset, worst.Bound, uint64(lateCycles), b1.RTT, s1.RTT, b1.Offset, s1.Offset))
}

// probeTears runs each tear kernel over a window that straddles a
// GLOBALTIMERLO wrap (H3).
func probeTears(d *device, r *report) {
	t := d.t
	readers := d.sms * tearThreads / 32
	rows := d.alloc(readers * TearRow)
	probe := d.alloc(stepReads)
	cycles := uint64(tearSeconds * maxGHz * 1e9)
	for i, k := range TearKernels {
		lead := "none"
		if strings.HasPrefix(k, "timer_tear_gt") {
			// Map globaltimer to the host clock with a one-read launch,
			// then start the window tearLead before the next wrap.
			h0 := time.Now()
			d.launch("timer_steps", 1, 32, 0, probe, uint32(1), uint32(0), uint32(0))
			h1 := time.Now()
			g := d.read(probe, 1)[0]
			mid := h0.Add(h1.Sub(h0) / 2)
			wrap := (g>>32 + 1) << 32
			at := mid.Add(time.Duration(wrap - g))
			if time.Until(at) < tearLead {
				at = at.Add(time.Duration(1 << 32))
			}
			t.Logf("tear %s: probe globaltimer %d, wrap in %v", k, g, time.Until(at))
			time.Sleep(time.Until(at.Add(-tearLead)))
			lead = tearLead.String()
		}
		d.zero(rows, 8*readers*TearRow)
		d.launch(k, uint32(d.sms), tearThreads, d.dyn, rows, cycles, uint32(tearDelay))
		ts, err := DecodeTears(d.read(rows, readers*TearRow))
		if err != nil {
			t.Fatal(err)
		}
		o := tearOut{Kernel: k, TearSummary: SummarizeTears(ts), WrapHostLead: lead}
		for _, tr := range ts {
			if tr.Wrapped && tr.Backward > 0 {
				o.FirstTorn = tr.Window
				break
			}
		}
		r.Tears[k] = o
		t.Logf("tear %d %s: %+v", i, k, o.TearSummary)
	}
	for _, k := range TearKernels {
		o := r.Tears[k]
		if o.Wrapped < readers/2 {
			t.Errorf("%s: only %d of %d readers saw the high word change", k, o.Wrapped, readers)
		}
	}
	ctl := r.Tears["timer_tear_gtdelayed"]
	if ctl.Wrapped == 0 || float64(ctl.Torn) < 0.9*float64(ctl.Wrapped) {
		t.Errorf("control: delayed split read tore in %d of %d wrapped readers, want >= 90%%", ctl.Torn, ctl.Wrapped)
	}
	for _, k := range TearKernels {
		o := r.Tears[k]
		safe := k == "timer_tear_gt64" || k == "timer_tear_gtretry" || k == "timer_tear_clock64"
		ok := o.Torn == 0 && o.WindowTorn == 0
		prop := "never steps backward across a high-word change"
		if !safe {
			ok = o.Torn > 0
			prop = "can tear: some reader steps backward across a high-word change"
		}
		if k == "timer_tear_gtdelayed" {
			prop = "control: tears in >= 90% of wrapped readers"
			ok = o.Wrapped > 0 && float64(o.Torn) >= 0.9*float64(o.Wrapped)
		}
		r.record("tear/"+strings.TrimPrefix(k, "timer_tear_"), prop, ok,
			fmt.Sprintf("%d of %d wrapped readers torn", o.Torn, o.Wrapped),
			fmt.Sprintf("readers %d, wrapped %d, unwrapped %d, torn %d (window %d), backward steps %d, reads %d, window lead %s", o.Readers, o.Wrapped, o.Unwrapped, o.Torn, o.WindowTorn, o.Backward, o.Reads, o.WrapHostLead))
	}
}
