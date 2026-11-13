package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"maps"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/qualify"
)

// An egraphIKETDelay plants a busy-wait of Ns nanoseconds at the end of
// every CTA of decode kernel Kernel (an index into [egraphIKET.kernels]), a
// delay of known size for a positive control. Ns 0 plants nothing.
type egraphIKETDelay struct {
	Kernel int
	Ns     uint64
}

// parseEgraphIKETDelay parses -egraph-iket-delay's kernel:ns.
func parseEgraphIKETDelay(s string) (egraphIKETDelay, error) {
	if s == "" {
		return egraphIKETDelay{}, nil
	}
	k, ns, ok := strings.Cut(s, ":")
	if !ok {
		return egraphIKETDelay{}, fmt.Errorf("e-graph iket delay %q: want kernel:ns", s)
	}
	kernel, err := strconv.Atoi(k)
	if err != nil || kernel < 0 {
		return egraphIKETDelay{}, fmt.Errorf("e-graph iket delay %q: bad kernel index", s)
	}
	n, err := strconv.ParseUint(ns, 10, 64)
	if err != nil || n == 0 {
		return egraphIKETDelay{}, fmt.Errorf("e-graph iket delay %q: bad nanoseconds", s)
	}
	return egraphIKETDelay{Kernel: kernel, Ns: n}, nil
}

// egraphIKETMaxMembers bounds egraph.fused_members and egraph.rewrites:
// each lists at most this many names, and egraph.fused_count and
// egraph.rewrite_count say how many there are.
const egraphIKETMaxMembers = 8

// egraphIKETStepSpanBudget is the most spans one traced decode step may
// produce: for Llama-3.2-1B, a step, 17 layer groups and 114 kernels, or
// 82 kernels and 66 megakernel stages, then 2 glue kernels and 5 host
// spans. A step over it is an error.
const egraphIKETStepSpanBudget = 200

// egraphIKETMaxSpans is the most spans one trace exports, session span
// included: [cudaotlp.PrepareExport]'s default limit. Past it, the trace
// keeps every other step it holds and stamps SampleRate ([egraphIKET.keep]).
const egraphIKETMaxSpans = 32000

// egraphIKETMaxCardinality bounds the distinct values a trace exports of
// each provenance attribute: one per plan or kernel definition, of which a
// decoder has a few dozen.
const egraphIKETMaxCardinality = 64

// egraphIKETLaunchNs is the per-launch overhead the e-graph cost model adds
// to every kernel: cudalower.CostConfig's default of 2000 ns
// (nvidia/x/egraph/cudalower/cost.go), an assumed figure, not a measurement.
// predictedNs takes it back out, since IKET times a kernel from its first
// CTA's entry and sees no launch overhead.
const egraphIKETLaunchNs = 2000

// egraphIKETOrderSlackNs is how far a launch may appear to start before the
// launch it follows ends: %globaltimer is read on different SMs, and L4's
// ticks are 1,024 ns.
const egraphIKETOrderSlackNs = 2 * iket.DefaultGlobalTimerToleranceNs

// An egraphIKET times every generated launch of the decode step with IKET
// (-egraph-iket): one range per CTA, from thread 0's entry to the CTA's
// last thread's exit. A kernel launched on its own records into the buffer
// of its definition, eg_iket_prof[slot] ([cudalower.AddIKETScope]); a
// megakernel records per-warp stage ranges into the buffer it takes as its
// last argument ([cudalower.Megakernel.TracedCUDA]).
//
// Each decode step is reset, run, and read back, then becomes a step span
// with one layer span per layer and one kernel span per launch, and stage
// spans under a megakernel's kernel span. Timestamp kernels bracket the
// step's hand-written glue, the embedding lookup and the argmax, which
// become kernel spans of their own, and host spans cover what the host
// does between steps ([egraphIKET.hostSpans]).
type egraphIKET struct {
	delay   egraphIKETDelay
	profile cudadevicetable.Profile
	kernels []egraphIKETKernel // by slot, in source order
	slots   map[string]int     // kernel name, without template arguments -> slot

	cost    cudalower.CostConfig
	hasCost bool
	sigs    map[*cudalower.Plan]string

	// l2GBps is the measured L2 rate the step is priced as replayed at,
	// or 0; level and levelReason are the memory level priceStep chose
	// for the step's bytes, and why.
	l2GBps      float64
	level       string
	levelReason string

	// Set by alloc.
	launches []egraphStepLaunch
	bufs     []egraphIKETBuffer // by slot, then one per megakernel launch
	megaBuf  map[int]int        // launch index -> index in bufs

	dev     *cuda.Device
	traceID string

	// The timestamp kernels, their buffer, and the clock they calibrate.
	stampFn, ticksFn driver.Function
	stamps           cudamem.Slice[uint64]
	clock            egraphClock

	// The traced steps, in step order. Every step keeps its step, glue
	// and host spans; only those whose index is a multiple of rate keep
	// their layer, kernel and stage spans, each standing for rate steps.
	steps     []egraphIKETStep
	rate      int
	nspans    int  // spans in steps, host spans at their most
	decoded   int  // decode steps traced
	truncated bool // a step was dropped: the trace had no room for it

	cur     egraphStepTimes // the step in progress
	prefill egraphIKETPrefill

	// tracing is the run's tracing configuration: its sample chooses
	// the traced steps, and its Stages exports megakernel stage spans.
	// gap gathers the untraced steps since the last traced one.
	tracing egraphTracing
	gap     egraphIKETGap
	// sessionAttrs are added to the session span: GPU telemetry.
	sessionAttrs map[string]any
}

// annotateStep adds attrs to the step span of decode step step, if it is
// the last step kept.
func (ik *egraphIKET) annotateStep(step int, attrs map[string]any) {
	if len(ik.steps) == 0 || ik.steps[len(ik.steps)-1].index != step {
		return
	}
	maps.Copy(ik.steps[len(ik.steps)-1].head[0].Attrs, attrs)
}

// An egraphIKETStep is one traced decode step: its step and glue spans,
// its layer, kernel and stage spans unless sampled away, all on the
// device clock, the host readings its host spans come from, and the
// untraced steps that ran since the traced step before it.
type egraphIKETStep struct {
	index int
	n     int // the step's place among the traced steps
	head  []cudaotlp.Span
	body  []cudaotlp.Span
	times egraphStepTimes
	gap   egraphIKETGap
}

// count returns the spans st exports, host spans at their most.
func (st *egraphIKETStep) count() int {
	n := len(st.head) + len(st.body)
	if st.times.begin != 0 {
		n += egraphIKETHostSpans
	}
	if st.gap.steps > 0 {
		n++
	}
	return n
}

// An egraphIKETGap is a run of decode steps -trace-sample left untraced:
// the host's bracket of them, on CLOCK_MONOTONIC, and their number.
type egraphIKETGap struct {
	begin, end uint64
	steps      int
}

// untracedBegin and untracedEnd bracket a decode step -trace-sample does
// not trace.
func (ik *egraphIKET) untracedBegin() {
	if ik.gap.steps == 0 {
		ik.gap.begin = monotonic()
	}
}

func (ik *egraphIKET) untracedEnd() {
	ik.gap.end = monotonic()
	ik.gap.steps++
}

// An egraphIKETKernel is a decode kernel definition AddIKETScope times.
type egraphIKETKernel struct {
	name        string // NVRTC name expression
	grid, block [3]uint32
	launches    int // per decode step
}

// An egraphIKETBuffer is one IKET buffer: its device memory and its
// initial contents, of which reset copies the first head bytes before each
// step and zeroes the rest, all zero in init, on the device; and the
// page-locked host memory read copies it to after each step.
type egraphIKETBuffer struct {
	mem  cudamem.Slice[byte]
	host cudamem.HostAllocation[byte]
	init []byte
	head int
}

// newEgraphIKETBuffer returns the buffer with initial contents init, whose
// head ends at init's last nonzero byte, rounded up to a 4-byte word.
// iket.NewBuffer writes only a buffer's header: the warp segments and event
// slots after it are zero.
func newEgraphIKETBuffer(init []byte) egraphIKETBuffer {
	head := (len(bytes.TrimRight(init, "\x00")) + 3) &^ 3
	return egraphIKETBuffer{init: init, head: min(head, len(init))}
}

// An egraphStepLaunch is a generated launch of the decode step, in launch
// order, with the layer it belongs to (-1 for the head), its role and,
// for a megakernel, its stages' roles.
type egraphStepLaunch struct {
	egraphLaunch
	name   string
	layer  int
	role   egraphRole
	stages []egraphRole
}

func newEgraphIKET(p cudadevicetable.Profile, delay egraphIKETDelay) *egraphIKET {
	ik := &egraphIKET{delay: delay, profile: p, slots: make(map[string]int), sigs: make(map[*cudalower.Plan]string), rate: 1,
		tracing: egraphTracing{Mode: cudaotlp.TraceModeIKETStage, Stages: true}}
	for _, dev := range []string{p.Product, "NVIDIA " + p.Product} {
		ceil, err := cudaroofline.LookupDeviceCeiling(dev, cudaroofline.DeviceResident)
		if err == nil {
			ik.cost = cudalower.CostConfig{Device: dev, Ceiling: ceil, SMs: int(p.SMs.Value), LaunchNs: egraphIKETLaunchNs}
			ik.hasCost = true
			break
		}
	}
	return ik
}

// iketEventName returns the IKET event name of the kernel named base: base
// itself if it fits in [iket.MaxEventNameLen] bytes, and otherwise its
// first bytes followed by a hash of all of it, which keeps the name within
// the limit and distinct from the decoder's other kernels'. Cross-layer
// fusion names kernels such as l1_llama_attn_in_llama_attn_in_out, 34
// bytes. The name only labels the decoded ranges; spans carry the full
// name in kernel.name.
func iketEventName(base string) string {
	if len(base) <= iket.MaxEventNameLen {
		return base
	}
	h := fnv.New32a()
	h.Write([]byte(base))
	suffix := fmt.Sprintf("_%08x", h.Sum32())
	return base[:iket.MaxEventNameLen-len(suffix)] + suffix
}

// baseName returns kernel name expression n without template arguments.
func baseName(n string) string {
	if i := strings.IndexByte(n, '<'); i >= 0 {
		return n[:i]
	}
	return n
}

// decodeKernels returns the name expressions of the decode step's kernels
// that run on their own (not as megakernel stages), in source order.
func (eg *egraphDecoder) decodeKernels() ([]string, error) {
	var names []string
	for _, p := range eg.decodePlans() {
		if _, ok := eg.megas[p]; ok {
			continue
		}
		for _, k := range p.Kernels {
			n, err := kernelName(k)
			if err != nil {
				return nil, err
			}
			if !slices.Contains(names, n) {
				names = append(names, n)
			}
		}
	}
	if eg.plans.attn {
		names = append(names, eg.plans.rope.Name, eg.plans.sdpa.Name)
		if eg.plans.sdpa.Splits > 0 {
			names = append(names, eg.plans.sdpa.Name+"_combine")
		}
	}
	return names, nil
}

// assign gives each of eg's decode kernels a slot and returns the scopes
// AddIKETScope instruments them with.
func (ik *egraphIKET) assign(eg *egraphDecoder) (map[string]cudalower.IKETScope, error) {
	names, err := eg.decodeKernels()
	if err != nil {
		return nil, err
	}
	if ik.delay.Ns > 0 && ik.delay.Kernel >= len(names) {
		return nil, fmt.Errorf("e-graph iket delay: kernel %d of %d", ik.delay.Kernel, len(names))
	}
	// Generating the source again keeps the launches bindLaunches found.
	old := ik.kernels
	ik.kernels = nil
	clear(ik.slots)
	scopes := make(map[string]cudalower.IKETScope, len(names))
	for i, n := range names {
		k := egraphIKETKernel{name: n}
		if i < len(old) && old[i].name == n {
			k = old[i]
		}
		ik.kernels = append(ik.kernels, k)
		ik.slots[baseName(n)] = i
		sc := cudalower.IKETScope{Slot: i}
		if ik.delay.Ns > 0 && ik.delay.Kernel == i {
			sc.DelayNs = ik.delay.Ns
		}
		scopes[baseName(n)] = sc
	}
	return scopes, nil
}

// stepLaunches returns the generated launches of a decode step with
// generated attention, in the order emitStep issues them.
func (eg *egraphDecoder) stepLaunches() []egraphStepLaunch {
	names := make(map[driver.Function]string, len(eg.fns))
	for n, fn := range eg.fns {
		names[fn] = n
	}
	var out []egraphStepLaunch
	add := func(layer int, ls []egraphLaunch) {
		for _, l := range ls {
			out = append(out, egraphStepLaunch{egraphLaunch: l, name: names[l.fn], layer: layer})
		}
	}
	add(0, eg.norm)
	for i := range eg.attnIn {
		add(i, eg.layerLaunches(i))
	}
	add(-1, eg.head)
	return out
}

// bindLaunches records the step's launches and their roles, counts each
// kernel's launches and sizes its buffer, and gives every megakernel launch
// its own buffer in its last argument. It needs no device.
func (ik *egraphIKET) bindLaunches(eg *egraphDecoder) error {
	ik.launches = eg.stepLaunches()
	ik.megaBuf = make(map[int]int)
	nmega := 0
	for i := range ik.launches {
		l := &ik.launches[i]
		var err error
		if l.role, l.stages, err = eg.launchRoles(*l); err != nil {
			return fmt.Errorf("e-graph iket: %w", err)
		}
		if _, ok := ik.sigs[l.plan]; l.plan != nil && !ok {
			var mp *cudalower.Megakernel
			if m, ok := eg.megas[l.plan]; ok {
				mp = &m
			}
			ik.sigs[l.plan] = qualify.ComputePlanSignature(l.plan, mp)
		}
		if _, ok := eg.megas[l.plan]; ok && l.epoch >= 0 {
			if len(l.args) != l.epoch+2 {
				return fmt.Errorf("e-graph iket: megakernel %s has no trace buffer argument", l.name)
			}
			ik.megaBuf[i] = len(ik.kernels) + nmega
			nmega++
			continue
		}
		slot, ok := ik.slots[baseName(l.name)]
		if !ok {
			return fmt.Errorf("e-graph iket: launch %d of %s has no slot", i, l.name)
		}
		k := &ik.kernels[slot]
		if k.launches > 0 && (k.grid != l.grid || k.block != l.block) {
			return fmt.Errorf("e-graph iket: %s launches over %v and %v", l.name, k.grid, l.grid)
		}
		k.grid, k.block = l.grid, l.block
		k.launches++
	}
	for _, k := range ik.kernels {
		if k.launches == 0 {
			return fmt.Errorf("e-graph iket: kernel %s never launches in a decode step", k.name)
		}
	}
	return ik.priceStep(eg)
}

// replay prices the decode step as one pass of many, at l2GBps, the
// device's L2 read rate as measured, for the bytes of a step that fits in
// its L2, whose size the driver reported. Each step reads what the one
// before it read, so a step that fits finds its bytes still in L2.
func (ik *egraphIKET) replay(l2GBps float64) error {
	if l2GBps <= 0 {
		return fmt.Errorf("e-graph iket: L2 rate %g GB/s is not positive", l2GBps)
	}
	// deviceProfile reads the size through the driver attribute; any
	// other value, probed or not, was read elsewhere.
	if l2 := ik.profile.L2Bytes; l2.Source != cudadevicetable.Probed || l2.Instrument != "DevAttrL2CacheSize" || l2.Value <= 0 {
		return fmt.Errorf("e-graph iket: no L2 size read from the device (%s, %q)", l2.Source, l2.Instrument)
	}
	if !ik.hasCost {
		return errors.New("e-graph iket: an L2 rate needs a device with a measured ceiling")
	}
	ik.cost.Replay = true
	ik.cost.L2Bytes = uint64(ik.profile.L2Bytes.Value)
	ik.cost.L2GBps = l2GBps
	ik.l2GBps = l2GBps
	return nil
}

// priceStep decides, for a step priced by [egraphIKET.replay], the memory
// level the cost model prices every plan kernel of the step at: L2 if the
// bytes of the step's plan kernels together fit in L2, and the memory
// bandwidth otherwise. Attention kernels are not plan kernels and are not
// counted.
func (ik *egraphIKET) priceStep(eg *egraphDecoder) error {
	if ik.l2GBps == 0 {
		return nil
	}
	step := &cudalower.Plan{Name: "decode_step"}
	for _, l := range ik.launches {
		m, mega := eg.megas[l.plan]
		switch {
		case l.plan == nil:
		case mega:
			for _, st := range m.Stages {
				step.Kernels = append(step.Kernels, st.Kernel)
			}
		case l.kern != nil:
			step.Kernels = append(step.Kernels, *l.kern)
		}
	}
	cfg := ik.cost
	cfg.Replay = true
	est, err := step.EstimateKernels(cfg)
	if err != nil {
		return fmt.Errorf("e-graph iket: %w", err)
	}
	if len(est) == 0 {
		return errors.New("e-graph iket: the decode step has no plan kernel to price")
	}
	ik.level, ik.levelReason = est[0].Level, est[0].Reason
	// Each kernel is priced alone below; it is priced at L2 only when
	// the whole step fits there.
	ik.cost.Replay = ik.level == cudalower.LevelL2
	return nil
}

// configs returns the IKET buffer configuration of each buffer, in
// ik.bufs order.
func (ik *egraphIKET) configs(eg *egraphDecoder) []iket.Config {
	var cs []iket.Config
	for _, k := range ik.kernels {
		cs = append(cs, iket.Config{
			Warps:            int(k.grid[0] * k.grid[1] * k.grid[2]),
			Block:            [3]int{32, 1, 1},
			MaxEventsPerWarp: 2 * k.launches,
		})
	}
	for i, l := range ik.launches {
		if _, ok := ik.megaBuf[i]; ok {
			// Each warp of a stage pushes and pops one range.
			c := eg.megas[l.plan].IKETBufferConfig()
			c.MaxEventsPerWarp = 2
			cs = append(cs, c)
		}
	}
	return cs
}

// alloc allocates ik's buffers on dev, points eg_iket_prof and every
// megakernel launch at them, and initializes them.
func (ik *egraphIKET) alloc(dev *cuda.Device, eg *egraphDecoder) error {
	if err := ik.bindLaunches(eg); err != nil {
		return err
	}
	ik.dev = dev
	ik.traceID = egraphSpanID(fmt.Sprint(time.Now().UnixNano(), os.Getpid()), "trace", 0)
	for _, c := range ik.configs(eg) {
		init, err := iket.NewBuffer(c)
		if err != nil {
			return fmt.Errorf("e-graph iket buffer: %w", err)
		}
		// ik.close, which eg.Close calls, frees what Alloc returns, even
		// with an error.
		ik.bufs = append(ik.bufs, newEgraphIKETBuffer(init))
		b := &ik.bufs[len(ik.bufs)-1]
		if b.mem, err = cudamem.Alloc[byte](dev, len(init)); err != nil {
			return fmt.Errorf("alloc e-graph iket buffer: %w", err)
		}
		err = dev.WithContext(func() error {
			var err error
			b.host, err = cudamem.AllocHost[byte](len(init))
			return err
		})
		if err != nil {
			return fmt.Errorf("alloc e-graph iket host buffer: %w", err)
		}
	}
	for i, b := range ik.megaBuf {
		l := ik.launches[i]
		l.args[len(l.args)-1] = ik.bufs[b].mem.Ptr()
	}
	if len(ik.kernels) > 0 {
		ptr, n, err := eg.mod.Global("eg_iket_prof")
		if err != nil {
			return fmt.Errorf("e-graph iket: lookup eg_iket_prof: %w", err)
		}
		table := make([]uint64, len(ik.kernels))
		if int(n) != 8*len(table) {
			return fmt.Errorf("e-graph iket: eg_iket_prof is %d bytes, want %d", n, 8*len(table))
		}
		for i := range table {
			table[i] = uint64(ik.bufs[i].mem.Ptr())
		}
		if err := ptr.CopyFromHostPtr(unsafe.Pointer(&table[0]), n); err != nil {
			return fmt.Errorf("e-graph iket: set eg_iket_prof: %w", err)
		}
	}
	if err := ik.allocStamps(eg); err != nil {
		return err
	}
	if err := ik.calibrate(); err != nil {
		return err
	}
	return ik.reset()
}

// reset returns every buffer to its initial contents for the next step:
// it copies each buffer's header from the host and zeroes the rest, the
// warp segments and event slots, on the device. Copying each buffer whole
// moved 121 MB from the host per step for Llama-3.2-1B with -egraph-mega;
// the headers are 64 bytes each.
//
// The event slots are zeroed, not just the segments' counts: iket.Decode
// rejects an unsealed slot and takes a sealed one as written, so a slot a
// warp counts but fails to write would otherwise read as the last step's
// event instead of an error.
func (ik *egraphIKET) reset() error {
	for _, b := range ik.bufs {
		if err := b.mem.Slice(0, b.head).CopyFromHost(b.init[:b.head]); err != nil {
			return fmt.Errorf("reset e-graph iket buffer: %w", err)
		}
	}
	err := ik.dev.WithContext(func() error {
		for _, b := range ik.bufs {
			// An IKET buffer is a whole number of 8-byte words and head
			// a whole number of 4-byte ones.
			rest := b.mem.Slice(b.head, b.mem.Len())
			if err := rest.Ptr().MemsetD32(0, uint(rest.Len()/4)); err != nil {
				return err
			}
		}
		// A bracket whose stamp kernel did not run reads zero, not
		// the last step's time.
		if err := ik.stamps.Ptr().MemsetD32(0, 2*egraphIKETStamps); err != nil {
			return err
		}
		// Memset is asynchronous to the host; the step's stream must not
		// run ahead of it.
		return driver.CtxSynchronize()
	})
	if err != nil {
		return fmt.Errorf("reset e-graph iket buffer: %w", err)
	}
	return nil
}

// read returns every buffer's contents after a step, in ik's page-locked
// host buffers, which the next read overwrites. With -egraph-mega the
// buffers are 121 MB a step for Llama-3.2-1B: a copy to pageable memory
// is staged through the driver's pinned buffers, and a fresh slice each
// step must also be zeroed and faulted in.
func (ik *egraphIKET) read() ([][]byte, error) {
	raws := make([][]byte, len(ik.bufs))
	for i, b := range ik.bufs {
		raws[i] = b.host.Slice()
		if err := b.mem.CopyToHost(raws[i]); err != nil {
			return nil, fmt.Errorf("read e-graph iket buffer: %w", err)
		}
	}
	return raws, nil
}

// close frees ik's buffers.
func (ik *egraphIKET) close() error {
	var errs []error
	for i := range ik.bufs {
		errs = append(errs, freeOwned(&ik.bufs[i].mem))
		if b := &ik.bufs[i]; b.host.Ptr() != 0 {
			errs = append(errs, ik.dev.WithContext(func() error { return freeOwned(&b.host) }))
		}
	}
	ik.bufs = nil
	errs = append(errs, freeOwned(&ik.stamps))
	return errors.Join(errs...)
}

// An egraphTiming is one launch's measured time.
type egraphTiming struct {
	start, end uint64 // the first CTA's start and the last CTA's end, device ns
	ctas       int
	durs       []uint64 // per CTA, or per warp of a megakernel
	skew       uint64   // latest recorded start less the earliest
	stages     []egraphStageTiming
}

// An egraphStageTiming is a megakernel stage's measured time.
type egraphStageTiming struct {
	stage      int
	start, end uint64
	durs       []uint64 // per warp
}

// timings decodes raws, the buffers after one step in ik.bufs order, into
// each launch's timing, in launch order. It is strict: a buffer that does
// not decode, a range from another kernel, a CTA with more or fewer ranges
// than its kernel's launches, or launches out of order is an error.
func (ik *egraphIKET) timings(eg *egraphDecoder, raws [][]byte) ([]egraphTiming, error) {
	if len(raws) != len(ik.kernels)+len(ik.megaBuf) {
		return nil, fmt.Errorf("e-graph iket: %d buffers, want %d", len(raws), len(ik.kernels)+len(ik.megaBuf))
	}
	out := make([]egraphTiming, len(ik.launches))
	perKernel := make([][]egraphTiming, len(ik.kernels))
	for slot, k := range ik.kernels {
		ts, err := decodeKernelBuffer(raws[slot], slot, k)
		if err != nil {
			return nil, fmt.Errorf("e-graph iket: %s: %w", k.name, err)
		}
		perKernel[slot] = ts
	}
	// Each megakernel launch has its own buffer, with a range per warp:
	// decode them concurrently.
	errs := make([]error, len(ik.launches))
	sem := make(chan struct{}, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	for i, l := range ik.launches {
		if b, ok := ik.megaBuf[i]; ok {
			wg.Go(func() {
				sem <- struct{}{}
				defer func() { <-sem }()
				out[i], errs[i] = decodeMegaBuffer(raws[b], eg.megas[l.plan])
			})
		}
	}
	wg.Wait()
	next := make([]int, len(ik.kernels))
	for i, l := range ik.launches {
		if _, ok := ik.megaBuf[i]; ok {
			if errs[i] != nil {
				return nil, fmt.Errorf("e-graph iket: launch %d (%s): %w", i, l.name, errs[i])
			}
			continue
		}
		slot := ik.slots[baseName(l.name)]
		out[i] = perKernel[slot][next[slot]]
		next[slot]++
	}
	if err := checkLaunchOrder(ik, out); err != nil {
		return nil, err
	}
	return out, nil
}

// checkLaunchOrder reports a launch that starts before the one before it
// ends, by more than egraphIKETOrderSlackNs: the step did not run its
// launches in the order ik attributes them.
func checkLaunchOrder(ik *egraphIKET, ts []egraphTiming) error {
	for i := 1; i < len(ts); i++ {
		if ts[i].start+egraphIKETOrderSlackNs < ts[i-1].end {
			return fmt.Errorf("e-graph iket: launch %d (%s) starts %d ns before launch %d (%s) ends",
				i, ik.launches[i].name, ts[i-1].end-ts[i].start, i-1, ik.launches[i-1].name)
		}
	}
	return nil
}

// decodeKernelBuffer decodes the buffer of kernel k, slot slot, into the
// timing of each of its launches.
func decodeKernelBuffer(raw []byte, slot int, k egraphIKETKernel) ([]egraphTiming, error) {
	grid := [3]int{int(k.grid[0]), int(k.grid[1]), int(k.grid[2])}
	event := iketEventName(baseName(k.name))
	tr, err := iket.Decode(raw, iket.LaunchInfo{
		KernelName: baseName(k.name), Grid: grid, Block: [3]int{int(k.block[0]), int(k.block[1]), int(k.block[2])},
		Names: map[uint16]string{cudalower.IKETScopeEvent: event},
	})
	if err != nil {
		return nil, err
	}
	if len(tr.Launches) != 1 {
		return nil, fmt.Errorf("%d decoded launches, want 1", len(tr.Launches))
	}
	ctas := grid[0] * grid[1] * grid[2]
	byCTA := make(map[[3]int][]iket.Range, ctas)
	for _, r := range tr.Launches[0].Ranges {
		if name := tr.StringTable[r.RangeNameIdx]; name != event {
			return nil, fmt.Errorf("range %q, want %s", name, event)
		}
		pt, pv := r.EffectivePayload()
		if v, err := pv.Uint(); pt != iket.PayloadUI32 || err != nil || v != uint64(slot) {
			return nil, fmt.Errorf("range payload %q, want slot %d", pv, slot)
		}
		loc := tr.LocationTable[r.PrimaryLocIdx()]
		c := loc.CTAID
		if loc.WarpID != 0 || c[0] >= grid[0] || c[1] >= grid[1] || c[2] >= grid[2] {
			return nil, fmt.Errorf("range at cta %v warp %d outside grid %v", c, loc.WarpID, grid)
		}
		byCTA[c] = append(byCTA[c], r)
	}
	if len(byCTA) != ctas {
		return nil, fmt.Errorf("%d of %d ctas recorded", len(byCTA), ctas)
	}
	out := make([]egraphTiming, k.launches)
	for c, rs := range byCTA {
		if len(rs) != k.launches {
			return nil, fmt.Errorf("cta %v recorded %d ranges, want one per launch (%d)", c, len(rs), k.launches)
		}
		for j, r := range rs {
			if j > 0 && r.StartTs < rs[j-1].EndTs {
				return nil, fmt.Errorf("cta %v: launch %d starts before launch %d ends", c, j, j-1)
			}
			t := &out[j]
			if t.ctas == 0 || r.StartTs < t.start {
				t.start = r.StartTs
			}
			t.end = max(t.end, r.EndTs)
			t.skew = max(t.skew, r.StartTs) // the latest start, until below
			t.durs = append(t.durs, r.EndTs-r.StartTs)
			t.ctas++
		}
	}
	for j := range out {
		out[j].skew -= out[j].start
		slices.Sort(out[j].durs)
	}
	return out, nil
}

// decodeMegaBuffer decodes the buffer of one launch of m into its timing
// and its stages'. Every CTA of every stage must record a range.
//
// A megakernel's buffer holds a range per warp of its grid, a million for
// Llama-3.2-1B's head, so decodeMegaBuffer folds each into its stage's
// timing as [iket.Ranges] reports it instead of decoding a [iket.Trace].
func decodeMegaBuffer(raw []byte, m cudalower.Megakernel) (egraphTiming, error) {
	info, err := m.IKETLaunchInfo()
	if err != nil {
		return egraphTiming{}, err
	}
	grid, block := m.Grid()
	warps := int(block[0] * block[1] * block[2] / 32)
	stage := make(map[string]int, len(m.Stages))
	t := egraphTiming{ctas: grid[0], stages: make([]egraphStageTiming, len(m.Stages))}
	for i, st := range m.Stages {
		if _, dup := stage[st.RegionName()]; dup {
			return egraphTiming{}, fmt.Errorf("stages share the region name %s", st.RegionName())
		}
		stage[st.RegionName()] = i
		t.stages[i] = egraphStageTiming{stage: i, durs: make([]uint64, 0, st.Blocks*warps)}
	}
	seen := make([]bool, grid[0])
	nseen, ranges := 0, 0
	last, i := "", 0 // the last range's name and stage: a stage's warps run together
	err = iket.Ranges(raw, info, func(r iket.Range, name string, loc iket.Location) error {
		if ranges == 0 || name != last {
			var ok bool
			if i, ok = stage[name]; !ok {
				return fmt.Errorf("range %q names no stage", name)
			}
			last = name
		}
		cta := loc.CTAID[0]
		if st := m.Stages[i]; cta < st.BlockBase || cta >= st.BlockBase+st.Blocks || cta >= len(seen) {
			return fmt.Errorf("stage %s range on cta %d outside its blocks", st.Name, cta)
		}
		if !seen[cta] {
			seen[cta] = true
			nseen++
		}
		s := &t.stages[i]
		if len(s.durs) == 0 || r.StartTs < s.start {
			s.start = r.StartTs
		}
		s.end = max(s.end, r.EndTs)
		s.durs = append(s.durs, r.EndTs-r.StartTs)
		if ranges == 0 || r.StartTs < t.start {
			t.start = r.StartTs
		}
		ranges++
		t.end = max(t.end, r.EndTs)
		t.skew = max(t.skew, r.StartTs) // the latest start, until below
		return nil
	})
	if err != nil {
		return egraphTiming{}, err
	}
	t.skew -= t.start
	if nseen != t.ctas {
		return egraphTiming{}, fmt.Errorf("%d of %d ctas recorded", nseen, t.ctas)
	}
	for i := range t.stages {
		if n, want := len(t.stages[i].durs), m.Stages[i].Blocks*warps; n != want {
			return egraphTiming{}, fmt.Errorf("stage %s: %d ranges, want one per warp of %d", m.Stages[i].Name, n, want)
		}
		slices.Sort(t.stages[i].durs)
	}
	t.durs = make([]uint64, 0, grid[0]*warps)
	for _, s := range t.stages {
		t.durs = mergeSorted(t.durs, s.durs)
	}
	return t, nil
}

// mergeSorted returns the sorted merge of sorted slices a and b, reusing
// a's array when it has room for both.
func mergeSorted(a, b []uint64) []uint64 {
	n := len(a)
	a = slices.Grow(a, len(b))[:n+len(b)]
	// Merge from the back, so that a's elements move only into slots the
	// merge has already passed.
	i, j := n-1, len(b)-1
	for k := len(a) - 1; j >= 0; k-- {
		if i >= 0 && a[i] > b[j] {
			a[k] = a[i]
			i--
		} else {
			a[k] = b[j]
			j--
		}
	}
	return a
}

// spans returns the spans of decode step step at position pos: a step span,
// one layer span per layer and one for the head, a kernel span per launch,
// and a stage span per megakernel stage.
//
// A kernel span of a plan carries the plan's name, signature and rewrites;
// one of a plan kernel, or a megakernel stage span, also carries its
// e-class and the cost model's time. The generated attention kernels
// belong to no plan: their spans are kernel.category egraph_attention,
// with a time from the bytes they move ([egraphIKET.attentionNs]).
func (ik *egraphIKET) spans(eg *egraphDecoder, step, pos int, ts []egraphTiming) []cudaotlp.Span {
	if len(ts) == 0 {
		return nil
	}
	stepID := egraphSpanID(ik.traceID, "step", step)
	var body []cudaotlp.Span
	type group struct {
		layer      int
		start, end uint64
		id         string
	}
	var groups []*group
	for i, l := range ik.launches {
		t := ts[i]
		if len(groups) == 0 || groups[len(groups)-1].layer != l.layer {
			groups = append(groups, &group{layer: l.layer, start: t.start, id: egraphSpanID(ik.traceID, fmt.Sprintf("layer.%d.%d", step, l.layer), step)})
		}
		g := groups[len(groups)-1]
		g.end = max(g.end, t.end)
		id := egraphSpanID(ik.traceID, fmt.Sprintf("kernel.%d.%d", step, i), step)
		attrs := map[string]any{
			"span_kind":            cudaotlp.SpanKindKernel,
			"engine":               "llama-infer",
			"engine.path":          "egraph",
			"phase":                "decode",
			"kernel.category":      "egraph_generated",
			"kernel.name":          baseName(l.name),
			"kernel.role":          l.role.role,
			"kernel.timing_source": "iket",
			"layer.index":          l.layer,
			"layer.section":        egraphSection(l.layer),
			"duration_ns":          int64(t.end - t.start),
			"SampleRate":           1,
			"grid_dim_x":           int(l.grid[0]),
			"grid_dim_y":           int(l.grid[1]),
			"grid_dim_z":           int(l.grid[2]),
			"block_dim_x":          int(l.block[0]),
			"block_dim_y":          int(l.block[1]),
			"block_dim_z":          int(l.block[2]),
			"iket.stage.count":     t.ctas,
			"iket.stage.min_ns":    int64(t.durs[0]),
			"iket.stage.p50_ns":    int64(t.durs[len(t.durs)/2]),
			"iket.stage.max_ns":    int64(t.durs[len(t.durs)-1]),
		}
		m, mega := eg.megas[l.plan]
		switch {
		case l.plan == nil:
			attrs["kernel.category"] = "egraph_attention"
			if ns, ok := ik.attentionNs(eg, baseName(l.name), pos); ok {
				attrs["egraph.predicted_ns"] = ns
			}
		case mega:
			ik.planAttrs(attrs, l.plan)
			if ns, ok := ik.megaNs(m); ok {
				attrs["egraph.predicted_ns"] = ns
			}
		default:
			ik.planAttrs(attrs, l.plan)
			if l.kern != nil {
				ik.kernelAttrs(attrs, *l.kern)
			}
		}
		attrs["iket.stage.skew_ns"] = int64(t.durs[len(t.durs)-1] - t.durs[0])
		attrs["iket.max_warp_skew_ns"] = int64(t.skew)
		ik.tickAttrs(attrs, t.end-t.start)
		body = append(body, cudaotlp.Span{TraceID: ik.traceID, SpanID: id, ParentID: g.id, Name: l.role.name(), Start: t.start, End: max(t.end, t.start+1), Attrs: attrs})
		if mega && ik.tracing.Stages {
			for _, s := range t.stages {
				if len(s.durs) == 0 {
					continue
				}
				st := m.Stages[s.stage]
				sa := map[string]any{
					"span_kind":            cudaotlp.SpanKindIKETStage,
					"engine.path":          "egraph",
					"iket.stage.name":      st.RegionName(),
					"stage_name":           st.RegionName(),
					"kernel.name":          m.Name,
					"kernel.role":          l.stages[s.stage].role,
					"kernel.timing_source": "iket",
					"layer.index":          l.layer,
					"duration_ns":          int64(s.end - s.start),
					"SampleRate":           1,
					"iket.warp_count":      len(s.durs),
					"iket.stage.min_ns":    int64(s.durs[0]),
					"iket.stage.p50_ns":    int64(s.durs[len(s.durs)/2]),
					"iket.stage.max_ns":    int64(s.durs[len(s.durs)-1]),
				}
				ik.planAttrs(sa, l.plan)
				ik.kernelAttrs(sa, st.Kernel)
				ik.tickAttrs(sa, s.end-s.start)
				body = append(body, cudaotlp.Span{TraceID: ik.traceID, SpanID: egraphSpanID(ik.traceID, fmt.Sprintf("stage.%d.%d.%d", step, i, s.stage), step),
					ParentID: id, Name: "egraph.stage." + strings.Join(l.stages[s.stage].ops, "+"), Start: s.start, End: max(s.end, s.start+1), Attrs: sa})
			}
		}
	}
	out := []cudaotlp.Span{{
		TraceID: ik.traceID, SpanID: stepID, ParentID: egraphSpanID(ik.traceID, "session", 0),
		Name: "llama_infer.step.decode", Start: groups[0].start, End: max(groups[len(groups)-1].end, groups[0].start+1),
		Attrs: map[string]any{
			"span_kind":            cudaotlp.SpanKindStep,
			"engine":               "llama-infer",
			"engine.path":          "egraph",
			"phase":                "decode",
			"step.index":           step,
			"step.duration_ns":     int64(groups[len(groups)-1].end - groups[0].start),
			"serve.decode_rows":    1,
			"serve.context_tokens": pos + 1,
			"kernels":              len(ik.launches),
			"SampleRate":           1,
		},
	}}
	if ik.level != "" {
		out[0].Attrs["egraph.memory_level"] = ik.level
		out[0].Attrs["egraph.memory_level_reason"] = ik.levelReason
	}
	for _, g := range groups {
		out = append(out, cudaotlp.Span{
			TraceID: ik.traceID, SpanID: g.id, ParentID: stepID, Name: egraphSection(g.layer), Start: g.start, End: max(g.end, g.start+1),
			Attrs: map[string]any{
				"span_kind":         cudaotlp.SpanKindLayer,
				"engine":            "llama-infer",
				"engine.path":       "egraph",
				"phase":             "decode",
				"layer.index":       g.layer,
				"layer.section":     egraphSection(g.layer),
				"layer.duration_ns": int64(g.end - g.start),
				"SampleRate":        1,
			},
		})
	}
	return append(out, body...)
}

// tickAttrs sets attrs' description of a duration of ns measured on the
// device timer, when its tick is known: iket.tick_ns, the duration in whole
// ticks, and iket.below_tick when that is at most one. Both ends of a span
// are rounded to a tick, so a span of one tick lasted anywhere from none to
// two: L4's timer ticks every 1,024 ns, and its 1.02 and 2.05 us kernels
// are readings of one and two ticks, not durations.
func (ik *egraphIKET) tickAttrs(attrs map[string]any, ns uint64) {
	tick := ik.clock.tickNs
	if tick == 0 {
		return
	}
	attrs["iket.tick_ns"] = int64(tick)
	attrs["iket.duration_ticks"] = int64(ns / tick)
	attrs["iket.below_tick"] = ns/tick <= 1
}

// planAttrs sets attrs' e-graph provenance of plan p: its name, signature
// and the rewrites that shaped it.
func (ik *egraphIKET) planAttrs(attrs map[string]any, p *cudalower.Plan) {
	attrs["egraph.plan_name"] = p.Name
	attrs["egraph.plan_signature"] = ik.sigs[p]
	rewrites := p.Rewrites
	if len(rewrites) > egraphIKETMaxMembers {
		rewrites = rewrites[:egraphIKETMaxMembers]
	}
	attrs["egraph.rewrites"] = strings.Join(rewrites, ",")
	attrs["egraph.rewrite_count"] = len(p.Rewrites)
}

// kernelAttrs sets attrs' e-graph provenance of k: its e-class, e-node,
// absorbed members and, when the device's ceiling is known, the cost
// model's in-kernel time.
func (ik *egraphIKET) kernelAttrs(attrs map[string]any, k cudalower.PlanKernel) {
	attrs["eclass_id"] = int64(k.EClass)
	attrs["enode"] = k.ChosenENode
	members := k.FusedMembers
	if len(members) > egraphIKETMaxMembers {
		members = members[:egraphIKETMaxMembers]
	}
	attrs["egraph.fused_members"] = strings.Join(members, ",")
	attrs["egraph.fused_count"] = len(k.FusedMembers)
	if ns, ok := ik.predictedNs(k); ok {
		attrs["egraph.predicted_ns"] = ns
	}
}

// predictedNs returns the cost model's time for k on ik's device without
// its per-launch overhead, which IKET does not see, or false when the
// device has no measured ceiling.
func (ik *egraphIKET) predictedNs(k cudalower.PlanKernel) (int64, bool) {
	if !ik.hasCost {
		return 0, false
	}
	p := &cudalower.Plan{Kernels: []cudalower.PlanKernel{k}}
	est, err := p.EstimateNs(ik.cost)
	if err != nil {
		return 0, false
	}
	ns := est - ik.cost.LaunchNs
	if ns <= 0 {
		return 0, false
	}
	return int64(ns), true
}

// megaNs returns the cost model's time for megakernel m: its stages' times
// summed, as if they ran one after another, or false when the device has
// no measured ceiling.
func (ik *egraphIKET) megaNs(m cudalower.Megakernel) (int64, bool) {
	var total int64
	for _, st := range m.Stages {
		ns, ok := ik.predictedNs(st.Kernel)
		if !ok {
			return 0, false
		}
		total += ns
	}
	return total, total > 0
}

// attentionNs returns the roofline time of generated attention kernel name
// at position pos on ik's device, the bytes it moves over the DRAM
// bandwidth, or false when the device has no measured ceiling or name is no
// attention kernel. These kernels are not plan kernels, so the e-graph cost
// model does not price them; the bytes follow their schedules:
//
//   - rotary (QKNormRoPEKVAppend): the BF16 qkv row in, the f32 cos/sin row,
//     and the BF16 q, k and v rows out;
//   - attention (SM120PagedAttention): the BF16 q and the pos+1 BF16 keys
//     and values of every KV head in, and the f32 output, or with splits
//     every split's f32 partial and its maximum and sum, out;
//   - combine: those partials in and the f32 output out.
func (ik *egraphIKET) attentionNs(eg *egraphDecoder, name string, pos int) (int64, bool) {
	if !ik.hasCost || !eg.plans.attn {
		return 0, false
	}
	r, a := eg.plans.rope, eg.plans.sdpa
	partials := 4 * a.NumQHeads * a.Splits * (a.HeadDim + 2)
	out := 4 * a.NumQHeads * a.HeadDim
	var bytes int
	switch name {
	case r.Name:
		qkv := (r.NumHeads + 2*r.KVHeads) * r.HeadDim
		rot := r.RotaryDim
		if rot == 0 {
			rot = r.HeadDim
		}
		bytes = 2*qkv + 4*rot + 2*qkv
	case a.Name:
		bytes = 2*a.NumQHeads*a.HeadDim + 2*2*a.NumKVHeads*a.HeadDim*(pos+1)
		if a.Splits > 0 {
			bytes += partials
		} else {
			bytes += out
		}
	case a.Name + "_combine":
		bytes = partials + out
	default:
		return 0, false
	}
	ns := float64(bytes) / ik.cost.Ceiling.PeakMemoryGBps // bytes per ns
	return max(int64(ns), 1), true
}

// sessionSpan returns the span every step span is a child of, from the
// first traced step's start, or the prefill's, to the last one's end, its
// spans built, on ik.clock: in Unix nanoseconds once it is calibrated, when
// capture.start_unix_ns records when the capture started even if the trace
// is later rebased. It is a capture, not a request: its time includes the
// tracer's own work between steps.
func (ik *egraphIKET) sessionSpan(cfg *ModelConfig) cudaotlp.Span {
	var start, end uint64
	add := func(s, e uint64) {
		if start == 0 || s < start {
			start = s
		}
		end = max(end, e)
	}
	for _, st := range ik.steps {
		if t := st.times; t.begin != 0 {
			add(ik.clock.host(t.begin), ik.clock.host(t.built))
		} else {
			add(ik.clock.device(st.head[0].Start), ik.clock.device(st.head[0].End))
		}
		if g := st.gap; g.steps > 0 {
			add(ik.clock.host(g.begin), ik.clock.host(g.end))
		}
	}
	if g := ik.gap; g.steps > 0 && !ik.truncated {
		add(ik.clock.host(g.begin), ik.clock.host(g.end))
	}
	if p := ik.prefill; p.end != 0 {
		add(ik.clock.host(p.begin), ik.clock.host(p.end))
	}
	steps := fmt.Sprintf("decode(M=1)x%d", ik.decoded)
	if p := ik.prefill; p.end != 0 {
		steps = fmt.Sprintf("prefill(P=%d)+%s", p.tokens, steps)
	}
	span := cudaotlp.Span{
		TraceID: ik.traceID, SpanID: egraphSpanID(ik.traceID, "session", 0), Name: "llama_infer.session",
		Start: start, End: max(end, start+1),
		Attrs: map[string]any{
			"span_kind":                   cudaotlp.SpanKindCapture,
			"engine":                      "llama-infer",
			"engine.path":                 "egraph",
			"precision":                   "bf16",
			"gpu.arch":                    ik.profile.Target,
			"gpu.name":                    ik.profile.Product,
			"model.layers":                cfg.NumHiddenLayers,
			"model.hidden_size":           cfg.HiddenSize,
			"model.intermediate_size":     cfg.IntermediateSize,
			"model.num_attention_heads":   cfg.NumAttentionHeads,
			"model.num_kv_heads":          cfg.NumKeyValueHeads,
			"model.head_dim":              cfg.HeadDim(),
			"model.vocab_size":            cfg.VocabSize,
			"model.max_seq_len":           cfg.MaxSeqLen,
			"session.kind":                "iket_capture",
			"session.is_request_latency":  false,
			"session.steps":               steps,
			"session.max_spans_truncated": ik.truncated,
			"decode_steps":                ik.decoded,
			"SampleRate":                  1,
			"trace.mode":                  ik.tracing.Mode.String(),
			"trace.sample":                ik.tracing.Sample.String(),
			"trace.level":                 ik.tracing.traceLevel(),
		},
	}
	maps.Copy(span.Attrs, ik.clock.attrs())
	maps.Copy(span.Attrs, ik.sessionAttrs)
	if ik.clock.calibrated() {
		span.Attrs["capture.start_unix_ns"] = int64(start)
	}
	return span
}

// egraphSection names layer layer's span, or the head's for -1.
func egraphSection(layer int) string {
	if layer < 0 {
		return "llama_infer.lm_head"
	}
	return fmt.Sprintf("llama_infer.layer.%02d", layer)
}

// egraphSpanID derives a 16-hex-digit span ID from the trace and a name;
// with name "trace" and n a seed, it is a 32-hex-digit trace ID.
func egraphSpanID(trace, name string, n int) string {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], uint64(n))
	sum := sha256.Sum256(append([]byte(trace+"/"+name+"/"), b[:]...))
	if name == "trace" {
		return hex.EncodeToString(sum[:16])
	}
	return hex.EncodeToString(sum[:8])
}

// iketBegin readies eg's trace buffers for a decode step.
func (eg *egraphDecoder) iketBegin() error {
	ik := eg.ik
	ik.cur = egraphStepTimes{begin: monotonic()}
	err := ik.reset()
	ik.cur.reset = monotonic()
	return err
}

// iketEnd reads eg's trace buffers after decode step step, at position
// pos, and keeps the step's spans.
func (eg *egraphDecoder) iketEnd(cfg *ModelConfig, step, pos int) error {
	ik := eg.ik
	ik.cur.ran = monotonic()
	raws, err := ik.read()
	if err != nil {
		return err
	}
	if err := ik.readStamps(&ik.cur); err != nil {
		return err
	}
	ik.cur.read = monotonic()
	ts, err := ik.timings(eg, raws)
	if err != nil {
		return fmt.Errorf("decode step %d: %w", step, err)
	}
	spans := ik.spans(eg, step, pos, ts)
	glue, err := ik.glueSpans(step, &spans[0], ts, ik.cur.stamps)
	if err != nil {
		return fmt.Errorf("decode step %d: %w", step, err)
	}
	ik.cur.built = monotonic()
	return ik.keep(step, append(spans[:1:1], glue...), spans[1:], ik.cur)
}

// keep records decode step step: head, its step and glue spans, body, its
// layer, kernel and stage spans, and times, its host readings. It refuses
// a step over egraphIKETStepSpanBudget. It keeps the trace within
// egraphIKETMaxSpans by sampling bodies: it keeps the body only of steps
// whose index is a multiple of ik.rate, and when the trace would exceed the
// limit it doubles the rate and drops the bodies that are no longer
// multiples of it. When only heads are left to drop, it drops the step and
// keeps no more.
func (ik *egraphIKET) keep(step int, head, body []cudaotlp.Span, times egraphStepTimes) error {
	st := egraphIKETStep{index: step, n: ik.decoded, head: head, body: body, times: times, gap: ik.gap}
	if n := st.count(); n > egraphIKETStepSpanBudget {
		return fmt.Errorf("e-graph iket: decode step %d has %d spans, over the budget of %d", step, n, egraphIKETStepSpanBudget)
	}
	ik.decoded++
	if ik.truncated {
		return nil
	}
	ik.gap = egraphIKETGap{}
	if st.n%ik.rate != 0 {
		st.body = nil
	}
	ik.steps = append(ik.steps, st)
	ik.nspans += st.count()
	// The session span and the prefill's.
	for 2+ik.nspans > egraphIKETMaxSpans {
		before, rate := ik.nspans, ik.rate
		ik.rate *= 2
		ik.nspans = 0
		for i := range ik.steps {
			if ik.steps[i].n%ik.rate != 0 {
				ik.steps[i].body = nil
			}
			ik.nspans += ik.steps[i].count()
		}
		if ik.nspans == before {
			ik.rate = rate
			ik.nspans -= ik.steps[len(ik.steps)-1].count()
			ik.steps = ik.steps[:len(ik.steps)-1]
			ik.truncated = true
		}
	}
	return nil
}

// export returns the session span, the prefill's, and the traced steps'
// spans on ik.clock, each stamped with the SampleRate of -trace-sample,
// N under every:N, and each body span with N times ik.rate,
// prepared by [cudaotlp.PrepareExport] within egraphIKETMaxSpans spans and
// egraphIKETMaxCardinality values of each provenance attribute, and the
// session's coverage by its children, which the session span records.
// Stage spans are kept as spans: each already summarizes its stage's warps
// and carries its plan's provenance.
func (ik *egraphIKET) export(cfg *ModelConfig) ([]cudaotlp.Span, cudaotlp.SessionCoverage, error) {
	var cov cudaotlp.SessionCoverage
	session := ik.sessionSpan(cfg)
	spans := []cudaotlp.Span{session}
	if s, ok := ik.prefillSpan(session.SpanID); ok {
		spans = append(spans, s)
	}
	device := func(s cudaotlp.Span, rate int) cudaotlp.Span {
		s.Attrs = maps.Clone(s.Attrs)
		s.Attrs["SampleRate"] = rate
		s.Start, s.End = ik.clock.device(s.Start), ik.clock.device(s.End)
		return s
	}
	rate := max(1, ik.tracing.Sample.SampleRate())
	for _, st := range ik.steps {
		for _, s := range st.head {
			spans = append(spans, device(s, rate))
		}
		for _, s := range st.body {
			spans = append(spans, device(s, rate*ik.rate))
		}
		spans = append(spans, ik.hostSpans(st, session.SpanID)...)
	}
	if ik.gap.steps > 0 && !ik.truncated {
		spans = append(spans, ik.gapSpan(ik.gap, -1, session.SpanID))
	}
	cov, err := cudaotlp.CheckSessionCoverage(spans, 0)
	if err != nil {
		return nil, cov, fmt.Errorf("e-graph iket spans: %w", err)
	}
	limits := make(map[string]int)
	for _, k := range []string{"kernel.name", "egraph.plan_name", "egraph.plan_signature", "egraph.rewrites"} {
		limits[k] = egraphIKETMaxCardinality
	}
	out, _, err := cudaotlp.PrepareExport(spans, cudaotlp.ExportOptions{FullDetail: true, MaxSpans: egraphIKETMaxSpans, MaxCardinality: limits})
	if err != nil {
		return nil, cov, fmt.Errorf("e-graph iket spans: %w", err)
	}
	return out, cov, nil
}

// write writes ik's exported spans to w as OTLP JSONL.
func (ik *egraphIKET) write(w io.Writer, cfg *ModelConfig) (int, cudaotlp.SessionCoverage, error) {
	spans, cov, err := ik.export(cfg)
	if err != nil {
		return 0, cov, err
	}
	return len(spans), cov, cudaotlp.WriteSpansJSONL(w, spans)
}

// describe returns the decode kernels' indices for -egraph-iket-delay.
func (ik *egraphIKET) describe() string {
	var b strings.Builder
	for i, k := range ik.kernels {
		if i > 0 {
			b.WriteString(", ")
		}
		fmt.Fprintf(&b, "%d %s (%d per step)", i, baseName(k.name), k.launches)
	}
	if ik.delay.Ns > 0 {
		fmt.Fprintf(&b, "; planted %d ns in kernel %d", ik.delay.Ns, ik.delay.Kernel)
	}
	return b.String()
}

// writeEgraphIKET writes ik's spans to the file named path.
func writeEgraphIKET(path string, ik *egraphIKET, cfg *ModelConfig) (err error) {
	// Calibrating again at the end fits the clocks' drift over the capture.
	if err := ik.calibrate(); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() {
		if cerr := f.Close(); cerr != nil {
			err = errors.Join(err, cerr)
		}
	}()
	n, cov, err := ik.write(f, cfg)
	if err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}
	fmt.Printf("[E-Graph IKET] %d spans of %d of %d decode steps (layer and kernel spans 1 in %d) -> %s\n", n, len(ik.steps), ik.decoded, ik.rate, path)
	fmt.Printf("[E-Graph IKET] session %.3f ms: child spans cover %.2f%% (device %.3f ms, host %.3f ms, uncovered %.3f ms)\n",
		float64(cov.SessionNs)/1e6, 100*cov.Ratio, float64(cov.DeviceNs)/1e6, float64(cov.HostNs)/1e6, float64(cov.UncoveredNs)/1e6)
	if cov.Ratio < egraphIKETMinCoverage {
		fmt.Printf("[E-Graph IKET] WARNING: session coverage %.2f%% is below %.0f%%: host work between steps that no span measures\n", 100*cov.Ratio, 100*egraphIKETMinCoverage)
	}
	return nil
}
