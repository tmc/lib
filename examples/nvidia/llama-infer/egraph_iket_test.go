package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// llama32_1B is Llama-3.2-1B's shape: 16 layers.
var llama32_1B = ModelConfig{
	ModelType:         "llama",
	HiddenSize:        2048,
	IntermediateSize:  8192,
	NumHiddenLayers:   16,
	NumAttentionHeads: 32,
	NumKeyValueHeads:  8,
	VocabSize:         128256,
	MaxSeqLen:         2048,
	RmsNormEps:        1e-5,
	RopeTheta:         500000,
}

// iketEmuConfig is a small Llama whose projections fit the skinny GEMMs
// of non-tcgen05 targets: K a multiple of 256.
var iketEmuConfig = ModelConfig{
	ModelType:         "llama",
	HiddenSize:        256,
	IntermediateSize:  512,
	NumHiddenLayers:   2,
	NumAttentionHeads: 4,
	NumKeyValueHeads:  1,
	VocabSize:         256,
	RmsNormEps:        1e-5,
	RopeTheta:         10000,
	MaxSeqLen:         16,
}

// newBoundIKETDecoder returns a decoder for cfg with opt's plans and IKET,
// bound to synthetic device addresses, with its trace launches recorded.
// It needs no device.
func newBoundIKETDecoder(t testing.TB, cfg *ModelConfig, opt egraphOptions) *egraphDecoder {
	t.Helper()
	plans, err := buildEgraphPlans(cfg, false, opt)
	if err != nil {
		t.Fatal(err)
	}
	eg := &egraphDecoder{
		plans:   plans,
		megas:   make(map[*cudalower.Plan]cudalower.Megakernel),
		fns:     make(map[string]driver.Function),
		ready:   make(map[*cudalower.Plan]cudamem.Slice[uint64]),
		tempPtr: make(map[string]driver.DevicePtr),
		posKind: make(map[driver.Function]string),
		posArgs: make(map[driver.Function][]egraphPosArg),
		encode: func(cudalower.TensorMap2D, driver.DevicePtr) (*driver.TensorMap, error) {
			return new(driver.TensorMap), nil
		},
		ik: newEgraphIKET(opt.Profile, opt.IKETDelay),
	}
	if opt.L2GBps != 0 {
		if err := eg.ik.replay(opt.L2GBps); err != nil {
			t.Fatal(err)
		}
	}
	if opt.Mega {
		for _, p := range eg.decodePlans() {
			if eg.megas[p], err = p.Megakernel(""); err != nil {
				t.Fatal(err)
			}
		}
	}
	_, names, err := eg.source()
	if err != nil {
		t.Fatal(err)
	}
	for i, n := range names {
		eg.fns[n] = driver.Function(i + 1)
	}
	next := driver.DevicePtr(0)
	ptr := func() driver.DevicePtr { next += 1 << 32; return next }
	for _, p := range eg.planList() {
		for _, tmp := range p.Temps {
			eg.tempPtr[tmp.Name] = ptr()
		}
	}
	b := egraphBuffers{
		x: ptr(), x2: ptr(), xn: ptr(), qkv: ptr(), attnOut: ptr(), norm: ptr(), lmHead: ptr(), logits: ptr(),
		qbf: ptr(), cs: ptr(), ropePage: ptr(), seqLen1: ptr(), pages: ptr(), ws: ptr(),
	}
	for range cfg.NumHiddenLayers {
		b.layers = append(b.layers, egraphLayerBuffers{attnNorm: ptr(), wqkv: ptr(), wo: ptr(), ffnNorm: ptr(), wgu: ptr(), wdown: ptr(), k: ptr(), v: ptr()})
	}
	if err := eg.bindDecode(cfg, b); err != nil {
		t.Fatal(err)
	}
	if err := eg.ik.bindLaunches(eg); err != nil {
		t.Fatal(err)
	}
	return eg
}

// An iketWriter writes ranges into an IKET buffer as iket.cuh does.
type iketWriter []byte

func (b iketWriter) segments() (n, maxEvents, wpb int) {
	le := binary.LittleEndian
	return int(le.Uint32(b[8:])), int(le.Uint32(b[12:])), int(le.Uint32(b[28:]))
}

// pushPop records a pushed range of event id with payload from start to
// end on warp warp of CTA cta (of a one-dimensional grid of gx CTAs).
func (b iketWriter) pushPop(cta [3]int, gx, gy, warp int, id uint16, payloadType uint8, payload uint64, start, end uint64) {
	le := binary.LittleEndian
	n, maxEv, wpb := b.segments()
	seg := ((cta[2]*gy+cta[1])*gx+cta[0])*wpb + warp
	so := 64 + seg*72
	used := int(le.Uint32(b[so:]))
	if le.Uint32(b[so+8:]) == 0 {
		le.PutUint32(b[so+8:], 1)
		le.PutUint32(b[so+20:], uint32(cta[0]))
		le.PutUint32(b[so+24:], uint32(cta[1]))
		le.PutUint32(b[so+28:], uint32(cta[2]))
		le.PutUint32(b[so+44:], uint32(warp))
		le.PutUint64(b[so+48:], 1)
	}
	le.PutUint32(b[so:], uint32(used+2))
	ev := func(i int, ts uint64, id uint16, pos, pt uint8, payload uint64) {
		o := 64 + n*72 + (seg*maxEv+i)*24
		le.PutUint64(b[o:], ts)
		le.PutUint16(b[o+8:], id)
		b[o+10], b[o+11] = pos, pt
		le.PutUint32(b[o+12:], 0x4c414500|2)
		le.PutUint64(b[o+16:], payload)
	}
	ev(used, start, id, 1, payloadType, payload)
	ev(used+1, end, iket.EventPop, 2, uint8(iket.PayloadCycles), 2*(end-start))
}

// fakeStepBuffers returns the buffers eg's kernels would leave after one
// step in which launch i runs for dur(i) ns, one after another, and CTA c
// starts c ns late.
func fakeStepBuffers(t *testing.T, eg *egraphDecoder, dur func(i int) uint64) [][]byte {
	t.Helper()
	ik := eg.ik
	var raws [][]byte
	for _, c := range ik.configs(eg) {
		b, err := iket.NewBuffer(c)
		if err != nil {
			t.Fatal(err)
		}
		raws = append(raws, b)
	}
	ts := uint64(1_000_000)
	for i, l := range ik.launches {
		d := dur(i)
		if b, ok := ik.megaBuf[i]; ok {
			m := eg.megas[l.plan]
			info, err := m.IKETLaunchInfo()
			if err != nil {
				t.Fatal(err)
			}
			grid, block := m.Grid()
			ids := make(map[string]uint16)
			for id, n := range info.Names {
				ids[n] = id
			}
			for _, st := range m.Stages {
				for c := st.BlockBase; c < st.BlockBase+st.Blocks; c++ {
					for w := range block[0] / 32 {
						iketWriter(raws[b]).pushPop([3]int{c, 0, 0}, grid[0], 1, w, ids[st.RegionName()], uint8(iket.PayloadUI32), 0, ts+uint64(c%7), ts+d)
					}
				}
			}
		} else {
			slot := ik.slots[baseName(l.name)]
			gx, gy, gz := int(l.grid[0]), int(l.grid[1]), int(l.grid[2])
			for z := range gz {
				for y := range gy {
					for x := range gx {
						c := (z*gy+y)*gx + x
						iketWriter(raws[slot]).pushPop([3]int{x, y, z}, gx, gy, 0, cudalower.IKETScopeEvent, uint8(iket.PayloadUI32), uint64(slot)|1<<40, ts+uint64(c%7), ts+d)
					}
				}
			}
		}
		ts += d + 500
	}
	return raws
}

// TestEgraphIKETSourceDisabled checks that without -egraph-iket the
// decoder's source carries no instrumentation and AddIKETScope leaves it
// byte for byte.
func TestEgraphIKETSourceDisabled(t *testing.T) {
	for _, mega := range []bool{false, true} {
		opt := egraphOptions{Profile: mustProfile(t, "GB10"), Attn: true, AttnSplits: -1, Mega: mega}
		plans, err := buildEgraphPlans(&llama32_1B, false, opt)
		if err != nil {
			t.Fatal(err)
		}
		eg := &egraphDecoder{plans: plans, megas: make(map[*cudalower.Plan]cudalower.Megakernel)}
		if mega {
			for _, p := range eg.decodePlans() {
				if eg.megas[p], err = p.Megakernel(""); err != nil {
					t.Fatal(err)
				}
			}
		}
		off, offNames, err := eg.source()
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range []string{"eg_iket", "iket_range_push", "IKET_CUH"} {
			if strings.Contains(off, s) {
				t.Errorf("mega=%v: source without -egraph-iket contains %q", mega, s)
			}
		}
		same, _, err := cudalower.AddIKETScope(off, nil)
		if err != nil || same != off {
			t.Errorf("mega=%v: AddIKETScope with no scopes changed the source (%v)", mega, err)
		}
		eg.ik = newEgraphIKET(opt.Profile, egraphIKETDelay{})
		on, onNames, err := eg.source()
		if err != nil {
			t.Fatal(err)
		}
		// Instrumented, the module adds the timestamp kernels.
		if on == off || !slices.Equal(onNames, append(offNames, egraphIKETStampName, egraphIKETTicksName)) {
			t.Errorf("mega=%v: instrumented source identical, or its kernels differ: %v vs %v", mega, onNames, offNames)
		}
	}
}

// TestEgraphIKETSourceCompiles compiles the instrumented decoder source,
// and the source with every planned kernel (prefill too) instrumented, for
// GB10 and L4, with and without megakernels: with the host C++ compiler
// under cudahostemu, and with NVRTC where it loads.
func TestEgraphIKETSourceCompiles(t *testing.T) {
	if testing.Short() {
		t.Skip("compiles generated sources on the host")
	}
	nvrtcErr := nvrtc.Load("")
	for _, target := range []string{"GB10", "L4"} {
		for _, mega := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/mega=%v", target, mega), func(t *testing.T) {
				opt := egraphOptions{Profile: mustProfile(t, target), Attn: true, AttnSplits: -1, PrefillRows: -1, Mega: mega, IKET: true}
				cfg := iketEmuConfig
				eg := newBoundIKETDecoder(t, &cfg, opt)
				src, names, err := eg.source()
				if err != nil {
					t.Fatal(err)
				}
				// Every kernel the planner emits, prefill included.
				eg.ik = nil
				plain, _, err := eg.source()
				if err != nil {
					t.Fatal(err)
				}
				head := cudalower.Prelude + cudalower.PDLHelpers()
				if !strings.HasPrefix(plain, head) {
					t.Fatal("source does not start with the prelude")
				}
				all := make(map[string]cudalower.IKETScope)
				var everyNames []string
				for _, n := range names {
					if n == egraphIKETStampName || n == egraphIKETTicksName {
						continue // in the instrumented source only
					}
					everyNames = append(everyNames, n)
					if _, ok := eg.megas[planOf(eg, n)]; !ok {
						all[baseName(n)] = cudalower.IKETScope{Slot: len(all)}
					}
				}
				every, rewrote, err := cudalower.AddIKETScope(head+cudalower.IKETScopePrelude(len(all))+plain[len(head):], all)
				if err != nil {
					t.Fatal(err)
				}
				if len(rewrote) != len(all) {
					t.Fatalf("rewrote %d of %d kernels", len(rewrote), len(all))
				}
				for _, s := range []struct {
					name, src string
					names     []string
				}{{"decode", src, names}, {"every", every, everyNames}} {
					if _, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{Source: s.src, Launch: "(void)0"}); err != nil {
						if errors.Is(err, cudahostemu.ErrNoCompiler) {
							t.Skip("no host C++ compiler")
						}
						t.Fatalf("%s: host compile: %v", s.name, err)
					}
					if nvrtcErr != nil {
						continue
					}
					_, err := nvrtcx.Compile(s.src, nvrtcx.WithName("llama_egraph.cu"), nvrtcx.WithPhysicalArchTarget(opt.Profile.Target),
						nvrtcx.WithStandard("c++20"), nvrtcx.WithNameExpressions(s.names...))
					if err != nil {
						t.Fatalf("%s: nvrtc: %v", s.name, releaseErrorOwner(err))
					}
				}
				how := "host C++ (cudahostemu) and NVRTC"
				if nvrtcErr != nil {
					how = fmt.Sprintf("host C++ (cudahostemu) only; no NVRTC: %v", nvrtcErr)
				}
				t.Logf("COMPILED %s mega=%v: %d decode kernels instrumented, %d of %d kernels in the all-kernel source; %s",
					opt.Profile.Target, mega, len(eg.decodeKernelsMust(t)), len(all), len(names), how)
			})
		}
	}
}

// planOf returns the plan whose megakernel is named n, or nil.
func planOf(eg *egraphDecoder, n string) *cudalower.Plan {
	for p, m := range eg.megas {
		if m.Name == n {
			return p
		}
	}
	return nil
}

func (eg *egraphDecoder) decodeKernelsMust(t *testing.T) []string {
	names, err := eg.decodeKernels()
	if err != nil {
		t.Fatal(err)
	}
	return names
}

// TestEgraphIKETDecodeStrict round-trips one kernel's buffer and checks
// that every damaged or inconsistent buffer is refused.
func TestEgraphIKETDecodeStrict(t *testing.T) {
	k := egraphIKETKernel{name: "k<1>", grid: [3]uint32{3, 2, 1}, block: [3]uint32{256, 1, 1}, launches: 2}
	const slot = 4
	type rng struct {
		cta        [3]int
		id         uint16
		payload    uint64
		start, end uint64
	}
	var good []rng
	for l := range 2 {
		for y := range 2 {
			for x := range 3 {
				base := uint64(1000 + 10000*l)
				good = append(good, rng{[3]int{x, y, 0}, cudalower.IKETScopeEvent, slot, base + uint64(x+3*y), base + 5000 + uint64(100*x)})
			}
		}
	}
	build := func(rs []rng, events int) []byte {
		b, err := iket.NewBuffer(iket.Config{Warps: 6, Block: [3]int{32, 1, 1}, MaxEventsPerWarp: events})
		if err != nil {
			t.Fatal(err)
		}
		for _, r := range rs {
			iketWriter(b).pushPop(r.cta, 3, 2, 0, r.id, uint8(iket.PayloadUI32), r.payload|1<<40, r.start, r.end)
		}
		return b
	}
	ts, err := decodeKernelBuffer(build(good, 4), slot, k)
	if err != nil {
		t.Fatal(err)
	}
	for l, tm := range ts {
		base := uint64(1000 + 10000*l)
		if tm.start != base || tm.end != base+5200 || tm.ctas != 6 || tm.skew != 5 {
			t.Errorf("launch %d: start %d end %d ctas %d skew %d; want %d, %d, 6, 5", l, tm.start, tm.end, tm.ctas, tm.skew, base, base+5200)
		}
		if tm.durs[0] != 4997 || tm.durs[5] != 5198 {
			t.Errorf("launch %d: cta durations %v", l, tm.durs)
		}
	}

	edit := func(f func([]rng) []rng) []byte { return build(f(slices.Clone(good)), 4) }
	tests := []struct {
		name string
		raw  []byte
	}{
		{"truncated", build(good, 4)[:len(build(good, 4))-1]},
		{"bad magic", func() []byte { b := build(good, 4); b[0] ^= 1; return b }()},
		{"unsealed event", func() []byte { b := build(good, 4); b[64+6*72+12] = 0; return b }()},
		{"garbled unused slot", func() []byte { b := build(good, 6); b[len(b)-1] = 1; return b }()},
		{"overflow", build(append(slices.Clone(good), good[0]), 4)},
		{"wrong slot", edit(func(rs []rng) []rng { rs[3].payload = slot + 1; return rs })},
		{"wrong event", edit(func(rs []rng) []rng { rs[2].id = 2; return rs })},
		{"missing cta", edit(func(rs []rng) []rng {
			return slices.DeleteFunc(rs, func(r rng) bool { return r.cta == [3]int{2, 1, 0} })
		})},
		{"extra launch", build(append(slices.Clone(good), rng{[3]int{0, 0, 0}, cudalower.IKETScopeEvent, slot, 30000, 31000}), 6)},
		{"launches out of order", edit(func(rs []rng) []rng {
			rs[6].start, rs[6].end = 500, 900 // cta (0,0): second launch before the first
			return rs
		})},
	}
	for _, tt := range tests {
		if _, err := decodeKernelBuffer(tt.raw, slot, k); err == nil {
			t.Errorf("%s: decoded", tt.name)
		}
	}
	// The same buffer read as another kernel's slot is refused.
	if _, err := decodeKernelBuffer(build(good, 4), slot+1, k); err == nil {
		t.Error("buffer of slot 4 decoded as slot 5")
	}
}

// TestEgraphIKETSpanBudget builds one traced decode step of the 16-layer
// llama32_1B from synthetic buffers and checks its span count against the
// budget, its attributes against the cudaotlp vocabulary, and that the
// launch-order check refuses swapped launches.
func TestEgraphIKETSpanBudget(t *testing.T) {
	tests := []struct {
		target string
		mega   bool
		want   int // spans in one step
	}{
		// step + 17 layer groups + 1 + 16·7 + 1 kernels
		{"GB10", false, 1 + 17 + 114},
		{"L4", false, 1 + 17 + 114},
		// step + 17 layer groups + 1 + 16·5 + 1 kernels + 1 + 16·(1+3) + 1 stages
		{"GB10", true, 1 + 17 + 82 + 66},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s/mega=%v", tt.target, tt.mega), func(t *testing.T) {
			cfg := llama32_1B
			eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, tt.target), Attn: true, AttnSplits: -1, Mega: tt.mega, IKET: true})
			ik := eg.ik
			ik.traceID = egraphSpanID("test", "trace", 0)
			raws := fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 + uint64(i)*10 })
			ts, err := ik.timings(eg, raws)
			if err != nil {
				t.Fatal(err)
			}
			spans := ik.spans(eg, 0, 9, ts)
			if len(spans) != tt.want || len(spans) > egraphIKETStepSpanBudget {
				t.Errorf("%d spans per step, want %d (budget %d)", len(spans), tt.want, egraphIKETStepSpanBudget)
			}
			if err := ik.keep(0, spans[:1], spans[1:], egraphStepTimes{}); err != nil {
				t.Fatal(err)
			}
			var out bytes.Buffer
			if _, _, err := ik.write(&out, &cfg); err != nil {
				t.Fatal(err)
			}
			kernels, predicted := 0, 0
			for _, s := range spans {
				if s.Attrs["engine.path"] != "egraph" || s.Attrs["SampleRate"] != 1 {
					t.Errorf("%s: engine.path %v SampleRate %v", s.Name, s.Attrs["engine.path"], s.Attrs["SampleRate"])
				}
				if s.Attrs["span_kind"] != cudaotlp.SpanKindKernel {
					continue
				}
				kernels++
				if _, ok := s.Attrs["egraph.predicted_ns"]; ok {
					predicted++
				}
				if s.Attrs["duration_ns"].(int64) <= 0 {
					t.Errorf("%s: duration %v", s.Name, s.Attrs["duration_ns"])
				}
			}
			if kernels != len(ik.launches) {
				t.Errorf("%d kernel spans for %d launches", kernels, len(ik.launches))
			}
			bufBytes, headBytes := 0, 0
			for _, c := range ik.configs(eg) {
				init, err := iket.NewBuffer(c)
				if err != nil {
					t.Fatal(err)
				}
				b := newEgraphIKETBuffer(init)
				if b.head == 0 || b.head > 64 || b.head%4 != 0 || len(init)%4 != 0 || slices.ContainsFunc(init[b.head:], func(c byte) bool { return c != 0 }) {
					t.Errorf("buffer of %d bytes: head %d, want a word-aligned part of the 64-byte header with zeros after it", len(init), b.head)
				}
				bufBytes += len(init)
				headBytes += b.head
			}
			// reset copies headBytes from the host and zeroes the rest on
			// the device, where it once copied bufBytes.
			if 100*headBytes > bufBytes {
				t.Errorf("reset copies %d of %d buffer bytes from the host, over 1%%", headBytes, bufBytes)
			}
			t.Logf("BUDGET %s mega=%v: %d spans per decode step (budget %d), %d kernel spans, %d with egraph.predicted_ns, %d bytes of JSONL, %d trace buffers of %d bytes, reset copies %d bytes per step from the host",
				tt.target, tt.mega, len(spans), egraphIKETStepSpanBudget, kernels, predicted, out.Len(), len(raws), bufBytes, headBytes)

			// Swap two launches' times: the order check refuses it.
			bad := slices.Clone(ts)
			bad[5], bad[6] = ts[6], ts[5]
			if err := checkLaunchOrder(ik, bad); err == nil {
				t.Error("swapped launches passed the order check")
			}
		})
	}
}

// TestEgraphIKETDelaySource plants the delay in each decode kernel in turn
// and checks that it lands in that kernel's definition and in no other.
func TestEgraphIKETDelaySource(t *testing.T) {
	const ns = 123457
	opt := egraphOptions{Profile: mustProfile(t, "GB10"), Attn: true, AttnSplits: -1}
	plans, err := buildEgraphPlans(&llama32_1B, false, opt)
	if err != nil {
		t.Fatal(err)
	}
	eg := &egraphDecoder{plans: plans, megas: make(map[*cudalower.Plan]cudalower.Megakernel)}
	names, err := eg.decodeKernels()
	if err != nil {
		t.Fatal(err)
	}
	for k := range names {
		eg.ik = newEgraphIKET(opt.Profile, egraphIKETDelay{Kernel: k, Ns: ns})
		src, _, err := eg.source()
		if err != nil {
			t.Fatal(err)
		}
		lit := fmt.Sprintf("< %dull)", ns)
		if n := strings.Count(src, lit); n != 1 {
			t.Fatalf("kernel %d: delay appears %d times", k, n)
		}
		if got := kernelDefining(src, strings.Index(src, lit)); got != baseName(names[k]) {
			t.Errorf("delay for kernel %d (%s) planted in %s", k, baseName(names[k]), got)
		}
	}
	eg.ik = newEgraphIKET(opt.Profile, egraphIKETDelay{Kernel: len(names), Ns: ns})
	if _, _, err := eg.source(); err == nil {
		t.Errorf("delay for kernel %d of %d accepted", len(names), len(names))
	}
}

// kernelDefining returns the name of the last __global__ kernel defined
// before offset off of src.
func kernelDefining(src string, off int) string {
	i := strings.LastIndex(src[:off], "__global__")
	if i < 0 {
		return ""
	}
	head := src[i:off]
	head = head[:strings.IndexByte(head, '{')]
	for _, m := range kernelCall.FindAllStringSubmatch(head, -1) {
		switch m[1] {
		case "__launch_bounds__", "__cluster_dims__", "__maxnreg__":
		default:
			return m[1]
		}
	}
	return ""
}

var kernelCall = regexp.MustCompile(`(\w+)\s*\(`)

// TestEgraphIKETEmulated runs one decode step of the instrumented sm_100a
// kernels (tcgen05 GEMMs, whose tensor maps the timed lambda reaches by
// reference) on the host: the logits must match the uninstrumented step
// bit for bit and the CPU reference within the BF16 tolerance, every
// launch must yield a kernel span, and a delay planted in the first norm
// must lengthen its every CTA and no other kernel's.
func TestEgraphIKETEmulated(t *testing.T) {
	if testing.Short() {
		t.Skip("emulates a decode step on the host")
	}
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip("no host C++ compiler; emulated decode not run")
	}
	cfg := tcgen05Config
	w := randomBF16Weights(&cfg, rand.New(rand.NewPCG(5, 8)))
	opt := egraphOptions{Profile: targetProfile(t, "sm_100a"), Attn: true, AttnSplits: 2}
	off := newEmuDecoder(t, &cfg, w, opt, false)
	want, _ := off.run(t, 7, 1)

	// IKET's clock is virtual: each read advances it 10us, so the planted
	// wait is 20,000 reads and any other CTA's duration is the reads made
	// while it ran. On the host clock, a CTA the host descheduled for
	// 200ms looked like it carried the delay.
	const delay = 200_000_000 // 200 ms, far above an emulated CTA
	opt.IKET = true
	opt.IKETDelay = egraphIKETDelay{Kernel: 0, Ns: delay}
	on := newEmuDecoder(t, &cfg, w, opt, false)
	on.clockStep = 10 * time.Microsecond
	got, _ := on.run(t, 7, 1)
	for i := range want[0] {
		if math.Float32bits(got[0][i]) != math.Float32bits(want[0][i]) {
			t.Fatalf("logit %d: %g instrumented, %g not", i, got[0][i], want[0][i])
		}
	}
	kv := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, cfg.NumKeyValueHeads*cfg.HeadDim())
	if d, scale := maxAbsDiff(got[0], Forward(w, &cfg, kv, 7, 0)); d > 0.02*scale {
		t.Fatalf("instrumented logits differ from the reference by %g (max |logit| %g)", d, scale)
	}
	ik := on.eg.ik
	var raws [][]byte
	for _, n := range on.iket {
		raws = append(raws, on.res[n])
	}
	ts, err := ik.timings(on.eg, raws)
	if err != nil {
		t.Fatal(err)
	}
	ik.traceID = egraphSpanID("emulated", "trace", 0)
	spans := ik.spans(on.eg, 0, 0, ts)
	kernels := 0
	for _, s := range spans {
		if s.Attrs["span_kind"] == cudaotlp.SpanKindKernel {
			kernels++
		}
	}
	if kernels != len(ik.launches) {
		t.Errorf("%d kernel spans for %d launches", kernels, len(ik.launches))
	}
	delayed := baseName(ik.kernels[0].name)
	var longest uint64
	for i, l := range ik.launches {
		short, long := ts[i].durs[0], ts[i].durs[len(ts[i].durs)-1]
		if baseName(l.name) == delayed {
			if short < delay {
				t.Errorf("launch %d (%s): shortest cta %d ns, under the planted %d ns", i, l.name, short, delay)
			}
			continue
		}
		longest = max(longest, long)
		if long >= delay {
			t.Errorf("launch %d (%s): longest cta %d ns carries the delay planted in %s", i, l.name, long, delayed)
		}
	}
	t.Logf("EMULATED sm_100a decode step: logits bit-identical with IKET and within 2%% of the reference; %d launches of %d kernels timed, %d spans; %s held %d ns per cta (planted %d), other ctas at most %d ns",
		len(ik.launches), len(ik.kernels), len(spans), delayed, ts[0].durs[0], delay, longest)
}

// TestEgraphIKETLongRun traces 600 decode steps of llama32_1B's megakernel
// decoder, 166 spans each, three times the 32,000 spans PrepareExport
// takes: the trace must keep every step span but sample the layer, kernel
// and stage spans down to the limit, stamping each kept one with the steps
// it stands for, and refuse a step over the per-step budget.
func TestEgraphIKETLongRun(t *testing.T) {
	const steps = 600
	cfg := llama32_1B
	eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "GB10"), Attn: true, AttnSplits: -1, Mega: true, IKET: true})
	ik := eg.ik
	ik.traceID = egraphSpanID("test", "trace", 0)
	ts, err := ik.timings(eg, fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 + uint64(i)*10 }))
	if err != nil {
		t.Fatal(err)
	}
	var all []cudaotlp.Span
	for step := range steps {
		spans := ik.spans(eg, step, step, ts)
		all = append(all, spans...)
		if err := ik.keep(step, spans[:1], spans[1:], egraphStepTimes{}); err != nil {
			t.Fatal(err)
		}
	}
	// The control: unsampled, the run is over the limit.
	if _, _, err := cudaotlp.PrepareExport(append([]cudaotlp.Span{ik.sessionSpan(&cfg)}, all...), cudaotlp.ExportOptions{FullDetail: true}); err == nil {
		t.Fatalf("%d unsampled spans passed PrepareExport", len(all)+1)
	}
	out, _, err := ik.export(&cfg)
	if err != nil {
		t.Fatal(err)
	}
	body := len(all)/steps - 1
	kept := (steps + ik.rate - 1) / ik.rate
	if want := 1 + steps + kept*body; ik.rate < 2 || len(ik.steps) != steps || ik.truncated || len(out) != want || len(out) > egraphIKETMaxSpans {
		t.Errorf("rate %d: %d steps (want %d), truncated %v, %d spans (want %d, at most %d)", ik.rate, len(ik.steps), steps, ik.truncated, len(out), want, egraphIKETMaxSpans)
	}
	session := out[0]
	if session.Attrs["decode_steps"] != steps || session.Attrs["session.steps"] != "decode(M=1)x600" || session.Attrs["SampleRate"] != 1 {
		t.Errorf("session decode_steps %v session.steps %v SampleRate %v, want %d, decode(M=1)x600, 1", session.Attrs["decode_steps"], session.Attrs["session.steps"], session.Attrs["SampleRate"], steps)
	}
	stepOf := make(map[string]int) // step span ID -> index
	for _, s := range out[1:] {
		if s.Attrs["span_kind"] == cudaotlp.SpanKindStep {
			stepOf[s.SpanID] = s.Attrs["step.index"].(int)
		}
	}
	layers := 0
	for _, s := range out[1:] {
		want := ik.rate
		if s.Attrs["span_kind"] == cudaotlp.SpanKindStep {
			want = 1
		}
		if s.Attrs["SampleRate"] != want {
			t.Fatalf("%s: SampleRate %v, want %d", s.Name, s.Attrs["SampleRate"], want)
		}
		if s.Attrs["span_kind"] == cudaotlp.SpanKindLayer {
			layers++
			if i := stepOf[s.ParentID]; i%ik.rate != 0 {
				t.Errorf("layer span of step %d, not a multiple of the rate %d", i, ik.rate)
			}
		}
	}
	if layers != kept*(cfg.NumHiddenLayers+1) {
		t.Errorf("%d layer spans, want %d", layers, kept*(cfg.NumHiddenLayers+1))
	}
	t.Logf("LONGRUN %d steps of %d spans: rate %d, kept %d steps' bodies, %d spans", steps, body+1, ik.rate, kept, len(out))

	over := make([]cudaotlp.Span, egraphIKETStepSpanBudget)
	if err := ik.keep(steps, over[:1], over[1:], egraphStepTimes{begin: 1}); err == nil {
		t.Errorf("a step of %d spans and its host spans passed the budget of %d", len(over), egraphIKETStepSpanBudget)
	}
}

// TestEgraphIKETTruncate traces steps of 100 step-level spans each, which
// no sampling can shrink: past the span limit the trace keeps no more
// steps, still counts them, and says so.
func TestEgraphIKETTruncate(t *testing.T) {
	ik := newEgraphIKET(mustProfile(t, "GB10"), egraphIKETDelay{})
	ik.traceID = egraphSpanID("test", "trace", 0)
	const steps = 400
	for step := range steps {
		head := make([]cudaotlp.Span, 100)
		head[0] = cudaotlp.Span{Start: uint64(step) * 10, End: uint64(step)*10 + 5}
		if err := ik.keep(step, head, nil, egraphStepTimes{}); err != nil {
			t.Fatal(err)
		}
	}
	if want := (egraphIKETMaxSpans - 2) / 100; !ik.truncated || len(ik.steps) != want || ik.decoded != steps || 2+ik.nspans > egraphIKETMaxSpans {
		t.Errorf("truncated %v, kept %d steps (want %d), decoded %d, %d spans", ik.truncated, len(ik.steps), want, ik.decoded, ik.nspans)
	}
	if s := ik.sessionSpan(&llama32_1B); s.Attrs["session.max_spans_truncated"] != true {
		t.Errorf("session.max_spans_truncated %v", s.Attrs["session.max_spans_truncated"])
	}
}

// TestEgraphIKETProvenance checks that every kernel span of a decode step
// says where it came from: a plan's name, signature and rewrites, or the
// egraph_attention category, and a predicted time; and that every stage
// span names its plan and carries its stage's predicted time.
func TestEgraphIKETProvenance(t *testing.T) {
	for _, tt := range []struct {
		target string
		mega   bool
	}{{"GB10", false}, {"L4", false}, {"GB10", true}} {
		t.Run(fmt.Sprintf("%s/mega=%v", tt.target, tt.mega), func(t *testing.T) {
			cfg := llama32_1B
			eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, tt.target), Attn: true, AttnSplits: -1, Mega: tt.mega, IKET: true})
			ik := eg.ik
			if !ik.hasCost {
				t.Fatalf("%s has no measured ceiling: nothing would carry egraph.predicted_ns", tt.target)
			}
			ik.traceID = egraphSpanID("test", "trace", 0)
			ts, err := ik.timings(eg, fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 + uint64(i)*10 }))
			if err != nil {
				t.Fatal(err)
			}
			categories := make(map[string]int)
			rewritten := 0
			for _, s := range ik.spans(eg, 0, 9, ts) {
				kind := s.Attrs["span_kind"]
				if kind != cudaotlp.SpanKindKernel && kind != cudaotlp.SpanKindIKETStage {
					continue
				}
				if ns, _ := s.Attrs["egraph.predicted_ns"].(int64); ns <= 0 {
					t.Errorf("%s: egraph.predicted_ns %v", s.Name, s.Attrs["egraph.predicted_ns"])
				}
				cat, _ := s.Attrs["kernel.category"].(string)
				if kind == cudaotlp.SpanKindKernel {
					categories[cat]++
				}
				if cat == "egraph_attention" {
					continue
				}
				name, _ := s.Attrs["egraph.plan_name"].(string)
				sig, _ := s.Attrs["egraph.plan_signature"].(string)
				rewrites, ok := s.Attrs["egraph.rewrites"].(string)
				if name == "" || sig == "" || !ok {
					t.Errorf("%s: plan %q signature %q rewrites %v", s.Name, name, sig, s.Attrs["egraph.rewrites"])
				}
				if strings.Contains(rewrites, "matmul-gemm") {
					rewritten++
				}
			}
			// Per layer: rotary, attention and combine.
			if want := 3 * cfg.NumHiddenLayers; categories["egraph_attention"] != want {
				t.Errorf("%d egraph_attention kernel spans, want %d", categories["egraph_attention"], want)
			}
			if rewritten == 0 {
				t.Error("no span names the matmul-gemm rewrite")
			}
		})
	}
}

// TestEgraphIKETAttentionNs checks the attention kernels' roofline times
// against bytes worked by hand for llama32_1B on GB10: the attention
// kernel's time grows with the keys it reads.
func TestEgraphIKETAttentionNs(t *testing.T) {
	cfg := llama32_1B
	eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "GB10"), Attn: true, AttnSplits: -1, IKET: true})
	ik := eg.ik
	bw := ik.cost.Ceiling.PeakMemoryGBps
	// 32 q heads and 8 kv heads of 64: qkv is 3072 values.
	rope := 2*3072 + 4*64 + 2*3072
	for _, tt := range []struct {
		name  string
		pos   int
		bytes int
	}{
		{"llama_rope_kv", 0, rope},
		{"llama_rope_kv", 100, rope},
		{"llama_sdpa", 0, 2*32*64 + 2*2*8*64*1 + 4*32*eg.plans.sdpa.Splits*66},
		{"llama_sdpa", 999, 2*32*64 + 2*2*8*64*1000 + 4*32*eg.plans.sdpa.Splits*66},
		{"llama_sdpa_combine", 0, 4*32*eg.plans.sdpa.Splits*66 + 4*32*64},
	} {
		got, ok := ik.attentionNs(eg, tt.name, tt.pos)
		if want := max(int64(float64(tt.bytes)/bw), 1); !ok || got != want {
			t.Errorf("attentionNs(%s, %d) = %d, %v, want %d", tt.name, tt.pos, got, ok, want)
		}
	}
	if eg.plans.sdpa.Splits == 0 {
		t.Fatal("llama32_1B on GB10 has no attention splits; the combine row tests nothing")
	}
	if _, ok := ik.attentionNs(eg, "llama_norm", 0); ok {
		t.Error("attentionNs priced llama_norm")
	}
}

// TestEgraphIKETEventName checks that a kernel name over the IKET limit is
// shortened to the limit and that names sharing a prefix stay distinct.
func TestEgraphIKETEventName(t *testing.T) {
	at := strings.Repeat("k", iket.MaxEventNameLen)
	tests := []struct {
		name string
		in   string
		want string // "" for a shortened name
	}{
		{"short", "llama_attn_in", "llama_attn_in"},
		{"at the limit", at, at},
		{"cross-layer", "l1_llama_attn_in_llama_attn_in_out", ""},
		{"cross-layer other layer", "l2_llama_attn_in_llama_attn_in_out", ""},
	}
	seen := make(map[string]string)
	for _, tt := range tests {
		got := iketEventName(tt.in)
		if tt.want != "" && got != tt.want {
			t.Errorf("%s: iketEventName(%q) = %q, want %q", tt.name, tt.in, got, tt.want)
		}
		if tt.want == "" && (len(got) != iket.MaxEventNameLen || !strings.HasPrefix(tt.in, got[:iket.MaxEventNameLen-9])) {
			t.Errorf("%s: iketEventName(%q) = %q (%d bytes), want a %d-byte prefix and hash", tt.name, tt.in, got, len(got), iket.MaxEventNameLen)
		}
		if prev, ok := seen[got]; ok {
			t.Errorf("iketEventName(%q) = iketEventName(%q) = %q", tt.in, prev, got)
		}
		seen[got] = tt.in
	}
}

// TestEgraphIKETCrossLayerNames builds the cross-layer decoder's kernels,
// whose fused names run over iket.MaxEventNameLen bytes, and checks that
// every event name the decoder decodes with is within the limit and
// distinct, and that a step decodes into kernel spans that keep the full
// kernel name and a role. -egraph-iket -egraph-cross-layer failed at
// decode on l1_llama_attn_in_llama_attn_in_out, 34 bytes.
func TestEgraphIKETCrossLayerNames(t *testing.T) {
	for _, target := range []string{"GB10", "L4"} {
		for _, mega := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/mega=%v", target, mega), func(t *testing.T) {
				cfg := llama32_1B
				eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, target), Attn: true, AttnSplits: -1, Mega: mega, CrossLayer: true, IKET: true})
				ik := eg.ik
				ik.traceID = egraphSpanID("test", "trace", 0)
				events := make(map[string]string)
				var long []string
				for _, k := range ik.kernels {
					base := baseName(k.name)
					ev := iketEventName(base)
					if len(ev) > iket.MaxEventNameLen {
						t.Errorf("%s: event name %q is %d bytes, over %d", base, ev, len(ev), iket.MaxEventNameLen)
					}
					if prev, ok := events[ev]; ok {
						t.Errorf("%s and %s share the event name %q", prev, base, ev)
					}
					events[ev] = base
					if len(base) > iket.MaxEventNameLen {
						long = append(long, base)
					}
				}
				for _, m := range eg.megas {
					for _, st := range m.Stages {
						if n := st.RegionName(); len(n) > iket.MaxEventNameLen {
							t.Errorf("megakernel %s stage %s: region name %q is %d bytes", m.Name, st.Name, n, len(n))
						}
					}
				}
				if !mega && len(long) == 0 {
					t.Fatal("no cross-layer kernel name is over the limit; the test no longer covers shortening")
				}
				raws := fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 + uint64(i)*10 })
				ts, err := ik.timings(eg, raws)
				if err != nil {
					t.Fatalf("decode a cross-layer step: %v", err)
				}
				named := make(map[string]bool)
				for _, s := range ik.spans(eg, 0, 9, ts) {
					if s.Attrs["span_kind"] != cudaotlp.SpanKindKernel {
						continue
					}
					if r, _ := s.Attrs["kernel.role"].(string); r == "" {
						t.Errorf("%s: no kernel.role", s.Name)
					}
					if n, _ := s.Attrs["kernel.name"].(string); n != "" {
						named[n] = true
					}
				}
				for _, n := range long {
					if !named[n] {
						t.Errorf("no kernel span has kernel.name %s", n)
					}
				}
			})
		}
	}
}

// TestEgraphIKETSampleEvery traces 11 decode steps under every:4 as
// egraphIKETTracer does, keeping steps 0, 4 and 8 and bracketing the
// rest as untraced, and checks the export: step spans for the traced
// steps only, SampleRate 4 on each of their spans, the untraced steps as
// host spans of 3, 3 and 2 steps with SampleRate 1, and trace.sample on
// the session span.
func TestEgraphIKETSampleEvery(t *testing.T) {
	cfg := llama32_1B
	eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "L4"), Attn: true, AttnSplits: -1, IKET: true})
	ik := eg.ik
	ik.traceID = egraphSpanID("test", "trace", 0)
	every, err := cudaotlp.ParseTraceSample("every:4")
	if err != nil {
		t.Fatal(err)
	}
	ik.tracing = egraphTracing{Mode: cudaotlp.TraceModeIKETKernel, ModeSet: true, Sample: every}
	for step := range 11 {
		if !every.Keep(step) {
			ik.untracedBegin()
			ik.untracedEnd()
			continue
		}
		raws := fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 })
		ts, err := ik.timings(eg, raws)
		if err != nil {
			t.Fatal(err)
		}
		spans := ik.spans(eg, step, 9+step, ts)
		if err := ik.keep(step, spans[:1], spans[1:], egraphStepTimes{}); err != nil {
			t.Fatal(err)
		}
	}
	spans, _, err := ik.export(&cfg)
	if err != nil {
		t.Fatal(err)
	}
	var steps []int
	var gaps []int
	for _, s := range spans {
		switch {
		case s.ParentID == "":
			if s.Attrs["trace.sample"] != "every:4" || s.Attrs["trace.mode"] != "iket-kernel" {
				t.Errorf("session trace.sample %v trace.mode %v", s.Attrs["trace.sample"], s.Attrs["trace.mode"])
			}
		case s.Name == "llama_infer.host.untraced_steps":
			gaps = append(gaps, s.Attrs["decode_steps"].(int))
			if s.Attrs["SampleRate"] != 1 {
				t.Errorf("untraced span SampleRate %v, want 1", s.Attrs["SampleRate"])
			}
		default:
			if s.Name == "llama_infer.step.decode" {
				steps = append(steps, s.Attrs["step.index"].(int))
			}
			if s.Attrs["SampleRate"] != 4 {
				t.Errorf("%s: SampleRate %v, want 4", s.Name, s.Attrs["SampleRate"])
			}
		}
	}
	if !slices.Equal(steps, []int{0, 4, 8}) {
		t.Errorf("traced steps %v, want [0 4 8]", steps)
	}
	if !slices.Equal(gaps, []int{3, 3, 2}) {
		t.Errorf("untraced spans cover %v steps, want [3 3 2]", gaps)
	}
}

// TestEgraphIKETKernelLevelDropsStages checks that a megakernel decoder
// traced at iket-kernel exports the same kernel spans as at iket-stage
// and no stage spans.
func TestEgraphIKETKernelLevelDropsStages(t *testing.T) {
	cfg := llama32_1B
	count := func(stages bool) (kernels, stageSpans int) {
		eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "GB10"), Attn: true, AttnSplits: -1, Mega: true, IKET: true})
		eg.ik.traceID = egraphSpanID("test", "trace", 0)
		eg.ik.tracing.Stages = stages
		ts, err := eg.ik.timings(eg, fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 }))
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range eg.ik.spans(eg, 0, 9, ts) {
			switch s.Attrs["span_kind"] {
			case cudaotlp.SpanKindKernel:
				kernels++
			case cudaotlp.SpanKindIKETStage:
				stageSpans++
			}
		}
		return kernels, stageSpans
	}
	sk, ss := count(true)
	kk, ks := count(false)
	if ss == 0 || ks != 0 || sk != kk {
		t.Errorf("iket-stage: %d kernel and %d stage spans; iket-kernel: %d and %d; want equal kernels and no stages at iket-kernel", sk, ss, kk, ks)
	}
}
