package plan_test

import (
	"context"
	"errors"
	"fmt"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudagreen "github.com/tmc/lib/nvidia/x/cuda/graph"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/cuda/lock"

	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
)

const (
	pipeElements = 1 << 22 // 16 MiB per tensor; a step reads and writes 32 MiB
	pipeSteps    = 6       // stamped steps; a seventh adds a skip input
	pipeMemory   = 3       // steps 0-2 stream memory; steps 3-5 are compute loops
	pipeFMAs     = 1024    // dependent FMAs per thread in a compute step
)

// pipeStageSteps are the stage cuts tested, for 1, 2 and 3 stages. With
// two stages the memory-bound steps form one stage and the compute-bound
// steps the other. The seventh step reads the first step's output, across
// every cut.
var pipeStageSteps = [][]int{{7}, {3, 4}, {2, 2, 3}}

func pipeConstant(k int) float32 { return float32(k+1) * 0.375 }

// pipeStepPTX is the kernel of stamped step k: out = a + c[k], with the
// block's %smid and %globaltimer at start and end written by thread 0
// into b at 32 bytes per block. A compute step first runs pipeFMAs
// dependent FMAs from a and adds their product with zero, which is +0
// for the finite values the fixture produces, so its output is a + c[k]
// as well. Whether the steps are in fact bound by memory and by compute
// is (not measured).
func pipeStepPTX(target string, k int) string {
	loop := ""
	if k >= pipeMemory {
		loop = fmt.Sprintf(` mov.f32 x, v;
 mov.u32 i, 0;
loop:
 fma.rn.f32 x, x, 0f3F000000, 0f3F800000;
 add.u32 i, i, 1;
 setp.lt.u32 p, i, %d;
 @p bra loop;
 mul.rn.f32 x, x, 0f00000000;
 add.rn.f32 v, v, x;
`, pipeFMAs)
	}
	return fmt.Sprintf((`.version 9.0
.target %s
.address_size 64
` + nvrtc.PTXEntryDirective + ` apply(.param .u64 a, .param .u64 b, .param .u64 out) {
 .reg .pred p;
 .reg .b32 tid, ctaid, gid, smid, i;
 .reg .b64 pa, ps, po, off, t0, t1;
 .reg .f32 v, x;
 mov.u32 tid, %%tid.x;
 mov.u32 ctaid, %%ctaid.x;
 mad.lo.u32 gid, ctaid, 256, tid;
 mov.u64 t0, %%globaltimer;
 setp.ge.u32 p, gid, %d;
 @p bra stamp;
 ld.param.u64 pa, [a];
 ld.param.u64 po, [out];
 mul.wide.u32 off, gid, 4;
 add.u64 pa, pa, off;
 add.u64 po, po, off;
 ld.global.f32 v, [pa];
%s add.rn.f32 v, v, 0f%08X;
 st.global.f32 [po], v;
stamp:
 bar.sync 0;
 setp.ne.u32 p, tid, 0;
 @p bra done;
 ld.param.u64 ps, [b];
 mul.wide.u32 off, ctaid, 32;
 add.u64 ps, ps, off;
 mov.u32 smid, %%smid;
 st.global.u32 [ps], smid;
 st.global.u64 [ps+8], t0;
 mov.u64 t1, %%globaltimer;
 st.global.u64 [ps+16], t1;
done:
 ret;
}
`), target, pipeElements, loop, math.Float32bits(pipeConstant(k)))
}

// pipelineFixture returns a chain t[k+1] = t[k] + c[k] of pipeSteps
// stamped kernels on input x, each with a stamp input s<k>, and a final
// step adding t[pipeSteps] and t[1]. Every node is cudair's add; the
// kernels are registered by node name.
func pipelineFixture(t *testing.T, target string) (*cudair.Snapshot, *cudaplan.KernelRegistry, string) {
	t.Helper()
	schema, err := cudakernel.NewSchema(
		cudakernel.Param{Name: "a", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "b", Type: "ptr", IsPointer: true},
		cudakernel.Param{Name: "out", Type: "ptr", IsPointer: true},
	)
	if err != nil {
		t.Fatal(err)
	}
	registry := cudaplan.NewKernelRegistry()
	register := func(n *cudair.Node, ptx string) {
		art, err := cudakernel.NewArtifact(cudakernel.KindPTX, []byte(ptx), "apply", schema, target)
		if err != nil {
			t.Fatal(err)
		}
		if err := registry.Register(n.Name, art); err != nil {
			t.Fatal(err)
		}
	}
	g := cudair.NewGraph()
	shape := []int{pipeElements}
	n := g.AddInput("x", shape, cudair.Float32)
	var first *cudair.Node
	for k := range pipeSteps {
		n = g.AddBinary("add", n, g.AddInput(fmt.Sprintf("s%d", k), shape, cudair.Float32))
		register(n, pipeStepPTX(target, k))
		if k == 0 {
			first = n
		}
	}
	out := g.AddBinary("add", n, first)
	register(out, fmt.Sprintf((`.version 9.0
.target %s
.address_size 64
`+nvrtc.PTXEntryDirective+` apply(.param .u64 a, .param .u64 b, .param .u64 out) {
 .reg .pred p;
 .reg .b32 tid, gid;
 .reg .b64 pa, pb, po, off;
 .reg .f32 va, vb;
 mov.u32 tid, %%tid.x;
 mov.u32 gid, %%ctaid.x;
 mad.lo.u32 gid, gid, 256, tid;
 setp.ge.u32 p, gid, %d;
 @p bra done;
 ld.param.u64 pa, [a];
 ld.param.u64 pb, [b];
 ld.param.u64 po, [out];
 mul.wide.u32 off, gid, 4;
 add.u64 pa, pa, off;
 add.u64 pb, pb, off;
 add.u64 po, po, off;
 ld.global.f32 va, [pa];
 ld.global.f32 vb, [pb];
 add.rn.f32 va, va, vb;
 st.global.f32 [po], va;
done:
 ret;
}
`), target, pipeElements))
	if err := g.SetOutputs(out); err != nil {
		t.Fatal(err)
	}
	snap, err := g.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	return snap, registry, out.Name
}

func pipeInput(b int) []float32 {
	x := make([]float32, pipeElements)
	for i := range x {
		x[i] = float32(i%97)/7 - 3 + float32(b)/10
	}
	return x
}

// pipeOracle computes the fixture on the host with float32 rounding at
// every add, as the kernels' add.rn.f32 does.
func pipeOracle(x []float32) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		var first float32
		for k := range pipeSteps {
			v += pipeConstant(k)
			if k == 0 {
				first = v
			}
		}
		out[i] = v + first
	}
	return out
}

type pipeStamp struct {
	sm     uint32
	t0, t1 uint64
}

// readStamps returns the stamp of every block of one step's launch.
func readStamps(t *testing.T, s cuda.Slice[float32]) []pipeStamp {
	t.Helper()
	words := make([]float32, s.Len())
	if err := s.CopyToHost(words); err != nil {
		t.Fatal(err)
	}
	u := func(i int) uint32 { return math.Float32bits(words[i]) }
	var stamps []pipeStamp
	for blk := range pipeElements / 256 {
		w := blk * 8
		if u(w) == math.MaxUint32 {
			t.Fatalf("block %d wrote no stamp", blk)
		}
		stamps = append(stamps, pipeStamp{u(w), uint64(u(w+2)) | uint64(u(w+3))<<32, uint64(u(w+4)) | uint64(u(w+5))<<32})
	}
	return stamps
}

type pipeBuffers struct {
	x, out cuda.Slice[float32]
	stamps [pipeSteps]cuda.Slice[float32]
}

// TestNativePipeline runs the fixture plan as 1, 2 and 3 stages on green
// contexts made of whole SM groups, for 1, 2 and 4 microbatches, by stream
// and by graph replay, and checks that each microbatch's output equals,
// bit for bit, both the single-stream run and the host oracle; that every
// block of every stage ran on an SM of that stage's groups, as
// cudagreen.GroupSMs measures them; that stage order held by the device
// clock; and, with two or more stages and microbatches, that two stages
// ran at the same time. It also injects a submission failure and checks
// that the failed stage and everything after it did not run.
func TestNativePipeline(t *testing.T) {
	if os.Getenv("CUDAPLAN_PIPELINE_NATIVE") != "1" {
		t.Skip("set CUDAPLAN_PIPELINE_NATIVE=1 to run the pipeline on device")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native pipeline test requires an inherited gpu lock: %v", err)
	}
	target := os.Getenv("CUDAPLAN_NATIVE_TARGET")
	if target != "sm_100a" && target != "sm_121a" {
		t.Fatal("set CUDAPLAN_NATIVE_TARGET to sm_100a or sm_121a")
	}
	ordinal, err := strconv.Atoi(os.Getenv("CUDAPLAN_NATIVE_DEVICE"))
	if err != nil || ordinal < 0 {
		t.Fatal("set CUDAPLAN_NATIVE_DEVICE to an explicit ordinal")
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		t.Fatal(err)
	}
	var cleanups []func() error
	defer func() {
		for i := len(cleanups) - 1; i >= 0; i-- {
			if err := cleanups[i](); err != nil {
				t.Errorf("cleanup: %v", err)
			}
		}
		if err := dev.Close(); err != nil {
			t.Error(err)
		}
	}()
	version, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}
	if err := cudagreen.Supported(); err != nil {
		t.Fatal(err)
	}
	raw := dev.Raw()
	total, g, err := cudagreen.DeviceGranularity(raw)
	if err != nil {
		t.Fatal(err)
	}
	if g.Min == 0 || g.Alignment == 0 {
		t.Fatalf("driver reports no split granularity: %+v", g)
	}
	if g, err = cudagreen.DeviceSplit(raw, g); err != nil {
		t.Fatal(err)
	}
	// cudagreen's probes leave a green context current after destroying
	// it, and cuda.Device.WithContext restores whatever was current, so
	// unbind the thread after each cudagreen call that may do so.
	unbind := func() {
		t.Helper()
		if err := driver.Context(0).SetCurrent(); err != nil {
			t.Fatal(err)
		}
	}
	groupSMs, err := cudagreen.GroupSMs(raw, g)
	unbind()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device=%d driver=%d sms=%d granularity=%+v groups=%v", ordinal, version, total, g, groupSMs)

	snap, registry, output := pipelineFixture(t, target)
	compile := func(replay bool) *cudaplan.ExecutablePlan {
		p, err := cudaplan.Compile(snap, cudaplan.WithDevice(dev), cudaplan.WithKernelRegistry(registry), cudaplan.WithGraphReplay(replay))
		if p != nil {
			cleanups = append(cleanups, p.Close)
		}
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	alloc := func() cuda.Slice[float32] {
		b, err := cuda.Alloc[float32](dev, pipeElements)
		if err != nil {
			t.Fatal(err)
		}
		cleanups = append(cleanups, b.Close)
		return b
	}
	fill := func(s cuda.Slice[float32], bits uint32) {
		v := make([]float32, s.Len())
		for i := range v {
			v[i] = math.Float32frombits(bits)
		}
		if err := s.CopyFromHost(v); err != nil {
			t.Fatal(err)
		}
	}
	read := func(s cuda.Slice[float32]) []float32 {
		v := make([]float32, s.Len())
		if err := s.CopyToHost(v); err != nil {
			t.Fatal(err)
		}
		return v
	}
	const maxMB = 4
	bufs := make([]pipeBuffers, maxMB)
	bindings := make([]*cudaplan.Bindings, maxMB)
	for b := range bufs {
		bufs[b].x, bufs[b].out = alloc(), alloc()
		if err := bufs[b].x.CopyFromHost(pipeInput(b)); err != nil {
			t.Fatal(err)
		}
		bindings[b] = cudaplan.NewBindings()
		for k := range bufs[b].stamps {
			bufs[b].stamps[k] = alloc()
			if err := cudaplan.SetInputSlice(bindings[b], fmt.Sprintf("s%d", k), bufs[b].stamps[k], dev); err != nil {
				t.Fatal(err)
			}
		}
		if err := cudaplan.SetInputSlice(bindings[b], "x", bufs[b].x, dev); err != nil {
			t.Fatal(err)
		}
		if err := cudaplan.SetOutputSlice(bindings[b], output, bufs[b].out, dev); err != nil {
			t.Fatal(err)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	wait := func(c *cudaplan.Completion, err error) {
		t.Helper()
		if c != nil {
			if werr := c.Wait(ctx); werr != nil && err == nil {
				err = werr
			}
		}
		if err != nil {
			t.Fatal(err)
		}
	}

	// The single-stream reference, on an ordinary stream of all SMs.
	single := compile(false)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	cleanups = append(cleanups, stream.Close)
	want := make([][]float32, maxMB)
	for b := range maxMB {
		fill(bufs[b].out, math.MaxUint32)
		wait(single.Execute(stream, bindings[b]))
		want[b] = read(bufs[b].out)
		oracle := pipeOracle(pipeInput(b))
		for i := range oracle {
			if math.Float32bits(want[b][i]) != math.Float32bits(oracle[i]) {
				t.Fatalf("single-stream microbatch %d element %d = %v, oracle %v", b, i, want[b][i], oracle[i])
			}
		}
	}

	for _, replay := range []bool{false, true} {
		p := single
		if replay {
			p = compile(true)
		}
		for _, cut := range pipeStageSteps {
			stages := len(cut)
			n := len(groupSMs)
			if n < stages {
				t.Fatalf("%d groups cannot make %d pools", n, stages)
			}
			sets := make([][]int, stages)
			allowed := make([][]uint32, stages)
			for s := range stages {
				for i := s * n / stages; i < (s+1)*n/stages; i++ {
					sets[s] = append(sets[s], i)
					for _, sm := range groupSMs[i] {
						allowed[s] = append(allowed[s], uint32(sm))
					}
				}
			}
			parts, err := cudagreen.OpenGroups(raw, g, sets)
			unbind()
			if err != nil {
				t.Fatal(err)
			}
			var stageList []cudaplan.Stage
			var streams []*cuda.Stream
			for s := range stages {
				gs, err := dev.NewGreenStream(parts.GreenCtx(s))
				if err != nil {
					t.Fatal(err)
				}
				streams = append(streams, gs)
				stageList = append(stageList, cudaplan.Stage{Steps: cut[s], Stream: gs})
			}
			stageOf := make([]int, pipeSteps)
			for s, k := 0, 0; s < stages; s++ {
				for range cut[s] {
					if k < pipeSteps {
						stageOf[k] = s
					}
					k++
				}
			}
			for _, mbs := range []int{1, 2, 4} {
				name := fmt.Sprintf("replay=%v/stages=%d/microbatches=%d", replay, stages, mbs)
				for b := range mbs {
					fill(bufs[b].out, math.MaxUint32)
					for _, s := range bufs[b].stamps {
						fill(s, math.MaxUint32)
					}
				}
				c, err := p.ExecutePipeline(stageList, bindings[:mbs])
				wait(c, err)
				for b := range mbs {
					got := read(bufs[b].out)
					for i := range got {
						if math.Float32bits(got[i]) != math.Float32bits(want[b][i]) {
							t.Fatalf("%s: microbatch %d element %d = %v, single-stream %v", name, b, i, got[i], want[b][i])
						}
					}
				}
				type window struct{ start, end uint64 }
				windows := make(map[[2]int]window) // (stage, microbatch)
				used := make([]map[uint32]bool, stages)
				for s := range used {
					used[s] = make(map[uint32]bool)
				}
				for b := range mbs {
					for k := range pipeSteps {
						s := stageOf[k]
						w, ok := windows[[2]int{s, b}]
						if !ok {
							w.start = math.MaxUint64
						}
						for _, st := range readStamps(t, bufs[b].stamps[k]) {
							if !slices.Contains(allowed[s], st.sm) {
								t.Fatalf("%s: step %d of microbatch %d (stage %d) ran on SM %d, outside its pool %v", name, k, b, s, st.sm, allowed[s])
							}
							used[s][st.sm] = true
							w.start, w.end = min(w.start, st.t0), max(w.end, st.t1)
						}
						windows[[2]int{s, b}] = w
					}
				}
				overlap := false
				for key, w := range windows {
					s, b := key[0], key[1]
					if prev, ok := windows[[2]int{s - 1, b}]; ok && w.start < prev.end {
						t.Errorf("%s: stage %d microbatch %d started before stage %d finished", name, s, b, s-1)
					}
					if prev, ok := windows[[2]int{s, b - 1}]; ok && w.start < prev.end {
						t.Errorf("%s: stage %d microbatch %d started before microbatch %d finished", name, s, b, b-1)
					}
					for other, o := range windows {
						if other[0] != s && w.start < o.end && o.start < w.end {
							overlap = true
						}
					}
				}
				counts := make([]int, stages)
				for s := range used {
					counts[s] = len(used[s])
				}
				t.Logf("%s: bit-exact; SMs used per stage %v of %v; stages overlapped: %v", name, counts, poolSizes(allowed), overlap)
				if stages > 1 && mbs > 1 && !overlap {
					t.Errorf("%s: no two stages ran at the same time", name)
				}
			}
			if !replay && stages == 2 {
				pipelineFailure(t, p, stageList, bindings[:2], bufs[:2], want, ctx)
			}
			for _, s := range streams {
				if err := s.Close(); err != nil {
					t.Fatal(err)
				}
			}
			err = parts.Close()
			unbind()
			if err != nil {
				t.Fatal(err)
			}
		}
	}
}

func poolSizes(allowed [][]uint32) []int {
	n := make([]int, len(allowed))
	for i, a := range allowed {
		n[i] = len(a)
	}
	return n
}

// pipelineFailure fails the submission of stage 1 of microbatch 1 and
// checks that ExecutePipeline and the completion report it, that
// microbatch 0 completed, and that microbatch 1's output was not written.
func pipelineFailure(t *testing.T, p *cudaplan.ExecutablePlan, stages []cudaplan.Stage, bindings []*cudaplan.Bindings, bufs []pipeBuffers, want [][]float32, ctx context.Context) {
	t.Helper()
	boom := errors.New("injected stage failure")
	cudaplan.SetPipelineFailure(p, func(s, b int) error {
		if s == 1 && b == 1 {
			return boom
		}
		return nil
	})
	defer cudaplan.SetPipelineFailure(p, nil)
	for _, b := range bufs {
		v := make([]float32, pipeElements)
		for i := range v {
			v[i] = math.Float32frombits(math.MaxUint32)
		}
		if err := b.out.CopyFromHost(v); err != nil {
			t.Fatal(err)
		}
	}
	c, err := p.ExecutePipeline(stages, bindings)
	if !errors.Is(err, boom) || c == nil {
		t.Fatalf("injected failure: completion=%v err=%v", c != nil, err)
	}
	if werr := c.Wait(ctx); !errors.Is(werr, boom) {
		t.Fatalf("completion did not report the failure: %v", werr)
	}
	for _, step := range c.ExecutedSteps() {
		if step.Microbatch == 1 && step.Index >= stages[0].Steps {
			t.Errorf("step %d of microbatch 1 submitted after its stage failed", step.Index)
		}
	}
	got := make([]float32, pipeElements)
	if err := bufs[0].out.CopyToHost(got); err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[0][i]) {
			t.Fatalf("microbatch 0 element %d = %v, want %v", i, got[i], want[0][i])
		}
	}
	if err := bufs[1].out.CopyToHost(got); err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if math.Float32bits(got[i]) != math.MaxUint32 {
			t.Fatalf("microbatch 1 element %d written after its stage failed: %v", i, got[i])
		}
	}
	t.Logf("injected failure at stage 1 microbatch 1: reported by ExecutePipeline and Wait; microbatch 0 complete; microbatch 1 output untouched; %d steps submitted", len(c.ExecutedSteps()))
}
