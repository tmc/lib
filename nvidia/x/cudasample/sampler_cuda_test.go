package cudasample_test

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudasample"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// TestSamplerCompiles runs SamplerKernelSource through NVRTC, so that a
// syntax or type error is reported without a device.
//
// It also counts the device-scope fences in the PTX. SampleRows needs two:
// one before a block counts itself arrived, so that its histogram and best
// atomics are visible to the last block, and one in the last block before
// it reads them. Without either the kernel still produces right answers
// almost always, so no output comparison or compute-sanitizer tool (racecheck
// sees shared memory only) can catch a dropped fence; this count can.
func TestSamplerCompiles(t *testing.T) {
	major, minor := cudatest.RequireNVRTC(t)
	mod, err := cudasample.CompileSampler(major, minor)
	if err != nil {
		t.Fatal(err)
	}
	if fences := deviceFences(mod.PTX()); len(fences) != 2 {
		t.Errorf("SampleRows PTX has %d device-scope fences %q, want 2", len(fences), fences)
	}
}

// gpuSampler runs SampleRows on rows of logits.
type gpuSampler struct {
	t      *testing.T
	dev    *cuda.Device
	stream *cuda.Stream
	fn     driver.Function
}

func newGPUSampler(t *testing.T) *gpuSampler { return newGPUSamplerDefines(t) }

// newGPUSamplerDefines is newGPUSampler with sampler.cu compiled with the
// given macros defined, such as the SAMPLE_TEST_NO_NOISE test hook.
func newGPUSamplerDefines(t *testing.T, defines ...string) *gpuSampler {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() })
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	var compiled *nvrtcx.CompiledModule
	if len(defines) == 0 {
		compiled, err = cudasample.CompileSampler(major, minor)
	} else {
		compiled, err = nvrtcx.Compile(cudasample.SamplerKernelSource,
			nvrtcx.WithName("cudasample_sampler_test.cu"),
			nvrtcx.WithPhysicalArch(major, minor),
			nvrtcx.WithDefines(defines...))
	}
	if err != nil {
		t.Fatal(err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.WithContext(mod.Close); err != nil {
			t.Error(err)
		}
	})
	fn, err := mod.Function("SampleRows")
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := stream.Close(); err != nil {
			t.Error(err)
		}
	})
	return &gpuSampler{t: t, dev: dev, stream: stream, fn: fn}
}

// buffers are the device inputs and outputs of one SampleRows problem.
type buffers struct {
	logits, xScale, wScale cudamem.Slice[float32]
	params                 cudamem.Slice[cudasample.SampleRowParams]
	scratch                cudamem.Slice[uint32]
	tokens                 cudamem.Slice[int32]
	rows, vocab            int
}

func (g *gpuSampler) alloc(rows, vocab int, fp8 bool) *buffers {
	b := &buffers{rows: rows, vocab: vocab}
	err := g.dev.WithContext(func() error {
		a := cudamem.NewArena(g.dev)
		g.t.Cleanup(func() { _ = g.dev.WithContext(a.Free) })
		b.logits = cudamem.AllocIn[float32](a, "logits", rows*vocab)
		if fp8 {
			b.xScale = cudamem.AllocIn[float32](a, "x-scale", rows)
			b.wScale = cudamem.AllocIn[float32](a, "w-scale", vocab)
		}
		b.params = cudamem.AllocIn[cudasample.SampleRowParams](a, "params", rows)
		b.scratch = cudamem.AllocIn[uint32](a, "scratch", rows*cudasample.SampleScratchWords)
		b.tokens = cudamem.AllocIn[int32](a, "tokens", rows)
		if err := a.Err(); err != nil {
			return err
		}
		if err := b.scratch.MemsetAsync(0, g.stream); err != nil {
			return err
		}
		return g.stream.Synchronize(g.t.Context())
	})
	if err != nil {
		g.t.Fatal(err)
	}
	return b
}

func (g *gpuSampler) launch(b *buffers) error {
	var xs, ws any = driver.DevicePtr(0), driver.DevicePtr(0)
	if b.xScale.Len() > 0 {
		xs, ws = b.xScale, b.wScale
	}
	for pass := range cudasample.SamplePasses {
		err := cudalaunch.Kernel(g.fn).On(g.stream).
			Grid(uint32(cudasample.SampleBlocks(b.vocab)), uint32(b.rows), 1).Block(cudasample.SampleThreads, 1, 1).
			Launch(b.logits, xs, ws, b.params, b.scratch, b.tokens, int32(b.vocab), int32(pass))
		if err != nil {
			return err
		}
	}
	return nil
}

// run uploads the inputs, launches SampleRows (or replays exec when it is
// not nil) and returns the tokens.
func (g *gpuSampler) run(b *buffers, logits, xScale, wScale []float32, params []cudasample.SampleRowParams, exec *cudagraph.Exec) []int32 {
	tokens := make([]int32, b.rows)
	for r := range tokens {
		tokens[r] = -7
	}
	err := g.dev.WithContext(func() error {
		if logits != nil {
			if err := b.logits.CopyFromHost(logits); err != nil {
				return err
			}
		}
		if xScale != nil {
			if err := b.xScale.CopyFromHost(xScale); err != nil {
				return err
			}
			if err := b.wScale.CopyFromHost(wScale); err != nil {
				return err
			}
		}
		if err := b.params.CopyFromHost(params); err != nil {
			return err
		}
		if err := b.tokens.CopyFromHost(tokens); err != nil {
			return err
		}
		var err error
		if exec != nil {
			err = exec.Launch(g.stream)
		} else {
			err = g.launch(b)
		}
		if err != nil {
			return err
		}
		if err := g.stream.Synchronize(g.t.Context()); err != nil {
			return err
		}
		if err := b.tokens.CopyToHost(tokens); err != nil {
			return err
		}
		scratch := make([]uint32, b.rows*cudasample.SampleScratchWords)
		if err := b.scratch.CopyToHost(scratch); err != nil {
			return err
		}
		for w, x := range scratch {
			if x != 0 {
				g.t.Fatalf("scratch word %d = %d after the last pass, want 0", w, x)
			}
		}
		return nil
	})
	if err != nil {
		g.t.Fatal(err)
	}
	return tokens
}

// referenceScore is the score SampleSeededCPU gives token i of row: the
// tempered logit plus its Gumbel noise.
func referenceScore(row []float32, p cudasample.SampleRowParams, i int) float64 {
	vmax := math.Inf(-1)
	for _, v := range row {
		if v > float32(math.Inf(-1)) {
			vmax = max(vmax, float64(v))
		}
	}
	u := float64(cudasample.PhiloxUniformFloat32(p.Seed, p.Step, i))
	return (float64(row[i])-vmax)/float64(p.Temperature) - math.Log(-math.Log(u))
}

// checkRows compares the tokens the kernel drew with SampleSeededCPU's.
// The kernel's expf and logf may differ from the host's in the last bit,
// so a mismatch is allowed where the two tokens' scores tie to 1e-5.
func checkRows(t *testing.T, logits, xScale, wScale []float32, params []cudasample.SampleRowParams, got []int32, vocab int) (mismatches int) {
	t.Helper()
	for r, p := range params {
		row := make([]float32, vocab)
		for i, l := range logits[r*vocab : (r+1)*vocab] {
			if xScale != nil {
				l *= xScale[r] * wScale[i]
			}
			row[i] = l
		}
		want := int32(-7)
		if p.Temperature > 0 {
			tok, _, err := cudasample.SampleSeededCPU(row, cudasample.SequenceSampleParams{SeqSeed: p.Seed, StepOffset: p.Step, Temperature: p.Temperature, TopK: int(p.TopK), TopP: p.TopP, MinP: p.MinP})
			if err == nil {
				want = tok
			}
		}
		if got[r] == want {
			continue
		}
		if want >= 0 && got[r] >= 0 && int(got[r]) < vocab {
			if d := math.Abs(referenceScore(row, p, int(got[r])) - referenceScore(row, p, int(want))); d < 1e-5 {
				t.Logf("row %d %+v: GPU %d, CPU %d, scores within %.2g", r, p, got[r], want, d)
				mismatches++
				continue
			}
		}
		t.Errorf("row %d %+v: GPU drew %d, SampleSeededCPU %d", r, p, got[r], want)
	}
	return mismatches
}

var gpuParamSets = []cudasample.SampleRowParams{
	{Temperature: 1},
	{Temperature: 0.7, TopK: 1},
	{Temperature: 0.7, TopK: 40},
	{Temperature: 1.3, TopP: 0.9},
	{Temperature: 1, TopP: 0.3},
	{Temperature: 0.6, MinP: 0.05},
	{Temperature: 0.8, TopK: 50, TopP: 0.95, MinP: 0.01},
	{Temperature: 2, TopK: 5000, TopP: 0.999},
	{Temperature: 0},
}

// TestSampleRowsCUDA compares SampleRows with SampleSeededCPU over vocab
// sizes that leave partial tiles, with ties, NaNs and infinities, with and
// without the FP8 logit scales. A greedy row must keep its token.
func TestSampleRowsCUDA(t *testing.T) {
	g := newGPUSampler(t)
	rng := rand.New(rand.NewPCG(3, 4))
	rows, total, near := len(gpuParamSets), 0, 0
	for _, vocab := range []int{5, 4097, 33000, 128256} {
		for _, ties := range []bool{false, true} {
			for _, fp8 := range []bool{false, true} {
				b := g.alloc(rows, vocab, fp8)
				for range 4 {
					logits := make([]float32, 0, rows*vocab)
					for range rows {
						logits = append(logits, randomRow(rng, vocab, ties)...)
					}
					var xScale, wScale []float32
					if fp8 {
						xScale = make([]float32, rows)
						for r := range xScale {
							xScale[r] = 0.01 + rng.Float32()
						}
						wScale = make([]float32, vocab)
						for i := range wScale {
							wScale[i] = 0.5 + rng.Float32()
						}
					}
					params := slices.Clone(gpuParamSets)
					for r := range params {
						params[r].Seed, params[r].Step = rng.Uint64(), uint64(rng.IntN(1000))
					}
					got := g.run(b, logits, xScale, wScale, params, nil)
					near += checkRows(t, logits, xScale, wScale, params, got, vocab)
					total += rows
				}
			}
		}
	}
	t.Logf("%d rows, %d near-tie mismatches", total, near)
	if near*1000 > total {
		t.Errorf("%d near-tie mismatches in %d rows, want at most 1 in 1000", near, total)
	}
}

// TestSampleRowsCUDABatchInvariant checks that a row's token depends on its
// own logits and parameters only: not on its position in the batch or on
// the rows beside it.
func TestSampleRowsCUDABatchInvariant(t *testing.T) {
	g := newGPUSampler(t)
	rng := rand.New(rand.NewPCG(5, 6))
	const vocab, rows = 32000, 8
	b := g.alloc(rows, vocab, false)
	row := randomRow(rng, vocab, false)
	p := cudasample.SampleRowParams{Seed: 99, Step: 4, Temperature: 0.9, TopK: 64, TopP: 0.9}
	var want int32 = -1
	for pos := range rows {
		logits := make([]float32, 0, rows*vocab)
		params := make([]cudasample.SampleRowParams, rows)
		for r := range rows {
			if r == pos {
				logits = append(logits, row...)
				params[r] = p
				continue
			}
			logits = append(logits, randomRow(rng, vocab, false)...)
			params[r] = cudasample.SampleRowParams{Seed: rng.Uint64(), Temperature: 1 + rng.Float32(), TopP: rng.Float32()}
		}
		got := g.run(b, logits, nil, nil, params, nil)[pos]
		if want < 0 {
			want = got
		}
		if got != want {
			t.Fatalf("row at position %d drew %d, at position 0 %d", pos, got, want)
		}
	}
}

// TestSampleRowsCUDAGraph captures the passes in a CUDA graph once and
// replays it with new parameters and logits; each replay must match
// SampleSeededCPU without a recapture.
func TestSampleRowsCUDAGraph(t *testing.T) {
	g := newGPUSampler(t)
	rng := rand.New(rand.NewPCG(7, 8))
	const vocab = 128256
	rows := len(gpuParamSets)
	b := g.alloc(rows, vocab, false)
	var exec *cudagraph.Exec
	if err := g.dev.WithContext(func() error {
		var lerr error
		graph, err := cudagraph.CaptureWithMode(g.stream, driver.StreamCaptureModeThreadLocal, func() { lerr = g.launch(b) })
		if err != nil || lerr != nil {
			return errors.Join(err, lerr)
		}
		defer graph.Destroy()
		exec, err = graph.Instantiate()
		return err
	}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = g.dev.WithContext(exec.Destroy) })
	for replay := range 5 {
		logits := make([]float32, 0, rows*vocab)
		for range rows {
			logits = append(logits, randomRow(rng, vocab, replay%2 == 1)...)
		}
		params := slices.Clone(gpuParamSets)
		rng.Shuffle(len(params), func(i, j int) { params[i], params[j] = params[j], params[i] })
		for r := range params {
			params[r].Seed, params[r].Step = rng.Uint64(), uint64(replay)
		}
		got := g.run(b, logits, nil, nil, params, exec)
		checkRows(t, logits, nil, nil, params, got, vocab)
	}
}

// TestSampleRowsCUDADistribution draws 8192 rows of one set of logits
// under different seeds and compares the frequencies with oracleProbs.
func TestSampleRowsCUDADistribution(t *testing.T) {
	g := newGPUSampler(t)
	logits := []float32{2.1, 0.3, 1.7, -0.4, 1.2, 0.9, -1.5, 2.4, 0.1, 1.5}
	const rows = 8192
	vocab := len(logits)
	b := g.alloc(rows, vocab, false)
	all := make([]float32, 0, rows*vocab)
	for range rows {
		all = append(all, logits...)
	}
	for _, p := range []cudasample.SampleRowParams{
		{Temperature: 0.8},
		{Temperature: 1, TopK: 6},
		{Temperature: 0.9, TopP: 0.8},
		{Temperature: 0.7, TopK: 7, TopP: 0.95, MinP: 0.02},
	} {
		params := make([]cudasample.SampleRowParams, rows)
		for r := range params {
			params[r] = p
			params[r].Seed, params[r].Step = uint64(r), 3
		}
		got := g.run(b, all, nil, nil, params, nil)
		want := oracleProbs(logits, float64(p.Temperature), int(p.TopK), float64(p.TopP), float64(p.MinP))
		x2, df := chiSquare(t, rows, want, func(i int) int32 { return got[i] })
		if crit := chiSquareCritical(df, 3.719); x2 > crit {
			t.Errorf("%+v: chi-square %.1f > %.1f (df %d)", p, x2, crit, df)
		}
	}
}

// TestSampleRowsCUDATieBreak checks that an exact score tie goes to the
// lowest token index, as SampleSeededCPU breaks it. With per-token noise
// exact ties essentially never happen, so the SAMPLE_TEST_NO_NOISE hook
// removes the noise: three equal top logits, one in each of three blocks,
// then tie exactly and the index alone decides. The noisy kernel, drawing
// the same rows, must spread over all three, or the rows cannot tell.
func TestSampleRowsCUDATieBreak(t *testing.T) {
	const rows = 64
	vocab := 3 * cudasample.SampleTile
	tied := []int32{5, int32(cudasample.SampleTile + 7), int32(2*cudasample.SampleTile + 9)}
	logits := make([]float32, rows*vocab)
	params := make([]cudasample.SampleRowParams, rows)
	for r := range rows {
		row := logits[r*vocab : (r+1)*vocab]
		for i := range row {
			// Far below the tie, so the tied tokens hold all but about
			// 1e-12 of the mass and every noisy draw is one of them.
			row[i] = -float32(i%97)/10 - 30
		}
		for _, i := range tied {
			row[i] = 3
		}
		params[r] = cudasample.SampleRowParams{Seed: uint64(r) + 1, Temperature: 1}
		if r%2 == 1 {
			params[r].TopK = 2 // the tie group is kept whole
		}
	}

	g := newGPUSamplerDefines(t, "SAMPLE_TEST_NO_NOISE")
	for r, tok := range g.run(g.alloc(rows, vocab, false), logits, nil, nil, params, nil) {
		if tok != tied[0] {
			t.Errorf("row %d %+v: tie went to %d, want the lowest index %d", r, params[r], tok, tied[0])
		}
	}

	g = newGPUSampler(t)
	seen := map[int32]int{}
	for r, tok := range g.run(g.alloc(rows, vocab, false), logits, nil, nil, params, nil) {
		if !slices.Contains(tied, tok) {
			t.Fatalf("row %d: noisy kernel drew %d, outside the tied tokens %v", r, tok, tied)
		}
		seen[tok]++
	}
	if len(seen) != len(tied) {
		t.Errorf("noisy kernel drew %v over %d rows; want every tied token, or the rows cannot tell the tie-break apart", seen, rows)
	}
}
