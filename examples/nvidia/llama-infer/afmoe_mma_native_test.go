package main

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// The tests in this file compare the tensor-core prefill kernels with the
// CUDA-core prompt-batched kernels they replace. Both round each output to
// BF16 from an FP32 sum, but sum in different orders, so an output whose
// exact value lies near a BF16 rounding boundary can round the other way:
// one BF16 ulp for a linear output, allowed with an absolute floor of 2^-16
// times the output's RMS for sums that cancel to near zero, where the FP32
// sums' own differences are no longer small against the result's ulp.
//
// A SwiGLU activation rounds gate g and up u, then s = SiLU(g), then s*u.
// One ulp of g moves s by ulp(g)*|SiLU'(g)|, which is many ulps of s for
// negative g, and g or u summing to near zero can differ by many of their
// own ulps. afmoeNativeSwiGLUClose recomputes g and u on the host for each
// activation that differs and allows the first-order effect of perturbing
// each of g and u by one ulp plus the standard bound on two FP32 sums of K
// terms (K*2^-24 times the sum of the terms' magnitudes, each), s by one
// ulp, and the result by one ulp. At Trinity-Mini shapes the tests print
// kernel times from CUDA events.

func afmoeNativeMMA(t *testing.T, dev *cuda.Device) *afmoeMMAModule {
	t.Helper()
	m, err := compileAFMoEMMAModule(dev)
	if m != nil {
		t.Cleanup(func() {
			if err := m.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// afmoeBF16Ulp returns the BF16 unit in the last place of v.
func afmoeBF16Ulp(v float32) float64 {
	if v == 0 {
		return 0
	}
	_, exp := math.Frexp(math.Abs(float64(v)))
	return math.Ldexp(1, exp-8)
}

// afmoeNativeClose requires each got[i] within ulps BF16 ulps of want[i]
// (the larger of the two values' ulps) or within the absolute floor, and
// logs the largest difference in ulps and how many values differ.
func afmoeNativeClose(t *testing.T, name string, got, want []float32, ulps float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	var sum float64
	for _, w := range want {
		sum += float64(w) * float64(w)
	}
	floor := math.Ldexp(math.Sqrt(sum/float64(len(want))), -16)
	worst, at, differ := 0.0, -1, 0
	for i := range got {
		g, w := got[i], want[i]
		if math.IsNaN(float64(g)) || math.IsInf(float64(g), 0) {
			t.Fatalf("%s[%d] = %v, want %v", name, i, g, w)
		}
		if g == w {
			continue
		}
		differ++
		d := math.Abs(float64(g) - float64(w))
		u := max(afmoeBF16Ulp(g), afmoeBF16Ulp(w))
		if d <= floor {
			continue
		}
		if r := d / u; r > worst {
			worst, at = r, i
		}
	}
	t.Logf("%s: %d of %d values differ, max %.2f BF16 ulps", name, differ, len(got), worst)
	if worst > ulps {
		t.Fatalf("%s[%d] = %v, want %v: %.2f BF16 ulps apart, allowed %v", name, at, got[at], want[at], worst, ulps)
	}
}

// afmoeNativeDot is the float64 dot product of x and w, and the error bound
// of any two FP32 sums of its terms: 2*K*2^-24 times their magnitudes' sum.
type afmoeNativeDot struct{ sum, err float64 }

func afmoeNativeDotOf(x, w []float32) afmoeNativeDot {
	var sum, abs float64
	for i := range x {
		p := float64(x[i]) * float64(w[i])
		sum += p
		abs += math.Abs(p)
	}
	return afmoeNativeDot{sum, math.Ldexp(float64(len(x))*abs, -23)}
}

// afmoeNativeSwiGLUClose requires each activation got[i] to equal want[i]
// or lie within the first-order effect, on afmoe_moe_swiglu, of one BF16 ulp
// of its gate, up and SiLU values and the gate and up sums' error bounds,
// plus one ulp of the result. gateUp returns activation i's gate and up dot
// products.
func afmoeNativeSwiGLUClose(t *testing.T, name string, got, want []float32, gateUp func(i int) (afmoeNativeDot, afmoeNativeDot)) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	worst, ulps, at, differ := 0.0, 0.0, -1, 0
	for i := range got {
		if got[i] == want[i] {
			continue
		}
		differ++
		gd, ud := gateUp(i)
		g, u := float64(afmoeBF16(float32(gd.sum))), float64(afmoeBF16(float32(ud.sum)))
		dg, du := afmoeBF16Ulp(float32(g))+gd.err, afmoeBF16Ulp(float32(u))+ud.err
		sig := 1 / (1 + math.Exp(-g))
		s := g * sig
		ds := sig * (1 + g*(1-sig))
		allowed := (math.Abs(u)+du)*(dg*(math.Abs(ds)+dg)+afmoeBF16Ulp(float32(s))) +
			math.Abs(s)*du + max(afmoeBF16Ulp(got[i]), afmoeBF16Ulp(want[i]))
		d := math.Abs(float64(got[i]) - float64(want[i]))
		ulps = max(ulps, d/max(afmoeBF16Ulp(got[i]), afmoeBF16Ulp(want[i])))
		if r := d / allowed; r > worst {
			worst, at = r, i
		}
	}
	t.Logf("%s: %d of %d values differ, max %.2f BF16 ulps, %.2f of the SwiGLU bound", name, differ, len(got), ulps, worst)
	if worst > 1 {
		t.Fatalf("%s[%d] = %v, want %v: %.2f times the SwiGLU bound", name, at, got[at], want[at], worst)
	}
}

// afmoeNativeTime returns the mean GPU time of iters calls of launch, from
// CUDA events on the null stream around all of them, after one warmup call.
func afmoeNativeTime(t *testing.T, dev *cuda.Device, iters int, launch func()) float64 {
	t.Helper()
	launch()
	var start, stop driver.Event
	t.Cleanup(func() {
		if err := dev.WithContext(func() error { return errors.Join(start.Close(), stop.Close()) }); err != nil {
			t.Error(err)
		}
	})
	err := dev.WithContext(func() error {
		var err error
		if start, err = driver.NewEvent(0); err != nil {
			return err
		}
		if stop, err = driver.NewEvent(0); err != nil {
			return err
		}
		return start.Record(0)
	})
	if err != nil {
		t.Fatal(err)
	}
	for range iters {
		launch()
	}
	var ms float32
	err = dev.WithContext(func() error {
		if err := stop.Record(0); err != nil {
			return err
		}
		if err := stop.Synchronize(); err != nil {
			return err
		}
		ms, err = start.ElapsedTime(stop)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return float64(ms) / float64(iters)
}

// afmoeNativeMMAEmit fails the test on a launch error.
func afmoeNativeMMAEmit(t *testing.T, dev *cuda.Device) func(l *cudalaunch.Launcher, args ...any) {
	emit := afmoeNativeEmit(dev)
	return func(l *cudalaunch.Launcher, args ...any) {
		t.Helper()
		if err := emit(l, args...); err != nil {
			t.Fatal(err)
		}
	}
}

func TestAFMoENativeMMALinear(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	core := afmoeNativeCore(t, dev)
	m := afmoeNativeMMA(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(11, 11))
	for _, tt := range []struct {
		name               string
		rows, cols, tokens int
	}{
		{"", 37, 296, 1}, {"", 37, 296, 17}, {"", 130, 104, 65}, {"", 3, 8, 2}, {"", 200, 2056, 128},
		{"q_gate", 4096, 2048, 128}, {"k_v", 512, 2048, 128}, {"o", 2048, 4096, 128}, {"", 2048, 4096, 17},
	} {
		t.Run(fmt.Sprintf("%s%dx%d_tokens%d", tt.name, tt.rows, tt.cols, tt.tokens), func(t *testing.T) {
			w := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, tt.rows*tt.cols, 0.05))
			in := afmoeNativeUpload(t, dev, afmoeNativeRandom(r, tt.tokens*tt.cols, 1))
			got := afmoeNativeUpload(t, dev, make([]float32, tt.tokens*tt.rows))
			want := afmoeNativeUpload(t, dev, make([]float32, tt.tokens*tt.rows))
			tc := func() {
				if err := m.emitLinearTokens(w, in, got, tt.rows, tt.cols, tt.tokens, true, emit); err != nil {
					t.Fatal(err)
				}
			}
			exact := func() {
				if err := core.emitLinearTokens(w, in, want, tt.rows, tt.cols, tt.tokens, true, emit); err != nil {
					t.Fatal(err)
				}
			}
			tc()
			exact()
			afmoeNativeSync(t, dev)
			afmoeNativeClose(t, "linear", afmoeNativeDownload(t, got), afmoeNativeDownload(t, want), 1)
			if tt.name != "" {
				t.Logf("%s M=%d: tensor core %.3f ms, cuda core %.3f ms", tt.name, tt.tokens,
					afmoeNativeTime(t, dev, 20, tc), afmoeNativeTime(t, dev, 5, exact))
			}
		})
	}
}

// TestAFMoENativeMMALinear4 requires the four-matrix launch to give the
// bits of four tensor-core linear launches: each output is summed in the
// same order by the same tile code. At Trinity-Mini's attention
// projections it prints both times.
func TestAFMoENativeMMALinear4(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeMMA(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(19, 19))
	for _, tt := range []struct {
		rows         [4]int
		cols, tokens int
	}{
		{[4]int{37, 8, 130, 1}, 296, 17}, {[4]int{4096, 512, 512, 4096}, 2048, 1}, {[4]int{4096, 512, 512, 4096}, 2048, 17},
		{[4]int{4096, 512, 512, 4096}, 2048, 128},
	} {
		t.Run(fmt.Sprintf("rows%v_cols%d_tokens%d", tt.rows, tt.cols, tt.tokens), func(t *testing.T) {
			in := afmoeNativeUpload(t, dev, afmoeNativeRandom(r, tt.tokens*tt.cols, 1))
			var w [4]deviceWeight
			var got, want [4]cudamem.Slice[float32]
			for i, rows := range tt.rows {
				w[i] = afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, rows*tt.cols, 0.05))
				got[i] = afmoeNativeUpload(t, dev, make([]float32, tt.tokens*rows))
				want[i] = afmoeNativeUpload(t, dev, make([]float32, tt.tokens*rows))
			}
			fused := func() {
				if err := m.emitLinear4Tokens(w, in, got, tt.rows, tt.cols, tt.tokens, emit); err != nil {
					t.Fatal(err)
				}
			}
			separate := func() {
				for i, rows := range tt.rows {
					if err := m.emitLinearTokens(w[i], in, want[i], rows, tt.cols, tt.tokens, true, emit); err != nil {
						t.Fatal(err)
					}
				}
			}
			fused()
			separate()
			afmoeNativeSync(t, dev)
			for i := range got {
				afmoeNativeSameBits(t, fmt.Sprintf("output %d", i), afmoeNativeDownload(t, got[i]), afmoeNativeDownload(t, want[i]))
			}
			if tt.rows[0] == 4096 {
				t.Logf("q/k/v/gate M=%d: one launch %.3f ms, four launches %.3f ms", tt.tokens,
					afmoeNativeTime(t, dev, 20, fused), afmoeNativeTime(t, dev, 20, separate))
			}
		})
	}
}

func TestAFMoENativeMMADenseMLP(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	core := afmoeNativeCore(t, dev)
	moe := afmoeNativeMoEKernels(t, dev)
	m := afmoeNativeMMA(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(12, 12))
	for _, tt := range []struct {
		name                  string
		hidden, inter, tokens int
	}{
		{"", 64, 96, 1}, {"", 64, 96, 17}, {"", 104, 40, 65}, {"", 2048, 1000, 33},
		{"dense", 2048, 6144, 128}, {"shared", 2048, 1024, 128},
	} {
		t.Run(fmt.Sprintf("%sh%d_i%d_tokens%d", tt.name, tt.hidden, tt.inter, tt.tokens), func(t *testing.T) {
			h, inter := tt.hidden, tt.inter
			gv, uv, xv := afmoeNativeRandom(r, h*inter, 0.05), afmoeNativeRandom(r, h*inter, 0.05), afmoeNativeRandom(r, tt.tokens*h, 1)
			gate, up := afmoeNativeMatrix(t, dev, gv), afmoeNativeMatrix(t, dev, uv)
			down := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.05))
			in := afmoeNativeUpload(t, dev, xv)
			alloc := func(n int) cudamem.Slice[float32] { return afmoeNativeUpload(t, dev, make([]float32, n)) }
			act, out, wantAct, wantOut, downOut := alloc(tt.tokens*inter), alloc(tt.tokens*h), alloc(tt.tokens*inter), alloc(tt.tokens*h), alloc(tt.tokens*h)
			tc := func() {
				if err := moe.emitDenseMLPTokens(gate, up, down, in, act, out, h, inter, tt.tokens, m, emit); err != nil {
					t.Fatal(err)
				}
			}
			exact := func() {
				if err := moe.emitDenseMLPTokens(gate, up, down, in, wantAct, wantOut, h, inter, tt.tokens, nil, emit); err != nil {
					t.Fatal(err)
				}
			}
			tc()
			exact()
			// The down projection of the tensor-core activation, on CUDA cores.
			if err := core.emitLinearTokens(down, act, downOut, h, inter, tt.tokens, true, emit); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSwiGLUClose(t, "activation", afmoeNativeDownload(t, act), afmoeNativeDownload(t, wantAct), func(i int) (afmoeNativeDot, afmoeNativeDot) {
				x, row := xv[i/inter*h:][:h], i%inter*h
				return afmoeNativeDotOf(x, gv[row:row+h]), afmoeNativeDotOf(x, uv[row:row+h])
			})
			afmoeNativeClose(t, "output", afmoeNativeDownload(t, out), afmoeNativeDownload(t, downOut), 1)
			if tt.name != "" {
				t.Logf("%s MLP M=%d: tensor core %.3f ms, cuda core %.3f ms", tt.name, tt.tokens,
					afmoeNativeTime(t, dev, 10, tc), afmoeNativeTime(t, dev, 3, exact))
			}
		})
	}
}

// afmoeNativeSkewedRoutes returns tokens*topK expert IDs, topK distinct per
// token, drawn with weights decay^i for the experts in a random order, the
// first of them weighted hot instead when hot is positive. With decay 0.95
// and hot 5 the counts are as skewed as Trinity-Mini's 128-token prompt
// routing: about a quarter of the experts get no routes, the median expert
// a few, and one about 100.
func afmoeNativeSkewedRoutes(r *rand.Rand, tokens, topK int, decay, hot float64) []int32 {
	perm := r.Perm(128)
	weight := make([]float64, 128)
	for i := range weight {
		weight[perm[i]] = math.Pow(decay, float64(i))
	}
	if hot > 0 {
		weight[perm[0]] = hot
	}
	ids := make([]int32, 0, tokens*topK)
	for range tokens {
		w := slices.Clone(weight)
		for range topK {
			var total float64
			for _, v := range w {
				total += v
			}
			x, e := r.Float64()*total, 0
			for ; e < 127 && x >= w[e]; e++ {
				x -= w[e]
			}
			for w[e] == 0 {
				e = (e + 1) % 128
			}
			ids = append(ids, int32(e))
			w[e] = 0
		}
	}
	return ids
}

// TestAFMoENativeMMARouted compares the routed tensor-core expert kernels
// with the CUDA-core ones on the same buckets, at Trinity-Mini's shape with
// skewed routing and at small and odd shapes. The down kernels both read the
// CUDA-core activation, so each comparison covers one kernel.
func TestAFMoENativeMMARouted(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	moe := afmoeNativeMoEKernels(t, dev)
	m := afmoeNativeMMA(t, dev)
	for _, tt := range []struct {
		name          string
		hidden, inter int
		tokens        int
		decay, hot    float64
	}{
		{"", 64, 48, 1, 0.9, 0}, {"", 64, 48, 17, 0.9, 0}, {"", 104, 264, 40, 0.5, 0}, {"", 104, 264, 128, 0.9, 50},
		{"mini", 2048, 1024, 128, 0.95, 5}, {"mini_uniform", 2048, 1024, 128, 1, 0}, {"", 2048, 1024, 17, 0.9, 0},
	} {
		t.Run(fmt.Sprintf("%sh%d_i%d_tokens%d", tt.name, tt.hidden, tt.inter, tt.tokens), func(t *testing.T) {
			afmoeNativeMMARouted(t, dev, moe, m, tt.name, tt.hidden, tt.inter, tt.tokens, tt.decay, tt.hot)
		})
	}
}

func afmoeNativeMMARouted(t *testing.T, dev *cuda.Device, moe *afmoeMoEKernels, m *afmoeMMAModule, name string, h, inter, tokens int, decay, hot float64) {
	const topK = 8
	r := rand.New(rand.NewPCG(13, uint64(h*tokens)))
	// Experts take windows of one random pool, so building 384 Mini-sized
	// matrices is cheap; each still has its own device memory.
	pool := afmoeNativeRandom(r, 1<<22+h*inter, 0.05)
	var host [2][128][]float32
	matrix := func() ([]float32, deviceWeight) {
		o := r.IntN(1 << 22)
		return pool[o : o+h*inter], afmoeNativeMatrix(t, dev, pool[o:o+h*inter])
	}
	gate, up, down := make([]deviceWeight, 128), make([]deviceWeight, 128), make([]deviceWeight, 128)
	for e := range 128 {
		host[0][e], gate[e] = matrix()
		host[1][e], up[e] = matrix()
		_, down[e] = matrix()
	}
	tables, err := newAFMoEExpertTables(dev, gate, up, down, h, inter)
	if tables != nil {
		t.Cleanup(func() {
			if err := tables.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	if err != nil {
		t.Fatal(err)
	}
	routes := tokens * topK
	idValues := afmoeNativeSkewedRoutes(r, tokens, topK, decay, hot)
	counts := make([]int, 128)
	for _, id := range idValues {
		counts[id]++
	}
	slices.Sort(counts)
	zero := 0
	for _, c := range counts {
		if c == 0 {
			zero++
		}
	}
	t.Logf("routes per expert: %d experts without routes, max %d, median %d", zero, counts[127], counts[64])

	alloc := func(n int) cudamem.Slice[float32] { return afmoeNativeUpload(t, dev, make([]float32, n)) }
	allocInt := func(n int) cudamem.Slice[int32] { return afmoeNativeUpload(t, dev, make([]int32, n)) }
	xv := afmoeNativeRandom(r, tokens*h, 1)
	b := &afmoeMoETokenBuffers{
		Input: afmoeNativeUpload(t, dev, xv),
		IDs:   afmoeNativeUpload(t, dev, idValues), Pairs: allocInt(routes), Offsets: allocInt(129), Fault: allocInt(1),
		RoutedAct: alloc(routes * inter), RoutedOut: alloc(routes * h),
	}
	want := &afmoeMoETokenBuffers{
		Input: b.Input, IDs: b.IDs, Pairs: b.Pairs, Offsets: b.Offsets, Fault: b.Fault,
		RoutedAct: alloc(routes * inter), RoutedOut: alloc(routes * h),
	}
	emit := afmoeNativeMMAEmit(t, dev)
	emit(cudalaunch.Kernel(moe.bucketFn).Grid(1, 1, 1).Block(128, 1, 1), b.IDs, int32(routes), b.Offsets, b.Pairs, b.Fault, int32(128))
	exactGateUp := func() {
		emit(cudalaunch.Kernel(moe.selectedGateTokensFn).Grid(afmoeTiles(inter, afmoeTileRows/2), 128, 1).Block(128, 1, 1),
			b.Input, tables.gate, tables.up, b.Offsets, b.Pairs, want.RoutedAct, int32(h), int32(inter), int32(topK), int32(128))
	}
	exactDown := func() {
		emit(cudalaunch.Kernel(moe.selectedDownTokensFn).Grid(afmoeTiles(h, afmoeTileRows), 128, 1).Block(128, 1, 1),
			want.RoutedAct, tables.down, b.Offsets, b.Pairs, want.RoutedOut, int32(inter), int32(h), int32(128))
	}
	tcLaunches := m.routedLaunches(tables, b, h, inter, topK, tokens)
	tcGateUp := func() { emit(tcLaunches[0].l, tcLaunches[0].args...) }
	// The tensor-core down kernel reads the CUDA-core activation.
	downArgs := tcLaunches[1].args
	downArgs[0] = want.RoutedAct
	tcDown := func() { emit(tcLaunches[1].l, downArgs...) }
	exactGateUp()
	exactDown()
	tcGateUp()
	tcDown()
	afmoeNativeSync(t, dev)
	if err := afmoeCheckFaults(b.Fault, 0); err != nil {
		t.Fatal(err)
	}
	afmoeNativeSwiGLUClose(t, "routed activation", afmoeNativeDownload(t, b.RoutedAct), afmoeNativeDownload(t, want.RoutedAct), func(i int) (afmoeNativeDot, afmoeNativeDot) {
		route, row := i/inter, i%inter*h
		x, e := xv[route/topK*h:][:h], idValues[route]
		return afmoeNativeDotOf(x, host[0][e][row:row+h]), afmoeNativeDotOf(x, host[1][e][row:row+h])
	})
	afmoeNativeClose(t, "routed output", afmoeNativeDownload(t, b.RoutedOut), afmoeNativeDownload(t, want.RoutedOut), 1)
	if name != "" {
		var bytes float64
		for _, c := range counts {
			if c > 0 {
				bytes += 3 * float64(h*inter*2)
			}
		}
		gu, dn := afmoeNativeTime(t, dev, 20, tcGateUp), afmoeNativeTime(t, dev, 20, tcDown)
		egu, edn := afmoeNativeTime(t, dev, 3, exactGateUp), afmoeNativeTime(t, dev, 3, exactDown)
		t.Logf("%s routed M=%d: tensor core gate/up %.3f ms + down %.3f ms = %.3f ms (%.1f GB/s of %.0f MB expert weights); cuda core gate/up %.3f ms + down %.3f ms = %.3f ms",
			name, tokens, gu, dn, gu+dn, bytes/(gu+dn)/1e6, bytes/1e6, egu, edn, egu+edn)
	}
}

// TestAFMoENativeMMAMoETokens compares emitMoETokens on tensor cores with
// the CUDA-core one. Routing is computed by the same kernels from the same
// input, so routes are identical and only the expert projections differ.
func TestAFMoENativeMMAMoETokens(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	moe := afmoeNativeMoEKernels(t, dev)
	m := afmoeNativeMMA(t, dev)
	const h, inter, topK = 256, 136, 8
	r := rand.New(rand.NewPCG(14, 14))
	// host[0] and host[1] are the gate and up matrices: experts 0-127, then
	// the shared expert.
	var host [2][129][]float32
	gate, up, down := make([]deviceWeight, 128), make([]deviceWeight, 128), make([]deviceWeight, 128)
	for e := range 129 {
		host[0][e], host[1][e] = afmoeNativeRandom(r, h*inter, 0.1), afmoeNativeRandom(r, h*inter, 0.1)
	}
	for e := range 128 {
		gate[e], up[e] = afmoeNativeMatrix(t, dev, host[0][e]), afmoeNativeMatrix(t, dev, host[1][e])
		down[e] = afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.1))
	}
	tables, err := newAFMoEExpertTables(dev, gate, up, down, h, inter)
	if tables != nil {
		t.Cleanup(func() {
			if err := tables.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	if err != nil {
		t.Fatal(err)
	}
	sharedGate, sharedUp := afmoeNativeMatrix(t, dev, host[0][128]), afmoeNativeMatrix(t, dev, host[1][128])
	sharedDown := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.1))
	router := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, 128*h, 0.2))
	biasValues := afmoeNativeRandom(r, 128, 0.01)
	biasValues[5] = 10 // expert 5 is selected by every token
	bias := afmoeNativeUpload(t, dev, biasValues)
	emit := afmoeNativeEmit(dev)
	for _, tokens := range []int{1, 17, 128} {
		t.Run(fmt.Sprintf("tokens%d", tokens), func(t *testing.T) {
			routes := tokens * topK
			xv := afmoeNativeRandom(r, tokens*h, 1)
			x := afmoeNativeUpload(t, dev, xv)
			alloc := func(n int) cudamem.Slice[float32] { return afmoeNativeUpload(t, dev, make([]float32, n)) }
			allocInt := func(n int) cudamem.Slice[int32] { return afmoeNativeUpload(t, dev, make([]int32, n)) }
			buffers := func() *afmoeMoETokenBuffers {
				return &afmoeMoETokenBuffers{
					Input: x, Logits: alloc(tokens * 128), Weights: alloc(routes),
					SharedAct: alloc(tokens * inter), SharedOut: alloc(tokens * h),
					RoutedAct: alloc(routes * inter), RoutedOut: alloc(routes * h), Output: alloc(tokens * h),
					IDs: allocInt(routes), Pairs: allocInt(routes), Offsets: allocInt(129), Fault: allocInt(1),
				}
			}
			got, want := buffers(), buffers()
			if err := moe.emitMoETokens(tables, router, bias, sharedGate, sharedUp, sharedDown, got, tokens, topK, true, 1e-20, 2.826, true, m, emit); err != nil {
				t.Fatal(err)
			}
			if err := moe.emitMoETokens(tables, router, bias, sharedGate, sharedUp, sharedDown, want, tokens, topK, true, 1e-20, 2.826, true, nil, emit); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)
			for _, f := range []cudamem.Slice[int32]{got.Fault, want.Fault} {
				if err := afmoeCheckFaults(f, 0); err != nil {
					t.Fatal(err)
				}
			}
			afmoeNativeSameBits(t, "IDs", afmoeNativeDownload(t, got.IDs), afmoeNativeDownload(t, want.IDs))
			ids := afmoeNativeDownload(t, want.IDs)
			gateUp := func(token, e, row int) (afmoeNativeDot, afmoeNativeDot) {
				x := xv[token*h:][:h]
				return afmoeNativeDotOf(x, host[0][e][row*h:][:h]), afmoeNativeDotOf(x, host[1][e][row*h:][:h])
			}
			afmoeNativeSwiGLUClose(t, "shared activation", afmoeNativeDownload(t, got.SharedAct), afmoeNativeDownload(t, want.SharedAct), func(i int) (afmoeNativeDot, afmoeNativeDot) {
				return gateUp(i/inter, 128, i%inter)
			})
			afmoeNativeSwiGLUClose(t, "routed activation", afmoeNativeDownload(t, got.RoutedAct), afmoeNativeDownload(t, want.RoutedAct), func(i int) (afmoeNativeDot, afmoeNativeDot) {
				return gateUp(i/inter/topK, int(ids[i/inter]), i%inter)
			})
			// The outputs compound activation differences through the down
			// projection; check them against their RMS instead of per ulp.
			for _, item := range []struct {
				name      string
				got, want cudamem.Slice[float32]
			}{{"shared output", got.SharedOut, want.SharedOut}, {"routed output", got.RoutedOut, want.RoutedOut}, {"output", got.Output, want.Output}} {
				afmoeNativeRMSClose(t, item.name, afmoeNativeDownload(t, item.got), afmoeNativeDownload(t, item.want), 1.0/64)
			}
		})
	}
}

// afmoeNativeRMSClose requires the RMS of got-want to be at most rel times
// the RMS of want, and logs both and the largest difference.
func afmoeNativeRMSClose(t *testing.T, name string, got, want []float32, rel float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	var diff, ref, worst float64
	for i := range got {
		d := float64(got[i]) - float64(want[i])
		if math.IsNaN(d) || math.IsInf(d, 0) {
			t.Fatalf("%s[%d] = %v, want %v", name, i, got[i], want[i])
		}
		diff += d * d
		ref += float64(want[i]) * float64(want[i])
		worst = max(worst, math.Abs(d))
	}
	diff, ref = math.Sqrt(diff/float64(len(got))), math.Sqrt(ref/float64(len(got)))
	t.Logf("%s: difference RMS %.3g (%.3g of value RMS %.3g), max %.3g", name, diff, diff/ref, ref, worst)
	if diff > rel*ref {
		t.Fatalf("%s: difference RMS %.3g exceeds %v of value RMS %.3g", name, diff, rel, ref)
	}
}
