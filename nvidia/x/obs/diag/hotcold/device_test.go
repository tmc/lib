package hotcold_test

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/hotcold"
)

var (
	pairs   = flag.Int("hotcold.pairs", 64, "ABBA blocks per comparison, and as many A/A blocks")
	warmup  = flag.Int("hotcold.warmup", 8, "launches discarded per module before timing")
	chainN  = flag.Int("hotcold.chain", 64, "launches per chain kernel")
	outPath = flag.String("hotcold.out", "", "file to write the run's JSON result to")
)

// A module is one loaded image's kernel and what its output must be.
type module struct {
	name string
	mod  *cuda.Module
	fn   driver.Function
	want uint32 // out[0] bits every launch must produce; 0 checks nothing
	tol  float32
	ref  float32 // when tol > 0, out[0] must lie within tol of ref instead
}

type rig struct {
	t      *testing.T
	dev    *cuda.Device
	stream *cuda.Stream
	in     cuda.Slice[uint32]
	out    cuda.Slice[uint32]
	tim    cuda.Slice[uint64]
	misses []string
}

func newRig(t *testing.T) *rig {
	dev := cudatest.Require(t)
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(stream.Close) })
	r := &rig{t: t, dev: dev, stream: stream}
	if r.in, err = cuda.Alloc[uint32](dev, 4); err != nil {
		t.Fatal(err)
	}
	if r.out, err = cuda.Alloc[uint32](dev, 1); err != nil {
		t.Fatal(err)
	}
	if r.tim, err = cuda.Alloc[uint64](dev, 1); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(r.in.Close); dev.WithContext(r.out.Close); dev.WithContext(r.tim.Close) })
	return r
}

func (r *rig) load(name string, image []byte, kernel string) *module {
	r.t.Helper()
	m, err := cuda.LoadModule(r.dev, image)
	if err != nil {
		r.t.Fatalf("load %s: %v", name, err)
	}
	return r.function(name, m, kernel)
}

// loadPatched is load for a patched (cold) image. The CUDA
// forward-compatibility stack (libcuda 620 over kernel module 580 on the
// GB10) fails cuModuleLoadData on these images with CUDA_ERROR_UNKNOWN,
// while it loads the unpatched hot image of the same cubin; only that
// failure, on that stack, skips the test. See
// [cudatest.DriverStack.CompatLoadFailure].
func (r *rig) loadPatched(name string, image []byte, kernel string) *module {
	r.t.Helper()
	m, err := cuda.LoadModule(r.dev, image)
	if err != nil {
		cudatest.SkipOnCompatLoadFailure(r.t, err, "patched image "+name)
		r.t.Fatalf("load %s: %v", name, err)
	}
	return r.function(name, m, kernel)
}

func (r *rig) function(name string, m *cuda.Module, kernel string) *module {
	r.t.Helper()
	r.t.Cleanup(func() { m.Close() })
	k, err := m.Function(kernel)
	if err != nil {
		r.t.Fatalf("%s: %v", name, err)
	}
	return &module{name: name, mod: m, fn: k.Raw()}
}

// run launches m once and returns its cycles. An output that is not the
// module's is recorded, and the sample is still returned.
func (r *rig) run(m *module) (float64, error) {
	if err := r.out.CopyFromHost([]uint32{0xffffffff}); err != nil {
		return 0, err
	}
	if err := r.tim.CopyFromHost([]uint64{0}); err != nil {
		return 0, err
	}
	err := cuda.RawKernel(m.fn).Grid(1, 1, 1).Block(128, 1, 1).On(r.stream).Launch(r.in, r.out, r.tim)
	if err != nil {
		return 0, err
	}
	if err := r.stream.Synchronize(nil); err != nil {
		return 0, err
	}
	out, tim := make([]uint32, 1), make([]uint64, 1)
	if err := r.out.CopyToHost(out); err != nil {
		return 0, err
	}
	if err := r.tim.CopyToHost(tim); err != nil {
		return 0, err
	}
	switch {
	case m.tol > 0:
		if f := math.Float32frombits(out[0]); !(math.Abs(float64(f-m.ref)) <= float64(m.tol)) {
			r.misses = append(r.misses, fmt.Sprintf("%s: out %v, want %v +/- %v", m.name, f, m.ref, m.tol))
		}
	case m.want != 0 && out[0] != m.want:
		r.misses = append(r.misses, fmt.Sprintf("%s: out %#x, want %#x", m.name, out[0], m.want))
	}
	if tim[0] == 0 {
		return 0, fmt.Errorf("%s: no cycles written", m.name)
	}
	return float64(tim[0]), nil
}

type arm struct {
	r *rig
	m *module
}

func (a arm) Time(context.Context) (float64, error) { return a.r.run(a.m) }

func (r *rig) warm(ms ...*module) {
	for _, m := range ms {
		for range *warmup {
			if _, err := r.run(m); err != nil {
				r.t.Fatal(err)
			}
		}
	}
}

// A comparison is one pairedtiming run of A (cold) against B (hot).
type comparison struct {
	Name     string         `json:"name"`
	Effect   float64        `json:"effect_cycles"` // median over blocks of mean(B) - mean(A)
	OneSided float64        `json:"one_sided_p"`   // B slower than A
	AAEffect float64        `json:"aa_effect_cycles"`
	AAMax    float64        `json:"aa_max_cycles"`
	Verdict  timing.Verdict `json:"verdict"`
	AB       []timing.Block `json:"ab"`
	AA       []timing.Block `json:"aa"`
}

func absEffect(blocks []timing.Block) (median, maxAbs float64) {
	d := make([]float64, len(blocks))
	for i, b := range blocks {
		d[i] = (b.B1+b.B2)/2 - (b.A1+b.A2)/2
		maxAbs = max(maxAbs, math.Abs(d[i]))
	}
	slices.Sort(d)
	n := len(d)
	if n%2 == 1 {
		return d[n/2], maxAbs
	}
	return (d[n/2-1] + d[n/2]) / 2, maxAbs
}

func (r *rig) compare(name string, a, b *module) comparison {
	r.t.Helper()
	r.warm(a, b)
	rep, err := timing.Run(context.Background(), arm{r, a}, arm{r, b}, timing.Plan{Pairs: *pairs})
	if err != nil {
		r.t.Fatalf("%s: %v", name, err)
	}
	c := comparison{Name: name, Verdict: rep.Verdict, AB: rep.AB, AA: rep.AA}
	c.Effect, _ = absEffect(rep.AB)
	c.AAEffect, c.AAMax = absEffect(rep.AA)
	c.OneSided = timing.OneSidedSignTest(rep.Losses, rep.Wins)
	r.t.Logf("%s: effect %.2f cycles (median A %.0f, B %.0f), one-sided p %.3g, A/A effect %.2f max %.1f, outcome %v",
		name, c.Effect, rep.MedianA, rep.MedianB, c.OneSided, c.AAEffect, c.AAMax, rep.Outcome)
	return c
}

func median(x []float64) float64 {
	s := slices.Clone(x)
	slices.Sort(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

// TestDeviceDifferential runs the preregistered comparisons of
// PREREG-190: an identity (cold against cold), MUFU.RSQ hot against cold,
// IMAD hot against cold with the stall kept and with stall 1, and the
// MUFU.RSQ dependent chain the differential is checked against. It must run
// under gpu-lock, which sass.AuthorizeLoad requires of any patched image.
func TestDeviceDifferential(t *testing.T) {
	cubin, d := harness(t)
	r := newRig(t)
	start := time.Now()

	type variant struct {
		hot  []byte
		cold []byte
	}
	variants := func(kernel, op string, stall int) variant {
		x := target(t, d, kernel, op)
		p, err := hotcold.ColdPlan(d.Function(kernel), x.Address, stall)
		if err != nil {
			t.Fatal(err)
		}
		hot, cold, err := hotcold.Variants(cubin, p)
		if err != nil {
			t.Fatal(err)
		}
		if err := sass.AuthorizeLoad(cold, os.Getenv); err != nil {
			t.Fatal(err)
		}
		return variant{hot, cold.Bytes}
	}
	f := math.Float32bits
	result := map[string]any{"start": start.Format(time.RFC3339), "pairs": *pairs, "warmup": *warmup}
	var comps []comparison

	// MUFU.RSQ: a=4, c=0.5. Hot: rsqrt(4)+0.5 ~ 1.0; cold: a+c = 4.5 exactly.
	if err := r.in.CopyFromHost([]uint32{f(4), f(0.5), 0, 0}); err != nil {
		t.Fatal(err)
	}
	rsq := variants("hotcold_rsq", "MUFU.RSQ", hotcold.KeepStall)
	hotR := r.load("rsq hot", rsq.hot, "hotcold_rsq")
	hotR.tol, hotR.ref = 1e-3, 1.0
	coldR := r.loadPatched("rsq cold", rsq.cold, "hotcold_rsq")
	coldR.want = f(4.5)
	coldR2 := r.loadPatched("rsq cold copy", rsq.cold, "hotcold_rsq")
	coldR2.want = f(4.5)
	comps = append(comps, r.compare("identity rsq cold/cold", coldR, coldR2))
	comps = append(comps, r.compare("rsq hot/cold", coldR, hotR))

	// Reference: the dependent MUFU.RSQ chain on the same inputs.
	stripped, _, err := hotcold.Variants(cubin, mustPlan(t, d))
	if err != nil {
		t.Fatal(err)
	}
	chain := map[int][]float64{}
	for _, n := range []int{1, 33} {
		m := r.load(fmt.Sprintf("chain%d", n), stripped, fmt.Sprintf("rsq_chain%d", n))
		r.warm(m)
		for range *chainN {
			c, err := r.run(m)
			if err != nil {
				t.Fatal(err)
			}
			chain[n] = append(chain[n], c)
		}
	}
	latency := (median(chain[33]) - median(chain[1])) / 32
	t.Logf("chain: median T1 %.0f, T33 %.0f cycles: MUFU.RSQ latency %.2f cycles", median(chain[1]), median(chain[33]), latency)

	// IMAD: a=3, b=5, c=7. Hot: (3*5+7)^7 = 17; cold: b^c = 2.
	if err := r.in.CopyFromHost([]uint32{3, 5, 7, 0}); err != nil {
		t.Fatal(err)
	}
	for _, stall := range []int{hotcold.KeepStall, 1} {
		v := variants("hotcold_imad", "IMAD", stall)
		hot := r.load("imad hot", v.hot, "hotcold_imad")
		hot.want = 17
		cold := r.loadPatched(fmt.Sprintf("imad cold stall %d", stall), v.cold, "hotcold_imad")
		cold.want = 2
		comps = append(comps, r.compare(fmt.Sprintf("imad hot/cold stall %d", stall), cold, hot))
	}

	result["comparisons"] = comps
	result["chain_cycles"] = chain
	result["rsq_latency_cycles"] = latency
	result["canary_misses"] = r.misses
	result["seconds"] = time.Since(start).Seconds()
	if *outPath != "" {
		b, _ := json.MarshalIndent(result, "", " ")
		if err := os.WriteFile(*outPath, b, 0o644); err != nil {
			t.Error(err)
		}
	}

	// Gates. Each is preregistered in PREREG-190.md.
	if len(r.misses) > 0 {
		t.Errorf("P5: %d launches with the wrong output, first: %s", len(r.misses), r.misses[0])
	}
	id := comps[0]
	if math.Abs(id.Effect) > 1 || id.Verdict.Outcome != timing.NoClaim {
		t.Errorf("P1 identity: effect %.2f cycles, outcome %v; want |effect| <= 1 and NoClaim", id.Effect, id.Verdict.Outcome)
	}
	if hc := comps[1]; hc.OneSided >= 0.01 || math.Abs(hc.Effect-(latency-2)) > 1 {
		t.Logf("P2 rsq: effect %.2f, chain latency - 2 = %.2f, one-sided p %.3g (judged across 5 runs in RESULTS)", hc.Effect, latency-2, hc.OneSided)
	}
}

// mustPlan returns any valid plan, so Variants can produce a stripped hot
// image of the whole cubin for the chain kernels.
func mustPlan(t *testing.T, d *sass.Disassembly) sass.MutationPlan {
	x := target(t, d, "hotcold_rsq", "MUFU.RSQ")
	p, err := hotcold.ColdPlan(d.Function("hotcold_rsq"), x.Address, hotcold.KeepStall)
	if err != nil {
		t.Fatal(err)
	}
	return p
}
