package pdsim

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/pdcost"
)

// regimeCuts are the decode-row bands of the regime test fits. Each band
// holds at least two decode batch sizes on one segment of the default L4
// decode curve, so an affine fit reproduces the curve exactly.
var regimeCuts = []int{0, 2, 4, 8, 16, 32, 64}

// representableL4 is the default L4 model reduced to what a pdcost fit
// on regimeCuts can express: one prefill slope per band (the highest
// padded-row tier of the default), no consecutive-prefill ramp, and
// isolated prefill priced as a decode-free step.
func representableL4() *CostModel {
	m := DefaultL4Llama1BCostModel()
	slope := func(d int) float64 {
		switch {
		case d <= 4:
			return 0.0320
		case d <= 16:
			return 0.0410
		}
		return 0.0440
	}
	m.PrefillSlopes = nil
	for _, c := range regimeCuts {
		m.PrefillSlopes = append(m.PrefillSlopes, PrefillSlopeEntry{MaxDecodeRows: c, MaxPaddedRows: int(^uint(0) >> 1), MSPerRow: slope(c)})
	}
	m.ConsecutivePrefillSlopes = nil
	m.IsolatedPrefillBaseMS = m.PureDecodeMS(0)
	m.IsolatedPrefillMSPerRow = slope(0)
	m.Envelope.Context = &ContextRange{Min: 0, Max: 1 << 16}
	return m
}

func regimeShape(m *CostModel) pdcost.Shape {
	// 16 layers x 8 kv heads x 64 head dim x 2 bytes x 2 (K and V) is the
	// default model's KVBytesPerToken.
	return pdcost.Shape{ConfigSHA256: strings.Repeat("c", 64), Model: m.Provenance.Model, DType: m.Provenance.DType, Layers: 16, KVHeads: 8, HeadDim: 64, ElementBytes: 2}
}

// regimeCapture samples m's step costs as a synthetic capture, scaled by
// scale: host time 0.1 ms and one operation for the rest.
func regimeCapture(t *testing.T, m *CostModel, source string, scale float64) pdcost.Capture {
	t.Helper()
	c := pdcost.Capture{Provenance: pdcost.Provenance{
		Kind: pdcost.MeasurementSynthetic, Commit: "synthetic", GPU: m.Provenance.GPU, Driver: "synthetic",
		Workload: "pdsim-step-oracle", Shape: regimeShape(m),
		Sources: []pdcost.Source{{Path: source, SHA256: fmt.Sprintf("%064x", len(source))}},
	}}
	for d := 0; d <= 64; d++ {
		for _, p := range []int{0, 1, 128, 512 - d} {
			if d+p == 0 || (d == 0 && p == 0) {
				continue
			}
			for _, ctx := range []int{0, 1 << 16} {
				step := scale * m.StepDurationMS(d, p)
				c.Samples = append(c.Samples, pdcost.Sample{
					ID:          fmt.Sprintf("%s/d%d/p%d/c%d", source, d, p, ctx),
					Composition: pdcost.Composition{DecodeRows: d, PromptRows: p, ContextTokens: ctx},
					HostMS:      0.1, StepMS: step, OpMS: map[string]float64{"step": step - 0.1},
				})
			}
		}
	}
	return c
}

// regimeModel fits m's sampled costs as configuration "l4" of a split
// that holds out an identical configuration "l4-heldout".
func regimeModel(t *testing.T, m *CostModel, scale float64) *pdcost.Model {
	t.Helper()
	cfg := func(name string) pdcost.Config {
		return pdcost.Config{Name: name, Labels: map[string]string{"topology": "tp1"}, Axes: map[string]float64{"chunk_tokens": 512}}
	}
	fitted, err := pdcost.FitSplit(pdcost.Split{Name: "regime-test", Fit: []string{"l4"}, HeldOut: []string{"l4-heldout"}},
		[]pdcost.ConfigCapture{
			{Config: cfg("l4"), Capture: regimeCapture(t, m, "fit", scale)},
			{Config: cfg("l4-heldout"), Capture: regimeCapture(t, m, "heldout", scale)},
		}, regimeCuts)
	if err != nil {
		t.Fatal(err)
	}
	return fitted
}

var regimeConfig = pdcost.Config{Name: "l4-heldout", Labels: map[string]string{"topology": "tp1"}, Axes: map[string]float64{"chunk_tokens": 512}}

func syntheticTransfer(t *testing.T, latencyMS float64) *pdcost.Transfer {
	t.Helper()
	// 32768 bytes per token; handoffs of 1 to 4096 tokens.
	tr, err := pdcost.FitTransfer(pdcost.MeasurementSynthetic, []pdcost.Source{{Path: "xfer", SHA256: strings.Repeat("d", 64)}},
		[]pdcost.TransferSample{{Bytes: 32768, MS: latencyMS + 32768e-9}, {Bytes: 4096 * 32768, MS: latencyMS + 4096*32768e-9}})
	if err != nil {
		t.Fatal(err)
	}
	return &tr
}

var allowSynthetic = MeasuredCostOptions{AllowSynthetic: true}

// TestRegimeCostModelReproducesRepresentableModel is the agreement check:
// a regime model fitted to the step costs of a model it can express
// prices every step as that model does, and the simulator's runs agree
// at one GPU and on a node of two.
func TestRegimeCostModelReproducesRepresentableModel(t *testing.T) {
	base := representableL4()
	fitted := regimeModel(t, base, 1)
	bound, err := RegimeCostModel(fitted, regimeConfig, Terms{}, base, regimeShape(base), 512, allowSynthetic)
	if err != nil {
		t.Fatal(err)
	}
	for d := 0; d <= 64; d++ {
		for p := 0; d+p <= 512; p += 7 {
			if d+p == 0 {
				continue
			}
			if got, want := bound.StepDurationMS(d, p), base.StepDurationMS(d, p); math.Abs(got-want) > 1e-6 {
				t.Fatalf("step d=%d p=%d: regime %.6f ms, base %.6f ms", d, p, got, want)
			}
		}
	}
	if got, want := bound.DedicatedPrefillDurationMS(300), base.DedicatedPrefillDurationMS(300); math.Abs(got-want) > 1e-6 {
		t.Errorf("dedicated prefill 300 rows: regime %.6f ms, base %.6f ms", got, want)
	}
	reqs := GeneratePoisson(1, 6, 200, UniformDist(200, 400), UniformDist(32, 256))
	for _, tt := range []struct {
		name   string
		level  ActuatorLevel
		gpus   int
		policy Policy
	}{
		{"gpu1 mixed", LevelGPU, 1, NewStaticMixedPolicy()},
		{"node2 split", LevelNode, 2, NewStaticRoleSplitPolicy(1, 1, 0)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := DefaultSimConfig(base, tt.level, tt.gpus)
			want := RunCappedOpenLoop(cfg, tt.policy, reqs, 64)
			got, err := Score(fitted, regimeConfig, Terms{}, cfg, regimeShape(base), 512, tt.policy, reqs, 64, allowSynthetic)
			if err != nil {
				t.Fatal(err)
			}
			if want.ReqPerSec <= 0 || got.ExtrapolatedSteps != want.ExtrapolatedSteps {
				t.Fatalf("base %.3f req/s with %d extrapolated steps, regime %d", want.ReqPerSec, want.ExtrapolatedSteps, got.ExtrapolatedSteps)
			}
			for _, v := range [][3]any{
				{"req/s", got.ReqPerSec, want.ReqPerSec},
				{"ttft p99", got.TTFTP99MS, want.TTFTP99MS},
				{"itl p99", got.ITLP99MS, want.ITLP99MS},
			} {
				if g, w := v[1].(float64), v[2].(float64); math.Abs(g-w) > 1e-3*math.Max(1, w) {
					t.Errorf("%s: regime %.4f, base %.4f", v[0], g, w)
				}
			}
		})
	}
}

// TestScoreReadsTheRegimeModel is the agreement check's control: a fit to
// costs 1.5x the base must slow every decode step and raise ITL p99.
func TestScoreReadsTheRegimeModel(t *testing.T) {
	base := representableL4()
	reqs := GeneratePoisson(1, 2, 100, UniformDist(200, 400), UniformDist(32, 128))
	cfg := DefaultSimConfig(base, LevelGPU, 1)
	run := func(scale float64) SimMetrics {
		m, err := Score(regimeModel(t, base, scale), regimeConfig, Terms{}, cfg, regimeShape(base), 512, NewStaticMixedPolicy(), reqs, 16, allowSynthetic)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	same, slow := run(1), run(1.5)
	if slow.ITLP99MS < 1.4*same.ITLP99MS {
		t.Errorf("itl p99 %.2f ms under 1.5x costs, %.2f ms at 1x: want at least 1.4x", slow.ITLP99MS, same.ITLP99MS)
	}
}

func TestRegimeCostModelRefuses(t *testing.T) {
	base := representableL4()
	fitted := regimeModel(t, base, 1)
	shape := regimeShape(base)
	if _, err := RegimeCostModel(fitted, regimeConfig, Terms{}, base, shape, 512); err == nil {
		t.Error("synthetic model accepted without allow-synthetic")
	}
	outside := pdcost.Config{Name: "pd", Labels: map[string]string{"topology": "pd"}, Axes: map[string]float64{"chunk_tokens": 512}}
	if _, err := RegimeCostModel(fitted, outside, Terms{}, base, shape, 512, allowSynthetic); err == nil || !strings.Contains(err.Error(), "outside the fitted range") {
		t.Errorf("unfitted topology: err = %v, want outside the fitted range", err)
	}
	if _, err := RegimeCostModel(nil, regimeConfig, Terms{}, base, shape, 512, allowSynthetic); err == nil {
		t.Error("nil model accepted")
	}
	bad := pdcost.Contention{Layout: "gc25", Factor: 0.5, Kind: pdcost.MeasurementSynthetic}
	if _, err := RegimeCostModel(fitted, regimeConfig, Terms{Contention: &bad}, base, shape, 512, allowSynthetic); err == nil {
		t.Error("contention factor below 1 accepted")
	}
}

// TestTransferTermReachesHandoffs plants a 5 ms handoff latency: TTFT p50
// of a prefill/decode split must rise by about that much, and a handoff
// larger than the fitted sizes must count as extrapolated.
func TestTransferTermReachesHandoffs(t *testing.T) {
	base := representableL4()
	fitted := regimeModel(t, base, 1)
	cfg := DefaultSimConfig(base, LevelNode, 2)
	policy := NewStaticRoleSplitPolicy(1, 1, 0)
	reqs := GeneratePoisson(1, 2, 100, UniformDist(200, 400), UniformDist(32, 64))
	score := func(terms Terms, r []RequestSpec) SimMetrics {
		m, err := Score(fitted, regimeConfig, terms, cfg, regimeShape(base), 512, policy, r, 16, allowSynthetic)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	fast, slow := score(Terms{Transfer: syntheticTransfer(t, 0.01)}, reqs), score(Terms{Transfer: syntheticTransfer(t, 5)}, reqs)
	if d := slow.TTFTP50MS - fast.TTFTP50MS; d < 4 || d > 6 {
		t.Errorf("ttft p50 moved %.2f ms under a 5 ms handoff latency, want about 5", d)
	}
	if fast.ExtrapolatedSteps != 0 {
		t.Errorf("%d extrapolated with every handoff inside the fitted sizes", fast.ExtrapolatedSteps)
	}
	long := GeneratePoisson(1, 2, 20, FixedDist(5000), FixedDist(8))
	if m := score(Terms{Transfer: syntheticTransfer(t, 0.01)}, long); m.ExtrapolatedSteps == 0 {
		t.Error("5000-token handoffs beyond the fitted 4096 tokens: want extrapolated")
	}
}

// TestContentionTermReachesSplitDecode checks that a measured contention
// factor scales a split decode step beside prompt rows, and only then.
func TestContentionTermReachesSplitDecode(t *testing.T) {
	base := representableL4()
	fitted := regimeModel(t, base, 1)
	c := pdcost.Contention{Layout: "gc25", Factor: 2, Kind: pdcost.MeasurementSynthetic}
	m, err := RegimeCostModel(fitted, regimeConfig, Terms{Contention: &c}, base, regimeShape(base), 512, allowSynthetic)
	if err != nil {
		t.Fatal(err)
	}
	alone, _ := m.GreenContextStepDurationMS(16, 0, 16)
	beside, _ := m.GreenContextStepDurationMS(16, 64, 16)
	if math.Abs(beside-2*alone) > 1e-9 {
		t.Errorf("split decode %.4f ms beside prefill, %.4f alone: want 2x", beside, alone)
	}
	if m.Envelope.GreenSplitSource != "" {
		t.Errorf("contention set GreenSplitSource %q: a contention factor is not a split fit", m.Envelope.GreenSplitSource)
	}
}
