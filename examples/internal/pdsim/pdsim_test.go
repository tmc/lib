package pdsim

import (
	"math"
	"path/filepath"
	"testing"
	"time"
)

func TestServebenchWorkloadParity(t *testing.T) {
	tests := []struct {
		name           string
		reqs           []RequestSpec
		wantWordsTotal int
		wantToksTotal  int
		wantOutTotal   int
		wantFirstWords int
		wantFirstOut   int
	}{
		{
			name:           "var-r1",
			reqs:           VarWorkloadSet(1),
			wantWordsTotal: 38629,
			wantToksTotal:  38757,
			wantOutTotal:   18825,
			wantFirstWords: 223,
			wantFirstOut:   220,
		},
		{
			name:           "fixed-r1",
			reqs:           FixedWorkloadSet(1),
			wantWordsTotal: 38635,
			wantToksTotal:  38763,
			wantOutTotal:   16384,
			wantFirstWords: 223,
			wantFirstOut:   128,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if len(tc.reqs) != 128 {
				t.Fatalf("len(reqs) = %d, want 128", len(tc.reqs))
			}
			var words, toks, outs int
			for _, r := range tc.reqs {
				words += r.PromptWords
				toks += r.PromptTokens
				outs += r.OutputTokens
			}
			if words != tc.wantWordsTotal {
				t.Errorf("prompt words total = %d, want %d", words, tc.wantWordsTotal)
			}
			if toks != tc.wantToksTotal {
				t.Errorf("prompt tokens total = %d, want %d", toks, tc.wantToksTotal)
			}
			if outs != tc.wantOutTotal {
				t.Errorf("output tokens total = %d, want %d", outs, tc.wantOutTotal)
			}
			if tc.reqs[0].PromptWords != tc.wantFirstWords {
				t.Errorf("reqs[0].PromptWords = %d, want %d", tc.reqs[0].PromptWords, tc.wantFirstWords)
			}
			if tc.reqs[0].OutputTokens != tc.wantFirstOut {
				t.Errorf("reqs[0].OutputTokens = %d, want %d", tc.reqs[0].OutputTokens, tc.wantFirstOut)
			}
		})
	}
}

func TestCalibrationL4Baseline(t *testing.T) {
	model := DefaultL4Llama1BCostModel()
	pts := RunCalibration(model)
	t.Logf("L4 Calibration against commit 30701de16 (20261106-campaign/results/m6-{var,fixed}-s-1.json):\n%s",
		FormatCalibrationTable(pts))

	const maxAllowedRelErrPct = 15.0
	const maxAllowedTokSecErrPct = 2.0

	for _, p := range pts {
		tokErr := relErrPct(p.Simulated.ThroughputTokPerSec, p.MeasuredTokPerSec)
		if tokErr > maxAllowedTokSecErrPct {
			t.Errorf("%s c=%d tok/s relative error = %.2f%% (sim %.1f vs meas %.1f), want <= %.1f%%",
				p.Workload, p.Concurrency, tokErr, p.Simulated.ThroughputTokPerSec, p.MeasuredTokPerSec, maxAllowedTokSecErrPct)
		}
		if p.MaxRelativeErrorPct > maxAllowedRelErrPct {
			t.Errorf("%s c=%d max relative error across TTFT/ITL p50/p95/p99 = %.2f%%, want <= %.1f%%",
				p.Workload, p.Concurrency, p.MaxRelativeErrorPct, maxAllowedRelErrPct)
		}
	}

	// Also evaluate the 00-common.md profile (fixed 256/128 and var uniform(64..400)/uniform(32..160))
	// to verify the calibrated cost model behaves consistently on both profiles.
	cfg := DefaultSimConfig(model, LevelGPU, 1)
	pol := NewStaticMixedPolicy()
	for _, c := range []int{4, 16, 64} {
		mv := RunClosedLoop(cfg, pol, CommonDocVarSet(1), c)
		mf := RunClosedLoop(cfg, pol, CommonDocFixedSet(1), c)
		t.Logf("00-common profile c=%2d: var(64..400/32..160) tok/s=%.1f ttft_p50=%.1f/p95=%.1f/p99=%.1fms itl_p50=%.1f/p95=%.1f/p99=%.1fms | fixed(256/128) tok/s=%.1f ttft_p50=%.1f/p95=%.1f/p99=%.1fms itl_p50=%.1f/p95=%.1f/p99=%.1fms",
			c,
			mv.ThroughputTokPerSec, mv.TTFTP50MS, mv.TTFTP95MS, mv.TTFTP99MS, mv.ITLP50MS, mv.ITLP95MS, mv.ITLP99MS,
			mf.ThroughputTokPerSec, mf.TTFTP50MS, mf.TTFTP95MS, mf.TTFTP99MS, mf.ITLP50MS, mf.ITLP95MS, mf.ITLP99MS,
		)
	}

	// Mutant check: corrupting the prefill slope by 2.5x must fail the calibration gate.
	corrupted := model.Clone()
	for i := range corrupted.PrefillSlopes {
		corrupted.PrefillSlopes[i].MSPerRow *= 2.5
	}
	badPts := RunCalibration(corrupted)
	var maxBadErr float64
	for _, p := range badPts {
		if p.MaxRelativeErrorPct > maxBadErr {
			maxBadErr = p.MaxRelativeErrorPct
		}
	}
	if maxBadErr <= maxAllowedRelErrPct {
		t.Fatalf("corrupted cost model unexpectedly passed calibration with max error %.2f%%", maxBadErr)
	}
}

func TestSanityZeroLoad(t *testing.T) {
	model := DefaultL4Llama1BCostModel()
	cfg := DefaultSimConfig(model, LevelGPU, 1)
	// Single request arriving on an idle server has zero queueing delay.
	reqs := []RequestSpec{
		{
			ID:           0,
			ArrivalTime:  0,
			PromptWords:  299,
			PromptTokens: 300,
			OutputTokens: 16,
		},
	}
	wantTTFTMS := model.StepDurationWithHistoryMS(0, 300, 1)
	for _, pol := range []Policy{
		NewStaticMixedPolicy(),
		NewReactivePolicy(),
		NewPredictivePolicy(NewOraclePredictor()),
	} {
		m := RunOpenLoop(cfg, pol, reqs)
		if math.Abs(m.TTFTP50MS-wantTTFTMS) > 1e-4 {
			t.Errorf("%s zero-load TTFT = %.3f ms, want exact isolated prefill %.3f ms (zero queueing)",
				pol.Name(), m.TTFTP50MS, wantTTFTMS)
		}
		if m.ReconfigCount != 0 {
			t.Errorf("%s zero-load ReconfigCount = %d, want 0", pol.Name(), m.ReconfigCount)
		}
	}
}

func TestSanityInfiniteKVBandwidth(t *testing.T) {
	finiteModel := DefaultL4Llama1BCostModel()
	infModel := finiteModel.Clone()
	infModel.NodeKVBandwidthGBps = math.Inf(1)

	reqs := GenerateBursty(1, 4.0, 22.0, 1500*time.Millisecond, 6*time.Second, 96,
		UniformDist(200, 400), UniformDist(32, 256))

	rolePol := NewStaticRoleSplitPolicy(1, 1, 0)
	finiteCfg := DefaultSimConfig(finiteModel, LevelNode, 2)
	infCfg := DefaultSimConfig(infModel, LevelNode, 2)

	mFinite := RunOpenLoop(finiteCfg, rolePol, reqs)
	mInf := RunOpenLoop(infCfg, rolePol, reqs)

	if mInf.KVTransferTotalMS != 0 {
		t.Errorf("infinite KV bandwidth KVTransferTotalMS = %.3f ms, want 0", mInf.KVTransferTotalMS)
	}
	if mFinite.KVTransferTotalMS <= 0 {
		t.Errorf("finite KV bandwidth KVTransferTotalMS = %.3f ms, want > 0", mFinite.KVTransferTotalMS)
	}
	if mInf.TTFTP50MS >= mFinite.TTFTP50MS {
		t.Errorf("infinite KV bandwidth TTFT p50 (%.2f ms) should be strictly less than finite PCIe TTFT p50 (%.2f ms)",
			mInf.TTFTP50MS, mFinite.TTFTP50MS)
	}

	// Also verify dynamic role switches incur 0 migration stall under infinite bandwidth.
	mReactInf := RunOpenLoop(infCfg, NewReactivePolicy(), reqs)
	if mReactInf.ReconfigStallMS != 0 {
		t.Errorf("infinite KV bandwidth ReconfigStallMS = %.3f ms, want 0", mReactInf.ReconfigStallMS)
	}
}

func TestSanityOraclePredictiveBeatsReactive(t *testing.T) {
	model := DefaultL4Llama1BCostModel()
	burstyReqs := GenerateBursty(1, 3.0, 24.0, 1200*time.Millisecond, 5*time.Second, 128,
		UniformDist(200, 400), UniformDist(32, 256))

	levels := []struct {
		level   ActuatorLevel
		numGPUs int
	}{
		{LevelGPU, 1},
		{LevelNode, 2},
		{LevelFleet, 4},
	}

	for _, tc := range levels {
		t.Run(tc.level.String(), func(t *testing.T) {
			cfg := DefaultSimConfig(model, tc.level, tc.numGPUs)
			reactive := RunOpenLoop(cfg, NewReactivePolicy(), burstyReqs)
			oracle := RunOpenLoop(cfg, NewPredictivePolicy(NewOraclePredictor()), burstyReqs)

			t.Logf("level=%s reactive: good=%.1f%% strict=%.1f%% goodput=%.1f tok/s ttft_p99=%.1fms itl_p99=%.1fms",
				tc.level, reactive.GoodFrac*100, reactive.StrictGoodFrac*100, reactive.GoodputTokPerSec, reactive.TTFTP99MS, reactive.ITLP99MS)
			t.Logf("level=%s oracle  : good=%.1f%% strict=%.1f%% goodput=%.1f tok/s ttft_p99=%.1fms itl_p99=%.1fms",
				tc.level, oracle.GoodFrac*100, oracle.StrictGoodFrac*100, oracle.GoodputTokPerSec, oracle.TTFTP99MS, oracle.ITLP99MS)

			if oracle.GoodFrac+1e-9 < reactive.GoodFrac {
				t.Errorf("level %s: oracle GoodFrac (%.3f) < reactive GoodFrac (%.3f)",
					tc.level, oracle.GoodFrac, reactive.GoodFrac)
			}
			if oracle.StrictGoodFrac+1e-9 < reactive.StrictGoodFrac {
				t.Errorf("level %s: oracle StrictGoodFrac (%.3f) < reactive StrictGoodFrac (%.3f)",
					tc.level, oracle.StrictGoodFrac, reactive.StrictGoodFrac)
			}
			if oracle.ITLP99MS > reactive.ITLP99MS+1e-6 {
				t.Errorf("level %s: oracle ITLP99MS (%.1f ms) > reactive ITLP99MS (%.1f ms)",
					tc.level, oracle.ITLP99MS, reactive.ITLP99MS)
			}
			if oracle.GoodputTokPerSec+1e-6 < reactive.GoodputTokPerSec {
				t.Errorf("level %s: oracle GoodputTokPerSec (%.1f) < reactive GoodputTokPerSec (%.1f)",
					tc.level, oracle.GoodputTokPerSec, reactive.GoodputTokPerSec)
			}
		})
	}
}

func TestCostModelJSONRoundTrip(t *testing.T) {
	orig := DefaultL4Llama1BCostModel()
	path := filepath.Join(t.TempDir(), "l4_cost_model.json")
	if err := SaveCostModel(path, orig); err != nil {
		t.Fatalf("SaveCostModel: %v", err)
	}
	loaded, err := LoadCostModel(path)
	if err != nil {
		t.Fatalf("LoadCostModel: %v", err)
	}
	if loaded.Provenance.Commit != orig.Provenance.Commit || loaded.TotalSMs != orig.TotalSMs {
		t.Fatalf("loaded metadata mismatch: got %+v, want %+v", loaded.Provenance, orig.Provenance)
	}
	for _, d := range []int{0, 1, 4, 16, 64} {
		for _, p := range []int{0, 128, 300} {
			got := loaded.StepDurationMS(d, p)
			want := orig.StepDurationMS(d, p)
			if math.Abs(got-want) > 1e-9 {
				t.Errorf("StepDurationMS(%d, %d) = %v, want %v", d, p, got, want)
			}
		}
	}
}

func TestParsersAndPredictors(t *testing.T) {
	distTests := []struct {
		spec    string
		wantStr string
		wantErr bool
	}{
		{"128", "128", false},
		{"fixed:256", "256", false},
		{"uniform:200:400", "uniform:200:400", false},
		{"uniform:400:200", "", true},
		{"invalid", "", true},
	}
	for _, tc := range distTests {
		d, err := ParseLengthDist(tc.spec)
		if (err != nil) != tc.wantErr {
			t.Errorf("ParseLengthDist(%q) err = %v, wantErr %v", tc.spec, err, tc.wantErr)
			continue
		}
		if err == nil && d.String() != tc.wantStr {
			t.Errorf("ParseLengthDist(%q).String() = %q, want %q", tc.spec, d.String(), tc.wantStr)
		}
	}

	req := RequestSpec{ID: 7, PromptTokens: 300, OutputTokens: 200}
	if got := NewOraclePredictor().PredictOutputTokens(req); got != 200 {
		t.Errorf("OraclePredictor = %d, want 200", got)
	}
	if got := NewFixedMeanPredictor(144).PredictOutputTokens(req); got != 144 {
		t.Errorf("FixedMeanPredictor = %d, want 144", got)
	}
	noisy := NewNoisyOraclePredictor(0.25, 1).PredictOutputTokens(req)
	if noisy < 150 || noisy > 250 {
		t.Errorf("NoisyOraclePredictor(25%%) = %d, want in [150, 250]", noisy)
	}
}
