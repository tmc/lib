package rank

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"slices"
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

func TestFleetSurrogateFitAndCrossArchPrediction(t *testing.T) {
	surrogate := NewFleetThroughputSurrogate(0.05)

	samples := []FleetTelemetrySample{
		{
			Arch:                     cudalower.TargetSM90A,
			BatchM:                   16,
			NumStages:                4,
			RegsPerThread:            112,
			SharedBytes:              32768,
			SpillBytes:               0,
			LongScoreboardStallRatio: 0.14,
			BarrierStallRatio:        0.08,
			HoldoutSpeedup:           1.42,
		},
		{
			Arch:                     cudalower.TargetSM100A,
			BatchM:                   32,
			NumStages:                4,
			RegsPerThread:            128,
			SharedBytes:              49152,
			SpillBytes:               0,
			LongScoreboardStallRatio: 0.11,
			BarrierStallRatio:        0.07,
			HoldoutSpeedup:           1.68,
		},
		{
			Arch:                     cudalower.TargetSM120A,
			BatchM:                   16,
			NumStages:                5,
			RegsPerThread:            120,
			SharedBytes:              32768,
			SpillBytes:               0,
			LongScoreboardStallRatio: 0.16,
			BarrierStallRatio:        0.09,
			HoldoutSpeedup:           1.38,
		},
		{
			Arch:                     cudalower.TargetSM121A,
			BatchM:                   32,
			NumStages:                4,
			RegsPerThread:            120,
			SharedBytes:              32768,
			SpillBytes:               0,
			LongScoreboardStallRatio: 0.13,
			BarrierStallRatio:        0.08,
			HoldoutSpeedup:           1.51,
		},
		{
			Arch:                     cudalower.TargetSM107A,
			BatchM:                   64,
			NumStages:                4,
			RegsPerThread:            128,
			SharedBytes:              49152,
			SpillBytes:               0,
			LongScoreboardStallRatio: 0.09,
			BarrierStallRatio:        0.06,
			HoldoutSpeedup:           1.84,
		},
		// High-spill, high-stall negative receipts across architectures.
		{
			Arch:                     cudalower.TargetSM121A,
			BatchM:                   32,
			NumStages:                10,
			RegsPerThread:            240,
			SharedBytes:              98304,
			SpillBytes:               512,
			LongScoreboardStallRatio: 0.62,
			BarrierStallRatio:        0.44,
			HoldoutSpeedup:           0.76,
		},
		{
			Arch:                     cudalower.TargetSM100A,
			BatchM:                   32,
			NumStages:                12,
			RegsPerThread:            248,
			SharedBytes:              131072,
			SpillBytes:               768,
			LongScoreboardStallRatio: 0.58,
			BarrierStallRatio:        0.48,
			HoldoutSpeedup:           0.81,
		},
	}

	if err := surrogate.Fit(samples); err != nil {
		t.Fatalf("surrogate.Fit: %v", err)
	}
	if got := len(surrogate.Samples()); got != len(samples) {
		t.Fatalf("len(surrogate.Samples()) = %d, want %d", got, len(samples))
	}

	fastPred, err := surrogate.PredictSpeedup(FleetTelemetrySample{
		Arch:                     cudalower.TargetSM121A,
		BatchM:                   32,
		NumStages:                4,
		RegsPerThread:            116,
		SharedBytes:              32768,
		SpillBytes:               0,
		LongScoreboardStallRatio: 0.12,
		BarrierStallRatio:        0.07,
	})
	if err != nil {
		t.Fatalf("PredictSpeedup(fast): %v", err)
	}

	spillingPred, err := surrogate.PredictSpeedup(FleetTelemetrySample{
		Arch:                     cudalower.TargetSM121A,
		BatchM:                   32,
		NumStages:                10,
		RegsPerThread:            240,
		SharedBytes:              98304,
		SpillBytes:               640,
		LongScoreboardStallRatio: 0.60,
		BarrierStallRatio:        0.45,
	})
	if err != nil {
		t.Fatalf("PredictSpeedup(spilling): %v", err)
	}

	if fastPred <= spillingPred {
		t.Fatalf("expected fastPred (%.3f) > spillingPred (%.3f)", fastPred, spillingPred)
	}

	latFast, err := surrogate.PredictLatencyUs(FleetTelemetrySample{
		Arch:                     cudalower.TargetSM107A,
		BatchM:                   64,
		NumStages:                4,
		RegsPerThread:            128,
		SharedBytes:              49152,
		SpillBytes:               0,
		LongScoreboardStallRatio: 0.10,
		BarrierStallRatio:        0.06,
	}, 100.0)
	if err != nil {
		t.Fatalf("PredictLatencyUs: %v", err)
	}
	if latFast >= 100.0 || latFast <= 0 {
		t.Fatalf("PredictLatencyUs = %.3f us, want in (0, 100.0)", latFast)
	}
}

func TestFleetSurrogateRankCandidatesZeroShot(t *testing.T) {
	surrogate := NewFleetThroughputSurrogate(0.05)

	// Candidate 0: Unfused 6-stage plan with no prefetch and high split-K barrier overhead.
	candSlow := &cudalower.Plan{
		Name: "cand_slow_unprefetched",
		Kernels: []cudalower.PlanKernel{
			{M: 4, GEMM: &cudalower.SkinnyGEMM{Name: "g0", N: 256, K: 256, MaxM: 4, Prefetch: 1, SplitK: 4}, Args: []string{"x", "w0", "t0", "ws0"}},
			{M: 4, GEMM: &cudalower.SkinnyGEMM{Name: "g1", N: 256, K: 256, MaxM: 4, Prefetch: 1, SplitK: 4}, Args: []string{"t0", "w1", "t1", "ws1"}},
			{M: 4, GEMM: &cudalower.SkinnyGEMM{Name: "g2", N: 256, K: 256, MaxM: 4, Prefetch: 1, SplitK: 4}, Args: []string{"t1", "w2", "t2", "ws2"}},
			{M: 4, GEMM: &cudalower.SkinnyGEMM{Name: "g3", N: 256, K: 256, MaxM: 4, Prefetch: 1, SplitK: 4}, Args: []string{"t2", "w3", "y", "ws3"}},
		},
	}

	// Candidate 1: Compact fused 2-stage plan with 3-stage register prefetch and SplitK=1.
	candFast := &cudalower.Plan{
		Name: "cand_fast_prefetched",
		Kernels: []cudalower.PlanKernel{
			{M: 16, GEMM: &cudalower.SkinnyGEMM{Name: "g0_fast", N: 256, K: 256, MaxM: 16, Prefetch: 3, SplitK: 1, BlackwellFP4: true}, Args: []string{"x", "w0", "t0"}},
			{M: 16, GEMM: &cudalower.SkinnyGEMM{Name: "g1_fast", N: 256, K: 256, MaxM: 16, Prefetch: 3, SplitK: 1, BlackwellFP4: true}, Args: []string{"t0", "w1", "y"}},
		},
	}

	// Candidate 2: Intermediate 3-stage plan with moderate prefetch.
	candMid := &cudalower.Plan{
		Name: "cand_mid",
		Kernels: []cudalower.PlanKernel{
			{M: 8, GEMM: &cudalower.SkinnyGEMM{Name: "g0_mid", N: 256, K: 256, MaxM: 8, Prefetch: 2, SplitK: 2}, Args: []string{"x", "w0", "t0", "ws0"}},
			{M: 8, GEMM: &cudalower.SkinnyGEMM{Name: "g1_mid", N: 256, K: 256, MaxM: 8, Prefetch: 2, SplitK: 2}, Args: []string{"t0", "w1", "t1", "ws1"}},
			{M: 8, GEMM: &cudalower.SkinnyGEMM{Name: "g2_mid", N: 256, K: 256, MaxM: 8, Prefetch: 2, SplitK: 1}, Args: []string{"t1", "w2", "y"}},
		},
	}

	candidates := []*cudalower.Plan{candSlow, candFast, candMid}

	for _, arch := range []cudalower.Arch{
		cudalower.TargetSM90A,
		cudalower.TargetSM100A,
		cudalower.TargetSM120A,
		cudalower.TargetSM121A,
		cudalower.TargetSM107A,
	} {
		order, scores, err := surrogate.RankCandidatesZeroShot(arch, candidates)
		if err != nil {
			t.Fatalf("RankCandidatesZeroShot(%s): %v", arch, err)
		}
		if len(order) != 3 || len(scores) != 3 {
			t.Fatalf("arch %s: got order=%v scores=%v, want len 3", arch, order, scores)
		}
		if order[0] != 1 {
			t.Fatalf("arch %s: expected candFast (index 1) ranked first, got order=%v scores=%v", arch, order, scores)
		}
		if order[2] != 0 {
			t.Fatalf("arch %s: expected candSlow (index 0) ranked last, got order=%v scores=%v", arch, order, scores)
		}
		if !(scores[0] >= scores[1] && scores[1] >= scores[2]) {
			t.Fatalf("arch %s: scores %v not sorted descending", arch, scores)
		}
	}
}

func TestFederatedPGOCandidates(t *testing.T) {
	local := NewVerifiedPGOCache(t.TempDir())
	remote := NewVerifiedPGOCache(t.TempDir())

	key := func(arch string, bucket int) PGOCacheKey {
		return PGOCacheKey{
			Arch:          arch,
			DriverVersion: "570.00",
			CUDAVersion:   "12.8",
			WeightDigest:  "sha256:weights_v1",
			PlanKey:       "cross_l0_l1",
			ShapeBucket:   bucket,
		}
	}
	keyShared := key(cudalower.TargetSM121A, 16)
	keyNew := key(cudalower.TargetSM100A, 32)
	keyNoSource := key(cudalower.TargetSM90A, 16)
	keySame := key(cudalower.TargetSM121A, 64)

	telJSON, err := json.Marshal(FleetTelemetrySample{
		Arch:                     cudalower.TargetSM121A,
		BatchM:                   16,
		NumStages:                5,
		RegsPerThread:            112,
		SharedBytes:              32768,
		LongScoreboardStallRatio: 0.14,
		BarrierStallRatio:        0.07,
		HoldoutSpeedup:           1.20,
	})
	if err != nil {
		t.Fatalf("json.Marshal telemetry: %v", err)
	}
	source := sha256.Sum256([]byte(nvrtc.KernelAttr + " void cross_l0_l1_mega() {}"))
	store := func(c *VerifiedPGOCache, k PGOCacheKey, name string, cubin []byte, src [32]byte, ratio float64) {
		t.Helper()
		err := c.Store(k, PGOPromotionProof{
			Key:            k,
			CandidateName:  name,
			ScheduleJSON:   telJSON,
			CubinSHA256:    sha256.Sum256(cubin),
			SourceSHA256:   src,
			ScreenBlocks:   6,
			HoldoutBlocks:  8,
			ScreenRatio:    ratio,
			HoldoutRatio:   ratio,
			OneSidedPValue: 0.0039,
			TokensMatched:  true,
		}, cubin)
		if err != nil {
			t.Fatalf("Store(%s): %v", name, err)
		}
	}

	store(local, keyShared, "local_v1", []byte("ELF_LOCAL_V1"), source, 1.20)
	store(local, keySame, "local_same", []byte("ELF_SAME"), source, 1.10)

	// A remote that claims 10x on the shared key must not replace the
	// local entry, however large the claim.
	store(remote, keyShared, "remote_liar", []byte("ELF_REMOTE_LIAR"), source, 10)
	store(remote, keyNew, "remote_new", []byte("ELF_REMOTE_NEW"), source, 1.61)
	store(remote, keyNoSource, "remote_no_source", []byte("ELF_NO_SOURCE"), [32]byte{}, 1.35)
	store(remote, keySame, "remote_same", []byte("ELF_SAME"), source, 3)

	cands, err := FederatedPGOCandidates(local, remote)
	if err != nil {
		t.Fatalf("FederatedPGOCandidates: %v", err)
	}
	type summary struct {
		key       PGOCacheKey
		name      string
		incumbent string
	}
	var got []summary
	for _, c := range cands {
		s := summary{key: c.Key, name: c.Proof.CandidateName}
		if c.Incumbent != nil {
			s.incumbent = c.Incumbent.CandidateName
		}
		if !bytes.Equal(c.Cubin, []byte("ELF_REMOTE_LIAR")) && !bytes.Equal(c.Cubin, []byte("ELF_REMOTE_NEW")) {
			t.Errorf("candidate %s carries cubin %q", s.name, c.Cubin)
		}
		got = append(got, s)
	}
	// Ordered by claimed ratio; the no-source entry and the entry whose
	// cubin local already holds are not candidates.
	want := []summary{
		{keyShared, "remote_liar", "local_v1"},
		{keyNew, "remote_new", ""},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("candidates = %+v, want %+v", got, want)
	}

	// Local is unchanged: nothing is adopted on a remote's word.
	gotShared, _, err := local.LoadVerified(keyShared)
	if err != nil {
		t.Fatalf("local.LoadVerified(keyShared): %v", err)
	}
	if gotShared.CandidateName != "local_v1" || gotShared.HoldoutRatio != 1.20 {
		t.Fatalf("local keyShared = %s at %v, want local_v1 at 1.20", gotShared.CandidateName, gotShared.HoldoutRatio)
	}
	for _, k := range []PGOCacheKey{keyNew, keyNoSource} {
		if _, _, err := local.LoadVerified(k); err == nil {
			t.Errorf("local gained %s without a local measurement", k.CacheID())
		}
	}

	// Only a local measurement promotes a candidate. Here the local
	// tournament found the new kernel worth 1.05, not the claimed 1.61.
	store(local, keyNew, "remote_new_local_proof", cands[1].Cubin, source, 1.05)
	gotNew, _, err := local.LoadVerified(keyNew)
	if err != nil || gotNew.HoldoutRatio != 1.05 {
		t.Fatalf("local keyNew = %+v, %v; want local ratio 1.05", gotNew, err)
	}

	surrogate := NewFleetThroughputSurrogate(0.05)
	count, err := surrogate.IngestVerifiedCache(local)
	if err != nil {
		t.Fatalf("IngestVerifiedCache: %v", err)
	}
	if count != 3 {
		t.Fatalf("IngestVerifiedCache count = %d, want 3", count)
	}
}

func TestFederatedPGOCandidatesInvalid(t *testing.T) {
	ok := NewVerifiedPGOCache(t.TempDir())
	tests := []struct {
		name          string
		local, remote *VerifiedPGOCache
	}{
		{"nil local", nil, ok},
		{"empty local dir", &VerifiedPGOCache{}, ok},
		{"nil remote", ok, nil},
		{"empty remote dir", ok, &VerifiedPGOCache{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := FederatedPGOCandidates(tt.local, tt.remote); err == nil {
				t.Fatal("FederatedPGOCandidates succeeded, want error")
			}
		})
	}
}
