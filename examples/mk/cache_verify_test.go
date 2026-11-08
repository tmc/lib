package main

import (
	"errors"
	"math"
	"testing"
)

func TestCacheVerify(t *testing.T) {
	const (
		opSig   = "fused_decode_step"
		arch    = "sm_103a"
		dtype   = DTypeMXFP8
		bucket  = BatchBucketB2_4
		baseSrc = "extern \"C\" __global__ void mk_baseline_kernel() {}"
		basePTX = ".version 8.5\n.target sm_103a\n.visible .entry mk_baseline_kernel() { ret; }\n"
		winSrc  = "extern \"C\" __global__ void mk_winner_kernel() {}"
		winPTX  = ".version 8.5\n.target sm_103a\n.visible .entry mk_winner_kernel() { ret; }\n"
	)

	makeStoreWithFallback := func(t *testing.T) (*ExecutableCacheStore, BatchBucketKey, CachedExecutableEntry, CachedExecutableEntry) {
		t.Helper()
		store := NewExecutableCacheStore()
		baseEntry := CachedExecutableEntry{
			OpSignature:    opSig,
			Arch:           arch,
			DType:          dtype,
			BatchBucket:    bucket,
			CandidateID:    "cand_baseline_v1",
			EntrySymbol:    "mk_baseline_kernel",
			Fusion:         "unfused",
			Tiling:         "16x64x32",
			BlockThreads:   128,
			SharedMemBytes: 4096,
			SourceSHA256:   sha256HexString(baseSrc),
			PTXSHA256:      sha256HexString(basePTX),
			MeasuredUs:     88.0,
		}
		if err := store.PutWinner(baseEntry); err != nil {
			t.Fatalf("PutWinner(baseline): %v", err)
		}

		winEntry := CachedExecutableEntry{
			OpSignature:    opSig,
			Arch:           arch,
			DType:          dtype,
			BatchBucket:    bucket,
			CandidateID:    "cand_winner_v2",
			EntrySymbol:    "mk_winner_kernel",
			Fusion:         "FusedRMSNormQKV+PagedVerifyMQAFP8",
			Tiling:         "16x128x32",
			BlockThreads:   256,
			SharedMemBytes: 8192,
			SourceSHA256:   sha256HexString(winSrc),
			PTXSHA256:      sha256HexString(winPTX),
			MeasuredUs:     49.5,
		}
		if err := store.PutWinner(winEntry); err != nil {
			t.Fatalf("PutWinner(winner): %v", err)
		}

		key := BatchBucketKey{
			OpSignature: opSig,
			Arch:        arch,
			DType:       dtype,
			BatchBucket: bucket,
		}
		return store, key, baseEntry, winEntry
	}

	t.Run("ExactMatch", func(t *testing.T) {
		store, key, _, winEntry := makeStoreWithFallback(t)
		loaded := LoadedExecutableArtifact{
			CandidateID:    winEntry.CandidateID,
			EntrySymbol:    winEntry.EntrySymbol,
			CUDASource:     winSrc,
			PTXImage:       winPTX,
			BlockThreads:   winEntry.BlockThreads,
			SharedMemBytes: winEntry.SharedMemBytes,
		}

		ver, err := VerifyCachedExecutableMatch(winEntry, loaded)
		if err != nil {
			t.Fatalf("VerifyCachedExecutableMatch unexpected error: %v", err)
		}
		if !ver.Verified {
			t.Fatalf("expected Verified=true, got %+v", ver)
		}
		if ver.ActualPTXSHA256 != winEntry.PTXSHA256 {
			t.Errorf("ActualPTXSHA256 = %s, want %s", ver.ActualPTXSHA256, winEntry.PTXSHA256)
		}
		if ver.ActualSourceSHA256 != winEntry.SourceSHA256 {
			t.Errorf("ActualSourceSHA256 = %s, want %s", ver.ActualSourceSHA256, winEntry.SourceSHA256)
		}

		bindVer, err := store.VerifyAndBindLoadedExecutable(key, loaded, true)
		if err != nil {
			t.Fatalf("VerifyAndBindLoadedExecutable unexpected error: %v", err)
		}
		if !bindVer.Verified || bindVer.RolledBackToFallback {
			t.Fatalf("unexpected bindVer: %+v", bindVer)
		}
		if bindVer.ActiveEntry.CandidateID != winEntry.CandidateID {
			t.Errorf("ActiveEntry.CandidateID = %q, want %q", bindVer.ActiveEntry.CandidateID, winEntry.CandidateID)
		}
	})

	t.Run("TamperedPTXDigestRejectedAndRolledBack", func(t *testing.T) {
		store, key, baseEntry, winEntry := makeStoreWithFallback(t)
		tampered := LoadedExecutableArtifact{
			CandidateID:    winEntry.CandidateID,
			EntrySymbol:    winEntry.EntrySymbol,
			CUDASource:     winSrc,
			PTXImage:       winPTX + "// tampered instruction\n",
			BlockThreads:   winEntry.BlockThreads,
			SharedMemBytes: winEntry.SharedMemBytes,
		}

		ver, err := store.VerifyAndBindLoadedExecutable(key, tampered, true)
		if !errors.Is(err, ErrCachedExecutableMismatch) {
			t.Fatalf("expected ErrCachedExecutableMismatch, got %v", err)
		}
		if ver.Verified {
			t.Fatalf("expected Verified=false on tampered PTX")
		}
		if !ver.RolledBackToFallback {
			t.Fatalf("expected RolledBackToFallback=true on tampered PTX")
		}
		if ver.ActiveEntry.CandidateID != baseEntry.CandidateID {
			t.Errorf("ActiveEntry.CandidateID = %q, want fallback %q", ver.ActiveEntry.CandidateID, baseEntry.CandidateID)
		}

		// Confirm store now serves fallback entry on subsequent lookup.
		activeNow, ok := store.LookupBucket(opSig, arch, dtype, bucket)
		if !ok {
			t.Fatal("expected bucket entry after rollback")
		}
		if activeNow.CandidateID != baseEntry.CandidateID {
			t.Errorf("store active candidate after rollback = %q, want %q", activeNow.CandidateID, baseEntry.CandidateID)
		}
	})

	t.Run("TamperedLaunchGeometryOrSymbolRejectedAndRolledBack", func(t *testing.T) {
		cases := []struct {
			name   string
			mutate func(*LoadedExecutableArtifact)
		}{
			{
				name: "entry_symbol",
				mutate: func(a *LoadedExecutableArtifact) {
					a.EntrySymbol = "mk_wrong_symbol"
				},
			},
			{
				name: "block_threads",
				mutate: func(a *LoadedExecutableArtifact) {
					a.BlockThreads = 512
				},
			},
			{
				name: "shared_mem_bytes",
				mutate: func(a *LoadedExecutableArtifact) {
					a.SharedMemBytes = 16384
				},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				store, key, baseEntry, winEntry := makeStoreWithFallback(t)
				loaded := LoadedExecutableArtifact{
					CandidateID:    winEntry.CandidateID,
					EntrySymbol:    winEntry.EntrySymbol,
					CUDASource:     winSrc,
					PTXImage:       winPTX,
					BlockThreads:   winEntry.BlockThreads,
					SharedMemBytes: winEntry.SharedMemBytes,
				}
				tc.mutate(&loaded)

				ver, err := store.VerifyAndBindLoadedExecutable(key, loaded, true)
				if !errors.Is(err, ErrCachedExecutableMismatch) {
					t.Fatalf("%s: expected ErrCachedExecutableMismatch, got %v", tc.name, err)
				}
				if ver.Verified {
					t.Fatalf("%s: expected Verified=false", tc.name)
				}
				if !ver.RolledBackToFallback {
					t.Fatalf("%s: expected RolledBackToFallback=true", tc.name)
				}
				if ver.ActiveEntry.CandidateID != baseEntry.CandidateID {
					t.Errorf("%s: ActiveEntry.CandidateID = %q, want %q", tc.name, ver.ActiveEntry.CandidateID, baseEntry.CandidateID)
				}
			})
		}
	})

	t.Run("TamperedCUDASourceRejected", func(t *testing.T) {
		store, key, _, winEntry := makeStoreWithFallback(t)
		loaded := LoadedExecutableArtifact{
			CandidateID:    winEntry.CandidateID,
			EntrySymbol:    winEntry.EntrySymbol,
			CUDASource:     winSrc + "\n// modified source",
			PTXImage:       winPTX,
			BlockThreads:   winEntry.BlockThreads,
			SharedMemBytes: winEntry.SharedMemBytes,
		}

		ver, err := store.VerifyAndBindLoadedExecutable(key, loaded, false)
		if !errors.Is(err, ErrCachedExecutableMismatch) {
			t.Fatalf("expected ErrCachedExecutableMismatch on tampered source, got %v", err)
		}
		if ver.Verified {
			t.Fatal("expected Verified=false on tampered source")
		}
		if ver.RolledBackToFallback {
			t.Fatal("expected RolledBackToFallback=false when autoRollback=false")
		}
	})
}

func TestWithBoundCUDAContext(t *testing.T) {
	before := CurrentCUDAContextStats()
	var insideDepth int64

	err := WithBoundCUDAContext(0, func() error {
		st := CurrentCUDAContextStats()
		insideDepth = st.ActiveDepth
		return nil
	})
	if err != nil {
		t.Fatalf("WithBoundCUDAContext(0) unexpected error: %v", err)
	}
	if insideDepth < 1 {
		t.Errorf("expected ActiveDepth >= 1 inside callback, got %d", insideDepth)
	}

	after := CurrentCUDAContextStats()
	if after.BoundCalls != before.BoundCalls+1 {
		t.Errorf("BoundCalls = %d, want %d", after.BoundCalls, before.BoundCalls+1)
	}
	if after.UnboundCalls != before.UnboundCalls+1 {
		t.Errorf("UnboundCalls = %d, want %d", after.UnboundCalls, before.UnboundCalls+1)
	}
	if after.ActiveDepth != before.ActiveDepth {
		t.Errorf("ActiveDepth = %d, want %d", after.ActiveDepth, before.ActiveDepth)
	}

	// Verify bind/unbind balance is preserved when callback returns an error.
	sentinel := errors.New("simulated callback failure")
	err = WithBoundCUDAContext(0, func() error {
		return sentinel
	})
	if !errors.Is(err, sentinel) {
		t.Fatalf("expected sentinel error, got %v", err)
	}
	afterErr := CurrentCUDAContextStats()
	if afterErr.BoundCalls != after.BoundCalls+1 || afterErr.UnboundCalls != after.UnboundCalls+1 {
		t.Errorf("stats after error = %+v, want BoundCalls=%d UnboundCalls=%d",
			afterErr, after.BoundCalls+1, after.UnboundCalls+1)
	}
	if afterErr.ActiveDepth != before.ActiveDepth {
		t.Errorf("ActiveDepth after error = %d, want %d", afterErr.ActiveDepth, before.ActiveDepth)
	}
}

func TestComputeRepeatedTimingSummary(t *testing.T) {
	cand := []float64{38.0, 39.0, 38.5, 37.5, 39.5}
	base := []float64{62.0, 64.0, 63.0, 61.5, 63.5}

	sum := ComputeRepeatedTimingSummary(cand, base)
	if sum.Samples != 5 {
		t.Fatalf("Samples = %d, want 5", sum.Samples)
	}
	if sum.MinUs != 37.5 || sum.MaxUs != 39.5 {
		t.Errorf("MinUs=%v MaxUs=%v, want 37.5, 39.5", sum.MinUs, sum.MaxUs)
	}
	if math.Abs(sum.MedianUs-38.5) > 1e-6 {
		t.Errorf("MedianUs = %v, want 38.5", sum.MedianUs)
	}
	if math.Abs(sum.BaselineMedianUs-63.0) > 1e-6 {
		t.Errorf("BaselineMedianUs = %v, want 63.0", sum.BaselineMedianUs)
	}
	if sum.IQRUs <= 0 || sum.StdDevUs <= 0 {
		t.Errorf("expected positive IQRUs (%v) and StdDevUs (%v)", sum.IQRUs, sum.StdDevUs)
	}
	if sum.SpeedupVsBaseline <= 1.5 {
		t.Errorf("SpeedupVsBaseline = %v, want > 1.5", sum.SpeedupVsBaseline)
	}
	if sum.CandidateWins != 5 {
		t.Errorf("CandidateWins = %d, want 5", sum.CandidateWins)
	}
	if math.Abs(sum.SignTestPValue-0.03125) > 1e-6 {
		t.Errorf("SignTestPValue = %v, want 0.03125", sum.SignTestPValue)
	}
	if !sum.IsStatisticallyFaster {
		t.Errorf("expected IsStatisticallyFaster=true, got false")
	}

	// Negative control: slower candidate must not be marked statistically faster.
	slower := ComputeRepeatedTimingSummary(base, cand)
	if slower.IsStatisticallyFaster {
		t.Errorf("expected slower candidate IsStatisticallyFaster=false, got true")
	}
	if slower.CandidateWins != 0 {
		t.Errorf("slower CandidateWins = %d, want 0", slower.CandidateWins)
	}
}
