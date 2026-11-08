package cudacache_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacache"
	"github.com/tmc/lib/nvidia/x/cudakernel"
)

func newLoadedVerifyTestArtifact(t *testing.T, entry, target string, jit cudakernel.JITOptions) *cudakernel.Artifact {
	t.Helper()
	schema, err := cudakernel.NewSchema(cudakernel.Param{Name: "ptr", Type: "ptr", IsPointer: true})
	if err != nil {
		t.Fatalf("NewSchema: %v", err)
	}
	raw := []byte(".version 8.5\n.target " + target + "\n.address_size 64\n.visible .entry " + entry + "(.param .u64 ptr) {\n\tret;\n}\n")
	art, err := cudakernel.NewArtifact(
		cudakernel.KindPTX,
		raw,
		entry,
		schema,
		target,
		cudakernel.WithJIT(jit),
	)
	if err != nil {
		t.Fatalf("NewArtifact: %v", err)
	}
	return art
}

func TestVerifyLoadedArtifact(t *testing.T) {
	jit := cudakernel.JITOptions{
		ThreadsPerBlock: 256,
		MaxRegisters:    64,
	}
	cached := newLoadedVerifyTestArtifact(t, "llama_rmsnorm_f16", "sm_90a", jit)
	raw := cached.Bytes()
	sum := sha256.Sum256(raw)
	oracleDigest := hex.EncodeToString(sum[:])

	validSummary := cudacache.LoadedModuleSummary{
		Kind:       cudakernel.KindPTX,
		RawImage:   raw,
		EntryPoint: "llama_rmsnorm_f16",
		Target:     "sm_90a",
		Launch: cudacache.LaunchContract{
			BlockThreads:          [3]uint32{256, 1, 1},
			DynamicSharedMemBytes: 4096,
			MaxRegisters:          64,
		},
	}

	report, err := cudacache.VerifyLoadedArtifact(cached, validSummary)
	if err != nil {
		t.Fatalf("VerifyLoadedArtifact valid: %v", err)
	}
	if !report.Verified {
		t.Fatalf("report.Verified = false, want true")
	}
	if report.ExpectedDigest != oracleDigest || report.LoadedDigest != oracleDigest {
		t.Fatalf("digest mismatch: expected=%q loaded=%q oracle=%q", report.ExpectedDigest, report.LoadedDigest, oracleDigest)
	}
	if report.ActiveArtifact != cached {
		t.Fatalf("report.ActiveArtifact = %p, want %p", report.ActiveArtifact, cached)
	}
	if report.UsedFallback {
		t.Fatalf("report.UsedFallback = true, want false")
	}

	tamperedRaw := append([]byte(nil), raw...)
	tamperedRaw[len(tamperedRaw)-2] ^= 0xff

	tests := []struct {
		name    string
		cached  *cudakernel.Artifact
		loaded  cudacache.LoadedModuleSummary
		wantErr error
	}{
		{
			name:    "nil_cached_artifact",
			cached:  nil,
			loaded:  validSummary,
			wantErr: cudacache.ErrCorruptArtifact,
		},
		{
			name:   "empty_raw_image",
			cached: cached,
			loaded: func() cudacache.LoadedModuleSummary {
				s := validSummary
				s.RawImage = nil
				return s
			}(),
			wantErr: cudacache.ErrCorruptArtifact,
		},
		{
			name:   "byte_tampering_raw_image",
			cached: cached,
			loaded: func() cudacache.LoadedModuleSummary {
				s := validSummary
				s.RawImage = tamperedRaw
				return s
			}(),
			wantErr: cudacache.ErrCorruptArtifact,
		},
		{
			name:   "kind_mismatch",
			cached: cached,
			loaded: func() cudacache.LoadedModuleSummary {
				s := validSummary
				s.Kind = cudakernel.KindCUBIN
				return s
			}(),
			wantErr: cudacache.ErrCorruptArtifact,
		},
		{
			name:   "entry_symbol_mismatch",
			cached: cached,
			loaded: func() cudacache.LoadedModuleSummary {
				s := validSummary
				s.EntryPoint = "wrong_entry_symbol"
				return s
			}(),
			wantErr: cudacache.ErrCorruptArtifact,
		},
		{
			name:   "target_architecture_incompatibility",
			cached: cached,
			loaded: func() cudacache.LoadedModuleSummary {
				s := validSummary
				s.Target = "sm_100a"
				return s
			}(),
			wantErr: cudacache.ErrIncompatibleTarget,
		},
		{
			name:   "launch_block_threads_mismatch",
			cached: cached,
			loaded: func() cudacache.LoadedModuleSummary {
				s := validSummary
				s.Launch.BlockThreads = [3]uint32{128, 1, 1}
				return s
			}(),
			wantErr: cudacache.ErrCorruptArtifact,
		},
		{
			name:   "launch_max_registers_exceeded",
			cached: cached,
			loaded: func() cudacache.LoadedModuleSummary {
				s := validSummary
				s.Launch.MaxRegisters = 96
				return s
			}(),
			wantErr: cudacache.ErrCorruptArtifact,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rep, err := cudacache.VerifyLoadedArtifact(tc.cached, tc.loaded)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("VerifyLoadedArtifact(%s) err = %v, want errors.Is(_, %v)", tc.name, err, tc.wantErr)
			}
			if rep.Verified {
				t.Fatalf("VerifyLoadedArtifact(%s) Verified = true on error", tc.name)
			}
			if rep.Reason == "" {
				t.Fatalf("VerifyLoadedArtifact(%s) Reason is empty on error", tc.name)
			}
		})
	}
}

func TestGetAndVerifyLoaded(t *testing.T) {
	ctx := context.Background()
	cache, err := cudacache.New(cudacache.Config{RootDir: t.TempDir()})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	jit := cudakernel.JITOptions{
		ThreadsPerBlock: 128,
		MaxRegisters:    48,
	}
	primary := newLoadedVerifyTestArtifact(t, "megakernel_step", "sm_90a", jit)
	fallback := newLoadedVerifyTestArtifact(t, "megakernel_fallback_bucket", "sm_90a", cudakernel.JITOptions{
		ThreadsPerBlock: 128,
		MaxRegisters:    32,
	})

	const key = "megakernel_step_sm90a"
	if err := cache.PutArtifact(ctx, key, primary); err != nil {
		t.Fatalf("PutArtifact: %v", err)
	}

	validLoaded := cudacache.LoadedModuleSummary{
		Kind:       cudakernel.KindPTX,
		RawImage:   primary.Bytes(),
		EntryPoint: "megakernel_step",
		Target:     "sm_90a",
		Launch: cudacache.LaunchContract{
			BlockThreads: [3]uint32{64, 2, 1},
			MaxRegisters: 48,
		},
	}

	// 1. Exact match succeeds without activating fallback.
	rep, err := cache.GetAndVerifyLoaded(ctx, key, validLoaded, fallback)
	if err != nil {
		t.Fatalf("GetAndVerifyLoaded exact match: %v", err)
	}
	if !rep.Verified {
		t.Fatalf("Verified = false, want true")
	}
	if rep.UsedFallback {
		t.Fatalf("UsedFallback = true, want false")
	}
	if rep.ActiveArtifact == nil || rep.ActiveArtifact.Digest() != primary.Digest() {
		t.Fatalf("ActiveArtifact digest = %v, want %s", rep.ActiveArtifact, primary.Digest())
	}

	// 2. Byte tampering in loaded.RawImage rejects with ErrCorruptArtifact and activates fallback.
	tampered := validLoaded
	tamperedBytes := primary.Bytes()
	tamperedBytes[0] ^= 0x01
	tampered.RawImage = tamperedBytes

	rep, err = cache.GetAndVerifyLoaded(ctx, key, tampered, fallback)
	if !errors.Is(err, cudacache.ErrCorruptArtifact) {
		t.Fatalf("GetAndVerifyLoaded tampered err = %v, want ErrCorruptArtifact", err)
	}
	if rep.Verified {
		t.Fatalf("Verified = true on tampered image")
	}
	if !rep.UsedFallback {
		t.Fatalf("UsedFallback = false, want true when fallback supplied")
	}
	if rep.ActiveArtifact != fallback {
		t.Fatalf("ActiveArtifact = %p, want fallback %p", rep.ActiveArtifact, fallback)
	}
	if rep.CacheKey != key {
		t.Fatalf("CacheKey = %q, want %q", rep.CacheKey, key)
	}
	if rep.ExpectedDigest != primary.Digest() {
		t.Fatalf("ExpectedDigest = %q, want %q", rep.ExpectedDigest, primary.Digest())
	}
	if rep.LoadedDigest == "" || rep.LoadedDigest == rep.ExpectedDigest {
		t.Fatalf("LoadedDigest = %q, want non-empty digest distinct from %q", rep.LoadedDigest, rep.ExpectedDigest)
	}

	// 3. Missing cache key activates fallback alongside ErrNotFound.
	rep, err = cache.GetAndVerifyLoaded(ctx, "missing_key", validLoaded, fallback)
	if !errors.Is(err, cudacache.ErrNotFound) {
		t.Fatalf("GetAndVerifyLoaded missing_key err = %v, want ErrNotFound", err)
	}
	if !rep.UsedFallback || rep.ActiveArtifact != fallback {
		t.Fatalf("missing_key fallback: UsedFallback=%v ActiveArtifact=%p, want true and %p", rep.UsedFallback, rep.ActiveArtifact, fallback)
	}

	// 4. Nil fallback leaves UsedFallback false and ActiveArtifact nil on error.
	rep, err = cache.GetAndVerifyLoaded(ctx, key, tampered, nil)
	if !errors.Is(err, cudacache.ErrCorruptArtifact) {
		t.Fatalf("GetAndVerifyLoaded nil fallback err = %v, want ErrCorruptArtifact", err)
	}
	if rep.UsedFallback || rep.ActiveArtifact != nil {
		t.Fatalf("nil fallback: UsedFallback=%v ActiveArtifact=%v, want false and nil", rep.UsedFallback, rep.ActiveArtifact)
	}
}
