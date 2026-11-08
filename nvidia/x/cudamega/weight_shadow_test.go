package cudamega_test

import (
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func TestWeightShadowConfigValidate(t *testing.T) {
	tests := []struct {
		name      string
		cfg       cudamega.WeightShadowConfig
		wantBytes int
		wantTotal int
		wantErr   bool
	}{
		{
			name: "valid fp32 ping-pong",
			cfg: cudamega.WeightShadowConfig{
				FuncPrefix:  "cudamega_shadow",
				TotalParams: 117344,
				ElemBytes:   4,
				Banks:       2,
			},
			wantBytes: 469376,
			wantTotal: 938752,
		},
		{
			name: "valid bf16 ping-pong",
			cfg: cudamega.WeightShadowConfig{
				FuncPrefix:  "_shadow_bf16_0",
				TotalParams: 1024,
				ElemBytes:   2,
				Banks:       2,
			},
			wantBytes: 2048,
			wantTotal: 4096,
		},
		{
			name: "empty prefix",
			cfg: cudamega.WeightShadowConfig{
				FuncPrefix:  "",
				TotalParams: 64,
				ElemBytes:   4,
				Banks:       2,
			},
			wantErr: true,
		},
		{
			name: "invalid prefix leading digit",
			cfg: cudamega.WeightShadowConfig{
				FuncPrefix:  "9shadow",
				TotalParams: 64,
				ElemBytes:   4,
				Banks:       2,
			},
			wantErr: true,
		},
		{
			name: "invalid prefix punctuation",
			cfg: cudamega.WeightShadowConfig{
				FuncPrefix:  "cudamega-shadow",
				TotalParams: 64,
				ElemBytes:   4,
				Banks:       2,
			},
			wantErr: true,
		},
		{
			name: "non-positive params",
			cfg: cudamega.WeightShadowConfig{
				FuncPrefix:  "cudamega_shadow",
				TotalParams: 0,
				ElemBytes:   4,
				Banks:       2,
			},
			wantErr: true,
		},
		{
			name: "invalid elem bytes",
			cfg: cudamega.WeightShadowConfig{
				FuncPrefix:  "cudamega_shadow",
				TotalParams: 64,
				ElemBytes:   8,
				Banks:       2,
			},
			wantErr: true,
		},
		{
			name: "invalid bank count",
			cfg: cudamega.WeightShadowConfig{
				FuncPrefix:  "cudamega_shadow",
				TotalParams: 64,
				ElemBytes:   4,
				Banks:       3,
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cfg.Validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("Validate() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantErr {
				if _, err := cudamega.NewWeightShadowRing(tc.cfg); err == nil {
					t.Fatalf("NewWeightShadowRing succeeded on invalid config")
				}
				if _, err := cudamega.EmitWeightShadowSource(tc.cfg); err == nil {
					t.Fatalf("EmitWeightShadowSource succeeded on invalid config")
				}
				return
			}
			if got := tc.cfg.BankBytes(); got != tc.wantBytes {
				t.Errorf("BankBytes() = %d, want %d", got, tc.wantBytes)
			}
			if got := tc.cfg.TotalShadowBytes(); got != tc.wantTotal {
				t.Errorf("TotalShadowBytes() = %d, want %d", got, tc.wantTotal)
			}
		})
	}
}

func TestWeightShadowRingPingPongAndNoTearing(t *testing.T) {
	cfg := cudamega.WeightShadowConfig{
		FuncPrefix:  "cudamega_shadow",
		TotalParams: 256,
		ElemBytes:   4,
		Banks:       2,
	}
	ring, err := cudamega.NewWeightShadowRing(cfg)
	if err != nil {
		t.Fatalf("NewWeightShadowRing: %v", err)
	}

	if got := ring.ActiveReadBank(); got != 0 {
		t.Fatalf("initial ActiveReadBank() = %d, want 0", got)
	}
	if got := ring.StagingWriteBank(); got != 1 {
		t.Fatalf("initial StagingWriteBank() = %d, want 1", got)
	}

	// Verify input validation on PublishStep.
	if _, _, err := ring.PublishStep(make([]float32, 10)); err == nil {
		t.Fatalf("PublishStep with wrong length succeeded")
	}
	bad := make([]float32, cfg.TotalParams)
	bad[3] = float32(math.NaN())
	if _, _, err := ring.PublishStep(bad); err == nil {
		t.Fatalf("PublishStep with NaN succeeded")
	}

	// Sequential ping-pong publication checks.
	for step := uint32(1); step <= 6; step++ {
		wantStaging := int(step & 1)
		if got := ring.StagingWriteBank(); got != wantStaging {
			t.Fatalf("step %d pre-publish StagingWriteBank() = %d, want %d", step, got, wantStaging)
		}
		weights := make([]float32, cfg.TotalParams)
		for i := range weights {
			weights[i] = float32(step)*1000.0 + float32(i)
		}
		newEpoch, bank, err := ring.PublishStep(weights)
		if err != nil {
			t.Fatalf("PublishStep(%d): %v", step, err)
		}
		if newEpoch != step {
			t.Fatalf("newEpoch = %d, want %d", newEpoch, step)
		}
		if bank != wantStaging {
			t.Fatalf("bank = %d, want %d", bank, wantStaging)
		}
		if got := ring.ActiveReadBank(); got != bank {
			t.Fatalf("ActiveReadBank() = %d, want %d", got, bank)
		}

		snapEpoch, snapBank, snap := ring.AcquireSnapshot()
		if snapEpoch != step || snapBank != bank {
			t.Fatalf("AcquireSnapshot() = (epoch=%d, bank=%d), want (%d, %d)", snapEpoch, snapBank, step, bank)
		}
		for i, v := range snap {
			want := float32(step)*1000.0 + float32(i)
			if v != want {
				t.Fatalf("snap[%d] = %v, want %v", i, v, want)
			}
		}
	}

	// Concurrent writer + multiple serving readers: verify zero torn reads.
	const totalSteps = 200
	const numReaders = 4
	var wg sync.WaitGroup
	done := make(chan struct{})

	for r := 0; r < numReaders; r++ {
		wg.Add(1)
		go func(readerID int) {
			defer wg.Done()
			for {
				select {
				case <-done:
					return
				default:
				}
				_, _, snap := ring.AcquireSnapshot()
				base := snap[0]
				for i, v := range snap {
					want := base + float32(i)
					if v != want {
						t.Errorf("reader %d observed torn snapshot at index %d: got %v, want %v (base=%v)",
							readerID, i, v, want, base)
						return
					}
				}
			}
		}(r)
	}

	for step := 7; step < 7+totalSteps; step++ {
		weights := make([]float32, cfg.TotalParams)
		for i := range weights {
			weights[i] = float32(step)*1000.0 + float32(i)
		}
		if _, _, err := ring.PublishStep(weights); err != nil {
			t.Fatalf("concurrent PublishStep(%d): %v", step, err)
		}
	}
	close(done)
	wg.Wait()
}

func TestEmitWeightShadowSource(t *testing.T) {
	cfg := cudamega.WeightShadowConfig{
		FuncPrefix:  "cudamega_shadow",
		TotalParams: 117344,
		ElemBytes:   4,
		Banks:       2,
	}
	src, err := cudamega.EmitWeightShadowSource(cfg)
	if err != nil {
		t.Fatalf("EmitWeightShadowSource: %v", err)
	}

	wantSubstrings := []string{
		"__device__ __forceinline__ uint32_t cudamega_shadow_acquire_read_bank(uint32_t* epoch_ptr)",
		"return atomicAdd(epoch_ptr, 0u) & 1u;",
		"__device__ __forceinline__ uint32_t cudamega_shadow_staging_write_bank(const uint32_t* epoch_ptr)",
		"return (*epoch_ptr + 1u) & 1u;",
		"__device__ __forceinline__ uint32_t cudamega_shadow_publish_epoch(uint32_t* epoch_ptr)",
		"__threadfence();",
		"return atomicAdd(epoch_ptr, 1u) + 1u;",
		"__device__ __forceinline__ const float* cudamega_shadow_select_bank_f32(const float* base_two_banks, uint32_t bank)",
		"return base_two_banks + (size_t)bank * 117344;",
	}
	for _, sub := range wantSubstrings {
		if !strings.Contains(src, sub) {
			t.Errorf("EmitWeightShadowSource missing %q in:\n%s", sub, src)
		}
	}
}
