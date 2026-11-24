package advise

import (
	"strings"
	"testing"
)

func TestAuditWaveQuantization(t *testing.T) {
	t.Run("fewer CTAs than SMs on GB300 hints split-KV attention", func(t *testing.T) {
		cap := streamCapture([]timedKernel{
			{name: "flash_attn_decode_kernel", durNs: 8_000_000, grid: "128,1,1"},
			{name: "rmsnorm_kernel", durNs: 1_000_000, grid: "320,1,1"},
		}, 500, 160)
		cap.SystemInfo.SMArch = "sm_103"

		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		var found *Item
		for i := range rep.Items {
			if rep.Items[i].Rule == "wave-quantization" {
				found = &rep.Items[i]
				break
			}
		}
		if found == nil {
			t.Fatalf("expected wave-quantization finding for 128-CTA kernel on 160 SMs; items=%+v", rep.Items)
		}
		if found.Location.Kernel != "flash_attn_decode_kernel" {
			t.Errorf("kernel = %q, want flash_attn_decode_kernel", found.Location.Kernel)
		}
		if !strings.Contains(strings.ToLower(found.ActionableRecommendation), "split-kv") {
			t.Errorf("recommendation %q should hint split-KV attention", found.ActionableRecommendation)
		}
	})

	t.Run("partial last wave on MoE kernel hints parallel experts", func(t *testing.T) {
		// 160 SMs, 1 block/SM -> waveCapacity=160. 200 CTAs -> 2 waves, tail=40/160 (25% < 50%), wasted=120/320 (37.5% >= 25%).
		cap := streamCapture([]timedKernel{
			{name: "moe_expert_grouped_gemm", durNs: 8_000_000, grid: "200,1,1"},
			{name: "small_cold_kernel", durNs: 100_000, grid: "16,1,1"},
		}, 500, 160)
		cap.SystemInfo.SMArch = "sm_103"

		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		var foundMoE, foundCold bool
		for _, it := range rep.Items {
			if it.Rule != "wave-quantization" {
				continue
			}
			if it.Location.Kernel == "moe_expert_grouped_gemm" {
				foundMoE = true
				if !strings.Contains(strings.ToLower(it.ActionableRecommendation), "moe") {
					t.Errorf("recommendation %q should hint parallel MoE experts", it.ActionableRecommendation)
				}
			}
			if it.Location.Kernel == "small_cold_kernel" {
				foundCold = true
			}
		}
		if !foundMoE {
			t.Fatalf("expected wave-quantization finding for moe_expert_grouped_gemm; items=%+v", rep.Items)
		}
		if foundCold {
			t.Fatalf("cold kernel (<5%% share) must not trigger wave-quantization")
		}
	})

	t.Run("full wave multiple does NOT trigger wave-quantization", func(t *testing.T) {
		cap := streamCapture([]timedKernel{
			{name: "well_sized_gemm", durNs: 8_000_000, grid: "320,1,1"},
		}, 500, 160)
		cap.SystemInfo.SMArch = "sm_103"

		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		for _, it := range rep.Items {
			if it.Rule == "wave-quantization" {
				t.Fatalf("unexpected wave-quantization for exact 2-wave grid: %+v", it)
			}
		}
	})
}
