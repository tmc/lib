package qwen35

import (
	"math"
	"strings"
	"testing"
)

const sampleLMHeadPTX = `.version 9.5
.target sm_121a
.address_size 64
.visible .entry qwen35_gemv_bf16_b1(
	.param .u64 p_w,
	.param .u64 p_x,
	.param .u64 p_y,
	.param .u32 p_rows,
	.param .u32 p_cols
) {
	.reg .pred %p<6>;
	.reg .b32 %r<16>;
	.reg .b64 %rd<6>;
	ld.param.b64 %rd0, [p_w];
	ld.param.b64 %rd1, [p_x];
	ld.param.b64 %rd2, [p_y];
	ld.param.b32 %r1, [p_rows];
	ld.param.b32 %r2, [p_cols];
	mov.u32 %r3, %tid.x;
	shr.u32 %r4, %r3, 5;
	and.b32 %r5, %r3, 31;
	mov.u32 %r6, %ctaid.x;
	shl.b32 %r7, %r6, 2;
	add.s32 %r8, %r7, %r4;
	setp.ge.s32 %p1, %r8, %r1;
	@%p1 bra $L_exit;
	mov.b32 %r9, 0f00000000;
	shfl.sync.down.b32 %r10|%p2, %r9, 16, 31, -1;
	add.f32 %r9, %r9, %r10;
	shfl.sync.down.b32 %r11|%p3, %r9, 8, 31, -1;
	add.f32 %r9, %r9, %r11;
	shfl.sync.down.b32 %r12|%p4, %r9, 1, 31, -1;
	add.f32 %r9, %r9, %r12;
	setp.ne.b32 %p5, %r5, 0;
	@%p5 bra $L_exit;
	st.global.b32 [%rd2], %r9;
$L_exit:
	ret;
}
`

func TestVerifyLMHeadPTX(t *testing.T) {
	t.Run("positive_warp_reduction", func(t *testing.T) {
		proof, err := VerifyLMHeadPTX([]byte(sampleLMHeadPTX), "qwen35_gemv_bf16_b1", 1024, 5120, 256, 128)
		if err != nil {
			t.Fatalf("VerifyLMHeadPTX failed: %v", err)
		}
		if !proof.ReductionChecked || proof.WarpSyncs != 3 || proof.LayoutEventsCTA0 != 12 || proof.LayoutEventsLast != 12 {
			t.Fatalf("unexpected proof: %+v", proof)
		}
	})

	t.Run("negative_divergent_shfl_rejected", func(t *testing.T) {
		bad := strings.Replace(sampleLMHeadPTX,
			"\tst.global.b32 [%rd2], %r9;\n",
			"\tshfl.sync.down.b32 %r12|%p4, %r9, 1, 31, -1;\n\tst.global.b32 [%rd2], %r9;\n", 1)
		if _, err := VerifyLMHeadPTX([]byte(bad), "qwen35_gemv_bf16_b1", 1024, 5120, 256, 128); err == nil {
			t.Fatal("expected rejection for lane-divergent shfl.sync")
		}
	})

	t.Run("negative_partial_mask_rejected", func(t *testing.T) {
		bad := strings.Replace(sampleLMHeadPTX,
			"shfl.sync.down.b32 %r10|%p2, %r9, 16, 31, -1;",
			"shfl.sync.down.b32 %r10|%p2, %r9, 16, 31, 65535;", 1)
		if _, err := VerifyLMHeadPTX([]byte(bad), "qwen35_gemv_bf16_b1", 1024, 5120, 256, 128); err == nil {
			t.Fatal("expected rejection for partial shfl.sync mask")
		}
	})

	t.Run("negative_non_warp_multiple_block_rejected", func(t *testing.T) {
		if _, err := VerifyLMHeadPTX([]byte(sampleLMHeadPTX), "qwen35_gemv_bf16_b1", 1024, 5120, 256, 48); err == nil {
			t.Fatal("expected rejection for blockX not a multiple of 32")
		}
	})
}

func TestValidateLMHeadCanary(t *testing.T) {
	ref := []float32{0.1, 2.5, -0.3, 1.2}
	if diff, rIdx, gIdx, err := ValidateLMHeadCanary(ref, []float32{0.1, 2.5005, -0.3, 1.2}, 1e-3); err != nil || rIdx != 1 || gIdx != 1 || diff > 1e-3 {
		t.Fatalf("expected valid canary, got diff=%g ref=%d got=%d err=%v", diff, rIdx, gIdx, err)
	}
	if _, _, _, err := ValidateLMHeadCanary(ref, []float32{0.1, float32(math.NaN()), -0.3, 1.2}, 1e-3); err == nil {
		t.Fatal("expected NaN rejection")
	}
	if _, _, _, err := ValidateLMHeadCanary(ref, []float32{0.1, 2.5, -0.3, 3.0}, 1e-3); err == nil {
		t.Fatal("expected argmax mismatch rejection")
	}
	if _, _, _, err := ValidateLMHeadCanary(ref, []float32{0.1, 2.52, -0.3, 1.2}, 1e-3); err == nil {
		t.Fatal("expected tolerance violation rejection")
	}
	if _, _, _, err := ValidateLMHeadCanary([]float32{0, 0, 0, 0}, []float32{0, 0, 0, 0}, 1e-3); err == nil {
		t.Fatal("expected degenerate all-zero reference logits rejection")
	}
}

func TestValidateLMHeadCanaryInput(t *testing.T) {
	if err := ValidateLMHeadCanaryInput([]float32{0.05, -0.02, 0.1}); err != nil {
		t.Fatalf("expected valid canary input, got %v", err)
	}
	if err := ValidateLMHeadCanaryInput(nil); err == nil {
		t.Fatal("expected empty input rejection")
	}
	if err := ValidateLMHeadCanaryInput([]float32{0, 0, 0, 0}); err == nil {
		t.Fatal("expected all-zero input rejection")
	}
	if err := ValidateLMHeadCanaryInput([]float32{1e-9, -1e-9}); err == nil {
		t.Fatal("expected near-zero input rejection")
	}
	if err := ValidateLMHeadCanaryInput([]float32{0.1, float32(math.NaN())}); err == nil {
		t.Fatal("expected NaN input rejection")
	}
}
