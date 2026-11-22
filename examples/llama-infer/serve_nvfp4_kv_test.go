//go:build !tpu

package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/nn/kvquant"
)

func TestNVFP4KVLayoutAndCapacity(t *testing.T) {
	for _, tc := range []struct {
		hd                             int
		wantPage                       int64
		wantKD, wantKS, wantVD, wantVS int64
	}{
		{64, 4608, 0, 2048, 2304, 4352},
		{128, 9216, 0, 4096, 4608, 8704},
	} {
		if got := nvfp4KVPageBytes(tc.hd); got != tc.wantPage {
			t.Errorf("nvfp4KVPageBytes(%d) = %d, want %d", tc.hd, got, tc.wantPage)
		}
		kd, ks, vd, vs := nvfp4KVPageOffsets(tc.hd)
		if kd != tc.wantKD || ks != tc.wantKS || vd != tc.wantVD || vs != tc.wantVS {
			t.Errorf("nvfp4KVPageOffsets(%d) = (%d,%d,%d,%d), want (%d,%d,%d,%d)",
				tc.hd, kd, ks, vd, vs, tc.wantKD, tc.wantKS, tc.wantVD, tc.wantVS)
		}
		for _, off := range []int64{kd, ks, vd, vs, tc.wantPage} {
			if off%256 != 0 {
				t.Errorf("head_dim=%d offset %d not 256-byte aligned", tc.hd, off)
			}
		}
	}

	// Llama-3.2-1B-Instruct: 16 layers, 8 KV heads, head_dim 64.
	for _, tc := range []struct {
		ctx       int
		wantRatio float64
		wantSlots int
		bf16Slots int
	}{
		{8192, 3.43, 64, 64},  // 74.5 MiB/slot -> capped at 64 under 16 GiB
		{32768, 3.52, 56, 16}, // 290.5 MiB/slot vs 1024 MiB/slot -> 56 vs 16 slots under 16 GiB
		{131072, 3.54, 14, 4}, // 1154.5 MiB/slot vs 4096 MiB/slot -> 14 vs 4 slots under 16 GiB
	} {
		cfg := ModelConfig{
			NumHiddenLayers:   16,
			NumAttentionHeads: 32,
			NumKeyValueHeads:  8,
			HiddenSize:        2048,
			MaxSeqLen:         tc.ctx,
		}
		bf16Bytes := serveKVBytesFor(cfg, 1, false)
		nvfp4Bytes := serveKVBytesFor(cfg, 1, true)
		ratio := float64(bf16Bytes) / float64(nvfp4Bytes)
		if ratio < tc.wantRatio {
			t.Errorf("ctx=%d compression ratio = %.3fx (bf16=%d, nvfp4=%d), want >= %.2fx",
				tc.ctx, ratio, bf16Bytes, nvfp4Bytes, tc.wantRatio)
		}
		serveCfg := Config{
			Dim:        cfg.HiddenSize,
			NumLayers:  cfg.NumHiddenLayers,
			NumHeads:   cfg.NumAttentionHeads,
			NumKVHeads: cfg.NumKeyValueHeads,
			HeadDim:    cfg.HeadDim(),
			MaxSeqLen:  tc.ctx,
		}
		bfSlots, err := effectiveServingSequencesFor(serveCfg, false)
		if err != nil {
			t.Fatalf("effectiveServingSequencesFor(bf16): %v", err)
		}
		nvSlots, err := effectiveServingSequencesFor(serveCfg, true)
		if err != nil {
			t.Fatalf("effectiveServingSequencesFor(nvfp4): %v", err)
		}
		if bfSlots != tc.bf16Slots || nvSlots != tc.wantSlots {
			t.Errorf("ctx=%d slots under 16 GiB cap: bf16=%d nvfp4=%d, want %d and %d",
				tc.ctx, bfSlots, nvSlots, tc.bf16Slots, tc.wantSlots)
		}
		t.Logf("ctx=%d: bf16=%.1f MiB/slot (%d slots) vs nvfp4=%.1f MiB/slot (%d slots), %.3fx memory ratio",
			tc.ctx, float64(bf16Bytes)/(1<<20), bfSlots, float64(nvfp4Bytes)/(1<<20), nvSlots, ratio)
	}
}

func TestNVFP4KVRefusals(t *testing.T) {
	// 1. Startup refusal when kv.nvfp4_enabled is combined with serve.prefix_cache
	// or other unsupported features.
	badCases := []struct {
		name      string
		bootstrap map[string]any
		want      string
	}{
		{
			name:      "prefix_cache",
			bootstrap: map[string]any{"kv.nvfp4_enabled": true, "serve.prefix_cache": true},
			want:      "serve.prefix_cache",
		},
		{
			name:      "tensor_parallel_2",
			bootstrap: map[string]any{"kv.nvfp4_enabled": true, "serve.tensor_parallel": 2},
			want:      "serve.tensor_parallel",
		},
		{
			name:      "megakernel",
			bootstrap: map[string]any{"kv.nvfp4_enabled": true, "serve.megakernel": true},
			want:      "serve.megakernel",
		},
		{
			name:      "pdl",
			bootstrap: map[string]any{"kv.nvfp4_enabled": true, "serve.pdl": true},
			want:      "serve.pdl",
		},
		{
			name:      "spec_ngram",
			bootstrap: map[string]any{"kv.nvfp4_enabled": true, "serve.spec_ngram": 1},
			want:      "serve.spec_ngram",
		},
		{
			name:      "green_decode_sms",
			bootstrap: map[string]any{"kv.nvfp4_enabled": true, "serve.green_decode_sms": "50%"},
			want:      "serve.green_decode_sms",
		},
	}
	for _, tc := range badCases {
		t.Run("startup/"+tc.name, func(t *testing.T) {
			_, err := servesettings.New(servesettings.Options{Bootstrap: tc.bootstrap})
			if err == nil {
				t.Fatalf("servesettings.New succeeded for %v, want refusal mentioning %q", tc.bootstrap, tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.want)
			}
		})
	}

	// 2. Live settings transition refusal: start cleanly with kv.nvfp4_enabled=true,
	// then attempt to enable serve.prefix_cache live via Apply.
	t.Run("live_transition/prefix_cache", func(t *testing.T) {
		mgr, err := servesettings.New(servesettings.Options{
			Bootstrap: map[string]any{"kv.nvfp4_enabled": true},
		})
		if err != nil {
			t.Fatalf("clean NVFP4 startup failed: %v", err)
		}
		if !mgr.Snapshot().Model.NVFP4KV {
			t.Fatal("Model.NVFP4KV = false, want true")
		}
		res := mgr.Apply(t.Context(), servesettings.Update{
			Layer:   "admin",
			Version: "test-prefix-on",
			Values:  map[string]any{"serve.prefix_cache": true},
		})
		if res.ACK {
			t.Fatal("live Apply enabling serve.prefix_cache ACKed under kv.nvfp4_enabled, want NACK")
		}
		if !strings.Contains(res.Error, "serve.prefix_cache") {
			t.Fatalf("live Apply error = %q, want substring serve.prefix_cache", res.Error)
		}
		if mgr.Snapshot().Prefill.PrefixCache {
			t.Fatal("serve.prefix_cache mutated to true after refused update")
		}
	})

	// 3. Shape and compute capability validation.
	t.Run("shape_and_sm", func(t *testing.T) {
		good := ModelConfig{NumAttentionHeads: 32, NumKeyValueHeads: 8, HiddenSize: 2048}
		if err := checkServeNVFP4Shape(good); err != nil {
			t.Errorf("good hd=64 group=4 rejected: %v", err)
		}
		good128 := ModelConfig{NumAttentionHeads: 32, NumKeyValueHeads: 4, HiddenSize: 4096}
		if err := checkServeNVFP4Shape(good128); err != nil {
			t.Errorf("good hd=128 group=8 rejected: %v", err)
		}
		badHD := ModelConfig{NumAttentionHeads: 8, NumKeyValueHeads: 2, HiddenSize: 768}
		if err := checkServeNVFP4Shape(badHD); err == nil {
			t.Error("hd=96 accepted, want error")
		}
		badGroup := ModelConfig{NumAttentionHeads: 32, NumKeyValueHeads: 2, HiddenSize: 2048}
		if err := checkServeNVFP4Shape(badGroup); err == nil {
			t.Error("group=16 accepted, want error")
		}
		// Qwen3-4B's geometry is supported; its QK-norm is not.
		qkNorm := ModelConfig{NumAttentionHeads: 32, NumKeyValueHeads: 8, HiddenSize: 2560, ExplicitHeadDim: 128}
		if err := checkServeNVFP4Shape(qkNorm); err != nil {
			t.Errorf("qwen3-4b geometry rejected: %v", err)
		}
		qkNorm.QKNorm = true
		if err := checkServeNVFP4Shape(qkNorm); err == nil || !strings.Contains(err.Error(), "qk_norm") {
			t.Errorf("qk_norm with nvfp4 kv: err = %v, want a qk_norm error", err)
		}
		if err := checkServeNVFP4ComputeCapability(12, 1); err != nil {
			t.Errorf("sm_121 rejected: %v", err)
		}
		if err := checkServeNVFP4ComputeCapability(9, 0); err == nil {
			t.Error("sm_90 accepted, want error")
		}
		if err := checkServeNVFP4ComputeCapability(10, 0); err == nil {
			t.Error("sm_100 accepted, want error")
		}
	})
}

func nvfp4F32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

func nvfp4I32Bytes(v []int32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(x))
	}
	return b
}

func nvfp4BF16ToF32(b []byte) []float32 {
	out := make([]float32, len(b)/2)
	for i := range out {
		u := uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16
		out[i] = math.Float32frombits(u)
	}
	return out
}

func nvfp4RelL2(got []float32, want []float64) float64 {
	var num, den float64
	for i := range got {
		d := float64(got[i]) - want[i]
		num += d * d
		den += want[i] * want[i]
	}
	if den == 0 {
		return math.Sqrt(num)
	}
	return math.Sqrt(num / den)
}

func nvfp4RelL2F32(got, want []float32) float64 {
	w64 := make([]float64, len(want))
	for i, v := range want {
		w64[i] = float64(v)
	}
	return nvfp4RelL2(got, w64)
}

func nvfp4RMSEF32(got, want []float32) float64 {
	var sum float64
	for i := range got {
		d := float64(got[i]) - float64(want[i])
		sum += d * d
	}
	return math.Sqrt(sum / float64(len(got)))
}

func readNVFP4KernelSource(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile("serve_nvfp4_kv.cu")
	if err != nil {
		t.Fatalf("read serve_nvfp4_kv.cu: %v", err)
	}
	return string(b)
}

func TestNVFP4KVHostEmuCodecMatchesKVQuant(t *testing.T) {
	src := readNVFP4KernelSource(t)

	for _, hd := range []int{64, 128} {
		t.Run(fmt.Sprintf("hd=%d", hd), func(t *testing.T) {
			const (
				nTok   = 64
				qH     = 4
				kvH    = 1
				layers = 1
				maxPg  = 1
				slotsN = 1
			)
			rng := rand.New(rand.NewPCG(42, uint64(hd)))
			qkvStride := (qH + 2*kvH) * hd
			qkv := make([]float32, nTok*qkvStride)
			kRef := make([]float32, nTok*hd)
			vRef := make([]float32, nTok*hd)

			// Populate edge cases in early rows and random Gaussian data in the rest.
			for p := 0; p < nTok; p++ {
				kRow := qkv[p*qkvStride+qH*hd : p*qkvStride+(qH+1)*hd]
				vRow := qkv[p*qkvStride+(qH+1)*hd : p*qkvStride+(qH+2)*hd]
				switch p {
				case 0:
					// All zeros + negative zero.
					for d := 0; d < hd; d++ {
						if d%2 == 1 {
							kRow[d] = math.Float32frombits(0x80000000)
							vRow[d] = math.Float32frombits(0x80000000)
						}
					}
				case 1:
					// E2M1 midpoints and saturation values.
					edges := []float32{0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -6.0}
					for d := 0; d < hd; d++ {
						kRow[d] = edges[d%len(edges)]
						vRow[d] = edges[(d+3)%len(edges)]
					}
				case 2:
					// Subnormal scale regime (tiny magnitudes near 2^-9).
					for d := 0; d < hd; d++ {
						kRow[d] = float32(rng.NormFloat64()) * 1e-3
						vRow[d] = float32(rng.NormFloat64()) * 1e-3
					}
				case 3:
					// Large single-channel outlier + large magnitude near E4M3 saturation.
					for d := 0; d < hd; d++ {
						kRow[d] = float32(rng.NormFloat64()) * 0.5
						vRow[d] = float32(rng.NormFloat64()) * 0.5
					}
					kRow[7] = 120.0
					vRow[11] = -3000.0
				default:
					for d := 0; d < hd; d++ {
						kRow[d] = float32(rng.NormFloat64()) * 1.5
						vRow[d] = float32(rng.NormFloat64()) * 1.2
					}
				}
				copy(kRef[p*hd:(p+1)*hd], kRow)
				copy(vRef[p*hd:(p+1)*hd], vRow)
			}

			invFreq := make([]float32, hd/2) // all zero => RoPE is exact identity
			slots := make([]int32, nTok)
			pos := make([]int32, nTok)
			for p := 0; p < nTok; p++ {
				pos[p] = int32(p)
			}
			slotMax := []int32{nTok - 1}
			pages := make([]byte, nvfp4KVPageBytes(hd))
			recent := make([]byte, 2*nvfp4KVRecentElems(slotsN, layers, kvH, hd))
			sink := make([]byte, 2*nvfp4KVSinkElems(slotsN, layers, kvH, hd))

			launch := fmt.Sprintf(`
				eg_emu_launch(dim3(%d), dim3(256), 0, ServeNVFP4RoPEStore,
					qkv, inv_freq, slots, pos, (const float*)nullptr, (const float*)nullptr,
					pages, sink, %d, %d, %d, %d, 0, %d, 0, 0);
				eg_emu_launch(dim3(%d, %d), dim3(64), 0, ServeNVFP4CommitV,
					qkv, slots, pos, slot_max, pages, recent,
					%d, %d, %d, %d, %d, 0, %d, 64, 0);
			`, nTok, qH, kvH, hd, maxPg, layers, slotsN, kvH, nTok, qH, kvH, hd, maxPg, layers)

			res, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
				Source: src,
				Launch: launch,
				Buffers: []hostemu.Buffer{
					{Name: "qkv", CType: "float", Data: nvfp4F32Bytes(qkv)},
					{Name: "inv_freq", CType: "float", Data: nvfp4F32Bytes(invFreq)},
					{Name: "slots", CType: "int", Data: nvfp4I32Bytes(slots)},
					{Name: "pos", CType: "int", Data: nvfp4I32Bytes(pos)},
					{Name: "slot_max", CType: "int", Data: nvfp4I32Bytes(slotMax)},
					{Name: "pages", CType: "uint8_t", Data: pages},
					{Name: "recent", CType: "uint16_t", Data: recent},
					{Name: "sink", CType: "uint16_t", Data: sink},
				},
			})
			if errors.Is(err, hostemu.ErrNoCompiler) {
				t.Skip("no host C++ compiler for cudahostemu")
			}
			if err != nil {
				t.Fatalf("hostemu.Run: %v", err)
			}

			gotPages := res["pages"]
			kdOff, ksOff, vdOff, vsOff := nvfp4KVPageOffsets(hd)

			// Verify K packed bytes and K scales bit-for-bit against kvquant.
			for p := 0; p < nTok; p++ {
				hk, err := kvquant.Hadamard(kRef[p*hd : (p+1)*hd])
				if err != nil {
					t.Fatal(err)
				}
				wantK, err := kvquant.QuantizeNVFP4Search(hk)
				if err != nil {
					t.Fatal(err)
				}
				gotKD := gotPages[kdOff+int64(p*(hd/2)) : kdOff+int64((p+1)*(hd/2))]
				gotKS := gotPages[ksOff+int64(p*(hd/16)) : ksOff+int64((p+1)*(hd/16))]
				if !bytes.Equal(gotKS, wantK.Scales) {
					t.Fatalf("pos %d K scales mismatch:\n got  %x\n want %x", p, gotKS, wantK.Scales)
				}
				if !bytes.Equal(gotKD, wantK.Packed) {
					t.Fatalf("pos %d K packed mismatch:\n got  %x\n want %x", p, gotKD, wantK.Packed)
				}
			}

			// Verify V^T packed bytes and scales bit-for-bit against kvquant.
			vCol := make([]float32, nTok)
			for d := 0; d < hd; d++ {
				for p := 0; p < nTok; p++ {
					vCol[p] = vRef[p*hd+d]
				}
				wantV, err := kvquant.QuantizeNVFP4(vCol)
				if err != nil {
					t.Fatal(err)
				}
				gotVD := gotPages[vdOff+int64(d*32) : vdOff+int64((d+1)*32)]
				gotVS := gotPages[vsOff+int64(d*4) : vsOff+int64((d+1)*4)]
				if !bytes.Equal(gotVS, wantV.Scales) {
					t.Fatalf("dim %d V^T scales mismatch:\n got  %x\n want %x", d, gotVS, wantV.Scales)
				}
				if !bytes.Equal(gotVD, wantV.Packed) {
					t.Fatalf("dim %d V^T packed mismatch:\n got  %x\n want %x", d, gotVD, wantV.Packed)
				}
			}
			t.Logf("hd=%d: 64-token page K (Hadamard+4/6) and V^T bit-exact with kvquant", hd)
		})
	}
}

func TestNVFP4KVHostEmuAttentionAndMutants(t *testing.T) {
	src := readNVFP4KernelSource(t)

	type attnCase struct {
		name      string
		kernel    string
		group, hd int
		nTok      int
		sinkTok   int
		recentTok int
		risingMax bool
		outlier   bool
		underflow bool
		mutant    int32
		wantFail  bool
		minMutErr float64
	}
	cases := []attnCase{
		// Exact single-page schedule (nTok=64): device must match kvquant.DecodeAttention to <= 0.005 (BF16 output rounding).
		{name: "decode_g4_hd64_exact64", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 64, sinkTok: 0, recentTok: 0},
		{name: "decode_g8_hd64_exact64", kernel: "ServeNVFP4DecodeAttention8_64", group: 8, hd: 64, nTok: 64, sinkTok: 0, recentTok: 0},
		{name: "decode_g4_hd128_exact64", kernel: "ServeNVFP4DecodeAttention4_128", group: 4, hd: 128, nTok: 64, sinkTok: 0, recentTok: 0},
		{name: "decode_g8_hd128_exact64", kernel: "ServeNVFP4DecodeAttention8_128", group: 8, hd: 128, nTok: 64, sinkTok: 0, recentTok: 0},
		// Multi-page rising-max schedule (mNew == tileMax per page): multi-warp merge matches kvquant.DecodeAttention to <= 0.005.
		{name: "decode_g4_hd64_rising128", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 128, sinkTok: 0, recentTok: 0, risingMax: true},
		// Multi-page random Gaussian, unaligned tail, and full hybrid (sink=16, recent=64).
		{name: "decode_g4_hd64_pure128", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 128, sinkTok: 0, recentTok: 0},
		{name: "decode_g4_hd64_pure_unaligned150", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 150, sinkTok: 0, recentTok: 0},
		{name: "decode_g4_hd64_hybrid_sink16_recent64", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 150, sinkTok: 16, recentTok: 64},
		// Clean controls paired 1:1 with each planted mutant on the exact same input.
		{name: "clean_outlier_control", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 64, sinkTok: 0, recentTok: 0, outlier: true},
		{name: "mutant_per_tensor_scale", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 64, sinkTok: 0, recentTok: 0, outlier: true, mutant: nvfp4MutantPerTensorScale, wantFail: true, minMutErr: 0.20},
		{name: "mutant_drop_residual_q", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 64, sinkTok: 0, recentTok: 0, mutant: nvfp4MutantDropResidualQ, wantFail: true, minMutErr: 0.04},
		{name: "mutant_off_by_one_block", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 128, sinkTok: 0, recentTok: 0, risingMax: true, mutant: nvfp4MutantOffByOneBlock, wantFail: true, minMutErr: 0.15},
		{name: "clean_underflow_control", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 256, sinkTok: 0, recentTok: 0, underflow: true},
		{name: "mutant_drop_prob_scale_c", kernel: "ServeNVFP4DecodeAttention4_64", group: 4, hd: 64, nTok: 256, sinkTok: 0, recentTok: 0, underflow: true, mutant: nvfp4MutantDropProbScaleC, wantFail: true, minMutErr: 0.10},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const (
				kvH    = 1
				layers = 1
				slotsN = 1
			)
			qH := tc.group * kvH
			hd := tc.hd
			nTok := tc.nTok
			maxPg := nvfp4KVPagesPerHead(nTok)
			qkvStride := (qH + 2*kvH) * hd
			rng := rand.New(rand.NewPCG(101, uint64(hd*17+tc.group*3+nTok)))

			qkv := make([]float32, nTok*qkvStride)
			kAll := make([]float32, nTok*hd)
			vAll := make([]float32, nTok*hd)

			for p := 0; p < nTok; p++ {
				qRow := qkv[p*qkvStride : p*qkvStride+qH*hd]
				kRow := qkv[p*qkvStride+qH*hd : p*qkvStride+(qH+1)*hd]
				vRow := qkv[p*qkvStride+(qH+1)*hd : p*qkvStride+(qH+2)*hd]
				for i := range qRow {
					qRow[i] = float32(rng.NormFloat64()) * 0.6
				}
				for d := 0; d < hd; d++ {
					kRow[d] = float32(rng.NormFloat64()) * 0.6
					vRow[d] = float32(rng.NormFloat64()) * 0.8
				}
				if tc.risingMax && p%64 == 0 {
					// Give each page a slightly higher aligned peak so mNew == tileMax per page.
					amp := float32(0.8 + 0.5*float64(p/64))
					for d := 0; d < hd; d++ {
						kRow[d] = amp
					}
				}
				if tc.outlier {
					// Put a huge V outlier at p=0 (low softmax weight via anti-aligned key)
					// and positive mean on V[1..63] so ||O|| is normal while per-tensor
					// page scaling wipes out blocks 1..3.
					if p == 0 {
						for d := 0; d < hd; d++ {
							kRow[d] = -1.5
						}
						vRow[0] = 120.0
					} else {
						for d := 0; d < hd; d++ {
							vRow[d] += 0.6
						}
					}
				}
				if tc.underflow {
					// Make token p%64==0 dominate each 64-token page by ~6.5 nats (with v=0),
					// suppress p%64 in 1..15, and place the remaining 48 tokens/page in the
					// E4M3 underflow regime (p ~ exp(-6.5) ~ 1.50e-3 < 6*2^-10 = 5.86e-3):
					// underflows to 0 when c=1, lifts cleanly with c=8 and kappa=2.
					// Equal page maxima also make multi-warp online softmax match kvquant exactly.
					tok := p & 63
					for d := 0; d < hd; d++ {
						if tok == 0 {
							kRow[d] = 2.125
							vRow[d] = 0.0
						} else if tok < 16 {
							kRow[d] = -1.0
							vRow[d] = 0.0
						} else {
							kRow[d] = 0.5
							vRow[d] = 2.0 + float32(d%7)*0.3
						}
					}
				}
				copy(kAll[p*hd:(p+1)*hd], kRow)
				copy(vAll[p*hd:(p+1)*hd], vRow)
			}
			if tc.risingMax || tc.outlier {
				lastQ := qkv[(nTok-1)*qkvStride : (nTok-1)*qkvStride+qH*hd]
				for h := 0; h < qH; h++ {
					for d := 0; d < hd; d++ {
						lastQ[h*hd+d] = 0.5 + 0.1*float32((h+d)%5)
					}
				}
			}
			if tc.underflow {
				lastQ := qkv[(nTok-1)*qkvStride : (nTok-1)*qkvStride+qH*hd]
				for i := range lastQ {
					lastQ[i] = 0.5
				}
			}

			invFreq := make([]float32, hd/2)
			slots := make([]int32, nTok)
			pos := make([]int32, nTok)
			for p := 0; p < nTok; p++ {
				pos[p] = int32(p)
			}
			slotMax := []int32{-999}
			rows := []int32{int32(nTok - 1)}
			pages := make([]byte, int(nvfp4KVPoolBytes(slotsN, layers, kvH, hd, nTok)))
			recent := make([]byte, 2*int(nvfp4KVRecentElems(slotsN, layers, kvH, hd)))
			sink := make([]byte, 2*int(nvfp4KVSinkElems(slotsN, layers, kvH, hd)))
			outBuf := make([]byte, 2*nTok*qH*hd)
			partial := make([]byte, 4*(tc.group*hd+2*tc.group))
			scale := float32(1.0 / math.Sqrt(float64(hd)))

			launch := fmt.Sprintf(`
				eg_emu_launch(dim3(%d), dim3(256), 0, ServeNVFP4RoPEStore,
					qkv, inv_freq, slots, pos, (const float*)nullptr, (const float*)nullptr,
					pages, sink, %d, %d, %d, %d, 0, %d, %d, %d);
				eg_emu_launch(dim3(%d, %d), dim3(64), 0, ServeNVFP4CommitV,
					qkv, slots, pos, slot_max, pages, recent,
					%d, %d, %d, %d, %d, 0, %d, %d, %d);
				eg_emu_launch(dim3(%d, 1, 1), dim3(128), 0, %s,
					qkv, pages, recent, sink, rows, slots, pos, slot_max,
					out_buf, partial, %d, %d, %d, 0, %d, %.9gf, %d, %d, %d);
			`, nTok, qH, kvH, hd, maxPg, layers, tc.sinkTok, tc.mutant,
				slotsN, kvH, nTok, qH, kvH, hd, maxPg, layers, tc.recentTok, tc.mutant,
				kvH, tc.kernel, qH, kvH, maxPg, layers, scale, tc.sinkTok, tc.recentTok, tc.mutant)

			res, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
				Source: src,
				Launch: launch,
				Buffers: []hostemu.Buffer{
					{Name: "qkv", CType: "float", Data: nvfp4F32Bytes(qkv)},
					{Name: "inv_freq", CType: "float", Data: nvfp4F32Bytes(invFreq)},
					{Name: "slots", CType: "int", Data: nvfp4I32Bytes(slots)},
					{Name: "pos", CType: "int", Data: nvfp4I32Bytes(pos)},
					{Name: "slot_max", CType: "int", Data: nvfp4I32Bytes(slotMax)},
					{Name: "rows", CType: "int", Data: nvfp4I32Bytes(rows)},
					{Name: "pages", CType: "uint8_t", Data: pages},
					{Name: "recent", CType: "uint16_t", Data: recent},
					{Name: "sink", CType: "uint16_t", Data: sink},
					{Name: "out_buf", CType: "uint16_t", Data: outBuf},
					{Name: "partial", CType: "float", Data: partial},
				},
			})
			if errors.Is(err, hostemu.ErrNoCompiler) {
				t.Skip("no host C++ compiler for cudahostemu")
			}
			if err != nil {
				t.Fatalf("hostemu.Run: %v", err)
			}

			gotAll := nvfp4BF16ToF32(res["out_buf"])
			gotRow := gotAll[(nTok-1)*qH*hd : nTok*qH*hd]
			qRow := qkv[(nTok-1)*qkvStride : (nTok-1)*qkvStride+qH*hd]

			var maxVsKVQ, maxRMSEVsKVQ, maxVsFP64, maxKVQVsFP64 float64
			checkKVQ := tc.recentTok > 0 || nTok%64 == 0
			exactSched := nTok == 64 || tc.risingMax || tc.underflow
			for h := 0; h < qH; h++ {
				qh := qRow[h*hd : (h+1)*hd]
				gotH := gotRow[h*hd : (h+1)*hd]
				wantFP64, err := kvquant.AttentionFP64(qh, kAll, vAll, nTok, hd)
				if err != nil {
					t.Fatal(err)
				}
				if e64 := nvfp4RelL2(gotH, wantFP64); e64 > maxVsFP64 {
					maxVsFP64 = e64
				}
				if checkKVQ {
					kvqCfg := kvquant.DefaultAttentionConfig(kvquant.NVFP4)
					kvqCfg.SinkTokens = tc.sinkTok
					if tc.recentTok > 0 {
						kvqCfg.RecentTokens = nTok % nvfp4KVPageTokens
					}
					wantKVQ, err := kvquant.DecodeAttention(qh, kAll, vAll, nTok, hd, kvqCfg)
					if err != nil {
						t.Fatal(err)
					}
					if ek := nvfp4RelL2F32(gotH, wantKVQ); ek > maxVsKVQ {
						maxVsKVQ = ek
					}
					if rmse := nvfp4RMSEF32(gotH, wantKVQ); rmse > maxRMSEVsKVQ {
						maxRMSEVsKVQ = rmse
					}
					if k64 := nvfp4RelL2(wantKVQ, wantFP64); k64 > maxKVQVsFP64 {
						maxKVQVsFP64 = k64
					}
				}
			}

			t.Logf("%s: maxRelL2 vs kvquant=%.5f (rmse=%.5f), vs FP64=%.5f (kvq vs FP64=%.5f)",
				tc.name, maxVsKVQ, maxRMSEVsKVQ, maxVsFP64, maxKVQVsFP64)
			if tc.wantFail {
				if maxVsKVQ < tc.minMutErr {
					t.Fatalf("planted mutant %s was NOT caught: maxRelL2 vs kvquant = %.5f (< %.2f)", tc.name, maxVsKVQ, tc.minMutErr)
				}
				return
			}
			if exactSched && maxVsKVQ > 0.005 {
				t.Fatalf("%s: exact-schedule maxRelL2 vs kvquant.DecodeAttention = %.5f, want <= 0.005", tc.name, maxVsKVQ)
			}
			if checkKVQ && !exactSched {
				// Parallel warp-per-page online softmax uses per-warp local m (different tile
				// reduction order than sequential kvquant, so P quantization shifts by <=1 E4M3 ULP).
				// Assert tight RMSE vs kvquant and no worse FP64 error than kvquant itself.
				if maxRMSEVsKVQ > 0.015 {
					t.Fatalf("%s: maxRMSE vs kvquant.DecodeAttention = %.5f, want <= 0.015", tc.name, maxRMSEVsKVQ)
				}
				if maxVsFP64 > 1.15*maxKVQVsFP64+0.01 {
					t.Fatalf("%s: maxRelL2 vs FP64 = %.5f exceeds kvquant FP64 error %.5f", tc.name, maxVsFP64, maxKVQVsFP64)
				}
			}
			if !checkKVQ && maxVsFP64 > 0.16 {
				t.Fatalf("%s: maxRelL2 vs FP64 = %.5f, want <= 0.16", tc.name, maxVsFP64)
			}
		})
	}

	// Also verify ServeNVFP4PrefillAttention64 on a 150-token sequence (mixed sink + 2 NVFP4 pages + 22 recent tail).
	t.Run("prefill_g4_hd64_mixed", func(t *testing.T) {
		const (
			qH      = 4
			kvH     = 1
			hd      = 64
			layers  = 1
			slotsN  = 1
			nTok    = 150
			sinkTok = 16
		)
		maxPg := nvfp4KVPagesPerHead(nTok)
		qkvStride := (qH + 2*kvH) * hd
		rng := rand.New(rand.NewPCG(777, 888))
		qkv := make([]float32, nTok*qkvStride)
		kAll := make([]float32, nTok*hd)
		vAll := make([]float32, nTok*hd)
		for p := 0; p < nTok; p++ {
			for i := 0; i < qH*hd; i++ {
				qkv[p*qkvStride+i] = float32(rng.NormFloat64()) * 0.6
			}
			for d := 0; d < hd; d++ {
				kv := float32(rng.NormFloat64()) * 0.6
				vv := float32(rng.NormFloat64()) * 0.8
				qkv[p*qkvStride+qH*hd+d] = kv
				qkv[p*qkvStride+(qH+1)*hd+d] = vv
				kAll[p*hd+d] = kv
				vAll[p*hd+d] = vv
			}
		}
		invFreq := make([]float32, hd/2)
		slots := make([]int32, nTok)
		pos := make([]int32, nTok)
		for p := 0; p < nTok; p++ {
			pos[p] = int32(p)
		}
		slotMax := []int32{nTok - 1}
		const tileSize = 16
		var tiles []int32
		for first := 0; first < nTok; first += tileSize {
			ln := min(tileSize, nTok-first)
			tiles = append(tiles, int32(first|(ln<<16)))
		}
		ntiles := []int32{int32(len(tiles))}
		pages := make([]byte, int(nvfp4KVPoolBytes(slotsN, layers, kvH, hd, nTok)))
		recent := make([]byte, 2*int(nvfp4KVRecentElems(slotsN, layers, kvH, hd)))
		sink := make([]byte, 2*int(nvfp4KVSinkElems(slotsN, layers, kvH, hd)))
		outBuf := make([]byte, 2*nTok*qH*hd)
		scale := float32(1.0 / math.Sqrt(float64(hd)))

		launch := fmt.Sprintf(`
			eg_emu_launch(dim3(%d), dim3(256), 0, ServeNVFP4RoPEStore,
				qkv, inv_freq, slots, pos, (const float*)nullptr, (const float*)nullptr,
				pages, sink, %d, %d, %d, %d, 0, %d, %d, 0);
			eg_emu_launch(dim3(%d, %d), dim3(64), 0, ServeNVFP4CommitV,
				qkv, slots, pos, slot_max, pages, recent,
				%d, %d, %d, %d, %d, 0, %d, 64, 0);
			eg_emu_launch(dim3(%d, %d), dim3(128), 0, ServeNVFP4PrefillAttention64,
				qkv, pages, recent, sink, slots, pos, slot_max, tiles, ntiles,
				out_buf, %d, %d, %d, 0, %d, %.9gf, %d, 64, 0);
		`, nTok, qH, kvH, hd, maxPg, layers, sinkTok,
			slotsN, kvH, nTok, qH, kvH, hd, maxPg, layers,
			kvH, len(tiles), qH, kvH, maxPg, layers, scale, sinkTok)

		res, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
			Source: src,
			Launch: launch,
			Buffers: []hostemu.Buffer{
				{Name: "qkv", CType: "float", Data: nvfp4F32Bytes(qkv)},
				{Name: "inv_freq", CType: "float", Data: nvfp4F32Bytes(invFreq)},
				{Name: "slots", CType: "int", Data: nvfp4I32Bytes(slots)},
				{Name: "pos", CType: "int", Data: nvfp4I32Bytes(pos)},
				{Name: "slot_max", CType: "int", Data: nvfp4I32Bytes(slotMax)},
				{Name: "tiles", CType: "int", Data: nvfp4I32Bytes(tiles)},
				{Name: "ntiles", CType: "int", Data: nvfp4I32Bytes(ntiles)},
				{Name: "pages", CType: "uint8_t", Data: pages},
				{Name: "recent", CType: "uint16_t", Data: recent},
				{Name: "sink", CType: "uint16_t", Data: sink},
				{Name: "out_buf", CType: "uint16_t", Data: outBuf},
			},
		})
		if errors.Is(err, hostemu.ErrNoCompiler) {
			t.Skip("no host C++ compiler for cudahostemu")
		}
		if err != nil {
			t.Fatalf("hostemu.Run: %v", err)
		}

		gotAll := nvfp4BF16ToF32(res["out_buf"])
		var maxErr float64
		for _, p := range []int{0, 15, 16, 63, 64, 127, 128, 149} {
			for h := 0; h < qH; h++ {
				qh := qkv[p*qkvStride+h*hd : p*qkvStride+(h+1)*hd]
				wantFP64, err := kvquant.AttentionFP64(qh, kAll[:(p+1)*hd], vAll[:(p+1)*hd], p+1, hd)
				if err != nil {
					t.Fatal(err)
				}
				gotH := gotAll[p*qH*hd+h*hd : p*qH*hd+(h+1)*hd]
				e := nvfp4RelL2(gotH, wantFP64)
				if e > maxErr {
					maxErr = e
				}
				// Early sink-only positions (p < 16) are pure BF16, so error must be tiny (< 0.015).
				limit := 0.16
				if p < sinkTok {
					limit = 0.015
				}
				if e > limit {
					t.Fatalf("prefill pos=%d head=%d: relL2 vs FP64 = %.5f > %.3f", p, h, e, limit)
				}
			}
		}
		t.Logf("prefill_g4_hd64_mixed (n=%d, sink=%d): maxRelL2 vs FP64 = %.5f", nTok, sinkTok, maxErr)
	})
}
