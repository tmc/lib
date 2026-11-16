//go:build linux && !tpu

package main

import (
	"os"
	"testing"
)

// realPagedRoPETolerance bounds |paged - dense| over the logits of
// TestRealCheckpointCUDAPagedRoPEScalingMatchesDense. On a GB10 with
// Llama-3.2-1B the paged and dense engines differ by 7.6e-6 at position
// 1000 and 6.7e-6 at 8000, and two dense runs of the same tokens by 4e-6 to
// 1e-5. Before the paged store rotated by RopeInvFreq they differed by 1.44
// at 1000.
const realPagedRoPETolerance = 1e-4

// TestRealCheckpointCUDAPagedRoPEScalingMatchesDense decodes the pinned
// Llama-3.2-1B checkpoint, whose rope_scaling is llama3, on a dense and a
// paged engine, and compares the logits at position 1000, where the scaling
// already changes the angles of some pairs by up to 0.98 radian.
//
// The dense engine attends one row at a time with one thread per head, so
// its prefill time grows with the square of the position: about 40s to
// reach 1000 on a GB10 and 45 minutes to reach 8000. Setting
// LLAMA_INFER_LONG_CONTEXT=1 adds position 8000.
func TestRealCheckpointCUDAPagedRoPEScalingMatchesDense(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	requireCUDAHardware(t)
	modelConfig, err := LoadModelConfig(path)
	if err != nil {
		t.Fatal(err)
	}
	requireCUDAParityCheckpoint(t, path, modelConfig)
	if rs := modelConfig.RopeScaling; rs == nil || rs.RopeType != "llama3" {
		t.Fatalf("checkpoint rope_scaling = %+v, want llama3", rs)
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "f32"

	positions := []int{1000}
	if os.Getenv("LLAMA_INFER_LONG_CONTEXT") == "1" {
		positions = append(positions, 8000)
	}
	ids := make([]int32, positions[len(positions)-1]+1)
	for i := range ids {
		ids[i] = int32(1000 + (i*7919)%100000)
	}
	decode := func(paged bool) [][]float32 {
		t.Helper()
		t.Setenv("LLAMA_INFER_CUDA_GRAPH", "")
		t.Setenv("LLAMA_INFER_PAGED_KV", "")
		if paged {
			t.Setenv("LLAMA_INFER_PAGED_KV", "1")
			t.Setenv("LLAMA_INFER_PAGED_KV_SEQS", "1")
		}
		eng, err := GetOrCompileEngine(cfg)
		if err != nil {
			t.Fatal(err)
		}
		// Each engine holds the model in float32; release it before the
		// other is built.
		defer closeCUDAEngine(cfg)
		if (eng.paged != nil) != paged {
			t.Fatalf("engine paged = %v, want %v", eng.paged != nil, paged)
		}
		if err := eng.ResetKV(); err != nil {
			t.Fatal(err)
		}
		var out [][]float32
		done := 0
		for _, p := range positions {
			if _, err := GPUBatchedPrefillPassKV(eng, cfg, nil, ids[done:p], done); err != nil {
				t.Fatalf("prefill %d..%d: %v", done, p-1, err)
			}
			if _, err := GPUForwardPassKV(eng, cfg, nil, ids[p], p); err != nil {
				t.Fatalf("decode at %d: %v", p, err)
			}
			done = p + 1
			l, err := eng.ReadLogits()
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, l)
		}
		if paged {
			if err := eng.paged.CheckStatus(); err != nil {
				t.Fatal(err)
			}
		}
		return out
	}
	want := decode(false)
	got := decode(true)
	for i, p := range positions {
		d := maxAbsDifference(want[i], got[i])
		t.Logf("pos %d: max |paged - dense| %.3g over %d logits", p, d, len(want[i]))
		if !(d <= realPagedRoPETolerance) {
			t.Errorf("pos %d: paged logits differ from dense by %.3g > %g", p, d, realPagedRoPETolerance)
		}
	}
}
