//go:build linux && !tpu

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

type dramCeilingMeasurement struct {
	TransferBytes           int64     `json:"transfer_bytes"`
	SpecPeakGBps            float64   `json:"spec_peak_gbps"`
	MeasuredReadCeilingGBps float64   `json:"measured_read_ceiling_gbps"`
	ReadSamplesGBps         []float64 `json:"read_samples_gbps"`
	ReadMinGBps             float64   `json:"read_min_gbps"`
	ReadMaxGBps             float64   `json:"read_max_gbps"`
	MeasuredCopyCeilingGBps float64   `json:"measured_copy_ceiling_gbps"`
	CopySamplesGBps         []float64 `json:"copy_samples_gbps"`
	CopyMinGBps             float64   `json:"copy_min_gbps"`
	CopyMaxGBps             float64   `json:"copy_max_gbps"`
}

type abbaM1Comparison struct {
	Rounds            int                `json:"rounds"`
	StepsPerTrial     int                `json:"steps_per_trial"`
	BF16SamplesMs     []float64          `json:"bf16_samples_ms"`
	BF16MedianMs      float64            `json:"bf16_median_ms"`
	BF16MinMs         float64            `json:"bf16_min_ms"`
	BF16MaxMs         float64            `json:"bf16_max_ms"`
	FP8GraphSamplesMs []float64          `json:"fp8_graph_samples_ms"`
	FP8GraphMedianMs  float64            `json:"fp8_graph_median_ms"`
	FP8GraphMinMs     float64            `json:"fp8_graph_min_ms"`
	FP8GraphMaxMs     float64            `json:"fp8_graph_max_ms"`
	FP8EagerSamplesMs []float64          `json:"fp8_eager_samples_ms"`
	FP8EagerMedianMs  float64            `json:"fp8_eager_median_ms"`
	FP8EagerMinMs     float64            `json:"fp8_eager_min_ms"`
	FP8EagerMaxMs     float64            `json:"fp8_eager_max_ms"`
	PreStamp          gpuContentionStamp `json:"pre_stamp"`
	PostStamp         gpuContentionStamp `json:"post_stamp"`
}

type scalingDecodePoint struct {
	M                  int       `json:"m"`
	Steps              int       `json:"steps"`
	StepLatencyMs      float64   `json:"step_latency_ms"`
	SamplesMs          []float64 `json:"samples_ms"`
	MinStepLatencyMs   float64   `json:"min_step_latency_ms"`
	MaxStepLatencyMs   float64   `json:"max_step_latency_ms"`
	GPUStepLatencyMs   float64   `json:"gpu_step_latency_ms"`
	EagerStepLatencyMs float64   `json:"eager_step_latency_ms,omitempty"`
	EagerSamplesMs     []float64 `json:"eager_samples_ms,omitempty"`
	ThroughputTokPerS  float64   `json:"throughput_tok_per_s"`
	AchievedDRAMGBps   float64   `json:"achieved_dram_gbps"`
	RooflineBWPct      float64   `json:"roofline_bw_pct"`
	SpecRooflineBWPct  float64   `json:"spec_roofline_bw_pct"`
}

type scalingPrefillPoint struct {
	PromptLen         int     `json:"prompt_len"`
	TTFTMs            float64 `json:"ttft_ms"`
	ThroughputTokPerS float64 `json:"throughput_tok_per_s"`
	AchievedTFLOPS    float64 `json:"achieved_tflops"`
	AchievedDRAMGBps  float64 `json:"achieved_dram_gbps"`
	RooflineBWPct     float64 `json:"roofline_bw_pct"`
	SpecRooflineBWPct float64 `json:"spec_roofline_bw_pct"`
}

type scalingCLIDecodeResult struct {
	Mode              string  `json:"mode"`
	Steps             int     `json:"steps"`
	PrefillMs         float64 `json:"prefill_ms"`
	StepLatencyMs     float64 `json:"step_latency_ms"`
	ThroughputTokPerS float64 `json:"throughput_tok_per_s"`
	AchievedDRAMGBps  float64 `json:"achieved_dram_gbps"`
	RooflineBWPct     float64 `json:"roofline_bw_pct"`
	SpecRooflineBWPct float64 `json:"spec_roofline_bw_pct"`
	GeneratedTokens   []int32 `json:"generated_tokens"`
	GeneratedText     string  `json:"generated_text"`
}

type scalingServeDTypeResult struct {
	DType                  string                  `json:"dtype"`
	SetupTimeSec           float64                 `json:"setup_time_sec"`
	WeightBytes            int64                   `json:"weight_bytes"`
	KVCacheBytes           int64                   `json:"kv_cache_bytes"`
	DeviceBytes            int64                   `json:"device_bytes"`
	Slots                  int                     `json:"slots"`
	Decode                 []scalingDecodePoint    `json:"decode"`
	Prefill                []scalingPrefillPoint   `json:"prefill"`
	GreedyTokens           []int32                 `json:"greedy_tokens"`
	GreedyText             string                  `json:"greedy_text"`
	TraceID                string                  `json:"trace_id"`
	TraceFile              string                  `json:"trace_file"`
	TraceSpans             int                     `json:"trace_spans"`
	PerfettoFile           string                  `json:"perfetto_file,omitempty"`
	PerfettoBytes          int                     `json:"perfetto_bytes,omitempty"`
	TotalWarpsTraced       int                     `json:"total_warps_traced"`
	SpanCountsByHierarchy  map[string]int          `json:"span_counts_by_hierarchy"`
	SpanCountsByKind       map[string]int          `json:"span_counts_by_kind"`
	SessionDurationMs      float64                 `json:"session_duration_ms"`
	SessionGPUStepMs       float64                 `json:"session_gpu_step_ms"`
	SessionHostInterstepMs float64                 `json:"session_host_interstep_ms"`
	SessionGPUStepCoverage float64                 `json:"session_gpu_step_coverage"`
	SessionChildCoverage   float64                 `json:"session_child_coverage"`
	DecodeGEMMShare        float64                 `json:"decode_gemm_share"`
	DecodeCustomShare      float64                 `json:"decode_custom_share"`
	DecodeMaxSkewNs        int64                   `json:"decode_max_warp_skew_ns"`
	PrefillGEMMShare       float64                 `json:"prefill_gemm_share"`
	PrefillCustomShare     float64                 `json:"prefill_custom_share"`
	DecodeStages           []iket.OTLPStageSummary `json:"decode_stages"`
	PrefillStages          []iket.OTLPStageSummary `json:"prefill_stages"`
}

type scalingModelReport struct {
	ModelKey           string                  `json:"model_key"`
	ModelName          string                  `json:"model_name"`
	ModelPath          string                  `json:"model_path"`
	ParamsB            float64                 `json:"params_b"`
	Layers             int                     `json:"layers"`
	HiddenSize         int                     `json:"hidden_size"`
	IntermediateSize   int                     `json:"intermediate_size"`
	NumHeads           int                     `json:"num_heads"`
	NumKVHeads         int                     `json:"num_kv_heads"`
	HeadDim            int                     `json:"head_dim"`
	VocabSize          int                     `json:"vocab_size"`
	ColdLoadTimeSec    float64                 `json:"cold_load_time_sec"`
	UploadTimeSec      float64                 `json:"upload_time_sec"`
	TotalInitTimeSec   float64                 `json:"total_init_time_sec"`
	RetainedDTypes     map[string]int          `json:"retained_dtypes"`
	PeakHostRSSMB      float64                 `json:"peak_host_rss_mb"`
	EngineWeightBytes  int64                   `json:"engine_weight_bytes"`
	EngineDeviceBytes  int64                   `json:"engine_device_bytes"`
	DRAMCeiling        dramCeilingMeasurement  `json:"dram_ceiling"`
	CLIEager           scalingCLIDecodeResult  `json:"cli_eager"`
	CLICUDAGraph       scalingCLIDecodeResult  `json:"cli_cuda_graph"`
	ServeBF16          scalingServeDTypeResult `json:"serve_bf16"`
	ServeFP8           scalingServeDTypeResult `json:"serve_fp8"`
	ABBAM1             *abbaM1Comparison       `json:"abba_m1,omitempty"`
	LogitCosineBF16FP8 float64                 `json:"logit_cosine_bf16_fp8"`
	PreContention      gpuContentionStamp      `json:"pre_contention"`
	PostContention     gpuContentionStamp      `json:"post_contention"`
}

const dramCeilingKernelCUDA = `
extern "C" __global__ void BenchDRAMReadUint4(const uint4* __restrict__ src, unsigned int* __restrict__ sink, long long n) {
    unsigned int acc = 0;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = idx; i < n; i += stride) {
        uint4 v = __ldcs(&src[i]);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefU) {
        sink[threadIdx.x] = acc;
    }
}

extern "C" __global__ void BenchDRAMCopyUint4(const uint4* __restrict__ src, uint4* __restrict__ dst, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = idx; i < n; i += stride) {
        __stcs(&dst[i], __ldcs(&src[i]));
    }
}
`

func statsFloat64(vals []float64) (median, minVal, maxVal float64) {
	if len(vals) == 0 {
		return 0, 0, 0
	}
	cp := slices.Clone(vals)
	slices.Sort(cp)
	minVal = cp[0]
	maxVal = cp[len(cp)-1]
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		median = cp[mid]
	} else {
		median = 0.5 * (cp[mid-1] + cp[mid])
	}
	return median, minVal, maxVal
}

func measureGB10DRAMCeiling(dev *cuda.Device, stream *cuda.Stream) (dramCeilingMeasurement, error) {
	const (
		totalBytes = int64(1 << 30) // 1 GiB (1,073,741,824 bytes, >40x L2 cache)
		readUint4s = totalBytes / 16
		copyBytes  = totalBytes / 2 // 512 MiB read + 512 MiB write = 1 GiB total traffic
		copyUint4s = copyBytes / 16
		trials     = 5
	)
	compiled, err := nvrtcx.Compile(
		dramCeilingKernelCUDA,
		nvrtcx.WithName("bench_dram_ceiling.cu"),
		nvrtcx.WithDeviceArch(dev),
	)
	if err != nil {
		return dramCeilingMeasurement{}, err
	}
	mod, err := loadCUDAProgram(dev, compiled)
	if err != nil {
		return dramCeilingMeasurement{}, err
	}
	defer mod.Close()

	readFn, err := mod.Function("BenchDRAMReadUint4")
	if err != nil {
		return dramCeilingMeasurement{}, err
	}
	copyFn, err := mod.Function("BenchDRAMCopyUint4")
	if err != nil {
		return dramCeilingMeasurement{}, err
	}

	arena := cudamem.NewArena(dev)
	defer arena.Free()
	buf := cudamem.AllocIn[byte](arena, "dram-ceiling-buf", int(totalBytes))
	sink := cudamem.AllocIn[uint32](arena, "dram-ceiling-sink", 256)
	ts, err := newServeTimestampBracket(dev, arena)
	if err != nil {
		return dramCeilingMeasurement{}, err
	}
	defer ts.close()
	if err := arena.Err(); err != nil {
		return dramCeilingMeasurement{}, err
	}

	var readSamples, copySamples []float64
	err = dev.WithContext(func() error {
		// Initialize buffer via copy kernel warmup so physical pages are faulted and resident.
		srcHalf := buf.Slice(0, int(copyBytes))
		dstHalf := buf.Slice(int(copyBytes), int(totalBytes))
		for w := 0; w < 2; w++ {
			if err := cudalaunch.OwnedKernel(copyFn).On(stream).Grid(1024, 1, 1).Block(256, 1, 1).Launch(srcHalf, dstHalf, int64(copyUint4s)); err != nil {
				return err
			}
			if err := cudalaunch.OwnedKernel(readFn).On(stream).Grid(1024, 1, 1).Block(256, 1, 1).Launch(buf, sink, int64(readUint4s)); err != nil {
				return err
			}
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			return err
		}

		for r := 0; r < trials; r++ {
			if err := ts.stamp(stream, 0); err != nil {
				return err
			}
			if err := cudalaunch.OwnedKernel(readFn).On(stream).Grid(1024, 1, 1).Block(256, 1, 1).Launch(buf, sink, int64(readUint4s)); err != nil {
				return err
			}
			if err := ts.stamp(stream, 1); err != nil {
				return err
			}
			if err := stream.Synchronize(context.Background()); err != nil {
				return err
			}
			t0, t1, err := ts.readSpan(dev)
			if err != nil {
				return err
			}
			durNs := float64(t1 - t0)
			readSamples = append(readSamples, float64(totalBytes)/durNs)
		}

		for r := 0; r < trials; r++ {
			if err := ts.stamp(stream, 0); err != nil {
				return err
			}
			if err := cudalaunch.OwnedKernel(copyFn).On(stream).Grid(1024, 1, 1).Block(256, 1, 1).Launch(srcHalf, dstHalf, int64(copyUint4s)); err != nil {
				return err
			}
			if err := ts.stamp(stream, 1); err != nil {
				return err
			}
			if err := stream.Synchronize(context.Background()); err != nil {
				return err
			}
			t0, t1, err := ts.readSpan(dev)
			if err != nil {
				return err
			}
			durNs := float64(t1 - t0)
			copySamples = append(copySamples, float64(totalBytes)/durNs)
		}
		return nil
	})
	if err != nil {
		return dramCeilingMeasurement{}, err
	}

	readMed, readMin, readMax := statsFloat64(readSamples)
	copyMed, copyMin, copyMax := statsFloat64(copySamples)
	return dramCeilingMeasurement{
		TransferBytes:           totalBytes,
		SpecPeakGBps:            273.0,
		MeasuredReadCeilingGBps: readMed,
		ReadSamplesGBps:         readSamples,
		ReadMinGBps:             readMin,
		ReadMaxGBps:             readMax,
		MeasuredCopyCeilingGBps: copyMed,
		CopySamplesGBps:         copySamples,
		CopyMinGBps:             copyMin,
		CopyMaxGBps:             copyMax,
	}, nil
}

func readLinuxVmHWM() float64 {
	data, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, "VmHWM:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if kb, err := strconv.ParseFloat(fields[1], 64); err == nil {
					return kb / 1024.0
				}
			}
		}
	}
	return 0
}

func cosineSimilarityFloat32(a, b []float32) float64 {
	n := min(len(a), len(b))
	if n == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := 0; i < n; i++ {
		va := float64(a[i])
		vb := float64(b[i])
		dot += va * vb
		na += va * va
		nb += vb * vb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func TestServeModelScaling(t *testing.T) {
	if os.Getenv("LLAMA_SERVE_SCALING") == "" {
		t.Skip("LLAMA_SERVE_SCALING is empty")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("GPU_LOCK_HELD must be set when running TestServeModelScaling")
	}

	targetModel := strings.ToLower(strings.TrimSpace(os.Getenv("LLAMA_SCALING_MODEL")))
	traceOnly := strings.TrimSpace(os.Getenv("LLAMA_SCALING_TRACE_ONLY")) == "1"
	outDir := strings.TrimSpace(os.Getenv("LLAMA_SCALING_OUT_DIR"))
	if outDir != "" {
		if err := os.MkdirAll(outDir, 0o755); err != nil {
			t.Fatalf("MkdirAll(%q): %v", outDir, err)
		}
	}

	type modelSpec struct {
		key       string
		traceSlug string
		cfg       Config
		slots     int
	}
	specs := []modelSpec{
		{key: "1b", traceSlug: "llama_3_2_1b", cfg: Llama3_2_1BConfig(findDefaultLlama3_2_1BPath()), slots: 16},
		{key: "8b", traceSlug: "llama_3_8b", cfg: Llama3_8BConfig(findDefaultLlama3_8BPath()), slots: 16},
		{key: "13b", traceSlug: "llama_2_13b", cfg: Llama2_13BConfig(findDefaultLlama2_13BPath()), slots: 8},
	}

	for _, sp := range specs {
		if targetModel != "" && targetModel != sp.key {
			continue
		}
		if sp.cfg.ModelPath == "" {
			t.Fatalf("model %s checkpoint not found on disk", sp.key)
		}
		t.Run(sp.key, func(t *testing.T) {
			preStamp := sampleGPUContention()
			if !preStamp.PreRunIdle {
				t.Fatalf("pre-run GPU contention detected: %v", preStamp.OtherComputePIDs)
			}

			cfg := sp.cfg
			cfg.Precision = "bf16"
			cfg.MaxSeqLen = 2048
			cfg.Prompt = "The key to scalable AI architectures is"

			var existingRep *scalingModelReport
			if traceOnly && outDir != "" {
				jsonPath := filepath.Join(outDir, fmt.Sprintf("scaling_%s.json", sp.key))
				if raw, err := os.ReadFile(jsonPath); err == nil {
					var parsed scalingModelReport
					if err := json.Unmarshal(raw, &parsed); err == nil {
						existingRep = &parsed
					}
				}
			}

			var coldLoadSec float64
			var retainedDTypes map[string]int
			if existingRep != nil {
				coldLoadSec = existingRep.ColdLoadTimeSec
				retainedDTypes = existingRep.RetainedDTypes
			} else {
				tLoad0 := time.Now()
				retained, _, err := LoadRetainedModel(cfg.ModelPath)
				if err != nil {
					t.Fatalf("LoadRetainedModel(%q): %v", cfg.ModelPath, err)
				}
				coldLoadSec = time.Since(tLoad0).Seconds()
				retainedDTypes = retained.DTypes()
				retained = nil
				runtime.GC()
			}

			tInit0 := time.Now()
			eng, err := GetOrCompileCudaEngine(cfg)
			if err != nil {
				t.Fatalf("GetOrCompileCudaEngine(%s): %v", sp.key, err)
			}
			totalInitSec := time.Since(tInit0).Seconds()
			uploadSec := max(totalInitSec-coldLoadSec, 0.01)
			peakRSSMB := readLinuxVmHWM()
			engWeightBytes := int64(eng.weights.WeightBytes())
			curBytes, _ := eng.memory.Snapshot()
			engDeviceBytes := int64(curBytes)
			if existingRep != nil {
				totalInitSec = existingRep.TotalInitTimeSec
				uploadSec = existingRep.UploadTimeSec
				peakRSSMB = existingRep.PeakHostRSSMB
			}

			t.Logf("[%s] cold_load=%.2fs init=%.2fs weights=%.2f GB device=%.2f GB rss=%.1f MB dtypes=%v",
				sp.key, coldLoadSec, totalInitSec,
				float64(engWeightBytes)/1e9, float64(engDeviceBytes)/1e9, peakRSSMB, retainedDTypes)

			var dramCeiling dramCeilingMeasurement
			if existingRep != nil && existingRep.DRAMCeiling.MeasuredReadCeilingGBps > 0 {
				dramCeiling = existingRep.DRAMCeiling
			} else {
				dramCeiling, err = measureGB10DRAMCeiling(eng.dev, eng.stream)
				if err != nil {
					t.Fatalf("measureGB10DRAMCeiling(%s): %v", sp.key, err)
				}
			}
			measuredCeilingBW := dramCeiling.MeasuredReadCeilingGBps
			specPeakBW := dramCeiling.SpecPeakGBps
			t.Logf("[%s] GB10 DRAM ceiling (1 GiB, 5 runs): read_median=%.2f GB/s [%.2f..%.2f] (%v), copy_median=%.2f GB/s [%.2f..%.2f], spec=%.1f GB/s",
				sp.key,
				dramCeiling.MeasuredReadCeilingGBps, dramCeiling.ReadMinGBps, dramCeiling.ReadMaxGBps, dramCeiling.ReadSamplesGBps,
				dramCeiling.MeasuredCopyCeilingGBps, dramCeiling.CopyMinGBps, dramCeiling.CopyMaxGBps,
				specPeakBW)

			promptTokens, err := eng.tokenizer.Encode(cfg.Prompt)
			if err != nil || len(promptTokens) == 0 {
				t.Fatalf("tokenizer.Encode(%q): %v", cfg.Prompt, err)
			}
			if cfg.BOSTokenID != 0 && promptTokens[0] != cfg.BOSTokenID {
				promptTokens = append([]int32{cfg.BOSTokenID}, promptTokens...)
			}
			t.Logf("[%s] prompt %q -> %d tokens: %v", sp.key, cfg.Prompt, len(promptTokens), promptTokens)

			const cliGenTokens = 20

			runCLIDecode := func(useGraph bool) scalingCLIDecodeResult {
				mode := "eager"
				if useGraph {
					mode = "cuda_graph"
					eng.scratch.graph = &decodeGraph{}
				} else {
					eng.scratch.graph = nil
				}
				if err := eng.ResetKV(); err != nil {
					t.Fatalf("ResetKV: %v", err)
				}
				// Warmup prefill + 2 decode steps
				wTok, err := gpuEnginePrefill(eng, cfg, promptTokens)
				if err != nil {
					t.Fatalf("warmup prefill (%s): %v", mode, err)
				}
				for s := 0; s < 2; s++ {
					wTok, err = GPUForwardPassKV(eng, cfg, nil, wTok, len(promptTokens)+s)
					if err != nil {
						t.Fatalf("warmup decode (%s): %v", mode, err)
					}
				}
				if err := eng.ResetKV(); err != nil {
					t.Fatalf("ResetKV: %v", err)
				}
				tP0 := time.Now()
				curTok, err := gpuEnginePrefill(eng, cfg, promptTokens)
				if err != nil {
					t.Fatalf("prefill (%s): %v", mode, err)
				}
				prefillMs := float64(time.Since(tP0).Microseconds()) / 1000.0

				genToks := make([]int32, 0, cliGenTokens)
				tD0 := time.Now()
				for s := 0; s < cliGenTokens; s++ {
					genToks = append(genToks, curTok)
					curTok, err = GPUForwardPassKV(eng, cfg, nil, curTok, len(promptTokens)+s)
					if err != nil {
						t.Fatalf("decode step %d (%s): %v", s, mode, err)
					}
				}
				decDur := time.Since(tD0)
				if useGraph && eng.scratch.graph != nil {
					_ = eng.dev.WithContext(func() error { return eng.scratch.graph.close() })
					eng.scratch.graph = nil
				}
				stepMs := float64(decDur.Microseconds()) / 1000.0 / float64(cliGenTokens)
				tokPerS := float64(cliGenTokens) / decDur.Seconds()
				dramGBps := (float64(engWeightBytes) / 1e9) / (stepMs / 1000.0)
				bwPct := dramGBps / measuredCeilingBW * 100.0
				specPct := dramGBps / specPeakBW * 100.0
				text, _ := eng.tokenizer.Decode(genToks)
				t.Logf("[%s] CLI decode (%s): %.2f ms/tok, %.2f tok/s, %.1f GB/s (%.1f%% of %.1f GB/s ceiling, %.1f%% of 273 GB/s spec) text=%q",
					sp.key, mode, stepMs, tokPerS, dramGBps, bwPct, measuredCeilingBW, specPct, text)
				return scalingCLIDecodeResult{
					Mode:              mode,
					Steps:             cliGenTokens,
					PrefillMs:         prefillMs,
					StepLatencyMs:     stepMs,
					ThroughputTokPerS: tokPerS,
					AchievedDRAMGBps:  dramGBps,
					RooflineBWPct:     bwPct,
					SpecRooflineBWPct: specPct,
					GeneratedTokens:   genToks,
					GeneratedText:     text,
				}
			}

			var cliEager, cliGraph scalingCLIDecodeResult
			if existingRep != nil {
				cliEager = existingRep.CLIEager
				cliGraph = existingRep.CLICUDAGraph
			} else {
				cliEager = runCLIDecode(false)
				cliGraph = runCLIDecode(true)
			}

			var bf16FirstLogits, fp8FirstLogits []float32

			runServeDType := func(dtype string) scalingServeDTypeResult {
				var prevDType *scalingServeDTypeResult
				if existingRep != nil {
					if dtype == "bf16" {
						prevDType = &existingRep.ServeBF16
					} else {
						prevDType = &existingRep.ServeFP8
					}
				}
				if prevDType == nil {
					t.Setenv("LLAMA_SERVE_DTYPE", dtype)
					t.Setenv("LLAMA_SERVE_IKET", "")
					t.Setenv("LLAMA_SERVE_IKET_SUBSTAGES", "")
					t.Setenv("LLAMA_SERVE_IKET_OTLP_OUT", "")
				}

				var setupSec float64
				var weightBytes, kvCacheBytes, totalDeviceBytes int64
				var greedy []int32
				var greedyText string
				var decodePoints []scalingDecodePoint
				var prefillPoints []scalingPrefillPoint
				var out []int32

				if prevDType != nil {
					setupSec = prevDType.SetupTimeSec
					weightBytes = prevDType.WeightBytes
					kvCacheBytes = prevDType.KVCacheBytes
					totalDeviceBytes = prevDType.DeviceBytes
					greedy = prevDType.GreedyTokens
					greedyText = prevDType.GreedyText
					decodePoints = prevDType.Decode
					prefillPoints = prevDType.Prefill
					if len(greedy) > 0 {
						out = []int32{greedy[0]}
					} else {
						out = []int32{promptTokens[0]}
					}
					t.Setenv("LLAMA_SERVE_DTYPE", dtype)
				} else {
					beforeCur, _ := eng.memory.Snapshot()
					beforeBytes := int64(beforeCur)
					tS0 := time.Now()
					step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, sp.slots)
					if err != nil {
						t.Fatalf("newTestServeStep(t, %s, %s): %v", sp.key, dtype, err)
					}
					setupSec = time.Since(tS0).Seconds()
					afterCur, _ := eng.memory.Snapshot()
					afterBytes := int64(afterCur)

					benchTS, err := newServeTimestampBracket(eng.dev, step.arena)
					if err != nil {
						step.close()
						t.Fatalf("newServeTimestampBracket bench (%s, %s): %v", sp.key, dtype, err)
					}

					_, weightBytes = step.modelParamsAndWeightBytes()
					kvDim := step.cfg.NumKeyValueHeads * step.cfg.HeadDim()
					kvCacheBytes = int64(2) * int64(sp.slots) * int64(step.cfg.NumHiddenLayers) * int64(step.cfg.MaxSeqLen) * int64(kvDim) * 2
					totalDeviceBytes = engWeightBytes + (afterBytes - beforeBytes)
					if dtype == "fp8" {
						// In FP8 mode, serveStep holds FP8 weights + KV cache + activations.
						totalDeviceBytes = afterBytes - beforeBytes + int64(eng.weights.EmbedTokens.Bytes()+eng.weights.Norm.Bytes())
					}

					// 1. First-step logits & greedy 32-token generation on promptTokens.
					// The FP8 step leaves s.logits unscaled unless asked, so turn
					// scaling on for the read and off again for the benchmarks.
					if err := step.setScaleLogits(true); err != nil {
						benchTS.close()
						step.close()
						t.Fatalf("setScaleLogits(true) (%s, %s): %v", sp.key, dtype, err)
					}
					pRows := make([]serveRow, len(promptTokens))
					for i, tok := range promptTokens {
						pRows[i] = serveRow{token: tok, slot: 0, pos: i}
					}
					out, err = step.run(context.Background(), pRows, []int{len(pRows) - 1})
					if err != nil {
						benchTS.close()
						step.close()
						t.Fatalf("serve prefill (%s, %s): %v", sp.key, dtype, err)
					}
					logitsHost := make([]float32, step.cfg.VocabSize)
					if err := eng.dev.WithContext(func() error {
						return step.logits.Slice(0, step.cfg.VocabSize).CopyToHost(logitsHost)
					}); err != nil {
						benchTS.close()
						step.close()
						t.Fatalf("copy logits (%s, %s): %v", sp.key, dtype, err)
					}
					if err := step.setScaleLogits(false); err != nil {
						benchTS.close()
						step.close()
						t.Fatalf("setScaleLogits(false) (%s, %s): %v", sp.key, dtype, err)
					}
					if dtype == "bf16" {
						bf16FirstLogits = logitsHost
					} else {
						fp8FirstLogits = logitsHost
					}

					greedy = make([]int32, 0, 32)
					cur := out[0]
					for s := 0; s < 32; s++ {
						greedy = append(greedy, cur)
						nextOut, err := step.run(context.Background(), []serveRow{{token: cur, slot: 0, pos: len(promptTokens) + s}}, []int{0})
						if err != nil {
							benchTS.close()
							step.close()
							t.Fatalf("serve greedy step %d (%s, %s): %v", s, sp.key, dtype, err)
						}
						cur = nextOut[0]
					}
					greedyText, _ = eng.tokenizer.Decode(greedy)

					// 2. Decode benchmark across M = 1, 4, 8 (max_tokens = 32, context pos = 64).
					const decSteps = 32
					for _, m := range []int{1, 4, 8} {
						if m > sp.slots {
							continue
						}
						// Seed 32 positions per slot
						for sl := 0; sl < m; sl++ {
							seed := make([]serveRow, 32)
							for p := 0; p < 32; p++ {
								seed[p] = serveRow{token: promptTokens[p%len(promptTokens)], slot: sl, pos: p}
							}
							if _, err := step.run(context.Background(), seed, []int{31}); err != nil {
								benchTS.close()
								step.close()
								t.Fatalf("seed slot %d (%s, %s): %v", sl, sp.key, dtype, err)
							}
						}
						// Warmup 4 decode steps at width m
						rows := make([]serveRow, m)
						outputs := make([]int, m)
						for j := 0; j < m; j++ {
							outputs[j] = j
						}
						for w := 0; w < 4; w++ {
							for j := 0; j < m; j++ {
								rows[j] = serveRow{token: promptTokens[j%len(promptTokens)], slot: j, pos: 32 + w}
							}
							if _, err := step.run(context.Background(), rows, outputs); err != nil {
								benchTS.close()
								step.close()
								t.Fatalf("warmup decode m=%d (%s, %s): %v", m, sp.key, dtype, err)
							}
						}

						numTrials := 3
						if m == 1 {
							numTrials = 5
						}
						var samplesMs, gpuSamplesMs, eagerSamplesMs []float64
						for trial := 0; trial < numTrials; trial++ {
							step.eager = false
							_ = eng.dev.WithContext(func() error { return benchTS.stamp(step.stream, 0) })
							tD0 := time.Now()
							for sIdx := 0; sIdx < decSteps; sIdx++ {
								for j := 0; j < m; j++ {
									rows[j] = serveRow{token: promptTokens[(j+sIdx)%len(promptTokens)], slot: j, pos: 36 + sIdx}
								}
								if _, err := step.run(context.Background(), rows, outputs); err != nil {
									benchTS.close()
									step.close()
									t.Fatalf("bench decode m=%d trial=%d (%s, %s): %v", m, trial, sp.key, dtype, err)
								}
							}
							dur := time.Since(tD0)
							_ = eng.dev.WithContext(func() error {
								if err := benchTS.stamp(step.stream, 1); err != nil {
									return err
								}
								return step.stream.Synchronize(context.Background())
							})
							t0, t1, _ := benchTS.readSpan(eng.dev)
							samplesMs = append(samplesMs, float64(dur.Microseconds())/1000.0/float64(decSteps))
							if t1 > t0 {
								gpuSamplesMs = append(gpuSamplesMs, float64(t1-t0)/1e6/float64(decSteps))
							}
							if m == 1 {
								step.eager = true
								tE0 := time.Now()
								for sIdx := 0; sIdx < decSteps; sIdx++ {
									for j := 0; j < m; j++ {
										rows[j] = serveRow{token: promptTokens[(j+sIdx)%len(promptTokens)], slot: j, pos: 36 + sIdx}
									}
									if _, err := step.run(context.Background(), rows, outputs); err != nil {
										benchTS.close()
										step.close()
										t.Fatalf("bench eager decode m=%d trial=%d (%s, %s): %v", m, trial, sp.key, dtype, err)
									}
								}
								eDur := time.Since(tE0)
								eagerSamplesMs = append(eagerSamplesMs, float64(eDur.Microseconds())/1000.0/float64(decSteps))
								step.eager = false
							}
						}
						stepMs, minMs, maxMs := statsFloat64(samplesMs)
						gpuStepMs, _, _ := statsFloat64(gpuSamplesMs)
						eagerMedMs, _, _ := statsFloat64(eagerSamplesMs)
						tokPerS := float64(m) / (stepMs / 1000.0)
						// Bytes moved per step: model weights + KV cache read (2 * m * layers * ctxLen * kvDim * 2).
						kvReadBytes := int64(2) * int64(m) * int64(step.cfg.NumHiddenLayers) * 52 * int64(kvDim) * 2
						dramGBps := (float64(weightBytes+kvReadBytes) / 1e9) / (stepMs / 1000.0)
						bwPct := dramGBps / measuredCeilingBW * 100.0
						specPct := dramGBps / specPeakBW * 100.0
						t.Logf("[%s] serve %s decode M=%d (%d runs): median=%.2f ms/step [%.2f..%.2f] (gpu=%.2f ms, eager=%.2f ms), %.2f tok/s, %.1f GB/s (%.1f%% of %.1f GB/s ceiling, %.1f%% of 273 GB/s spec) samples=%v",
							sp.key, dtype, m, numTrials, stepMs, minMs, maxMs, gpuStepMs, eagerMedMs, tokPerS, dramGBps, bwPct, measuredCeilingBW, specPct, samplesMs)
						decodePoints = append(decodePoints, scalingDecodePoint{
							M:                  m,
							Steps:              decSteps,
							StepLatencyMs:      stepMs,
							SamplesMs:          samplesMs,
							MinStepLatencyMs:   minMs,
							MaxStepLatencyMs:   maxMs,
							GPUStepLatencyMs:   gpuStepMs,
							EagerStepLatencyMs: eagerMedMs,
							EagerSamplesMs:     eagerSamplesMs,
							ThroughputTokPerS:  tokPerS,
							AchievedDRAMGBps:   dramGBps,
							RooflineBWPct:      bwPct,
							SpecRooflineBWPct:  specPct,
						})
					}

					// 3. Prefill TTFT across P = 32, 128, 512.
					h := int64(step.cfg.HiddenSize)
					inter := int64(step.cfg.IntermediateSize)
					qDim := int64(step.cfg.NumAttentionHeads * step.cfg.HeadDim())
					qkvDim := qDim + 2*int64(kvDim)
					vocab := int64(step.cfg.VocabSize)
					layers := int64(step.cfg.NumHiddenLayers)
					flopsPerToken := float64(2*(layers*(qkvDim*h+h*qDim+2*inter*h+h*inter)) + 2*vocab*h)

					for _, pLen := range []int{32, 128, 512} {
						pBatch := make([]serveRow, pLen)
						for j := 0; j < pLen; j++ {
							pBatch[j] = serveRow{token: promptTokens[j%len(promptTokens)], slot: 0, pos: j}
						}
						// Warmup
						if _, err := step.run(context.Background(), pBatch, []int{pLen - 1}); err != nil {
							benchTS.close()
							step.close()
							t.Fatalf("warmup prefill P=%d (%s, %s): %v", pLen, sp.key, dtype, err)
						}
						const pReps = 5
						tP0 := time.Now()
						for r := 0; r < pReps; r++ {
							if _, err := step.run(context.Background(), pBatch, []int{pLen - 1}); err != nil {
								benchTS.close()
								step.close()
								t.Fatalf("bench prefill P=%d (%s, %s): %v", pLen, sp.key, dtype, err)
							}
						}
						pDur := time.Since(tP0)
						ttftMs := float64(pDur.Microseconds()) / 1000.0 / float64(pReps)
						tokPerS := float64(pLen*pReps) / pDur.Seconds()
						tflops := (flopsPerToken * float64(pLen) / 1e12) / (ttftMs / 1000.0)
						dramGBps := (float64(weightBytes) / 1e9) / (ttftMs / 1000.0)
						bwPct := dramGBps / measuredCeilingBW * 100.0
						specPct := dramGBps / specPeakBW * 100.0
						t.Logf("[%s] serve %s prefill P=%d: TTFT=%.2f ms, %.1f tok/s, %.2f TFLOPS, %.1f GB/s (%.1f%% ceiling)",
							sp.key, dtype, pLen, ttftMs, tokPerS, tflops, dramGBps, bwPct)
						prefillPoints = append(prefillPoints, scalingPrefillPoint{
							PromptLen:         pLen,
							TTFTMs:            ttftMs,
							ThroughputTokPerS: tokPerS,
							AchievedTFLOPS:    tflops,
							AchievedDRAMGBps:  dramGBps,
							RooflineBWPct:     bwPct,
							SpecRooflineBWPct: specPct,
						})
					}

					benchTS.close()
					step.close()
				}

				// 4. Capture 6-level IKET OTel trace (prefill P=32 + host drain/layout + decode M=1).
				// Both steps are drained raw to pre-allocated host buffers first, and OTLP spans
				// are constructed only after decode finishes on the GPU so zero OTLP construction
				// overhead sits inside the session timeline.
				t.Setenv("LLAMA_SERVE_IKET", "1")
				t.Setenv("LLAMA_SERVE_IKET_SUBSTAGES", "1")
				t.Setenv("LLAMA_SERVE_EAGER", "1")
				iketStep, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 4)
				if err != nil {
					t.Fatalf("newServeStep IKET (%s, %s): %v", sp.key, dtype, err)
				}
				tsBracket, err := newServeTimestampBracket(eng.dev, iketStep.arena)
				if err != nil {
					iketStep.close()
					t.Fatalf("newServeTimestampBracket: %v", err)
				}
				cal, err := calibrateDeviceGlobaltimer(eng.dev, iketStep.stream, tsBracket)
				if err != nil {
					tsBracket.close()
					iketStep.close()
					t.Fatalf("calibrateDeviceGlobaltimer: %v", err)
				}

				traceID := deriveServeHexID(fmt.Sprintf("lane57-%s-%s:%d", sp.key, dtype, time.Now().UnixNano()), 16)
				sessionID := deriveServeHexID("session:"+traceID, 8)

				// Pre-allocate and pre-touch raw drain buffers and prepare inputs before the session window begins.
				pRaw := make([]byte, len(iketStep.iket.hostDrain))
				d1Raw := make([]byte, len(iketStep.iket.hostDrain))
				clear(pRaw)
				clear(d1Raw)
				iketPrefill := make([]serveRow, 32)
				for j := 0; j < 32; j++ {
					iketPrefill[j] = serveRow{token: promptTokens[j%len(promptTokens)], slot: 0, pos: j}
				}
				pSh, err := iketStep.layout(iketPrefill, []int{31})
				if err != nil {
					t.Fatalf("iket prefill layout: %v", err)
				}
				d1Rows := []serveRow{{token: out[0], slot: 0, pos: 32}}
				runtime.GC()

				// Step 0: 32-token prefill on GPU.
				if _, err := iketStep.run(context.Background(), iketPrefill, []int{31}); err != nil {
					t.Fatalf("iket prefill run: %v", err)
				}

				// Host Action 1: Raw D2H drain of prefill IKET buffer (no OTLP construction yet).
				tDrain0 := time.Now()
				pRaw, err = iketStep.drainIKETRaw(pRaw)
				if err != nil {
					t.Fatalf("iket drain prefill raw: %v", err)
				}
				if err := eng.dev.WithContext(func() error {
					if err := tsBracket.stamp(iketStep.stream, 1); err != nil {
						return err
					}
					return iketStep.stream.Synchronize(context.Background())
				}); err != nil {
					t.Fatalf("iket stamp after prefill drain: %v", err)
				}
				drainWallNs := time.Since(tDrain0).Nanoseconds()

				// Host Action 2: Decode layout preparation before decode step launches on GPU.
				tLayout0 := time.Now()
				d1Sh, err := iketStep.layout(d1Rows, []int{0})
				if err != nil {
					t.Fatalf("iket decode M=1 layout: %v", err)
				}
				layoutWallNs := time.Since(tLayout0).Nanoseconds()

				// Step 1: M=1 decode at pos 32 on GPU.
				if _, err := iketStep.run(context.Background(), d1Rows, []int{0}); err != nil {
					t.Fatalf("iket decode M=1 run: %v", err)
				}

				// Post-session: drain decode buffer & construct OTLP spans outside the GPU session window.
				d1Raw, err = iketStep.drainIKETRaw(d1Raw)
				if err != nil {
					t.Fatalf("iket drain decode M=1 raw: %v", err)
				}
				pTrace, err := iketStep.decodeIKETRaw(pRaw, "llama_serve_prefill_step")
				if err != nil {
					t.Fatalf("iket decode prefill trace: %v", err)
				}
				d1Trace, err := iketStep.decodeIKETRaw(d1Raw, "llama_serve_decode_step")
				if err != nil {
					t.Fatalf("iket decode M=1 trace: %v", err)
				}

				traceOpts, err := traceOptionsFromSettings(testServeSettings(t, 4).Snapshot())
				if err != nil {
					t.Fatal(err)
				}
				var pfFile string
				var pfBaseName string
				var pfBytes int
				_, totalWarpsTraced := mergeIKETTraces(pTrace, d1Trace)
				if outDir != "" && traceOpts.Perfetto {
					pfFile = filepath.Join(outDir, fmt.Sprintf("%s_%s_iket.pftrace", sp.traceSlug, dtype))
					pfBaseName = filepath.Base(pfFile)
					tw, nb, pfErr := writeSessionPerfettoTrace(pfFile, pTrace, d1Trace)
					if pfErr != nil {
						t.Fatalf("writeSessionPerfettoTrace(%q): %v", pfFile, pfErr)
					}
					totalWarpsTraced = tw
					pfBytes = nb
				}

				pSpans, pSummaries, err := iketStep.stepHierarchyToOTLP(pSh, pTrace, &ServeStepOTLPOptions{
					TraceID:         traceID,
					SessionSpanID:   sessionID,
					EmitSessionSpan: false,
					StepIndex:       0,
					Phase:           "prefill",
					BatchRows:       len(iketPrefill),
					GPUName:         preStamp.GPUName,
					DriverVersion:   preStamp.DriverVersion,
					PeakDRAMGBps:    measuredCeilingBW,
					Calibration:     cal,
					TraceOpts:       &traceOpts,
				})
				if err != nil {
					t.Fatalf("iket prefill OTLP: %v", err)
				}

				d1Spans, d1Summaries, err := iketStep.stepHierarchyToOTLP(d1Sh, d1Trace, &ServeStepOTLPOptions{
					TraceID:         traceID,
					SessionSpanID:   sessionID,
					EmitSessionSpan: false,
					StepIndex:       1,
					Phase:           "decode",
					BatchRows:       1,
					GPUName:         preStamp.GPUName,
					DriverVersion:   preStamp.DriverVersion,
					PeakDRAMGBps:    measuredCeilingBW,
					Calibration:     cal,
					TraceOpts:       &traceOpts,
				})
				if err != nil {
					t.Fatalf("iket decode M=1 OTLP: %v", err)
				}

				pEndNs := pSpans[0].End
				drainHostSpan, layoutHostSpan := buildInterstepHostSpans(
					traceID, sessionID,
					pEndNs,
					drainWallNs, layoutWallNs,
					len(pRaw), len(iketStep.hostIO)*4+len(iketStep.iket.hostInit),
				)

				sessionSpan := iketStep.buildSessionSpan(traceID, sessionID, pSpans[0].Start, d1Spans[0].End, &ServeStepOTLPOptions{
					TraceID:                 traceID,
					SessionSpanID:           sessionID,
					SessionKind:             "iket_capture",
					SessionSteps:            "prefill(P=32)+decode(M=1)",
					SessionIsRequestLatency: false,
					GPUName:                 preStamp.GPUName,
					DriverVersion:           preStamp.DriverVersion,
					PeakDRAMGBps:            measuredCeilingBW,
					TraceOpts:               &traceOpts,
					PerfettoTracePath:       pfBaseName,
					TotalWarpsTraced:        totalWarpsTraced,
				})
				sessionDurNs := d1Spans[0].End - pSpans[0].Start
				gpuStepNs := (pSpans[0].End - pSpans[0].Start) + (d1Spans[0].End - d1Spans[0].Start)
				hostInterstepNs := d1Spans[0].Start - pSpans[0].End
				hostWallNs := uint64(max(drainWallNs, 1)) + uint64(max(layoutWallNs, 1))
				var uncoveredNs uint64
				if sessionDurNs > gpuStepNs+hostWallNs {
					uncoveredNs = sessionDurNs - (gpuStepNs + hostWallNs)
				}
				gpuStepCoverage := float64(gpuStepNs) / float64(max(sessionDurNs, 1))
				sessionSpan.Attrs["gpu.measured_ceiling_dram_gbps"] = measuredCeilingBW
				sessionSpan.Attrs["gpu.spec_peak_dram_gbps"] = specPeakBW
				sessionSpan.Attrs["session.gpu_step_ns"] = int64(gpuStepNs)
				sessionSpan.Attrs["session.host_interstep_ns"] = int64(hostInterstepNs)
				sessionSpan.Attrs["session.host_wall_ns"] = int64(hostWallNs)
				sessionSpan.Attrs["session.uncovered_ns"] = int64(uncoveredNs)
				sessionSpan.Attrs["session.gpu_step_coverage"] = gpuStepCoverage

				allSpans := make([]cudaotlp.Span, 0, 3+len(pSpans)+len(d1Spans))
				allSpans = append(allSpans, sessionSpan)
				allSpans = append(allSpans, pSpans...)
				allSpans = append(allSpans, drainHostSpan, layoutHostSpan)
				allSpans = append(allSpans, d1Spans...)

				if len(allSpans) > DefaultHoneycombMaxSpans {
					t.Fatalf("[%s %s] trace produced %d spans, exceeding Honeycomb 32,000-span waterfall limit", sp.key, dtype, len(allSpans))
				}
				if !traceOpts.EmitsAllWarps() && len(allSpans) > 4000 {
					t.Fatalf("[%s %s] compact exemplar trace produced %d spans, want <= 4000", sp.key, dtype, len(allSpans))
				}

				childCoverage, _, _, covErr := validateSessionSpanCoverage(allSpans, 0.95)
				if covErr != nil {
					t.Fatalf("[%s %s] session coverage check failed: %v", sp.key, dtype, covErr)
				}
				if _, err := cudaotlp.InspectExport(allSpans); err != nil {
					t.Fatalf("[%s %s] cudaotlp.InspectExport failed: %v", sp.key, dtype, err)
				}
				byHL, byKind := countSpansByHierarchy(allSpans)
				t.Logf("[%s] IKET %s session=%.2f ms (prefill=%.2f ms, host_drain=%.2f ms, host_layout=%.2f ms, decode=%.2f ms): gpu_coverage=%.2f%%, child_coverage=%.2f%%, spans=%d (hl=%v, warps_traced=%d, pftrace=%s %d B)",
					sp.key, dtype,
					float64(sessionDurNs)/1e6,
					float64(pSpans[0].End-pSpans[0].Start)/1e6,
					float64(drainHostSpan.End-drainHostSpan.Start)/1e6,
					float64(layoutHostSpan.End-layoutHostSpan.Start)/1e6,
					float64(d1Spans[0].End-d1Spans[0].Start)/1e6,
					gpuStepCoverage*100.0,
					childCoverage*100.0,
					len(allSpans),
					byHL,
					totalWarpsTraced,
					pfBaseName,
					pfBytes,
				)

				var traceFile string
				if outDir != "" {
					var buf bytes.Buffer
					if err := cudaotlp.WriteSpansJSONL(&buf, allSpans); err != nil {
						t.Fatalf("WriteSpansJSONL: %v", err)
					}
					traceFile = filepath.Join(outDir, fmt.Sprintf("%s_%s_iket.jsonl", sp.traceSlug, dtype))
					if err := os.WriteFile(traceFile, buf.Bytes(), 0o644); err != nil {
						t.Fatalf("WriteFile(%q): %v", traceFile, err)
					}
					t.Logf("[%s] wrote %s (%d spans, %d bytes, trace_id=%s)", sp.key, traceFile, len(allSpans), buf.Len(), traceID)
				}

				tsBracket.close()
				iketStep.close()
				t.Setenv("LLAMA_SERVE_EAGER", "")

				decGEMMShare, _ := d1Spans[0].Attrs["step.gemm_share"].(float64)
				decCustomShare, _ := d1Spans[0].Attrs["step.custom_kernel_share"].(float64)
				decSkew, _ := d1Spans[0].Attrs["step.max_warp_skew_ns"].(int64)
				prefGEMMShare, _ := pSpans[0].Attrs["step.gemm_share"].(float64)
				prefCustomShare, _ := pSpans[0].Attrs["step.custom_kernel_share"].(float64)

				return scalingServeDTypeResult{
					DType:                  dtype,
					SetupTimeSec:           setupSec,
					WeightBytes:            weightBytes,
					KVCacheBytes:           kvCacheBytes,
					DeviceBytes:            totalDeviceBytes,
					Slots:                  sp.slots,
					Decode:                 decodePoints,
					Prefill:                prefillPoints,
					GreedyTokens:           greedy,
					GreedyText:             greedyText,
					TraceID:                traceID,
					TraceFile:              traceFile,
					TraceSpans:             len(allSpans),
					PerfettoFile:           pfFile,
					PerfettoBytes:          pfBytes,
					TotalWarpsTraced:       totalWarpsTraced,
					SpanCountsByHierarchy:  byHL,
					SpanCountsByKind:       byKind,
					SessionDurationMs:      float64(sessionDurNs) / 1e6,
					SessionGPUStepMs:       float64(gpuStepNs) / 1e6,
					SessionHostInterstepMs: float64(hostInterstepNs) / 1e6,
					SessionGPUStepCoverage: gpuStepCoverage,
					SessionChildCoverage:   childCoverage,
					DecodeGEMMShare:        decGEMMShare,
					DecodeCustomShare:      decCustomShare,
					DecodeMaxSkewNs:        decSkew,
					PrefillGEMMShare:       prefGEMMShare,
					PrefillCustomShare:     prefCustomShare,
					DecodeStages:           d1Summaries,
					PrefillStages:          pSummaries,
				}
			}

			serveBF16 := runServeDType("bf16")
			runtime.GC()
			serveFP8 := runServeDType("fp8")
			runtime.GC()

			// 5. Explicit 5-round interleaved ABBA M=1 comparison for 1B and 8B (holding both BF16 and FP8 steps live).
			var abbaRes *abbaM1Comparison
			if existingRep != nil && existingRep.ABBAM1 != nil {
				abbaRes = existingRep.ABBAM1
			} else if sp.key == "1b" || sp.key == "8b" {
				abbaPre := sampleGPUContention()
				t.Setenv("LLAMA_SERVE_IKET", "")
				t.Setenv("LLAMA_SERVE_IKET_SUBSTAGES", "")
				t.Setenv("LLAMA_SERVE_IKET_OTLP_OUT", "")
				t.Setenv("LLAMA_SERVE_EAGER", "")

				t.Setenv("LLAMA_SERVE_DTYPE", "bf16")
				bf16Step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 4)
				if err != nil {
					t.Fatalf("newServeStep ABBA bf16 (%s): %v", sp.key, err)
				}
				t.Setenv("LLAMA_SERVE_DTYPE", "fp8")
				fp8Step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 4)
				if err != nil {
					bf16Step.close()
					t.Fatalf("newServeStep ABBA fp8 (%s): %v", sp.key, err)
				}

				seed := make([]serveRow, 32)
				for p := 0; p < 32; p++ {
					seed[p] = serveRow{token: promptTokens[p%len(promptTokens)], slot: 0, pos: p}
				}
				if _, err := bf16Step.run(context.Background(), seed, []int{31}); err != nil {
					fp8Step.close()
					bf16Step.close()
					t.Fatalf("ABBA seed bf16: %v", err)
				}
				if _, err := fp8Step.run(context.Background(), seed, []int{31}); err != nil {
					fp8Step.close()
					bf16Step.close()
					t.Fatalf("ABBA seed fp8: %v", err)
				}

				const abbaSteps = 32
				const abbaRounds = 5
				runTrial := func(st *serveStep, eager bool) float64 {
					st.eager = eager
					// 2 warmup steps before timed window
					for w := 0; w < 2; w++ {
						if _, err := st.run(context.Background(), []serveRow{{token: promptTokens[w%len(promptTokens)], slot: 0, pos: 32 + w}}, []int{0}); err != nil {
							t.Fatalf("ABBA warmup: %v", err)
						}
					}
					t0 := time.Now()
					for sIdx := 0; sIdx < abbaSteps; sIdx++ {
						if _, err := st.run(context.Background(), []serveRow{{token: promptTokens[sIdx%len(promptTokens)], slot: 0, pos: 36 + sIdx}}, []int{0}); err != nil {
							t.Fatalf("ABBA step: %v", err)
						}
					}
					dur := time.Since(t0)
					st.eager = false
					return float64(dur.Microseconds()) / 1000.0 / float64(abbaSteps)
				}

				var bf16S, fp8GraphS, fp8EagerS []float64
				for r := 0; r < abbaRounds; r++ {
					if r%2 == 0 {
						// A -> B(graph) -> B(eager)
						bf16S = append(bf16S, runTrial(bf16Step, false))
						fp8GraphS = append(fp8GraphS, runTrial(fp8Step, false))
						fp8EagerS = append(fp8EagerS, runTrial(fp8Step, true))
					} else {
						// B(eager) -> B(graph) -> A
						fp8EagerS = append(fp8EagerS, runTrial(fp8Step, true))
						fp8GraphS = append(fp8GraphS, runTrial(fp8Step, false))
						bf16S = append(bf16S, runTrial(bf16Step, false))
					}
				}
				fp8Step.close()
				bf16Step.close()
				abbaPost := sampleGPUContention()

				bfMed, bfMin, bfMax := statsFloat64(bf16S)
				fgMed, fgMin, fgMax := statsFloat64(fp8GraphS)
				feMed, feMin, feMax := statsFloat64(fp8EagerS)
				t.Logf("[%s] ABBA M=1 (%d interleaved rounds, %d steps/round): BF16=%.2f ms [%.2f..%.2f] (%v) | FP8(graph)=%.2f ms [%.2f..%.2f] (%v) | FP8(eager)=%.2f ms [%.2f..%.2f] (%v) | clocks=%s/%s power=%s temp=%s",
					sp.key, abbaRounds, abbaSteps,
					bfMed, bfMin, bfMax, bf16S,
					fgMed, fgMin, fgMax, fp8GraphS,
					feMed, feMin, feMax, fp8EagerS,
					abbaPost.SMClockMHz, abbaPost.MemClockMHz, abbaPost.PowerDrawW, abbaPost.TempC)

				abbaRes = &abbaM1Comparison{
					Rounds:            abbaRounds,
					StepsPerTrial:     abbaSteps,
					BF16SamplesMs:     bf16S,
					BF16MedianMs:      bfMed,
					BF16MinMs:         bfMin,
					BF16MaxMs:         bfMax,
					FP8GraphSamplesMs: fp8GraphS,
					FP8GraphMedianMs:  fgMed,
					FP8GraphMinMs:     fgMin,
					FP8GraphMaxMs:     fgMax,
					FP8EagerSamplesMs: fp8EagerS,
					FP8EagerMedianMs:  feMed,
					FP8EagerMinMs:     feMin,
					FP8EagerMaxMs:     feMax,
					PreStamp:          abbaPre,
					PostStamp:         abbaPost,
				}
			}

			var logitCos float64
			if existingRep != nil && existingRep.LogitCosineBF16FP8 > 0 {
				logitCos = existingRep.LogitCosineBF16FP8
			} else {
				logitCos = cosineSimilarityFloat32(bf16FirstLogits, fp8FirstLogits)
			}
			t.Logf("[%s] BF16 vs FP8 first-step LogitCosine = %.6f (BF16 text=%q, FP8 text=%q)",
				sp.key, logitCos, serveBF16.GreedyText, serveFP8.GreedyText)
			if logitCos < 0.99 {
				t.Fatalf("[%s] BF16 vs FP8 LogitCosine = %.6f, want >= 0.99", sp.key, logitCos)
			}

			postStamp := sampleGPUContention()
			if !postStamp.PostRunIdle {
				t.Fatalf("post-run GPU contention detected: %v", postStamp.OtherComputePIDs)
			}

			paramsB := math.Round((float64(engWeightBytes)/2.0/1e9)*100) / 100
			rep := scalingModelReport{
				ModelKey:           sp.key,
				ModelName:          cfg.Name,
				ModelPath:          cfg.ModelPath,
				ParamsB:            paramsB,
				Layers:             cfg.NumLayers,
				HiddenSize:         cfg.Dim,
				IntermediateSize:   cfg.HiddenDim,
				NumHeads:           cfg.NumHeads,
				NumKVHeads:         cfg.NumKVHeads,
				HeadDim:            cfg.HeadDim,
				VocabSize:          cfg.VocabSize,
				ColdLoadTimeSec:    coldLoadSec,
				UploadTimeSec:      uploadSec,
				TotalInitTimeSec:   totalInitSec,
				RetainedDTypes:     retainedDTypes,
				PeakHostRSSMB:      peakRSSMB,
				EngineWeightBytes:  engWeightBytes,
				EngineDeviceBytes:  engDeviceBytes,
				DRAMCeiling:        dramCeiling,
				CLIEager:           cliEager,
				CLICUDAGraph:       cliGraph,
				ServeBF16:          serveBF16,
				ServeFP8:           serveFP8,
				ABBAM1:             abbaRes,
				LogitCosineBF16FP8: logitCos,
				PreContention:      preStamp,
				PostContention:     postStamp,
			}
			if outDir != "" {
				raw, err := json.MarshalIndent(rep, "", "  ")
				if err != nil {
					t.Fatal(err)
				}
				jsonPath := filepath.Join(outDir, fmt.Sprintf("scaling_%s.json", sp.key))
				if err := os.WriteFile(jsonPath, raw, 0o644); err != nil {
					t.Fatal(err)
				}
				t.Logf("[%s] wrote summary JSON to %s", sp.key, jsonPath)
			}
		})
	}
}
