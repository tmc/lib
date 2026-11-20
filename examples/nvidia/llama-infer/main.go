// Command llama-infer demonstrates an end-to-end tensor LLM inference runtime
// executing full Hugging Face BPE tokenization, 100% GPU-resident transformer decoder
// forward passes, KV-cache management, GQA causal attention, SwiGLU MLP, and token generation
// with integrated pprof GPU SASS profiling and Perfetto timeline tracing.
package main

import (
	"context"
	_ "embed"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/examples/internal/llamaegraph"
	"github.com/tmc/lib/lm/speculative"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/host/grammar"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

var engineStepTimesFlag = flag.Bool("engine-step-times", false, "record synchronized CPU-wall input-to-host-token steps (requires explicit tokens, greedy N128)")

var (
	modelPath             = flag.String("model", "", "path to model directory containing config.json, tokenizer.json, and model.safetensors")
	promptFlag            = flag.String("prompt", "The capital of France is", "text prompt for model generation")
	tokenIDsFlag          = flag.String("token-ids", "", "comma-separated int32 prompt token IDs (overrides -prompt tokenization when non-empty)")
	stepsFlag             = flag.Int("steps", 10, "number of autoregressive tokens to generate")
	tempFlag              = flag.Float64("temp", 0.0, "sampling temperature (0.0 = greedy argmax)")
	seedFlag              = flag.Uint64("seed", 0, "deterministic Philox-4x32-10 sequence seed for sampling")
	topKFlag              = flag.Int("top-k", 0, "top-k sampling cutoff (0 = disabled)")
	topPFlag              = flag.Float64("top-p", 1.0, "sorting-free cumulative probability mass top-p cutoff in [0, 1]")
	minPFlag              = flag.Float64("min-p", 0.0, "min-p relative probability threshold in [0, 1]")
	jsonSchemaFlag        = flag.String("json-schema", "", "optional JSON Schema constraining token sampling")
	syncGuardFlag         = flag.String("sync-guard", "", "host synchronization guard mode for decode graph execution: allow, warn, or reject")
	yocoProducersFlag     = flag.Int("yoco-producers", 0, "print the YoCo cross-layer KV sharing plan for this many producer layers; decode does not apply it (0 = off)")
	swaWindowFlag         = flag.Int("swa-window", 0, "print the sliding-window attention (SWA) bounded replay plan for this window; decode does not apply it (0 = off)")
	tracePath             = flag.String("trace", "", "write Perfetto protobuf timeline trace to file (.pftrace)")
	profilePath           = flag.String("profile", "", "write GPU SASS/PTX pprof profile to file (.pprof)")
	disasmFlag            = flag.String("disasm", "", "print JIT-compiled disassembly for kernel (e.g. LinearGEMV, RMSNorm, all)")
	disasmModeFlag        = flag.String("disasm-mode", "both", "disassembly format mode: both, ptx, or sass")
	fuseEGraphFlag        = flag.Bool("fuse-egraph", false, "enable pure-Go E-Graph megakernel fusion (fused RMSNorm+QKV and SwiGLU)")
	fuseDecodeFlag        = flag.Bool("fuse-decode", false, "Use 5-node/layer norm-folded and epilogue-fused decode kernels")
	specDraftFlag         = flag.Int("draft", 0, "speculative decoding draft budget (e.g. 3..5, 0 = disabled)")
	benchFlag             = flag.Bool("bench", false, "run benchstat-compatible benchmark suite")
	benchCountFlag        = flag.Int("bench-count", 10, "number of benchmark iterations to run")
	weightDTypeFlag       = flag.String("weight-dtype", "f32", "device storage of matrix weights: f32 or bf16 (bf16 rounds to nearest even; exact for BF16 checkpoints)")
	warmUpFlag            = flag.Bool("warmup", true, "with -egraph and -cuda-graph, run a throwaway prefill and decode step before the prompt; Ready Time includes it")
	cudaGraphFlag         = flag.Bool("cuda-graph", false, "replay the single-token decode step as an explicit CUDA graph")
	stepTimesFlag         = flag.Bool("step-times", false, "time every forward pass with CUDA events and print each step's wall and event nanoseconds")
	egraphFlag            = flag.Bool("egraph", false, "run norms, projections, SwiGLU and residuals as nvidia/x/egraph/cudalower generated kernels (needs -weight-dtype bf16)")
	egraphTempFlag        = flag.Uint64("egraph-temp-bytes", 0, "with -egraph, maximum generated-plan temporary arena bytes (0: unlimited)")
	egraphMegaFlag        = flag.Bool("egraph-mega", false, "with -egraph, run each generated plan as one persistent megakernel launch")
	egraphAttnFlag        = flag.Bool("egraph-attn", true, "with -egraph, run RoPE, the KV-cache store and attention as generated kernels over a BF16 KV cache; false keeps llama-infer's and prefills token by token")
	egraphPrefillFlag     = flag.Bool("egraph-prefill", true, "with -egraph, prefill a prompt of more than one token in batched chunks; false prefills token by token")
	egraphStageFlag       = flag.Bool("egraph-stage-weights", false, "with -egraph, stage QKV, gate/up and down narrow-prefill weights in shared memory")
	egraphChunkFlag       = flag.Int("egraph-prefill-rows", 0, "with -egraph, the prefill chunk in rows (0: the KV cache length, so a prompt is one chunk)")
	maxContextFlag        = flag.Int("max-context", 0, "KV cache length in tokens (0: the model's max_position_embeddings; more is an error)")
	afmoeScatterFlag      = flag.String("afmoe-scatter", "", "with explicitly enabled AFMoE: bf16-expert-order or fp32-then-bf16")
	egraphPDLFlag         = flag.Bool("egraph-pdl", false, "with -egraph, launch each generated kernel as the programmatic dependent of the one before it (sm_90 and newer; ignored on older devices)")
	egraphSplitsFlag      = flag.Int("egraph-attn-splits", -1, "with -egraph-attn, split decode attention's keys among this many CTAs per KV head (-1: SMs / KV heads; 0: no splits)")
	egraphEmitFlag        = flag.String("egraph-emit", "", "write the e-graph kernels for -egraph-target, planned for -model's config.json, to this directory and exit; needs no GPU")
	egraphTargetFlag      = flag.String("egraph-target", "sm_121a", "with -egraph-emit, the target or product to plan for, such as sm_103a, GB300 or H200; with -egraph, it must name this device's target (default: the device's)")
	egraphIKETFlag        = flag.String("egraph-iket", "", "with -egraph and -egraph-attn, time every generated decode kernel per CTA with IKET and write the session, decode step, layer and kernel spans to this file as OTLP JSONL")
	egraphL2GBpsFlag      = flag.Float64("egraph-l2-gbps", 0, "with -egraph-iket, the device's L2 read rate in GB/s, as measured: the cost model then prices a decode step whose bytes fit in the device's L2, whose size it reads from the driver, at this rate")
	egraphIKETDelayFlag   = flag.String("egraph-iket-delay", "", "with -egraph-iket, kernel:ns plants a busy-wait of ns nanoseconds at the end of every CTA of decode kernel kernel (the index -egraph-iket prints), for a positive control")
	egraphCrossLayerFlag  = flag.Bool("egraph-cross-layer", false, "with -egraph, fuse each layer's post plan with the next layer's attn_in plan across the inter-layer boundary")
	egraphPTXASLoopFlag   = flag.Bool("egraph-ptxas-loop", false, "with -egraph, refine generated decode plans with closed-loop ptxas -v spill and register feedback")
	egraphPGOCacheDirFlag = flag.String("egraph-pgo-cache-dir", "", "with -egraph, directory for verified on-disk PGO schedules and cubins")
	egraphAutonomousFlag  = flag.Bool("egraph-autonomous", false, "with -egraph, enable the autonomous cross-layer flight-control decode engine")
	tpFlag                = flag.Int("tp", 0, "with -egraph, run the decode step tensor-parallel over this many ranks (Megatron-sharded layers, an all-reduce after o_proj and down); prompts prefill token by token")
	tpModeFlag            = flag.String("tp-mode", "serial", "with -tp and -tp-backend device, how ranks share the one GPU: serial (one stream), streams (one stream per rank) or green (one green-context SM partition per rank)")
	tpBackendFlag         = flag.String("tp-backend", "device", "with -tp, the all-reduce: device (a kernel reading every rank's buffer; all ranks on one GPU) or nccl (one GPU per rank)")
	tpFuseFlag            = flag.Bool("tp-fuse", false, "with -tp, fuse each all-reduce into the row-parallel GEMM epilogue (red.global.add into one shared buffer; one GPU only)")
)

// engineStepOptionsFromFlags reports the flags that -engine-step-times
// validates, for both the dense and the AFMoE routes.
func engineStepOptionsFromFlags() engineStepOptions {
	return engineStepOptions{
		Steps: *stepsFlag, Draft: *specDraftFlag, TP: *tpFlag, Bench: *benchFlag,
		StepTimes: *stepTimesFlag, Trace: *tracePath != "", Profile: *profilePath != "",
		Disasm: *disasmFlag != "", Emit: *egraphEmitFlag != "",
		Greedy:         *tempFlag == 0 && *topKFlag == 0 && *topPFlag == 1 && *minPFlag == 0 && *jsonSchemaFlag == "",
		ExplicitTokens: *tokenIDsFlag != "",
	}
}

// processStart is when the program started, for the ready time it
// reports before the prompt runs.
var processStart = time.Now()

func main() {
	flag.Parse()
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() (rerr error) {
	if *trainStepsFlag > 0 {
		return runTrain(*modelPath)
	}
	var err error
	if tracing, err = resolveEgraphTracing(egraphFlagTraceInputs()); err != nil {
		return err
	}
	tracing.apply()
	if tracing.ModeSet {
		fmt.Printf("Tracing: %s\n", tracing.describe())
	}
	if routed, err := routeAfmoeFromFlags(); routed || err != nil {
		return err
	}
	if *engineStepTimesFlag {
		if err := validateEngineStepOptions(engineStepOptionsFromFlags()); err != nil {
			return err
		}
	}

	if *disasmFlag != "" {
		return printKernelDisassembly(*disasmFlag, *disasmModeFlag)
	}
	if *egraphEmitFlag != "" {
		cfg, err := LoadModelConfig(findDefaultModelPath())
		if err != nil {
			return err
		}
		if err := limitContext(cfg, *maxContextFlag); err != nil {
			return fmt.Errorf("-max-context: %w", err)
		}
		prefillRows := -1
		if !*egraphPrefillFlag || !*egraphAttnFlag {
			prefillRows = 0
		} else if *egraphChunkFlag > 0 {
			prefillRows = *egraphChunkFlag
		}
		splits := *egraphSplitsFlag
		if !*egraphAttnFlag {
			splits = 0
		}
		return emitEgraph(*egraphEmitFlag, *egraphTargetFlag, cfg, egraphOptions{
			Mega:         *egraphMegaFlag,
			Attn:         *egraphAttnFlag,
			PrefillRows:  prefillRows,
			StageWeights: *egraphStageFlag,
			AttnSplits:   splits,
			CrossLayer:   *egraphCrossLayerFlag || *egraphAutonomousFlag,
			PTXASLoop:    *egraphPTXASLoopFlag,
			PGOCacheDir:  *egraphPGOCacheDirFlag,
			Autonomous:   *egraphAutonomousFlag,
		})
	}

	var tracer *obs_cudaprof.Tracer
	if *tracePath != "" {
		f, err := os.Create(*tracePath)
		if err != nil {
			return fmt.Errorf("create trace file: %w", err)
		}
		defer closeInto(&rerr, f, "close trace file")
		tracer = obs_cudaprof.NewTraceCollector(f)
		fmt.Printf("[Observability] Timeline trace enabled -> %s\n", *tracePath)
	}

	var profSession *obs_cudaprof.Session
	if *profilePath != "" {
		f, err := os.Create(*profilePath)
		if err != nil {
			return fmt.Errorf("create profile file: %w", err)
		}
		defer closeInto(&rerr, f, "close profile file")
		profSession = obs_cudaprof.NewSession(f)
		// Registered after the file's, so the session flushes into the
		// file before the file closes.
		defer closeInto(&rerr, profSession, "close profile session")
		fmt.Printf("[Profiling] GPU pprof SASS profiler enabled -> %s\n", *profilePath)
	}

	// 1. Load or initialize Tokenizer
	effectivePath := findDefaultModelPath()
	tokenizer, tokType, err := loadRunTokenizer(effectivePath, *engineStepTimesFlag)
	if err != nil {
		return err
	}

	dtype, err := parseWeightDType(*weightDTypeFlag)
	if err != nil {
		return err
	}
	if *cudaGraphFlag && *specDraftFlag > 0 {
		return errors.New("-cuda-graph cannot be combined with -draft")
	}

	// Retain the device's context, if there is one, for 100% GPU-resident
	// execution. Whether there is one decides how the weights load.
	dev, devErr := cuda.NewDevice(0)
	if *engineStepTimesFlag && devErr != nil {
		return fmt.Errorf("-engine-step-times requires CUDA: %w", devErr)
	}
	if devErr == nil {
		if err := gpuSamplingErr(*tempFlag, *jsonSchemaFlag); err != nil {
			return err
		}
	}
	if devErr == nil {
		defer func() {
			// Work on an undrained stream may still use the context.
			if errors.Is(rerr, errReleasesHeld) {
				return
			}
			if cerr := dev.Close(); cerr != nil {
				rerr = errors.Join(rerr, fmt.Errorf("close device: %w", cerr))
			}
		}()
	}

	// 2. Load or generate Model Weights. The GPU path streams them from
	// the checkpoint to the device as it uploads them; only the CPU
	// reference reads them all into host memory, as float32.
	var (
		weights *ModelWeights
		ck      checkpoint
		tied    bool
		cfg     *ModelConfig
	)
	if devErr == nil {
		ck, cfg, tied, err = openCheckpoint(effectivePath)
		if err != nil {
			return err
		}
		defer closeInto(&rerr, ck, "close checkpoint")
		if err := limitContext(cfg, *maxContextFlag); err != nil {
			return fmt.Errorf("-max-context: %w", err)
		}
		// The tensor-parallel decoder cuts each rank's shard from the
		// float32 host weights.
		if *tpFlag > 0 {
			if weights, _, err = loadWeights(effectivePath); err != nil {
				return err
			}
		}
	} else {
		weights, cfg, err = loadWeights(effectivePath)
		if err != nil {
			return err
		}
		if err := limitContext(cfg, *maxContextFlag); err != nil {
			return fmt.Errorf("-max-context: %w", err)
		}
	}
	if effectivePath != "" {
		fmt.Printf("[Model Loader] Loaded real weights from %s (layers: %d, hidden: %d)\n",
			effectivePath, cfg.NumHiddenLayers, cfg.HiddenSize)
	} else {
		fmt.Printf("[Model Loader] No model path given; initialized testing LLaMA model (layers: %d, hidden: %d, heads: %d, kv_heads: %d)\n",
			cfg.NumHiddenLayers, cfg.HiddenSize, cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
	}

	// 3. Tokenize Prompt (or parse explicit -token-ids)
	var promptTokens []int32
	if *tokenIDsFlag != "" {
		promptTokens, err = parseTokenIDs(*tokenIDsFlag, cfg.VocabSize)
		if err != nil {
			return fmt.Errorf("parse -token-ids: %w", err)
		}
	} else {
		promptTokens, err = encodePrompt(tracer, tokenizer, *promptFlag)
		if err != nil {
			return fmt.Errorf("tokenize prompt: %w", err)
		}
		if promptTokens, err = effectivePrompt(promptTokens, cfg.VocabSize); err != nil {
			return err
		}
	}

	if *logitsOutFlag == "" && *logitsRefFlag {
		return errors.New("-logits-ref needs -logits-out")
	}
	if (*scoreTextFlag == "") != (*scoreOutFlag == "") || *scoreTextFlag != "" && (*logitsOutFlag != "" || *specDraftFlag > 0) {
		return errors.New("-score-text needs -score-out, and neither -logits-out nor -draft")
	}
	if *logitsRefFlag {
		if weights == nil {
			if weights, _, err = loadWeights(effectivePath); err != nil {
				return err
			}
		}
		return writeRefLogits(weights, cfg, promptTokens)
	}

	fmt.Printf("\n=== Tensor LLM Inference Engine ===\n")
	fmt.Printf("Tokenizer : %s\n", tokType)
	fmt.Printf("Prompt    : %q\n", *promptFlag)
	fmt.Printf("Tokens    : %v\n", promptTokens)
	fmt.Printf("Generating: %d tokens (temp=%.2f)\n\n", *stepsFlag, *tempFlag)

	if *yocoProducersFlag > 0 {
		topo, yerr := buildModelYOCOTopology(cfg.NumHiddenLayers, *yocoProducersFlag, *swaWindowFlag)
		if yerr != nil {
			return yerr
		}
		fmt.Printf("[KV Topology] YoCo cross-layer KV sharing plan, not applied to decode (%d/%d producer layers, %.1f%% memory savings)\n",
			*yocoProducersFlag, cfg.NumHiddenLayers, topo.MemorySavingsRatio()*100)
	}
	if *swaWindowFlag > 0 {
		win, serr := planLayerSWAReplay(len(promptTokens)+*stepsFlag, 1, *swaWindowFlag, *specDraftFlag, 64)
		if serr != nil {
			return serr
		}
		fmt.Printf("[KV Topology] SWA bounded replay plan, not applied to decode (window: %d, active: %d tokens, pages: %d)\n",
			*swaWindowFlag, win.ActiveTokens, win.RequiredPages)
	}

	if devErr == nil {
		name, err := dev.Name()
		if err != nil {
			return fmt.Errorf("device name: %w", err)
		}
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			return fmt.Errorf("device compute capability: %w", err)
		}
		fmt.Printf("[Execution Target] Running 100%% GPU-Resident on %s (sm_%d%d)\n", name, major, minor)

		return dev.WithContext(func() error {
			err := runGPUInference(dev, ck, weights, cfg, tied, tokenizer, promptTokens, major, minor, tracer, profSession)
			// Nsight Systems flushes its trace from a C atexit handler,
			// which a Go exit skips; without this stop its report of the
			// run holds no kernels.
			return errors.Join(err, driver.ProfilerStop())
		})
	}

	if dtype != weightF32 {
		return fmt.Errorf("-weight-dtype %s needs a CUDA device (%v); the CPU reference runs float32 only", dtype, devErr)
	}
	if *cudaGraphFlag {
		return fmt.Errorf("-cuda-graph needs a CUDA device (%v); the CPU reference has no graph executor", devErr)
	}
	fmt.Printf("[Execution Target] CUDA device unavailable (%v). Running CPU reference executor.\n", devErr)
	return runCPUInference(weights, cfg, tokenizer, promptTokens, tracer, profSession)
}

func runGPUInference(
	dev *cuda.Device,
	ck checkpoint,
	w *ModelWeights,
	cfg *ModelConfig,
	tied bool,
	tokenizer Tokenizer,
	promptTokens []int32,
	major, minor int,
	tracer *obs_cudaprof.Tracer,
	prof *obs_cudaprof.Session,
) (rerr error) {
	// The deferred releases below record their errors in td, which is
	// joined into the result last. Once the step timer reports that its
	// stream did not drain, the releases that run after it keep their
	// resources, which the undrained work may still use.
	td := new(teardown)
	defer func() {
		rerr = errors.Join(rerr, td.err())
	}()

	// Refuse an e-graph target other than the device's before uploading
	// anything.
	targetSet := false
	flag.Visit(func(f *flag.Flag) { targetSet = targetSet || f.Name == "egraph-target" })
	if *egraphFlag && targetSet {
		want, err := devicetable.LookupProfile(*egraphTargetFlag)
		if err != nil {
			return fmt.Errorf("e-graph target: %w", err)
		}
		if err := checkEgraphTarget(devicetable.TargetName(major, minor), want); err != nil {
			return err
		}
	}

	// Compile GPU kernel modules
	gm, err := CompileGPUModules(dev)
	if gm != nil {
		defer func() {
			if td.held() {
				return
			}
			if cerr := gm.Close(); cerr != nil {
				td.add(fmt.Errorf("close gpu modules: %w", cerr))
			}
		}()
	}
	if err != nil {
		return fmt.Errorf("compile gpu modules: %w", err)
	}

	attnModCompiled, err := compileAttention(major, minor)
	if err != nil {
		return fmt.Errorf("compile attn: %w", releaseErrorOwner(err))
	}
	attnMod, err := attnModCompiled.Load(dev)
	if err != nil {
		return releaseErrorOwner(err)
	}
	defer func() {
		if td.held() {
			return
		}
		if cerr := attnMod.Close(); cerr != nil {
			td.add(fmt.Errorf("close attention module: %w", cerr))
		}
	}()
	attnFn, err := attnMod.Function("CausalFlashAttentionDecode")
	if err != nil {
		return fmt.Errorf("lookup kernel CausalFlashAttentionDecode: %w", err)
	}

	sampleModCompiled, err := cudasample.Compile(major, minor)
	if err != nil {
		return fmt.Errorf("compile sampler: %w", releaseErrorOwner(err))
	}
	sampleMod, err := sampleModCompiled.Load(dev)
	if err != nil {
		return releaseErrorOwner(err)
	}
	defer func() {
		if td.held() {
			return
		}
		if cerr := sampleMod.Close(); cerr != nil {
			td.add(fmt.Errorf("close sampler module: %w", cerr))
		}
	}()
	sampleFn, err := sampleMod.Function("ArgmaxLogits")
	if err != nil {
		return fmt.Errorf("lookup kernel ArgmaxLogits: %w", err)
	}

	// Upload weights directly into GPU VRAM
	dtype, err := parseWeightDType(*weightDTypeFlag)
	if err != nil {
		return err
	}
	// streamModel can return the weights it could not free along with its
	// error; release them on every path.
	gpuWeights, err := streamModel(dev, ck, cfg, tied, dtype)
	if gpuWeights != nil {
		defer func() {
			if td.held() {
				return
			}
			if ferr := gpuWeights.Free(); ferr != nil {
				td.add(fmt.Errorf("free gpu weights: %w", ferr))
			}
		}()
	}
	if err != nil {
		return fmt.Errorf("upload weights to gpu: %w", err)
	}

	// Allocate GPU KV Cache & Scratchpad
	headDim := cfg.HeadDim()
	// cudakv.New can return a cache to close along with its error.
	kvCache, err := cudakv.New(dev, cfg.NumHiddenLayers, cfg.NumKeyValueHeads, headDim, cfg.MaxSeqLen)
	if kvCache != nil {
		defer func() {
			if td.held() {
				return
			}
			if cerr := kvCache.Close(); cerr != nil {
				td.add(fmt.Errorf("close kv cache: %w", cerr))
			}
		}()
	}
	if err != nil {
		return fmt.Errorf("alloc kv cache: %w", err)
	}

	scratch, err := NewGPUScratchpad(dev, cfg)
	if scratch != nil {
		defer func() {
			if td.held() {
				return
			}
			if ferr := scratch.Free(); ferr != nil {
				td.add(fmt.Errorf("free scratchpad: %w", ferr))
			}
		}()
	}
	if err != nil {
		return fmt.Errorf("alloc scratchpad: %w", err)
	}

	if *egraphMegaFlag && !*egraphFlag {
		return errors.New("-egraph-mega needs -egraph")
	}
	if *egraphIKETFlag != "" && (!*egraphFlag || !*egraphAttnFlag || *tpFlag > 0 || *specDraftFlag > 0 || *benchFlag) {
		return errors.New("-egraph-iket needs -egraph with -egraph-attn, and not -tp, -draft or -bench")
	}
	if *egraphIKETDelayFlag != "" && *egraphIKETFlag == "" {
		return errors.New("-egraph-iket-delay needs -egraph-iket")
	}
	if *egraphL2GBpsFlag != 0 && *egraphIKETFlag == "" {
		return errors.New("-egraph-l2-gbps needs -egraph-iket")
	}
	iketDelay, err := parseEgraphIKETDelay(*egraphIKETDelayFlag)
	if err != nil {
		return err
	}
	if *tpFlag > 0 && (!*egraphFlag || !*egraphAttnFlag || *egraphMegaFlag || *egraphPDLFlag || *cudaGraphFlag || *specDraftFlag > 0) {
		return errors.New("-tp needs -egraph with -egraph-attn, and not -egraph-mega, -egraph-pdl, -cuda-graph or -draft")
	}
	var tpd *tpDecoder
	if *tpFlag > 0 {
		mode, err := ncclx.ParseMode(*tpModeFlag)
		if err != nil {
			return err
		}
		splits := *egraphSplitsFlag
		if splits < 0 {
			// The same splits as the unsharded decoder, so each head's
			// attention sums in the same order at every TP degree.
			sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
			if err != nil {
				return fmt.Errorf("read SM count: %w", err)
			}
			splits = max(1, sms/cfg.NumKeyValueHeads)
		}
		tpd, err = newTPDecoder(dev, w, cfg, gpuWeights, scratch, sampleFn, tpOptions{
			TP: *tpFlag, Mode: mode, Fuse: *tpFuseFlag, Backend: *tpBackendFlag, Splits: splits,
		})
		if err != nil {
			return fmt.Errorf("tp decoder: %w", err)
		}
		defer func() {
			if td.held() {
				return
			}
			if cerr := tpd.Close(); cerr != nil {
				td.add(fmt.Errorf("close tp decoder: %w", cerr))
			}
		}()
		fmt.Printf("[E-Graph TP] %s; attention splits %d per KV head; prefill: token by token\n", tpd.describe(), splits)
	}
	if *egraphFlag && tpd == nil {
		// Batched prefill writes the generated attention's BF16 cache, and
		// -bench times its own token-by-token prefill.
		prefillRows, prefillOff := 0, ""
		switch {
		case !*egraphPrefillFlag:
			prefillOff = "-egraph-prefill=false"
		case !*egraphAttnFlag:
			prefillOff = "needs -egraph-attn"
		case *benchFlag:
			prefillOff = "-bench"
		case len(promptTokens) < 2:
			prefillOff = "one-token prompt"
		case *egraphChunkFlag > 0:
			prefillRows = *egraphChunkFlag
		default:
			prefillRows = -1
		}
		prof, err := deviceProfile(dev)
		if err != nil {
			return fmt.Errorf("e-graph target: %w", err)
		}
		// Split decode attention so its KV heads × splits CTAs cover the
		// SMs once.
		splits := *egraphSplitsFlag
		if !*egraphAttnFlag {
			splits = 0
		} else if splits < 0 {
			splits = llamaegraph.AttnSplits(int(prof.SMs.Value), cfg.NumKeyValueHeads)
			fmt.Printf("[E-Graph] decode attention: %d SMs (%s) / %d KV heads = %d splits per KV head\n", prof.SMs.Value, prof.SMs.Source, cfg.NumKeyValueHeads, splits)
		}
		// Programmatic dependent launch needs sm_90; the generated
		// kernels' griddepcontrol compiles away below it.
		pdl := *egraphPDLFlag
		if pdl {
			major, _, err := dev.ComputeCapability()
			if err != nil {
				return fmt.Errorf("read compute capability: %w", err)
			}
			if major < 9 {
				fmt.Printf("[E-Graph] -egraph-pdl ignored: compute capability %d < 9\n", major)
				pdl = false
			}
		}
		eg, err := newEgraphDecoder(dev, cfg, gpuWeights, scratch, egraphOptions{
			Profile:      prof,
			TempBytes:    *egraphTempFlag,
			Mega:         *egraphMegaFlag,
			PDL:          pdl,
			Attn:         *egraphAttnFlag,
			PrefillRows:  prefillRows,
			StageWeights: *egraphStageFlag,
			AttnSplits:   splits,
			CrossLayer:   *egraphCrossLayerFlag || *egraphAutonomousFlag,
			PTXASLoop:    *egraphPTXASLoopFlag,
			PGOCacheDir:  *egraphPGOCacheDirFlag,
			Autonomous:   *egraphAutonomousFlag,
			IKET:         *egraphIKETFlag != "",
			IKETDelay:    iketDelay,
			L2GBps:       *egraphL2GBpsFlag,
		})
		if eg != nil {
			defer func() {
				if td.held() {
					return
				}
				if cerr := eg.Close(); cerr != nil {
					td.add(fmt.Errorf("close e-graph decoder: %w", cerr))
				}
			}()
		}
		if err != nil {
			return fmt.Errorf("e-graph decoder: %w", err)
		}
		gm.eg = eg
		if eg.ik != nil {
			eg.ik.tracing = tracing
		}
		gen, fallback := eg.plans.ops()
		fmt.Printf("[E-Graph] %d generated launches per step: %s; llama-infer kernels: %s\n",
			eg.Kernels(), strings.Join(gen, ", "), strings.Join(fallback, ", "))
		if pdl {
			fmt.Printf("[E-Graph] programmatic dependent launch: %d generated kernels wait at entry\n", len(eg.pdl))
		}
		if eg.ik != nil {
			fmt.Printf("[E-Graph IKET] decode kernels timed per CTA: %s\n", eg.ik.describe())
		}
		if eg.pf != nil {
			tiles, skinny := eg.prefillGEMMs()
			fmt.Printf("[E-Graph] prefill: %d-row chunks, %d launches per chunk then head (%d) and argmax (1); "+
				"generated: tile gemm (mma.sync) %s, in chunks of at most %d rows skinny mma (mma.sync) %s, "+
				"rope+kv_append (generated, direct emitter) 1 per layer, "+
				"attention (generated, direct emitter: MTPPagedAttention, causal groups of %d rows, %d in a skinny chunk) 1 per layer; "+
				"hand-written, not generated: embedding gather (1 per chunk); llama-infer kernels: argmax\n",
				eg.pf.rows, eg.pf.launches(), len(eg.head), strings.Join(tiles, ", "), eg.pf.narrow, strings.Join(skinny, ", "), eg.pf.qtok, eg.pf.narrowQTok)
		} else {
			fmt.Printf("[E-Graph] prefill: token by token (%s)\n", prefillOff)
		}
	}

	var dg *DecodeGraph
	if *cudaGraphFlag {
		if *specDraftFlag > 0 {
			return errors.New("-cuda-graph cannot be combined with -draft")
		}
		syncMode, serr := parseSyncGuardMode(*syncGuardFlag)
		if serr != nil {
			return serr
		}
		defer closeDecodeGraph(td, &dg)
		if dg, err = NewDecodeGraph(dev, gpuWeights, cfg, kvCache, scratch, gm, attnFn, sampleFn); err != nil {
			return fmt.Errorf("build decode graph: %w", err)
		}
		dg.SetSyncArbiter(newDecodeSyncArbiter(syncMode, nil))
		bucketRunner, berr := newDecodeBucketRunner(1, dg)
		if berr != nil {
			return fmt.Errorf("register decode bucket runner: %w", berr)
		}
		var bucketPad any
		dg, bucketPad, err = selectDecodeBucket(bucketRunner, 1)
		if err != nil {
			return fmt.Errorf("select decode bucket: %w (%v)", err, bucketPad)
		}
	}

	forwardCU := findForwardCUPath()

	// GPU telemetry samples NVML on its own goroutine and uses no CUDA
	// stream, so its release runs whether or not the timer's drained.
	var tele *gpuTelemetry
	if tracing.Telemetry {
		tele = openGPUTelemetry(dev)
		defer func() {
			if cerr := tele.close(); cerr != nil {
				td.add(fmt.Errorf("close gpu telemetry: %w", cerr))
			}
		}()
	}

	var timer *stepTimer
	if prof != nil || tracer != nil || *stepTimesFlag {
		// newStepTimer can return a timer it could not release along with
		// its error; close it on every path.
		timer, err = newStepTimer(dev, prof, tracer, forwardCU)
		if timer != nil {
			defer func() {
				if cerr := timer.close(); cerr != nil {
					td.add(fmt.Errorf("close step timer: %w", cerr))
				}
			}()
		}
		if err != nil {
			return fmt.Errorf("start step timer: %w", err)
		}
	}

	if *benchFlag {
		forward := func(tok int32, pos int) (int32, error) {
			if dg != nil && pos >= len(promptTokens) {
				return dg.Step(pos, nil)
			}
			return GPUForwardPass(gpuWeights, cfg, kvCache, scratch, gm, attnFn, sampleFn, tok, pos)
		}
		variant := ""
		if tpd != nil {
			forward = func(tok int32, pos int) (int32, error) { return tpd.step(tok, pos, cfg.MaxSeqLen) }
			variant = tpd.benchVariant()
		}
		return runBenchmark(os.Stdout, dtype, variant, promptTokens, *stepsFlag, *benchCountFlag, cfg.MaxSeqLen, kvCache.Reset, forward)
	}

	fmt.Print("Streaming : ", *promptFlag)

	// Speculative decoding initialization
	var drafter *speculative.NgramDrafter
	if *specDraftFlag > 0 {
		drafter = speculative.NewNgramDrafter(3)
		fmt.Printf("[Speculative Decoding] N-gram drafter active (budget: %d tokens/step)\n", *specDraftFlag)
	}
	st := newDecodeState(promptTokens, *stepsFlag, drafter)
	if *specDraftFlag > 0 {
		sched, serr := newSpecVarlenScheduler(*specDraftFlag)
		if serr != nil {
			return serr
		}
		st.setScheduler(sched)
	}

	prefill := func(tokID int32, pos int) (int32, error) {
		var tok int32
		var err error
		labels := obs_cudaprof.Labels("phase", "prefill", "pos", fmt.Sprintf("%d", pos), "token_id", fmt.Sprintf("%d", tokID))
		obs_cudaprof.Do(context.Background(), labels, func(stepCtx context.Context) {
			if timer == nil {
				tok, err = GPUForwardPass(gpuWeights, cfg, kvCache, scratch, gm, attnFn, sampleFn, tokID, pos)
				return
			}
			err = timer.measure(stepCtx, fmt.Sprintf("Prefill Token %d", pos+1), stepAnnotations("prefill", pos, tokID, major, minor), func(stream *cuda.Stream) error {
				var ferr error
				_, ferr = enqueueGPUForwardPass(gpuWeights, cfg, kvCache, scratch, gm, attnFn, sampleFn, tokID, pos, stream)
				return ferr
			})
			if err == nil {
				tok = scratch.HostTokenOut[0]
			}
		})
		return tok, err
	}
	forward := func(tok int32, pos int) (int32, error) {
		return GPUForwardPass(gpuWeights, cfg, kvCache, scratch, gm, attnFn, sampleFn, tok, pos)
	}
	if tpd != nil {
		forward = func(tok int32, pos int) (int32, error) { return tpd.step(tok, pos, cfg.MaxSeqLen) }
		prefill = forward
	}
	if *logitsOutFlag != "" {
		return writeGPULogits(promptTokens, cfg.VocabSize, scratch, dg, forward)
	}
	if *scoreTextFlag != "" {
		step, read := decodeStep(cfg.VocabSize, scratch, dg, forward)
		return writeScores(tokenizer, cfg.MaxSeqLen, step, read)
	}
	if gm.eg != nil && gm.eg.pf != nil {
		// The batched prefill runs the whole prompt when its last token
		// arrives, so generate's prefill time covers all of it.
		prefill = func(tokID int32, pos int) (int32, error) {
			if pos < len(promptTokens)-1 {
				return 0, nil
			}
			return gm.eg.prefill(gpuWeights, cfg, scratch, sampleFn, promptTokens, 0, nil)
		}
	}

	show := func(tok int32) error {
		return printToken(tokenizer, tok)
	}
	decode := func(step int, nextTokID int32, curPos int) (int32, error) {
		var tok int32
		var err error
		labels := obs_cudaprof.Labels("phase", "decode", "step", fmt.Sprintf("%d", step+1), "pos", fmt.Sprintf("%d", curPos), "token_id", fmt.Sprintf("%d", nextTokID))
		obs_cudaprof.Do(context.Background(), labels, func(stepCtx context.Context) {
			if tpd != nil {
				tok, err = tpd.step(nextTokID, curPos, cfg.MaxSeqLen)
				return
			}
			if timer == nil {
				if dg != nil {
					tok, err = dg.Step(curPos, nil)
					return
				}
				tok, err = GPUForwardPass(gpuWeights, cfg, kvCache, scratch, gm, attnFn, sampleFn, nextTokID, curPos)
				return
			}
			err = timer.measure(stepCtx, fmt.Sprintf("Decode Token %d", step+1), stepAnnotations("decode", curPos, nextTokID, major, minor), func(stream *cuda.Stream) error {
				var ferr error
				if dg != nil {
					_, ferr = dg.Enqueue(curPos, stream)
					return ferr
				}
				_, ferr = enqueueGPUForwardPass(gpuWeights, cfg, kvCache, scratch, gm, attnFn, sampleFn, nextTokID, curPos, stream)
				return ferr
			})
			if err == nil {
				tok = scratch.HostTokenOut[0]
			}
		})
		if err != nil {
			return 0, fmt.Errorf("gpu decode step %d: %w", step, err)
		}
		return tok, nil
	}

	// The tracer brackets the measured run only: the prefill's host
	// bracket becomes the trace's prefill span, and each decode step is
	// reset, run and read back.
	var steps stepTracer
	switch {
	case gm.eg != nil && gm.eg.ik != nil:
		steps = egraphIKETTracer{eg: gm.eg, cfg: cfg, sample: tracing.Sample, tele: tele}
	case tele != nil:
		steps = telemetryTracer{tele}
	}
	ready := func() { fmt.Printf("Ready Time   : %v after startup\n", time.Since(processStart)) }
	if !*engineStepTimesFlag && *warmUpFlag && gm.eg != nil && gm.eg.pf != nil && dg != nil {
		if err := warmUp(gm.eg, dg, gpuWeights, cfg, scratch, sampleFn); err != nil {
			return err
		}
	}
	var prefillDuration, genDuration time.Duration
	if *engineStepTimesFlag {
		emit := func(tok int32) error { st.emit(tok); return nil }
		reset := func() error {
			return clearEngineKV(kvCache.ClearBuffers, func() error { return gm.eg.clearKV(cfg) }, driver.CtxSynchronize, kvCache.Reset)
		}
		warmed := func(ids []int32) {
			fmt.Printf("ENGINE_WARMUP requests=1 prompt_tokens=%d generated_tokens=%d kv_reset=physical_zero_verified\nWARMUP_GEN_IDS: %v\n", len(promptTokens), len(ids), ids)
			ready()
		}
		var packets []engineStep
		packets, err = runEngineSteps(promptTokens, *stepsFlag, cfg.MaxSeqLen, reset, driver.CtxSynchronize, prefill, decode, steps, warmed, emit, time.Now)
		if err == nil {
			prefillDuration = time.Duration(packets[0].WallNS)
			for _, p := range packets[1:] {
				genDuration += time.Duration(p.WallNS)
			}
			fmt.Printf("\nENGINE_REQUEST boundary=%s request_id=cli prompt_tokens=%d generated_tokens=%d decode_steps=%d decode_time=step_wall_sum\n", engineStepBoundary, len(promptTokens), len(packets), len(packets)-1)
			err = writeEngineSteps(os.Stdout, packets)
		}
	} else {
		ready()
		plain := decode
		if steps != nil {
			prefill, plain = traceSteps(steps, len(promptTokens), prefill, decode)
		}
		prefillDuration, genDuration, err = generate(st, promptTokens, prefill, forward, plain, show, cfg.MaxSeqLen, *stepsFlag, *specDraftFlag)
	}
	if err != nil {
		return err
	}

	fmt.Printf("\nGEN_IDS: %v\n", st.generated)
	if tele != nil {
		attrs := tele.session()
		fmt.Println(telemetryLine(attrs))
		if gm.eg != nil && gm.eg.ik != nil {
			gm.eg.ik.sessionAttrs = attrs
		}
	}
	if gm.eg != nil && gm.eg.ik != nil {
		if err := writeEgraphIKET(*egraphIKETFlag, gm.eg.ik, cfg); err != nil {
			return err
		}
	}
	if timer != nil && *stepTimesFlag {
		// Steps 0..len(promptTokens)-1 are prefill positions; the rest decode.
		for i, s := range timer.steps {
			fmt.Printf("STEP %d wall_ns=%d event_ns=%d\n", i, s.wall.Nanoseconds(), s.event.Nanoseconds())
		}
	}

	if *engineStepTimesFlag {
		fmt.Printf("ENGINE_TIMING prefill_wall_ns=%d decode_wall_sum_ns=%d decode_intervals=%d legacy_metrics=omitted\n", prefillDuration.Nanoseconds(), genDuration.Nanoseconds(), len(st.generated)-1)
		return nil
	}

	tokensPerSec := float64(len(st.generated)) / genDuration.Seconds()
	fmt.Printf("\n\n--- GPU Performance Metrics ---\n")
	fmt.Printf("Prefill Time : %v (%d prompt tokens)\n", prefillDuration, len(promptTokens))
	fmt.Printf("Decode Time  : %v (%d generated tokens)\n", genDuration, len(st.generated))
	fmt.Printf("Throughput   : %.2f tokens/sec\n", tokensPerSec)
	if len(st.generated) > 0 {
		tpot := genDuration / time.Duration(len(st.generated))
		if bw := formatBenchmarkBandwidth(gpuWeights.StreamedBytesPerToken(), tpot); bw != "" {
			fmt.Printf("Bandwidth    : %s\n", bw)
		}
	}

	return nil
}

func runCPUInference(
	weights *ModelWeights,
	cfg *ModelConfig,
	tokenizer Tokenizer,
	promptTokens []int32,
	tracer *obs_cudaprof.Tracer,
	prof *obs_cudaprof.Session,
) error {
	headDim := cfg.HeadDim()
	kvDim := cfg.NumKeyValueHeads * headDim
	kvCache := NewKVCacheState(cfg.NumHiddenLayers, cfg.MaxSeqLen, kvDim)

	fmt.Print("Streaming : ", *promptFlag)
	var lastLogits []float32

	tPrefill0 := time.Now()
	for pos, tokID := range promptTokens {
		lastLogits = Forward(weights, cfg, kvCache, tokID, pos)
	}

	prefillDuration := time.Since(tPrefill0)

	curPos := len(promptTokens)
	generatedTokens := make([]int32, 0, *stepsFlag)

	var grammarMatcher *grammar.Matcher
	var grammarVocab *grammar.Vocabulary
	if *jsonSchemaFlag != "" {
		g, gerr := grammar.CompileString(*jsonSchemaFlag)
		if gerr != nil {
			return fmt.Errorf("compile -json-schema: %w", gerr)
		}
		grammarVocab, gerr = buildGrammarVocabulary(tokenizer, cfg.VocabSize)
		if gerr != nil {
			return gerr
		}
		grammarMatcher = g.Match()
	}

	tGen0 := time.Now()
	for step := 0; step < *stepsFlag; step++ {
		if curPos >= cfg.MaxSeqLen {
			break
		}

		var allowedWords []uint32
		if grammarMatcher != nil {
			bm, berr := grammarMatcher.Bitmask(grammarVocab)
			if berr != nil {
				return fmt.Errorf("compute grammar bitmask at step %d: %w", step, berr)
			}
			allowedWords = bm.Words
		}

		var nextTokID int32
		if *tempFlag <= 0 && len(allowedWords) == 0 {
			nextTokID = sampleArgmax(lastLogits)
		} else {
			var serr error
			nextTokID, serr = sampleStepLogits(lastLogits, step, sampleConfig{
				seed:           *seedFlag,
				temp:           float32(*tempFlag),
				topK:           *topKFlag,
				topP:           float32(*topPFlag),
				minP:           float32(*minPFlag),
				allowedBitmask: allowedWords,
			})
			if serr != nil {
				return serr
			}
		}
		if grammarMatcher != nil {
			if aerr := grammarMatcher.AcceptToken(grammarVocab, nextTokID); aerr != nil {
				return fmt.Errorf("grammar rejected sampled token %d at step %d: %w", nextTokID, step, aerr)
			}
		}

		generatedTokens = append(generatedTokens, nextTokID)
		if err := printToken(tokenizer, nextTokID); err != nil {
			return err
		}

		if tracer != nil {
			err := tracer.SpanSource(nil, fmt.Sprintf("Decode Token %d", step+1), "forward_pass", "examples/nvidia/llama-infer/model.go", 100, "", map[string]any{
				"phase": "cpu_decode",
				"step":  step + 1,
				"pos":   curPos,
			}, func() {
				lastLogits = Forward(weights, cfg, kvCache, nextTokID, curPos)
			})
			if err != nil {
				return fmt.Errorf("trace decode token %d: %w", step+1, err)
			}
		} else {
			lastLogits = Forward(weights, cfg, kvCache, nextTokID, curPos)
		}

		curPos++
	}

	genDuration := time.Since(tGen0)

	tokensPerSec := float64(len(generatedTokens)) / genDuration.Seconds()
	fmt.Printf("\n\n--- Performance Metrics ---\n")
	fmt.Printf("Prefill Time : %v (%d prompt tokens)\n", prefillDuration, len(promptTokens))
	fmt.Printf("Decode Time  : %v (%d generated tokens)\n", genDuration, len(generatedTokens))
	fmt.Printf("Throughput   : %.2f tokens/sec\n", tokensPerSec)

	return nil
}

// encodePrompt encodes prompt with tok. If tracer is not nil, it records
// the encoding as a span and returns an error if the span cannot be
// written; the encoding may not have run.
func encodePrompt(tracer *obs_cudaprof.Tracer, tok Tokenizer, prompt string) ([]int32, error) {
	if tracer == nil {
		return tok.Encode(prompt)
	}
	var tokens []int32
	var err error
	if terr := tracer.Span(nil, "Tokenize Prompt", "tokenizer", func() {
		tokens, err = tok.Encode(prompt)
	}); terr != nil {
		return nil, fmt.Errorf("trace: %w", terr)
	}
	return tokens, err
}

// printToken decodes the token id with tok and prints its text to
// standard output.
func printToken(tok Tokenizer, id int32) error {
	s, err := tok.Decode([]int32{id})
	if err != nil {
		return fmt.Errorf("decode token %d: %w", id, err)
	}
	fmt.Print(s)
	return nil
}

// closeInto closes c and joins its error, if any, wrapped with what, into
// *errp.
func closeInto(errp *error, c io.Closer, what string) {
	if err := c.Close(); err != nil {
		*errp = errors.Join(*errp, fmt.Errorf("%s: %w", what, err))
	}
}

// archOr returns the compute capability cc reports. If cc fails, it
// returns major and minor with cc's error.
func archOr(cc func() (int, int, error), major, minor int) (int, int, error) {
	m, n, err := cc()
	if err != nil {
		return major, minor, err
	}
	return m, n, nil
}

func findForwardCUPath() string {
	candidates := []string{
		"forward.cu",
		"nvidia/llama-infer/forward.cu",
		"examples/nvidia/llama-infer/forward.cu",
	}
	for _, c := range candidates {
		if abs, err := filepath.Abs(c); err == nil && fileExists(abs) {
			return abs
		}
	}
	return "forward.cu"
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// gpuSamplingErr reports an error if temp or jsonSchema asks for anything
// but the argmax token, which is all the GPU decoders produce: their step
// ends in ArgmaxLogits. The CPU reference executor honors both.
func gpuSamplingErr(temp float64, jsonSchema string) error {
	if temp > 0 {
		return fmt.Errorf("-temp %v: the GPU decoders take the argmax token only; use -temp 0, or run without a CUDA device for the CPU reference sampler", temp)
	}
	if jsonSchema != "" {
		return errors.New("-json-schema: the GPU decoders take the argmax token only; run without a CUDA device for the CPU reference sampler")
	}
	return nil
}

func sampleArgmax(logits []float32) int32 {
	if len(logits) == 0 {
		return 0
	}
	maxIdx := int32(0)
	maxVal := logits[0]
	for i, v := range logits {
		if v > maxVal {
			maxVal = v
			maxIdx = int32(i)
		}
	}
	return maxIdx
}

func sampleTemperature(logits []float32, temp float32) int32 {
	if len(logits) == 0 {
		return 0
	}
	if temp <= 0 {
		return sampleArgmax(logits)
	}

	maxVal := logits[0]
	for _, v := range logits {
		if v > maxVal {
			maxVal = v
		}
	}

	var sumExp float32
	probs := make([]float32, len(logits))
	for i, v := range logits {
		e := float32(math.Exp(float64((v - maxVal) / temp)))
		probs[i] = e
		sumExp += e
	}

	r := rand.Float32() * sumExp
	var acc float32
	for i, p := range probs {
		acc += p
		if r <= acc {
			return int32(i)
		}
	}
	return int32(len(logits) - 1)
}

func printKernelDisassembly(targetKernel, mode string) (rerr error) {
	archMajor, archMinor := 8, 0
	if dev, err := cuda.NewDevice(0); err == nil {
		defer closeInto(&rerr, dev, "close device")
		if archMajor, archMinor, err = archOr(dev.ComputeCapability, archMajor, archMinor); err != nil {
			fmt.Fprintf(os.Stderr, "compute capability: %v; compiling for sm_%d%d\n", err, archMajor, archMinor)
		}
	}

	opts := []nvrtc.Option{
		nvrtc.WithName("llama_forward.cu"),
		nvrtc.WithArch(archMajor, archMinor),
	}
	mod, err := nvrtc.Compile(ForwardKernelsCUDA, opts...)
	if err != nil {
		return fmt.Errorf("compile for disasm: %w", releaseErrorOwner(err))
	}

	ptx := mod.PTX()

	showPTX := mode == "ptx" || mode == "both"
	showSASS := mode == "sass" || mode == "both"

	if showPTX {
		fmt.Printf("\n=======================================================\n")
		fmt.Printf("=== 1. JIT-Compiled PTX Virtual Assembly (compute_%d%d) ===\n", archMajor, archMinor)
		fmt.Printf("=======================================================\n")
		if targetKernel == "all" {
			fmt.Println(ptx)
		} else {
			lines := strings.Split(ptx, "\n")
			inTarget := false
			printed := 0
			for _, l := range lines {
				if strings.Contains(l, ".entry "+targetKernel) {
					inTarget = true
				} else if inTarget && strings.HasPrefix(l, ".visible .entry ") {
					break
				}
				if inTarget {
					fmt.Println(l)
					printed++
				}
			}
			if printed == 0 {
				fmt.Printf("[Disasm Notice] Kernel %q not found in PTX.\nAvailable kernels: EmbeddingLookup, RMSNorm, LinearGEMV, ApplyRoPE, StoreKVCache, SwiGLU, AddResidual\n", targetKernel)
			}
		}
	}

	if showSASS {
		fmt.Printf("\n=======================================================\n")
		fmt.Printf("=== 2. Hardware SASS Instruction Microarchitecture  ===\n")
		fmt.Printf("=======================================================\n")
		return printSASSDisassembly(targetKernel)
	}

	return nil
}

//go:embed forward.sass
var forwardSASS string

func printSASSDisassembly(targetKernel string) error {
	d, err := sass.ParseString(forwardSASS)
	if err != nil {
		return fmt.Errorf("parse SASS disassembly: %w", err)
	}

	if targetKernel == "all" {
		for _, fn := range d.Functions {
			fmt.Printf("\n--- Kernel: %s ---\n", fn.Name)
			for _, inst := range fn.Instructions {
				fmt.Println(inst.Raw)
			}
		}
		return nil
	}

	if fn := d.Function(targetKernel); fn != nil {
		fmt.Printf("\n--- Kernel: %s ---\n", fn.Name)
		for _, inst := range fn.Instructions {
			fmt.Println(inst.Raw)
		}
	} else {
		fmt.Printf("[SASS Notice] %q is not among the kernels in forward.sass; run go run gen.go to regenerate it.\n", targetKernel)
	}
	return nil
}

// parseTokenIDs parses a comma-separated list of int32 token IDs and checks
// that each ID is within [0, vocabSize).
func parseTokenIDs(spec string, vocabSize int) ([]int32, error) {
	trimmed := strings.TrimSpace(spec)
	if trimmed == "" {
		return nil, errors.New("empty token ID list")
	}
	parts := strings.Split(trimmed, ",")
	tokens := make([]int32, 0, len(parts))
	for i, part := range parts {
		field := strings.TrimSpace(part)
		if field == "" {
			return nil, fmt.Errorf("token %d: empty token ID", i)
		}
		v, err := strconv.ParseInt(field, 10, 32)
		if err != nil {
			return nil, fmt.Errorf("token %d (%q): %w", i, field, err)
		}
		tok := int32(v)
		if err := checkToken(tok, vocabSize); err != nil {
			return nil, fmt.Errorf("token %d: %w", i, err)
		}
		tokens = append(tokens, tok)
	}
	return tokens, nil
}

// effectivePrompt returns the tokens to run: tokens, or token 1 when tokens
// is empty. Every token it returns, including that default, must be in a
// vocabulary of vocab tokens.
func effectivePrompt(tokens []int32, vocab int) ([]int32, error) {
	if len(tokens) == 0 {
		tokens = []int32{1}
	}
	for i, tok := range tokens {
		if err := checkToken(tok, vocab); err != nil {
			return nil, fmt.Errorf("prompt token %d: %w", i, err)
		}
	}
	return tokens, nil
}

// loadRunTokenizer loads the tokenizer in dir, except for -engine-step-times,
// whose validated input is explicit token IDs and whose output is the IDs it
// records: that path never encodes or decodes text, so it needs no
// tokenizer.json.
func loadRunTokenizer(dir string, engineSteps bool) (Tokenizer, string, error) {
	if engineSteps {
		return nil, "explicit token IDs (no tokenizer)", nil
	}
	return loadTokenizer(dir)
}

// loadTokenizer loads the tokenizer in dir. With no dir it returns the
// byte-level fallback tokenizer. A tokenizer that fails to load is an error:
// it never falls back to the byte tokenizer.
func loadTokenizer(dir string) (Tokenizer, string, error) {
	if dir == "" {
		return NewByteTokenizer(), "Byte-Level BPE Fallback", nil
	}
	tokFile := filepath.Join(dir, "tokenizer.json")
	hfTok, err := LoadHFTokenizer(tokFile)
	if err != nil {
		return nil, "", fmt.Errorf("load tokenizer %s: %w", tokFile, err)
	}
	return hfTok, fmt.Sprintf("HuggingFace BPE (vocab: %d)", hfTok.VocabSize()), nil
}

// loadWeights loads the checkpoint in dir. With no dir it returns the
// deterministic testing model. A checkpoint that fails to load is an error:
// it never falls back to the testing model.
func loadWeights(dir string) (*ModelWeights, *ModelConfig, error) {
	if dir == "" {
		cfg := DefaultModelConfig()
		return GenerateDeterministicWeights(&cfg), &cfg, nil
	}
	w, cfg, err := LoadModel(dir)
	if err != nil {
		return nil, nil, fmt.Errorf("load model %s: %w", dir, err)
	}
	return w, cfg, nil
}

func findDefaultModelPath() string {
	if *modelPath != "" {
		return *modelPath
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	// 1. HuggingFace cache snapshots (TinyLlama-1.1B)
	pattern := filepath.Join(home, ".cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/*")
	matches, _ := filepath.Glob(pattern)
	for _, m := range matches {
		if _, err := os.Stat(filepath.Join(m, "model.safetensors")); err == nil {
			return m
		}
	}
	// 2. Common model directories
	candidates := []string{
		filepath.Join(home, "models/TinyLlama-1.1B-Chat-v1.0"),
		"/models/TinyLlama-1.1B-Chat-v1.0",
		"/tmp/TinyLlama-1.1B-Chat-v1.0",
	}
	for _, c := range candidates {
		if _, err := os.Stat(filepath.Join(c, "model.safetensors")); err == nil {
			return c
		}
	}
	return ""
}
