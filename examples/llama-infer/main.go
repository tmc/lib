// Command llama-infer demonstrates an end-to-end lightweight AOT static-graph tensor
// inference runtime for LLaMA architectures, automatically selecting either the Apple
// Silicon Metal backend (on darwin/arm64) or the NVIDIA CUDA backend with CPU oracle fallback.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

// Config defines hyperparameters for a LLaMA model.
type Config struct {
	// Settings supplies immutable live serving configuration.
	Settings     *servesettings.Manager
	AdminToken   string
	SettingsFile string
	Name         string
	ModelPath    string
	VocabSize    int
	Dim          int
	HiddenDim    int
	NumLayers    int
	NumHeads     int
	NumKVHeads   int
	HeadDim      int
	MaxSeqLen    int
	Eps          float32
	RopeTheta    float32
	FuseEGraph   bool
	Precision    string // backend precision: "f32" (default), "f16", "bf16", or "fp8"
	// MMapWeights reads checkpoint weights in place through a registered
	// read-only file mapping instead of uploading them (model.mmap_weights).
	// The CUDA engine refuses it on a device without coherent unified memory.
	// It is off by default: on GB10 (sm_121a) it cut the weight load from
	// 1.09 s to 205 ms but slowed decode steps by 6.7% at 1 row and 15% at
	// 16 rows.
	MMapWeights bool
	Prompt      string
	// HTTPAddr sets the optional address for the live telemetry HTTP server.
	HTTPAddr                string
	gpuvisHandler           http.Handler
	tpGPUVisWindow          time.Duration
	tpGPUVisToken           string
	tpGPUVisProfileDir      string
	tpGPUVisPublish         bool
	tpGPUVisPublisherConfig string
	// PeerAddr sets an optional peer node to join into the P2P inference mesh.
	PeerAddr string
	// NodeKeyPath stores the persistent Iroh node key. An empty path uses an
	// ephemeral identity, which is useful for tests.
	NodeKeyPath string
	// PeerStatePath stores registered mesh peers. An empty path keeps peer
	// registrations in memory only, which is useful for tests.
	PeerStatePath string
	// ServeMode serves OpenAI-compatible requests until SIGINT or SIGTERM.
	ServeMode bool
	// ServeSlots overrides the continuous serving slot count when nonzero.
	ServeSlots int
	// BatchArgmaxStage is an app-owned opt-in for width-one eager CUDA serving
	// decode. The binding must select only qualified BatchArgmax stages for
	// this model and device. The app retains the service until serving closes.
	BatchArgmaxStage       *BatchArgmaxStageBinding
	batchArgmaxManifest    string
	batchArgmaxManifestSHA string
	batchArgmaxOptimizer   batchArgmaxOptimizerOptions
	batchArgmaxControl     *batchArgmaxControl
	// deviceMemory is the memory serving slots can use on each device,
	// or nil if unknown. The default slot count, and with it the default
	// serve.max_active, shrinks to fit it.
	deviceMemory []deviceMemory
	// ServeStepLogPath writes per-step JSONL telemetry records when non-empty.
	ServeStepLogPath string
	// Logprobs, set when -serve-logprobs is on, names the served weights in
	// evidence records and holds the -serve-logprob-log file.
	Logprobs *serveLogprobSink
	// ServeBurstPrefillTokens overrides the initial prefill-only budget.
	ServeBurstPrefillTokens int
	// BOSTokenID is prepended to the prompt when nonzero. LLaMA 3 conditions
	// on a beginning-of-text token, and its absence skews the first generated
	// token.
	BOSTokenID int32
	// EOSTokenID is the primary end-of-sequence token ID that terminates generation.
	EOSTokenID int32
	// EOSTokenIDs is the full list of allowed end-of-sequence token IDs.
	EOSTokenIDs []int32
	// GenTokens sets the number of autoregressive decode tokens to generate.
	// If <= 0, defaults to 10.
	GenTokens int
	// SearchGraphs is the number of graph search candidates explored.
	SearchGraphs int
	// SearchDepths is an optional list of search depths to sweep during benchmarks.
	SearchDepths []int
	// TestMode explicitly permits synthetic deterministic test weights for unit testing.
	TestMode bool
	// TraceRequests configures tracing of the requests that ask for it.
	TraceRequests requestTraceOptions
	// FlightRecorder configures opt-in bounded tail recording.
	FlightRecorder serveFlightOptions
	// SpecDraftPath enables greedy speculative decoding using the draft model
	// checkpoint at this directory.
	SpecDraftPath string
	// SpecDraftK is the number of draft tokens proposed per target step.
	SpecDraftK int
}

// IsEOS reports whether tokenID is one of the configured end-of-sequence tokens.
func (cfg Config) IsEOS(tokenID int32) bool {
	if len(cfg.EOSTokenIDs) > 0 {
		for _, eos := range cfg.EOSTokenIDs {
			if tokenID == eos {
				return true
			}
		}
		return false
	}
	if cfg.EOSTokenID != 0 {
		return tokenID == cfg.EOSTokenID
	}
	return false
}

// DefaultTinyLlamaConfig returns configuration for a tiny testing model.
func DefaultTinyLlamaConfig() Config {
	return Config{
		TestMode:    true,
		Name:        "TinyLlama-Testing",
		VocabSize:   256,
		Dim:         64,
		HiddenDim:   128,
		NumLayers:   2,
		NumHeads:    4,
		NumKVHeads:  2,
		HeadDim:     16,
		MaxSeqLen:   32,
		Eps:         1e-5,
		RopeTheta:   10000.0,
		EOSTokenID:  2,
		EOSTokenIDs: []int32{2},
	}
}

// Llama3_2_1BConfig returns configuration for official LLaMA-3.2-1B.
func Llama3_2_1BConfig(modelPath string) Config {
	return Config{
		Name:        "LLaMA-3.2-1B-Instruct",
		ModelPath:   modelPath,
		VocabSize:   128256,
		Dim:         2048,
		HiddenDim:   8192,
		NumLayers:   16,
		NumHeads:    32,
		NumKVHeads:  8,
		HeadDim:     64,
		MaxSeqLen:   8192,
		Eps:         1e-5,
		RopeTheta:   500000.0,
		BOSTokenID:  128000,
		EOSTokenID:  128009,
		EOSTokenIDs: []int32{128001, 128008, 128009},
	}
}

// Llama3_8BConfig returns configuration for standard LLaMA-3-8B.
func Llama3_8BConfig(modelPath string) Config {
	return Config{
		Name:        "LLaMA-3-8B-Instruct",
		ModelPath:   modelPath,
		VocabSize:   128256,
		Dim:         4096,
		HiddenDim:   14336,
		NumLayers:   32,
		NumHeads:    32,
		NumKVHeads:  8,
		HeadDim:     128,
		MaxSeqLen:   8192,
		Eps:         1e-5,
		RopeTheta:   500000.0,
		BOSTokenID:  128000,
		EOSTokenID:  128009,
		EOSTokenIDs: []int32{128001, 128008, 128009},
	}
}

// Llama2_13BConfig returns configuration for standard LLaMA-2-13B-hf.
func Llama2_13BConfig(modelPath string) Config {
	return Config{
		Name:        "LLaMA-2-13B-hf",
		ModelPath:   modelPath,
		VocabSize:   32000,
		Dim:         5120,
		HiddenDim:   13824,
		NumLayers:   40,
		NumHeads:    40,
		NumKVHeads:  40,
		HeadDim:     128,
		MaxSeqLen:   4096,
		Eps:         1e-5,
		RopeTheta:   10000.0,
		BOSTokenID:  1,
		EOSTokenID:  2,
		EOSTokenIDs: []int32{2},
	}
}

// TinyLlama_1_1BConfig returns configuration for TinyLlama-1.1B.
func TinyLlama_1_1BConfig() Config {
	return Config{
		Name:        "TinyLlama-1.1B",
		VocabSize:   32000,
		Dim:         2048,
		HiddenDim:   5632,
		NumLayers:   22,
		NumHeads:    32,
		NumKVHeads:  4,
		HeadDim:     64,
		MaxSeqLen:   2048,
		Eps:         1e-5,
		RopeTheta:   10000.0,
		BOSTokenID:  1,
		EOSTokenID:  2,
		EOSTokenIDs: []int32{2},
	}
}

// contextLength returns the positions a run holds per sequence: requested,
// or the model's modelMax if requested is zero. A request beyond modelMax
// is an error if the user asked for it explicitly and is clamped if it is
// the flag's default.
func contextLength(requested, modelMax int, explicit bool) (int, error) {
	switch {
	case requested < 0:
		return 0, fmt.Errorf("-max-seq-len %d is negative", requested)
	case requested == 0 && modelMax <= 0:
		return 0, errors.New("-max-seq-len 0 needs a model whose context is known")
	case requested == 0:
		return modelMax, nil
	}
	if modelMax > 0 && requested > modelMax {
		if explicit {
			return 0, fmt.Errorf("-max-seq-len %d exceeds the model's %d positions", requested, modelMax)
		}
		return modelMax, nil
	}
	return requested, nil
}

// modelContext returns the context of cfg's model: its checkpoint's
// max_position_embeddings when the checkpoint has one, else the preset's.
func modelContext(cfg Config) int {
	if cfg.ModelPath != "" {
		if loaded, err := LoadModelConfig(cfg.ModelPath); err == nil && loaded.MaxSeqLen > 0 {
			return loaded.MaxSeqLen
		}
	}
	return cfg.MaxSeqLen
}

func findDefaultLlama3_2_1BPath() string {
	candidates := []string{
		"../../models/Llama-3.2-1B-Instruct",
		"../models/Llama-3.2-1B-Instruct",
		"models/Llama-3.2-1B-Instruct",
		os.ExpandEnv("$HOME/.llama/checkpoints/Llama-3.2-1B-Instruct"),
		os.ExpandEnv("$HOME/models/Llama-3.2-1B-Instruct"),
		os.ExpandEnv("$HOME/Downloads/Llama-3.2-1B-Instruct"),
	}
	for _, p := range candidates {
		if fi, err := os.Stat(p); err == nil && fi.IsDir() {
			return p
		}
	}
	for _, pat := range []string{
		"$HOME/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/*",
		"$HOME/.cache/huggingface/hub/models--unsloth--Llama-3.2-1B-Instruct/snapshots/*",
	} {
		if matches, _ := filepath.Glob(os.ExpandEnv(pat)); len(matches) > 0 {
			return matches[0]
		}
	}
	return ""
}

func findDefaultLlama3_8BPath() string {
	candidates := []string{
		"../../models/Meta-Llama-3-8B-Instruct",
		"../models/Meta-Llama-3-8B-Instruct",
		"models/Meta-Llama-3-8B-Instruct",
		os.ExpandEnv("$HOME/.llama/checkpoints/Meta-Llama-3-8B-Instruct"),
		os.ExpandEnv("$HOME/models/Meta-Llama-3-8B-Instruct"),
	}
	for _, p := range candidates {
		if fi, err := os.Stat(p); err == nil && fi.IsDir() {
			return p
		}
	}
	for _, pat := range []string{
		"$HOME/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/*",
		"$HOME/.cache/huggingface/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/*",
	} {
		if matches, _ := filepath.Glob(os.ExpandEnv(pat)); len(matches) > 0 {
			return matches[0]
		}
	}
	return ""
}

func findDefaultLlama2_13BPath() string {
	candidates := []string{
		"../../models/Llama-2-13b-hf",
		"../models/Llama-2-13b-hf",
		"models/Llama-2-13b-hf",
		os.ExpandEnv("$HOME/.llama/checkpoints/Llama-2-13b-hf"),
		os.ExpandEnv("$HOME/models/Llama-2-13b-hf"),
	}
	for _, p := range candidates {
		if fi, err := os.Stat(p); err == nil && fi.IsDir() {
			return p
		}
	}
	for _, pat := range []string{
		"$HOME/.cache/huggingface/hub/models--NousResearch--Llama-2-13b-hf/snapshots/*",
		"$HOME/.cache/huggingface/hub/models--meta-llama--Llama-2-13b-hf/snapshots/*",
	} {
		if matches, _ := filepath.Glob(os.ExpandEnv(pat)); len(matches) > 0 {
			return matches[0]
		}
	}
	return ""
}

func main() {
	startupMark("main")
	if len(os.Args) > 1 && os.Args[1] == "prepare-batch-argmax-manifest" {
		if err := runPrepareBatchArgmaxManifest(context.Background(), os.Args[2:], os.Stdout, os.Stderr); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "prepare-batch-argmax-stage" {
		if err := runPrepareBatchArgmaxStage(context.Background(), os.Args[2:], os.Stdout, os.Stderr); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "batch-argmax-receipt" {
		if err := runBatchArgmaxReceipt(context.Background(), os.Args[2:], os.Stdout, os.Stderr); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}

	if len(os.Args) > 1 && os.Args[1] == "batch-argmax-campaign" {
		if err := runBatchArgmaxCampaign(os.Args[2:], os.Stdout); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}

	if len(os.Args) > 1 && os.Args[1] == "retain-tp-gpuvis" {
		if err := runRetainTPGPUVis(context.Background(), os.Args[2:], os.Stdout); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}

	if len(os.Args) > 1 && os.Args[1] == "pair-tp-gpuvis" {
		if err := runPairTPGPUVis(os.Args[2:], os.Stdout); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}

	if len(os.Args) > 1 && os.Args[1] == "prepare-tp-gpuvis-publisher" {
		if err := runPrepareTPGPUVisPublisher(os.Args[2:]); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}
	modelSize := flag.String("model", "llama3.2-1b", "model size (tiny, llama3.2-1b, 1b, 8b, 13b)")
	modelPath := flag.String("path", "", "path to model directory containing model.safetensors")
	precision := flag.String("precision", "", "numeric precision (f32, f16, bf16, fp8; default: model preset)")
	dtypeFlag := flag.String("dtype", "", "alias for -precision")
	prompt := flag.String("prompt", "The key to scalable AI architectures is", "prompt text for inference")
	genTokens := flag.Int("gen-tokens", 10, "tokens to generate in one-shot CLI mode; when explicitly passed, also sets HTTP serving serve.default_max_tokens (HTTP default is 64 when omitted)")
	maxSeqLenFlag := flag.Int("max-seq-len", 2048, "maximum sequence length / KV cache context limit, up to the model's max_position_embeddings (0 uses all of it)")
	fuseEGraph := flag.Bool("fuse-egraph", false, "enable E-Graph equality saturation (f16 uses discrete kernels)")
	tpPublisherFile := flag.String("tp-gpuvis-publisher-config", "", "Prepared publisher.json path, defaults to the profile directory")
	tpPublish := flag.Bool("tp-gpuvis-publish", false, "Publish the configured rank-0 PC or counter acquisition after the CUPTI journal finalizes")
	tpProfileDir := flag.String("tp-gpuvis-profile-dir", "", "Read rank-0 eager CUPTI acquisition and journal from a producer-owned directory")
	tpGPUVis := flag.Duration("tp-gpuvis-window", 0, "Capture calibrated CUDA TP=2 GPUVis steps for this duration (requires LLAMA_GPUVIS_TOKEN)")
	gpuvisBundle := flag.String("gpuvis-retained-bundle", "", "Mount /debug/gpuvis from a calibrated IKET bundle with gpuvis_capture.json (requires LLAMA_GPUVIS_TOKEN)")
	httpAddr := flag.String("http", "", "HTTP address to serve live telemetry dashboard (e.g. :8080)")
	peerAddr := flag.String("peer", "", "peer HTTP address to join into P2P inference mesh (e.g. gpu-host:8080)")
	nodeKeyPath := flag.String("node-key", defaultNodeKeyPath(), "path to persistent Iroh node key")
	peerStatePath := flag.String("peer-state", defaultPeerStatePath(), "path to persistent mesh peer registrations")
	serve := flag.Bool("serve", false, "run in continuous OpenAI-compatible serving mode")
	serveSlots := flag.Int("serve-slots", 0, "override continuous serving slot count (1..64; 0 uses model-aware default)")
	serveStepLog := flag.String("serve-step-log", "", "write per-step JSONL serving telemetry records to file")
	benchMode := flag.Bool("bench", false, "run benchstat-compatible benchmark suite")
	benchCount := flag.Int("bench-count", 10, "number of benchmark iterations to run")
	inferbenchSpec := flag.String("inferbench-spec", "", "collect one fail-closed inference benchmark arm from JSON")
	replayDescriptors := flag.String("replay-descriptors", "", "replay a serving step descriptor log on the model and report divergence")
	searchGraphs := flag.Int("search-graphs", 100, "number of search graphs / depth for compiler optimization search")
	searchDepthsFlag := flag.String("search-depths", "", "comma-separated list of search depths to sweep (e.g. 0,10,50,100,200,500)")
	flightDelayStep := flag.Uint64("flight-test-delay-step", 0, "step number for the flight recorder spin-kernel positive control")
	flightDelay := flag.Duration("flight-test-delay", 0, "device delay for the flight recorder positive control (maximum 1s)")
	flightDir := flag.String("flight-dir", "", "write tail-triggered IKET bundles to this directory (CUDA serving)")
	flightRing := flag.Int("flight-ring", 4, "device buffers retained by flight recording")
	flightRepro := flag.Bool("flight-reproducers", false, "keep a standalone reproducer of each slow step under -flight-dir/reproducers")
	flightReproKV := flag.String("flight-reproducer-kv", "prefill", "how reproducers keep KV state: prefill (prefix tokens) or pages (copied KV)")
	replayRepro := flag.String("replay-reproducer", "", "replay a step reproducer bundle on the model and report its step times as JSON")
	replayRuns := flag.Int("replay-runs", 20, "timed runs in each of the two blocks of -replay-reproducer")
	replayDelay := flag.Duration("replay-test-delay", 0, "device delay added to every replayed step, to repeat a -flight-test-delay capture (maximum 1s)")
	traceRequests := flag.Bool("trace-requests", false, "honour X-Llama-Trace: iket (or iket=sub) request headers with a per-request IKET trace; compiles IKET into the bf16 serving kernels, which slows untraced steps by an amount not yet measured (TestServeRequestTraceCost measures it)")
	traceToken := flag.String("trace-requests-token", "", "with -trace-requests, trace only requests whose X-Llama-Trace-Token matches")
	traceDir := flag.String("trace-requests-dir", "llama-traces", "with -trace-requests, directory for <trace-id>.jsonl traces")
	traceMax := flag.Int("trace-requests-max", 1, "with -trace-requests, most requests traced at once")
	traceStepRate := flag.Int("trace-requests-steps-per-sec", 20, "with -trace-requests, most traced steps per second")
	batchArgmaxManifest := flag.String("serve-batch-argmax-manifest", "", "local reviewed width-one CUDA BatchArgmax deployment manifest")
	batchArgmaxManifestSHA := flag.String("serve-batch-argmax-manifest-sha256", "", "trusted SHA-256 pin for the complete BatchArgmax manifest")
	var batchArgmaxOptimizer batchArgmaxOptimizerOptions
	flag.StringVar(&batchArgmaxOptimizer.authorization, "serve-batch-argmax-optimizer-authorization", "", "signed optimizer deployment authorization JSON")
	flag.StringVar(&batchArgmaxOptimizer.signature, "serve-batch-argmax-optimizer-signature", "", "detached SSH signature for the optimizer deployment authorization")
	flag.StringVar(&batchArgmaxOptimizer.allowedSigners, "serve-batch-argmax-optimizer-allowed-signers", "", "administrator-owned SSH allowed signers for optimizer deployment")
	flag.StringVar(&batchArgmaxOptimizer.principal, "serve-batch-argmax-optimizer-principal", "", "administrator-selected SSH principal for optimizer deployment")
	serveCert := flag.String("serve-cert", "", "load only modules this serving certificate (cudaprof certify) covers, and refuse a model or precision it does not")
	serveCertID := flag.String("serve-cert-id", "", "with -serve-cert, the certificate's pinned ID")
	mmapPack := flag.String("mmap-pack", "", "rewrite the -path checkpoint into this directory with its tensors aligned for -mmap-weights, then exit")
	specDraftPath := flag.String("spec-draft-path", "", "path to draft model directory for lossless greedy speculative decoding")
	specDraftK := flag.Int("spec-draft-k", 4, "number of draft tokens per speculative step (1..15)")
	registerServingSettingsFlags(flag.CommandLine)
	flag.Parse()
	logprobs, err := initServeLogprobs(*modelPath)
	if err != nil {
		log.Fatalf("-serve-logprobs: %v", err)
	}
	if *logprobRescoreIn != "" {
		if err := runLogprobRescore(*modelPath); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}
	if (*batchArgmaxManifest == "") != (*batchArgmaxManifestSHA == "") ||
		*batchArgmaxManifest != "" && (!*serve || !batchArgmaxCUDAAvailable) {
		log.Fatal("BatchArgmax deployment requires both manifest flags and Linux CUDA serving")
	}
	if err := batchArgmaxOptimizer.validate(*batchArgmaxManifest != ""); err != nil {
		log.Fatal(err)
	}
	if *batchArgmaxManifest != "" && *serveCert != "" {
		log.Fatal("BatchArgmax deployment cannot add a kernel to a certificate-only serving configuration")
	}
	maxSeqLenSet := false
	flag.Visit(func(f *flag.Flag) { maxSeqLenSet = maxSeqLenSet || f.Name == "max-seq-len" })
	family, err := checkpointFamily(*modelPath)
	if err != nil {
		log.Fatalf("llama-infer: %v", err)
	}
	switch family {
	case modelQwen35, modelQwen35MoE, modelQwen3Next, modelAFMoE:
		if *batchArgmaxManifest != "" {
			log.Fatal("BatchArgmax deployment requires generic LLaMA serving")
		}
		if !*serve {
			log.Fatalf("llama-infer: %s checkpoints require -serve", family)
		}
		if *serveCert != "" || *serveCertID != "" || logprobs != nil || *mmapPack != "" {
			log.Fatalf("llama-infer: %s serving does not support certificate, logprob or mmap packing options", family)
		}
		var err error
		if family == modelAFMoE {
			p := *precision
			if p == "" {
				p = *dtypeFlag
			}
			err = runAFMoE(*modelPath, *httpAddr, *maxSeqLenFlag, *serveSlots, maxSeqLenSet, p)
		} else {
			err = runQwen35(*modelPath, *httpAddr, *maxSeqLenFlag, *serveSlots, maxSeqLenSet)
		}
		if err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}
	if *precision == "" && *dtypeFlag != "" {
		*precision = *dtypeFlag
	}
	if _, err := DefaultIKETTraceOptionsFromFlags(); err != nil {
		log.Fatalf("llama-infer: %v", err)
	}
	switch *precision {
	case "", "f32", "f16", "bf16", "fp8":
	default:
		log.Fatalf("precision must be f32, f16, bf16 or fp8")
	}

	var cfg Config
	if *modelPath != "" {
		if loadedCfg, err := LoadModelConfig(*modelPath); err == nil {
			name := filepath.Base(*modelPath)
			switch *modelSize {
			case "1b", "llama3.2-1b", "llama3.2", "3.2-1b":
				name = "LLaMA-3.2-1B-Instruct"
			case "8b", "llama3", "llama3-8b":
				name = "LLaMA-3-8B-Instruct"
			case "13b", "llama2-13b":
				name = "LLaMA-2-13B-hf"
			}
			maxSeq, err := contextLength(*maxSeqLenFlag, loadedCfg.MaxSeqLen, maxSeqLenSet)
			if err != nil {
				log.Fatalf("llama-infer: %v", err)
			}
			cfg = Config{
				Name:        name,
				ModelPath:   *modelPath,
				VocabSize:   loadedCfg.VocabSize,
				Dim:         loadedCfg.HiddenSize,
				HiddenDim:   loadedCfg.IntermediateSize,
				NumLayers:   loadedCfg.NumHiddenLayers,
				NumHeads:    loadedCfg.NumAttentionHeads,
				NumKVHeads:  loadedCfg.NumKeyValueHeads,
				HeadDim:     loadedCfg.HeadDim(),
				MaxSeqLen:   maxSeq,
				Eps:         loadedCfg.RmsNormEps,
				RopeTheta:   loadedCfg.RopeTheta,
				BOSTokenID:  loadedCfg.BOSTokenID,
				EOSTokenID:  loadedCfg.EOSTokenID,
				EOSTokenIDs: loadedCfg.EOSTokenIDs,
			}
		} else {
			log.Fatalf("load model config: %v", err)
		}
	}

	if *modelPath == "" {
		switch *modelSize {
		case "1b", "llama3.2-1b", "llama3.2", "3.2-1b":
			cfg = Llama3_2_1BConfig(findDefaultLlama3_2_1BPath())
		case "1.1b", "tinyllama":
			cfg = TinyLlama_1_1BConfig()
		case "8b", "llama3", "llama3-8b":
			cfg = Llama3_8BConfig(findDefaultLlama3_8BPath())
		case "13b", "llama2-13b":
			cfg = Llama2_13BConfig(findDefaultLlama2_13BPath())
		default:
			cfg = DefaultTinyLlamaConfig()
		}
		maxSeq, err := contextLength(*maxSeqLenFlag, modelContext(cfg), maxSeqLenSet)
		if err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		cfg.MaxSeqLen = maxSeq
	}
	if *precision != "" {
		cfg.Precision = *precision
	} else if *specDraftPath != "" {
		cfg.Precision = "bf16"
	}
	if *specDraftPath != "" {
		if *specDraftK < 1 || *specDraftK >= serveVerifyRows {
			log.Fatalf("llama-infer: -spec-draft-k %d must be in [1, %d]", *specDraftK, serveVerifyRows-1)
		}
		cfg.SpecDraftPath = *specDraftPath
		cfg.SpecDraftK = *specDraftK
	}
	if *serveCert != "" {
		m, err := loadServingCert(*serveCert, *serveCertID, cfg.ModelPath, cfg.Precision)
		if err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		if err := kernel.Register(m.Clause()); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
	} else if *serveCertID != "" {
		log.Fatalf("llama-infer: -serve-cert-id requires -serve-cert")
	}
	if *mmapPack != "" {
		if cfg.ModelPath == "" {
			log.Fatalf("llama-infer: -mmap-pack requires -path")
		}
		if err := writeAlignedCheckpoint(cfg.ModelPath, *mmapPack); err != nil {
			log.Fatalf("llama-infer: mmap pack: %v", err)
		}
		return
	}
	mmapWeights, err := boolFlag(flag.CommandLine, "mmap-weights")
	if err != nil {
		log.Fatalf("llama-infer: %v", err)
	}
	cfg.MMapWeights = mmapWeights
	cfg.Logprobs = logprobs
	cfg.GenTokens = *genTokens
	cfg.FuseEGraph = *fuseEGraph
	cfg.Prompt = *prompt
	cfg.HTTPAddr = *httpAddr
	cfg.PeerAddr = *peerAddr
	cfg.NodeKeyPath = *nodeKeyPath
	cfg.PeerStatePath = *peerStatePath
	cfg.ServeMode = *serve
	cfg.batchArgmaxManifest, cfg.batchArgmaxManifestSHA = *batchArgmaxManifest, *batchArgmaxManifestSHA
	cfg.batchArgmaxOptimizer = batchArgmaxOptimizer
	cfg.ServeSlots = *serveSlots
	cfg.ServeStepLogPath = *serveStepLog
	cfg.FlightRecorder = serveFlightOptions{Dir: *flightDir, Ring: *flightRing, TestDelayStep: *flightDelayStep, TestDelay: *flightDelay, Reproducers: *flightRepro, ReproducerKV: *flightReproKV}
	cfg.TraceRequests = requestTraceOptions{Enabled: *traceRequests, Token: *traceToken, Dir: *traceDir, MaxConcurrent: *traceMax, MaxStepsPerSecond: *traceStepRate}
	cfg.SearchGraphs = *searchGraphs

	if *searchDepthsFlag != "" {
		parts := strings.Split(*searchDepthsFlag, ",")
		for _, p := range parts {
			p = strings.TrimSpace(p)
			if d, err := strconv.Atoi(p); err == nil {
				cfg.SearchDepths = append(cfg.SearchDepths, d)
			}
		}
	}
	if len(cfg.SearchDepths) == 0 {
		cfg.SearchDepths = []int{*searchGraphs}
	}

	if *benchMode {
		if err := RunBenchSuite(cfg, *benchCount); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}
	if *replayDescriptors != "" {
		if err := runReplayDescriptors(context.Background(), cfg, *replayDescriptors); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}
	if *replayRepro != "" {
		if err := runReplayReproducer(context.Background(), cfg, *replayRepro, *replayRuns, *replayDelay); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}
	if *inferbenchSpec != "" {
		if err := runInferbench(context.Background(), cfg, *inferbenchSpec); err != nil {
			log.Fatalf("llama-infer: %v", err)
		}
		return
	}

	if *serve && cfg.HTTPAddr == "" {
		cfg.HTTPAddr = ":8080"
	}
	if *tpPublisherFile != "" && !*tpPublish {
		log.Fatal("llama-infer: -tp-gpuvis-publisher-config requires -tp-gpuvis-publish")
	}
	if *tpPublish && *tpProfileDir == "" {
		log.Fatal("llama-infer: -tp-gpuvis-publish requires -tp-gpuvis-profile-dir")
	}
	if *tpProfileDir != "" && *tpGPUVis <= 0 {
		log.Fatal("llama-infer: -tp-gpuvis-profile-dir requires -tp-gpuvis-window")
	}
	if *tpGPUVis != 0 {
		cfg.tpGPUVisProfileDir = *tpProfileDir
		cfg.tpGPUVisPublish = *tpPublish
		cfg.tpGPUVisPublisherConfig = *tpPublisherFile
		if *tpGPUVis < 0 || *gpuvisBundle != "" || !cfg.ServeMode || runtime.GOOS != "linux" {
			log.Fatal("llama-infer: -tp-gpuvis-window requires Linux serving, a positive duration and no retained bundle")
		}
		cfg.tpGPUVisWindow = *tpGPUVis
		cfg.tpGPUVisToken = os.Getenv("LLAMA_GPUVIS_TOKEN")
		if cfg.tpGPUVisToken == "" {
			log.Fatal("llama-infer: -tp-gpuvis-window requires LLAMA_GPUVIS_TOKEN")
		}
	}
	if *gpuvisBundle != "" {
		if cfg.HTTPAddr == "" {
			log.Fatal("llama-infer: -gpuvis-retained-bundle requires HTTP serving")
		}
		cfg.gpuvisHandler, err = openServeGPUVis(*gpuvisBundle, os.Getenv("LLAMA_GPUVIS_TOKEN"))
		if err != nil {
			log.Fatalf("llama-infer: GPUVis: %v", err)
		}
	}
	if err := validateServeTPFlag(flag.CommandLine, cfg.ServeMode, cfg.HTTPAddr); err != nil {
		log.Fatalf("llama-infer: %v", err)
	}
	if cfg.ServeMode || cfg.HTTPAddr != "" {
		// Check the settings before loading weights. The server builds
		// its own once free device memory is known.
		settings, err := newRuntimeSettings(cfg)
		if err != nil {
			log.Fatalf("serving settings: %v", err)
		}
		if cfg.batchArgmaxManifest != "" {
			cfg.Settings = settings
		}
		if cfg.tpGPUVisWindow != 0 && settings.Snapshot().Model.TensorParallel != 2 {
			log.Fatal("llama-infer: -tp-gpuvis-window requires tensor_parallel=2")
		}
	}

	fmt.Printf("=== Cross-Platform LLaMA Tensor Inference (%s on %s/%s) ===\n", cfg.Name, runtime.GOOS, runtime.GOARCH)
	fmt.Printf("Architecture: Dim=%d, HiddenDim=%d, Layers=%d, Heads=%d, KVHeads=%d, Vocab=%d\n",
		cfg.Dim, cfg.HiddenDim, cfg.NumLayers, cfg.NumHeads, cfg.NumKVHeads, cfg.VocabSize)
	if cfg.ModelPath != "" {
		fmt.Printf("Safetensors Path: %s\n", cfg.ModelPath)
	}
	fmt.Printf("E-Graph Optimization: %v\n", cfg.FuseEGraph)
	if *serve {
		fmt.Printf("Serving Mode: Active (HTTP: %s, OpenAI API: http://localhost%s/v1/chat/completions)\n\n", cfg.HTTPAddr, cfg.HTTPAddr)
	} else {
		fmt.Printf("Prompt: %q\n\n", *prompt)
	}

	// In serve mode the first SIGINT or SIGTERM shuts the server down and
	// main returns normally, so profiler exit hooks run; a second signal
	// kills the process.
	ctx := context.Background()
	if *serve {
		var stop context.CancelFunc
		ctx, stop = notifyShutdown()
		defer stop()
	}
	if err := runPlatform(ctx, cfg); err != nil {
		log.Fatalf("llama-infer: %v", err)
	}
}
