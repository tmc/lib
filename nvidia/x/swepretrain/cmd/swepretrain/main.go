// Command swepretrain trains the 22.82M non-embedding Qwen3 model in pure Go +
// CUDA (BF16 Tensor Core GEMMs, tiled FlashAttention-2 varlen, chunked CE,
// FP32 master weights and MuonH/AdamH/Adam optimizer) using the exact PCG64
// data permutation and checkpoint format of SWE-PreTrain.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/swepretrain/ckpt"
	"github.com/tmc/lib/nvidia/x/swepretrain/data"
	"github.com/tmc/lib/nvidia/x/swepretrain/qwen3"
)

type stepLog struct {
	Arm       string             `json:"arm"`
	Step      int                `json:"step"`
	Loss      float32            `json:"loss"`
	LRFactor  float32            `json:"lr_factor"`
	StepS     float64            `json:"step_s"`
	StepMS    float64            `json:"step_ms"`
	ClockS    float64            `json:"clock_s"`
	TokS      float64            `json:"tok_s"`
	GNormMuon float32            `json:"gnorm_muon"`
	GNormHead float32            `json:"gnorm_head"`
	GNormAdam float32            `json:"gnorm_adam"`
	Profile   *qwen3.StepProfile `json:"profile,omitempty"`
}

type summaryJSON struct {
	Arm            string  `json:"arm"`
	Seed           uint64  `json:"seed"`
	Steps          int     `json:"steps"`
	TotalSteps     int     `json:"total_steps"`
	Batch          int     `json:"batch"`
	MicroBatch     int     `json:"micro_batch"`
	SeqLen         int     `json:"seq_len"`
	Tokens         int64   `json:"tokens"`
	WarmupS        float64 `json:"warmup_s"`
	TrainS         float64 `json:"train_seconds"`
	StepSMean      float64 `json:"step_s_mean"`
	TokSMean       float64 `json:"tok_s_mean"`
	LossFirst      float32 `json:"loss_first"`
	LossLast       float32 `json:"loss_last"`
	LRMult         float64 `json:"lr_mult"`
	LRSchedule     string  `json:"lr_schedule,omitempty"`
	DecayFrac      float64 `json:"decay_frac,omitempty"`
	EmbedEps       float64 `json:"embed_eps,omitempty"`
	Vocab          int     `json:"vocab,omitempty"`
	EOSTokenID     int32   `json:"eos_token_id,omitempty"`
	LayerWindows   string  `json:"layer_windows,omitempty"`
	Heads          int     `json:"heads,omitempty"`
	KVHeads        int     `json:"kv_heads,omitempty"`
	Inter          int     `json:"inter,omitempty"`
	Layers         int     `json:"layers,omitempty"`
	ShortSeqLen    int     `json:"short_seq_len,omitempty"`
	ShortSteps     int     `json:"short_steps,omitempty"`
	NonEmbedParams int64   `json:"non_embed_params,omitempty"`
	CEChunk        int     `json:"ce_chunk"`
	Precision      string  `json:"precision,omitempty"`
	SMLimit        int     `json:"sm_limit,omitempty"`
	Device         string  `json:"device"`
	ComputeCap     string  `json:"compute_cap"`
}

type resumeMeta struct {
	Step      int     `json:"step"`
	ClockS    float64 `json:"clock_s"`
	LossFirst float32 `json:"loss_first"`
	Seed      uint64  `json:"seed"`
}

func main() {
	var (
		dataDir      = flag.String("data", "", "data directory containing train/tokens.bin")
		trainSubdir  = flag.String("train-subdir", "train", "subdirectory under --data containing tokens.bin (e.g. train or train_resolved)")
		outDir       = flag.String("out", "", "output directory for logs and checkpoints")
		seed         = flag.Uint64("seed", 0, "random seed (data seed = 42 + seed)")
		steps        = flag.Int("steps", 300, "total planned steps for LR schedule")
		maxSteps     = flag.Int("max-steps", 0, "stop after this global step (0 = run to --steps)")
		batch        = flag.Int("batch", 16, "global batch size in windows")
		mb           = flag.Int("mb", 1, "microbatch size in windows (must divide --batch)")
		seqLen       = flag.Int("seq-len", 32768, "sequence length per window")
		shortSeqLen  = flag.Int("short-seq-len", 0, "optional short sequence length for curriculum (0 = off; must divide --seq-len)")
		shortSteps   = flag.Int("short-steps", 0, "number of initial steps to run at --short-seq-len (0 = off)")
		lrMult       = flag.Float64("lr-mult", 0.5, "learning rate multiplier")
		lrSchedule   = flag.String("lr-schedule", "linear", "LR decay schedule: linear, wsd, or cosine")
		decayFrac    = flag.Float64("decay-frac", 0.8, "fraction of total steps spent in LR decay")
		embedEps     = flag.Float64("embed-eps", 0, "override Adam eps for embed.weight (0 = use default 1e-20)")
		vocab        = flag.Int("vocab", 0, "override vocab size (0 = baseline 128256)")
		eosID        = flag.Int("eos-id", 0, "override document-boundary EOS token ID (0 = default 128001; set 1 for 32K BPE)")
		layerWindows = flag.String("layer-windows", "", "comma-separated per-layer causal sliding-window sizes (e.g. 4096,4096,0,4096,4096,0)")
		heads        = flag.Int("heads", 0, "override query heads (0 = baseline 8)")
		kvHeads      = flag.Int("kv-heads", 0, "override KV heads for GQA (0 = baseline 8)")
		inter        = flag.Int("inter", 0, "override SwiGLU intermediate dim (0 = baseline 1792)")
		layers       = flag.Int("layers", 0, "override transformer layers (0 = baseline 6)")
		swaStart     = flag.Int("swa-start", 0, "first global step to include in tail SWA average (0 = off)")
		swaEvery     = flag.Int("swa-every", 5, "sample interval in steps for tail SWA average")
		ceChunk      = flag.Int("ce-chunk", 4096, "chunk size for chunked cross-entropy")
		precision    = flag.String("precision", "bf16", "forward linear projection precision: bf16, fp8, mxfp8, or nvfp4")
		saveSteps    = flag.String("save-steps", "200,225,250,275,300", "comma-separated steps to save eval checkpoints")
		resumeDir    = flag.String("resume", "", "resume directory saved by a previous chunk")
		initCkpt     = flag.String("init-ckpt", "", "optional initial checkpoint dir (weights only)")
		warmup       = flag.Int("warmup", 2, "untimed warmup steps before timing (skipped when resuming)")
		logEvery     = flag.Int("log-every", 1, "log every N steps")
		arm          = flag.String("arm", "go-bf16", "arm label for logs")
		deviceID     = flag.Int("device", 0, "CUDA device ordinal")
		smLimit      = flag.Int("sm-limit", 0, "limit GPU execution to N SMs via CUDA green context (0 = full device)")
		saveFinal    = flag.Bool("save-final", true, "save final weights and resume state on exit")
		profile      = flag.Bool("profile", false, "enable per-phase CUDA event profiling")
	)
	flag.Parse()

	if *dataDir == "" || *outDir == "" {
		fmt.Fprintln(os.Stderr, "swepretrain: --data and --out are required")
		os.Exit(2)
	}
	if *batch <= 0 || *mb <= 0 || *batch%*mb != 0 {
		fmt.Fprintf(os.Stderr, "swepretrain: --mb (%d) must divide --batch (%d)\n", *mb, *batch)
		os.Exit(2)
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "swepretrain: mkdir %s: %v\n", *outDir, err)
		os.Exit(1)
	}

	saveSet := parseStepSet(*saveSteps)

	cfg := qwen3.DefaultConfig()
	cfg.SeqLen = *seqLen
	if *vocab > 0 {
		cfg.Vocab = *vocab
	}
	if *eosID > 0 {
		cfg.EOSTokenID = int32(*eosID)
	}
	if *layerWindows != "" {
		cfg.LayerWindows = *layerWindows
	}
	if *heads > 0 {
		cfg.Heads = *heads
	}
	if *kvHeads > 0 {
		cfg.KVHeads = *kvHeads
	}
	if *inter > 0 {
		cfg.Inter = *inter
	}
	if *layers > 0 {
		cfg.Layers = *layers
	}
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "swepretrain: invalid config: %v\n", err)
		os.Exit(2)
	}
	if _, err := lrFactorSchedule(0, *steps, *lrSchedule, *decayFrac); err != nil {
		fmt.Fprintf(os.Stderr, "swepretrain: %v\n", err)
		os.Exit(2)
	}
	shortB, shortMB, err := resolveShortCurriculum(*batch, *mb, *seqLen, *shortSeqLen, *shortSteps)
	if err != nil {
		fmt.Fprintf(os.Stderr, "swepretrain: %v\n", err)
		os.Exit(2)
	}
	nonEmbedParams, _ := cfg.ParamCounts()
	if *smLimit < 0 {
		fmt.Fprintf(os.Stderr, "swepretrain: --sm-limit (%d) must be >= 0\n", *smLimit)
		os.Exit(2)
	}
	linPrec, err := qwen3.ParseLinearPrecision(*precision)
	if err != nil {
		fmt.Fprintf(os.Stderr, "swepretrain: %v\n", err)
		os.Exit(2)
	}
	optCfg := qwen3.DefaultOptimizerConfig()
	optCfg.CEChunk = *ceChunk
	optCfg.SMLimit = *smLimit
	optCfg.LinearPrecision = linPrec
	if *embedEps > 0 {
		optCfg.EmbedEps = float32(*embedEps)
	}

	dev, err := cuda.NewDevice(*deviceID)
	if err != nil {
		fmt.Fprintf(os.Stderr, "swepretrain: cuda device %d: %v\n", *deviceID, err)
		os.Exit(1)
	}
	defer dev.Close()
	devName, _ := dev.Name()
	maj, min, _ := dev.ComputeCapability()

	tokPath := filepath.Join(*dataDir, *trainSubdir, "tokens.bin")
	toks, err := data.OpenTokens(tokPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "swepretrain: open tokens %s: %v\n", tokPath, err)
		os.Exit(1)
	}
	defer toks.Close()

	var (
		w         *qwen3.Weights
		optState  *qwen3.OptimizerState
		startStep int
		clockS    float64
		lossFirst float32
	)

	if *resumeDir != "" {
		var meta resumeMeta
		w, optState, meta, err = loadResume(*resumeDir, cfg)
		if err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: load resume %s: %v\n", *resumeDir, err)
			os.Exit(1)
		}
		startStep = meta.Step
		clockS = meta.ClockS
		lossFirst = meta.LossFirst
	} else if *initCkpt != "" {
		w, err = loadWeightsCkpt(*initCkpt, cfg)
		if err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: load init ckpt %s: %v\n", *initCkpt, err)
			os.Exit(1)
		}
	} else {
		w, err = qwen3.InitWeights(cfg, *seed)
		if err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: init weights: %v\n", err)
			os.Exit(1)
		}
	}

	tWarm := time.Now()
	tr, err := qwen3.NewBF16Trainer(dev, cfg, optCfg, w, qwen3.Mutation{})
	if err != nil {
		fmt.Fprintf(os.Stderr, "swepretrain: new trainer: %v\n", err)
		os.Exit(1)
	}
	defer tr.Close()

	if optState != nil {
		if err := tr.UploadOptimizerState(optState); err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: upload opt state: %v\n", err)
			os.Exit(1)
		}
	}

	dataSeed := uint64(42) + *seed
	loader, err := data.NewLoader(toks, *seqLen, *batch, 0, 1, dataSeed, int64(startStep))
	if err != nil {
		fmt.Fprintf(os.Stderr, "swepretrain: new loader: %v\n", err)
		os.Exit(1)
	}

	batchBuf := make([]int32, (*batch)*(*seqLen))

	// Untimed warmup (when starting fresh): run N steps at lr=0, then reset trainer.
	if *resumeDir == "" && *warmup > 0 {
		for i := 0; i < *warmup; i++ {
			if err := loader.NextInto(batchBuf); err != nil {
				fmt.Fprintf(os.Stderr, "swepretrain: warmup batch: %v\n", err)
				os.Exit(1)
			}
			if _, err := tr.StepAccum(batchBuf, *batch, *mb, *seqLen, 0, 0); err != nil {
				fmt.Fprintf(os.Stderr, "swepretrain: warmup step: %v\n", err)
				os.Exit(1)
			}
		}
		// Reset weights, optimizer, and loader for clean timed run.
		_ = tr.Close()
		tr, err = qwen3.NewBF16Trainer(dev, cfg, optCfg, w, qwen3.Mutation{})
		if err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: reinit trainer after warmup: %v\n", err)
			os.Exit(1)
		}
		loader, err = data.NewLoader(toks, *seqLen, *batch, 0, 1, dataSeed, 0)
		if err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: reinit loader: %v\n", err)
			os.Exit(1)
		}
	}
	if *profile {
		tr.SetProfile(true)
	}
	warmupS := time.Since(tWarm).Seconds()

	targetEnd := *steps
	if *maxSteps > 0 && *maxSteps < targetEnd {
		targetEnd = *maxSteps
	}

	logFlags := os.O_CREATE | os.O_WRONLY | os.O_APPEND
	if *resumeDir == "" {
		logFlags = os.O_CREATE | os.O_WRONLY | os.O_TRUNC
	}
	logFile, err := os.OpenFile(filepath.Join(*outDir, "train_log.jsonl"), logFlags, 0o644)
	if err != nil {
		fmt.Fprintf(os.Stderr, "swepretrain: open log: %v\n", err)
		os.Exit(1)
	}
	defer logFile.Close()

	peakLR := float32(0.02 * (*lrMult))
	peakALR := float32(0.008 * (*lrMult))
	tokensPerStep := float64((*batch) * (*seqLen))

	var (
		lossLast float32
		swa      *swaAccumulator
	)
	if *swaStart > 0 {
		if *swaEvery <= 0 {
			*swaEvery = 1
		}
		swa = newSWAAccumulator(cfg)
	}
	var shortLoader *data.Loader
	if *shortSteps > 0 {
		shortLoader, err = data.NewLoader(toks, *shortSeqLen, shortB, 0, 1, dataSeed, int64(startStep))
		if err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: new short loader: %v\n", err)
			os.Exit(1)
		}
	}
	stepsRun := 0
	for step := startStep; step < targetEnd; step++ {
		stepB, stepMB, stepT := *batch, *mb, *seqLen
		curLoader := loader
		if shortLoader != nil && step < *shortSteps {
			stepB, stepMB, stepT = shortB, shortMB, *shortSeqLen
			curLoader = shortLoader
		}
		if err := curLoader.NextInto(batchBuf); err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: step %d load batch: %v\n", step+1, err)
			os.Exit(1)
		}

		f, _ := lrFactorSchedule(step, *steps, *lrSchedule, *decayFrac)
		lr := peakLR * f
		alr := peakALR * f

		t0 := time.Now()
		st, err := tr.StepAccum(batchBuf, stepB, stepMB, stepT, lr, alr)
		if err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: step %d: %v\n", step+1, err)
			os.Exit(1)
		}
		dt := time.Since(t0).Seconds()
		clockS += dt
		stepsRun++

		if math.IsNaN(float64(st.Loss)) || math.IsInf(float64(st.Loss), 0) {
			fmt.Fprintf(os.Stderr, "swepretrain: non-finite loss at step %d: %v\n", step+1, st.Loss)
			os.Exit(1)
		}
		if step == 0 && lossFirst == 0 {
			lossFirst = st.Loss
		}
		lossLast = st.Loss

		curStep := step + 1
		if curStep%*logEvery == 0 || curStep <= 3 || curStep == targetEnd {
			rec := stepLog{
				Arm:       *arm,
				Step:      curStep,
				Loss:      st.Loss,
				LRFactor:  f,
				StepS:     dt,
				StepMS:    dt * 1000.0,
				ClockS:    clockS,
				TokS:      tokensPerStep / math.Max(dt, 1e-9),
				GNormMuon: st.GNormMuon,
				GNormHead: st.GNormHead,
				GNormAdam: st.GNormAdam,
			}
			if *profile {
				p := tr.LastProfile()
				rec.Profile = &p
			}
			b, _ := json.Marshal(rec)
			line := string(b) + "\n"
			_, _ = logFile.WriteString(line)
			fmt.Print(line)
		}

		needSync := saveSet[curStep] || (swa != nil && curStep >= *swaStart && ((curStep-*swaStart)%*swaEvery == 0 || curStep == targetEnd))
		var syncedW *qwen3.Weights
		if needSync {
			hw, err := tr.SyncWeightsToHost()
			if err != nil {
				fmt.Fprintf(os.Stderr, "swepretrain: sync weights at step %d: %v\n", curStep, err)
				os.Exit(1)
			}
			syncedW = hw
		}
		if swa != nil && curStep >= *swaStart && ((curStep-*swaStart)%*swaEvery == 0 || curStep == targetEnd) {
			if err := swa.Add(syncedW); err != nil {
				fmt.Fprintf(os.Stderr, "swepretrain: swa add step %d: %v\n", curStep, err)
				os.Exit(1)
			}
		}
		if saveSet[curStep] {
			ckptDir := filepath.Join(*outDir, fmt.Sprintf("step_%04d", curStep))
			if err := saveWeightsCkpt(ckptDir, syncedW, map[string]any{
				"step":    curStep,
				"clock_s": clockS,
				"loss":    st.Loss,
				"seed":    *seed,
				"arm":     *arm,
			}); err != nil {
				fmt.Fprintf(os.Stderr, "swepretrain: save ckpt step %d: %v\n", curStep, err)
				os.Exit(1)
			}
			if swa != nil && swa.Count() > 1 {
				avgW, err := swa.Mean()
				if err != nil {
					fmt.Fprintf(os.Stderr, "swepretrain: swa mean step %d: %v\n", curStep, err)
					os.Exit(1)
				}
				swaDir := filepath.Join(*outDir, fmt.Sprintf("step_%04d_swa", curStep))
				if err := saveWeightsCkpt(swaDir, avgW, map[string]any{
					"step":      curStep,
					"clock_s":   clockS,
					"loss":      st.Loss,
					"seed":      *seed,
					"arm":       *arm,
					"swa_start": *swaStart,
					"swa_every": *swaEvery,
					"swa_count": swa.Count(),
				}); err != nil {
					fmt.Fprintf(os.Stderr, "swepretrain: save swa ckpt step %d: %v\n", curStep, err)
					os.Exit(1)
				}
			}
		}
	}

	if *saveFinal {
		hw, err := tr.SyncWeightsToHost()
		if err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: final sync weights: %v\n", err)
			os.Exit(1)
		}
		ost, err := tr.DownloadOptimizerState()
		if err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: download opt state: %v\n", err)
			os.Exit(1)
		}
		resDir := filepath.Join(*outDir, "resume")
		if err := saveResume(resDir, hw, ost, resumeMeta{
			Step:      targetEnd,
			ClockS:    clockS,
			LossFirst: lossFirst,
			Seed:      *seed,
		}); err != nil {
			fmt.Fprintf(os.Stderr, "swepretrain: save resume: %v\n", err)
			os.Exit(1)
		}
	}

	totalTok := int64(targetEnd) * int64((*batch)*(*seqLen))
	summ := summaryJSON{
		Arm:            *arm,
		Seed:           *seed,
		Steps:          targetEnd,
		TotalSteps:     *steps,
		Batch:          *batch,
		MicroBatch:     *mb,
		SeqLen:         *seqLen,
		Tokens:         totalTok,
		WarmupS:        warmupS,
		TrainS:         clockS,
		StepSMean:      clockS / math.Max(float64(targetEnd), 1.0),
		TokSMean:       float64(totalTok) / math.Max(clockS, 1e-9),
		LossFirst:      lossFirst,
		LossLast:       lossLast,
		LRMult:         *lrMult,
		LRSchedule:     *lrSchedule,
		DecayFrac:      *decayFrac,
		EmbedEps:       float64(optCfg.EffectiveEmbedEps()),
		Vocab:          cfg.Vocab,
		EOSTokenID:     cfg.EffectiveEOSID(),
		LayerWindows:   cfg.LayerWindows,
		Heads:          cfg.Heads,
		KVHeads:        cfg.KVHeads,
		Inter:          cfg.Inter,
		Layers:         cfg.Layers,
		ShortSeqLen:    *shortSeqLen,
		ShortSteps:     *shortSteps,
		NonEmbedParams: nonEmbedParams,
		CEChunk:        *ceChunk,
		Precision:      string(linPrec),
		SMLimit:        *smLimit,
		Device:         devName,
		ComputeCap:     fmt.Sprintf("sm_%d%d", maj, min),
	}
	sb, _ := json.MarshalIndent(summ, "", "  ")
	sb = append(sb, '\n')
	_ = os.WriteFile(filepath.Join(*outDir, "summary.json"), sb, 0o644)
	fmt.Printf("SUMMARY %s", string(sb))
}

func parseStepSet(s string) map[int]bool {
	out := make(map[int]bool)
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if v, err := strconv.Atoi(part); err == nil && v > 0 {
			out[v] = true
		}
	}
	return out
}

func saveWeightsCkpt(dir string, w *qwen3.Weights, meta map[string]any) error {
	tensors := make(map[string]ckpt.Float32Tensor)
	for _, s := range qwen3.TensorSpecs(w.Config) {
		data, ok := w.Tensor(s.Name)
		if !ok {
			return fmt.Errorf("missing tensor %s", s.Name)
		}
		shape := []int{s.Rows}
		if s.NDim == 2 {
			shape = []int{s.Rows, s.Cols}
		}
		tensors[s.Name] = ckpt.Float32Tensor{Shape: shape, Data: data}
	}
	if _, err := ckpt.SaveFloat32(dir, "weights.bin", tensors, meta); err != nil {
		return err
	}
	cfgPayload := map[string]any{"model": w.Config}
	cb, err := json.MarshalIndent(cfgPayload, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "config.json"), append(cb, '\n'), 0o644)
}

// resolveShortCurriculum validates --short-seq-len / --short-steps and computes
// (shortBatch, shortMB) preserving exact B*T tokens/step and mb*T tokens/microbatch.
func resolveShortCurriculum(batch, mb, seqLen, shortSeqLen, shortSteps int) (shortB, shortMB int, err error) {
	if shortSteps < 0 || shortSeqLen < 0 {
		return 0, 0, fmt.Errorf("short-seq-len (%d) and short-steps (%d) must be >= 0", shortSeqLen, shortSteps)
	}
	if shortSteps == 0 {
		return 0, 0, nil
	}
	if shortSeqLen <= 0 || shortSeqLen >= seqLen || seqLen%shortSeqLen != 0 {
		return 0, 0, fmt.Errorf("short-seq-len (%d) must be positive and strictly divide seq-len (%d)", shortSeqLen, seqLen)
	}
	scale := seqLen / shortSeqLen
	return batch * scale, mb * scale, nil
}

// lrFactorSchedule computes the learning rate multiplier for 0-indexed step out
// of total planned steps under "linear" (matches qwen3.LRFactor), "wsd"
// (constant then 1-sqrt cooldown), or "cosine" (constant then cosine cooldown).
func lrFactorSchedule(step, total int, schedule string, decayFrac float64) (float32, error) {
	if decayFrac < 0 || decayFrac > 1 || math.IsNaN(decayFrac) {
		return 0, fmt.Errorf("invalid decay-frac %g: must be in [0, 1]", decayFrac)
	}
	switch schedule {
	case "", "linear":
		return qwen3.LRFactor(step, total, decayFrac), nil
	case "wsd", "cosine":
		decaySteps := int(decayFrac * float64(total))
		stable := total - decaySteps
		if step < stable || decaySteps <= 0 {
			return 1.0, nil
		}
		p := float64(step-stable) / float64(decaySteps)
		if p >= 1.0 {
			return 0.0, nil
		}
		if schedule == "wsd" {
			return float32(1.0 - math.Sqrt(p)), nil
		}
		return float32(0.5 * (1.0 + math.Cos(math.Pi*p))), nil
	default:
		return 0, fmt.Errorf("unknown lr-schedule %q (want linear, wsd, or cosine)", schedule)
	}
}

type swaAccumulator struct {
	cfg   qwen3.Config
	sums  map[string][]float64
	count int
}

func newSWAAccumulator(cfg qwen3.Config) *swaAccumulator {
	specs := qwen3.TensorSpecs(cfg)
	sums := make(map[string][]float64, len(specs))
	for _, s := range specs {
		sums[s.Name] = make([]float64, s.Numel())
	}
	return &swaAccumulator{cfg: cfg, sums: sums}
}

func (a *swaAccumulator) Count() int { return a.count }

func (a *swaAccumulator) Add(w *qwen3.Weights) error {
	for _, s := range qwen3.TensorSpecs(a.cfg) {
		src, ok := w.Tensor(s.Name)
		if !ok {
			return fmt.Errorf("swa: missing tensor %q", s.Name)
		}
		dst := a.sums[s.Name]
		if len(src) != len(dst) {
			return fmt.Errorf("swa: tensor %q len=%d want %d", s.Name, len(src), len(dst))
		}
		for i, v := range src {
			dst[i] += float64(v)
		}
	}
	a.count++
	return nil
}

func (a *swaAccumulator) Mean() (*qwen3.Weights, error) {
	if a.count == 0 {
		return nil, fmt.Errorf("swa: no snapshots accumulated")
	}
	out, err := qwen3.NewWeights(a.cfg)
	if err != nil {
		return nil, err
	}
	inv := 1.0 / float64(a.count)
	for _, s := range qwen3.TensorSpecs(a.cfg) {
		dst, _ := out.Tensor(s.Name)
		src := a.sums[s.Name]
		for i, v := range src {
			dst[i] = float32(v * inv)
		}
	}
	return out, nil
}

func loadWeightsCkpt(dir string, cfg qwen3.Config) (*qwen3.Weights, error) {
	tensors, _, err := ckpt.LoadFloat32(dir)
	if err != nil {
		return nil, err
	}
	w, err := qwen3.NewWeights(cfg)
	if err != nil {
		return nil, err
	}
	for _, s := range qwen3.TensorSpecs(cfg) {
		t, ok := tensors[s.Name]
		if !ok {
			return nil, fmt.Errorf("checkpoint missing tensor %q", s.Name)
		}
		dst, _ := w.Tensor(s.Name)
		if len(t.Data) != len(dst) {
			return nil, fmt.Errorf("tensor %q len %d != %d", s.Name, len(t.Data), len(dst))
		}
		copy(dst, t.Data)
	}
	return w, nil
}

func saveResume(dir string, w *qwen3.Weights, ost *qwen3.OptimizerState, meta resumeMeta) error {
	if err := saveWeightsCkpt(filepath.Join(dir, "weights"), w, map[string]any{"step": meta.Step}); err != nil {
		return err
	}
	optTensors := make(map[string]ckpt.Float32Tensor)
	for name, buf := range ost.MuonBuf {
		optTensors["muon."+name] = ckpt.Float32Tensor{Shape: []int{len(buf)}, Data: buf}
	}
	optTensors["head.mu"] = ckpt.Float32Tensor{Shape: []int{len(ost.HeadMu)}, Data: ost.HeadMu}
	optTensors["head.nu"] = ckpt.Float32Tensor{Shape: []int{len(ost.HeadNu)}, Data: ost.HeadNu}
	for name, buf := range ost.AdamM {
		optTensors["adamM."+name] = ckpt.Float32Tensor{Shape: []int{len(buf)}, Data: buf}
	}
	for name, buf := range ost.AdamV {
		optTensors["adamV."+name] = ckpt.Float32Tensor{Shape: []int{len(buf)}, Data: buf}
	}
	if _, err := ckpt.SaveFloat32(filepath.Join(dir, "opt"), "opt.bin", optTensors, map[string]any{"step": ost.Step}); err != nil {
		return err
	}
	mb, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "resume.json"), append(mb, '\n'), 0o644)
}

func loadResume(dir string, cfg qwen3.Config) (*qwen3.Weights, *qwen3.OptimizerState, resumeMeta, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "resume.json"))
	if err != nil {
		return nil, nil, resumeMeta{}, err
	}
	var meta resumeMeta
	if err := json.Unmarshal(raw, &meta); err != nil {
		return nil, nil, resumeMeta{}, err
	}
	w, err := loadWeightsCkpt(filepath.Join(dir, "weights"), cfg)
	if err != nil {
		return nil, nil, resumeMeta{}, err
	}
	optTensors, _, err := ckpt.LoadFloat32(filepath.Join(dir, "opt"))
	if err != nil {
		return nil, nil, resumeMeta{}, err
	}
	ost := &qwen3.OptimizerState{
		Step:    meta.Step,
		MuonBuf: make(map[string][]float32),
		AdamM:   make(map[string][]float32),
		AdamV:   make(map[string][]float32),
	}
	for k, t := range optTensors {
		switch {
		case strings.HasPrefix(k, "muon."):
			ost.MuonBuf[strings.TrimPrefix(k, "muon.")] = t.Data
		case k == "head.mu":
			ost.HeadMu = t.Data
		case k == "head.nu":
			ost.HeadNu = t.Data
		case strings.HasPrefix(k, "adamM."):
			ost.AdamM[strings.TrimPrefix(k, "adamM.")] = t.Data
		case strings.HasPrefix(k, "adamV."):
			ost.AdamV[strings.TrimPrefix(k, "adamV.")] = t.Data
		}
	}
	return w, ost, meta, nil
}
