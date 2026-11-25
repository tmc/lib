package afmoe

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// RunOptions configures the legacy AFMoE command.
type RunOptions struct {
	Model, TokenIDs     string
	Steps, Context      int
	Scatter             string
	Warmup, EngineSteps bool
}

// RunMini runs the existing BF16 checkpoint command.
func RunMini(opt RunOptions, parse func(string, int) ([]int32, error), steps func(io.Writer, []int32, int, int, func() error, func() error, func(int32, int, bool) (int32, error), func() time.Time) error, start time.Time) (rerr error) {
	if opt.EngineSteps && !opt.Warmup {
		return fmt.Errorf("afmoe -engine-step-times requires -warmup=true")
	}
	if opt.Model == "" || opt.TokenIDs == "" || opt.Steps < 1 || opt.Context < 1 || opt.Context > 12032 {
		return fmt.Errorf("afmoe run: requires model, explicit token IDs, positive steps and context <= 12032")
	}
	if opt.Scatter != "bf16-expert-order" && opt.Scatter != "fp32-then-bf16" {
		return fmt.Errorf("afmoe run: explicitly select bf16-expert-order or fp32-then-bf16 scatter")
	}
	serial, exact, prefillMMA, err := afmoePrefillEnv()
	if err != nil {
		return err
	}
	model, err := filepath.Abs(opt.Model)
	if err != nil {
		return err
	}
	ck, cfg, err := openAfmoeCheckpoint(model)
	if ck != nil {
		defer closeInto(&rerr, ck, "close afmoe checkpoint")
	}
	if err != nil {
		return err
	}
	prompt, err := parse(opt.TokenIDs, cfg.VocabSize)
	if err != nil {
		return fmt.Errorf("afmoe prompt: %w", err)
	}
	if len(prompt) == 0 || opt.Context > cfg.MaxSeqLen || len(prompt) > opt.Context || opt.Steps-1 > opt.Context-len(prompt) {
		return fmt.Errorf("afmoe run: prompt and output count exceed context")
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return fmt.Errorf("afmoe requires CUDA: %w", err)
	}
	var weights *afmoeWeights
	var decoder *afmoeDecoder
	defer func() {
		// A failed drain or retained table/module owner must not be followed
		// by releasing its weights or context. Report the failure as HOLD.
		if decoder != nil {
			if err := decoder.Close(); err != nil {
				rerr = errors.Join(rerr, errReleasesHeld, fmt.Errorf("close afmoe decoder: %w", err))
				return
			}
		}
		if weights != nil {
			if err := weights.Free(); err != nil {
				rerr = errors.Join(rerr, errReleasesHeld, fmt.Errorf("free afmoe weights: %w", err))
				return
			}
		}
		rerr = errors.Join(rerr, dev.Close())
	}()
	if weights, err = streamAfmoeWeights(dev, ck, cfg); err != nil {
		return err
	}
	if decoder, err = newAfmoeDecoder(dev, cfg, weights, opt.Context, opt.Scatter == "fp32-then-bf16"); err != nil {
		return err
	}
	if prefillMMA == "1" {
		decoder.moe.prefillMMA = true
	}
	fmt.Printf("[Model Loader] Loaded real weights from %s (layers: %d, hidden: %d)\n", model, cfg.NumHiddenLayers, cfg.HiddenSize)
	fmt.Printf("Tokens    : %v\nGenerating: %d tokens (greedy, no EOS stop)\n", prompt, opt.Steps)
	fmt.Printf("AFMOE_MODE: tokenwise eager BF16 values; physical KV=f32; scatter=%s; context=%d\n", opt.Scatter, opt.Context)
	fmt.Printf("AFMOE_TIMING: CPU wall input staging through synchronization and scalar host ID; predrain excluded; no GPU event intervals\n")
	// Batched prefill runs its projections on tensor cores, within BF16
	// rounding of the sequential prefill. LLAMA_AFMOE_PREFILL_EXACT=1
	// selects the CUDA-core batched kernels, which are bit-identical to the
	// sequential one; LLAMA_AFMOE_SERIAL_PREFILL=1 selects the sequential
	// one to compare.
	decoder.exactPrefill = exact == "1" || prefillMMA == "0"
	kernels := "tensor-core bf16 mma"
	if decoder.exactPrefill {
		kernels = "exact cuda-core"
	}
	forward, prefillMode := afmoePromptForward(prompt, decoder.prefill, decoder.forward), fmt.Sprintf("batched tile=%d %s", decoder.tile, kernels)
	if serial == "1" {
		forward, prefillMode = decoder.forward, "sequential"
	}
	fmt.Printf("AFMOE_PREFILL: %s\n", prefillMode)
	if opt.EngineSteps {
		return steps(os.Stdout, prompt, opt.Steps, opt.Context, decoder.reset, decoder.drain, forward, time.Now)
	}
	if opt.Warmup {
		warmupIDs, _, _, err := generateAfmoe(prompt, opt.Steps, opt.Context, decoder.drain, forward)
		if err != nil {
			return fmt.Errorf("afmoe warmup: %w", err)
		}
		fmt.Printf("WARMUP_GEN_IDS: %v\n", warmupIDs)
		if err := decoder.reset(); err != nil {
			return fmt.Errorf("afmoe reset after warmup: %w", err)
		}
		fmt.Printf("AFMOE_WARMUP: complete prompt=%d outputs=%d KV-reset=physical-zero outside-timing\n", len(prompt), opt.Steps)
	} else {
		fmt.Println("AFMOE_WARMUP: disabled (cold first forward)")
	}
	fmt.Printf("Ready Time   : %v after startup\n", time.Since(start))
	ids, prefill, decode, gerr := generateAfmoe(prompt, opt.Steps, opt.Context, decoder.drain, forward)
	fmt.Printf("GEN_IDS: %v\n", ids)
	if gerr != nil {
		return gerr
	}
	fmt.Printf("Prefill Time : %v (%d prompt tokens, %s)\n", prefill, len(prompt), prefillMode)
	fmt.Printf("STEP 0 wall_ns=%d\n", prefill.Nanoseconds())
	for i, d := range decode {
		fmt.Printf("STEP %d wall_ns=%d\n", i+1, d.Nanoseconds())
	}
	return nil
}

// afmoePrefillEnv reads and validates the prefill selection variables:
// LLAMA_AFMOE_SERIAL_PREFILL, LLAMA_AFMOE_PREFILL_EXACT and
// LLAMA_AFMOE_PREFILL_MMA (or AFMOE_PREFILL_MMA). Each is "", "0" or "1".
// PREFILL_MMA=1 is rejected with SERIAL_PREFILL=1, and with
// PREFILL_EXACT=1: it turns on the inline tensor-core expert kernels,
// which batched prefill launches even when exact is set.
func afmoePrefillEnv() (serial, exact, mma string, err error) {
	serial = os.Getenv("LLAMA_AFMOE_SERIAL_PREFILL")
	if serial != "" && serial != "0" && serial != "1" {
		return "", "", "", fmt.Errorf("LLAMA_AFMOE_SERIAL_PREFILL must be 0 or 1")
	}
	exact = os.Getenv("LLAMA_AFMOE_PREFILL_EXACT")
	if exact != "" && exact != "0" && exact != "1" {
		return "", "", "", fmt.Errorf("LLAMA_AFMOE_PREFILL_EXACT must be 0 or 1")
	}
	mma = os.Getenv("LLAMA_AFMOE_PREFILL_MMA")
	if mma == "" {
		mma = os.Getenv("AFMOE_PREFILL_MMA")
	}
	if mma != "" && mma != "0" && mma != "1" {
		return "", "", "", fmt.Errorf("LLAMA_AFMOE_PREFILL_MMA must be 0 or 1")
	}
	if serial == "1" && mma == "1" {
		return "", "", "", fmt.Errorf("LLAMA_AFMOE_PREFILL_MMA=1 cannot be combined with LLAMA_AFMOE_SERIAL_PREFILL=1")
	}
	if exact == "1" && mma == "1" {
		return "", "", "", fmt.Errorf("LLAMA_AFMOE_PREFILL_MMA=1 cannot be combined with LLAMA_AFMOE_PREFILL_EXACT=1")
	}
	return serial, exact, mma, nil
}
