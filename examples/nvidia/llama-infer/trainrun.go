package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"runtime/debug"
	"time"

	"github.com/tmc/lib/nvidia/cublas"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/nn/train"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

var (
	trainStepsFlag   = flag.Int("train-steps", 0, "fine-tune -model on the GPU for this many AdamW steps and exit (0: no training)")
	trainSeqFlag     = flag.Int("train-seq", 256, "with -train-steps, tokens per step; the trainer's activations are sized to it")
	trainDataFlag    = flag.String("train-data", "", "with -train-steps, a text file, tokenized with -model's tokenizer and cut into windows of -train-seq+1 tokens")
	trainSeedFlag    = flag.Uint64("train-seed", 1, "with -train-steps, the seed of the window order (0: the file's order)")
	trainLRFlag      = flag.Float64("train-lr", 1e-5, "with -train-steps, the AdamW learning rate")
	trainMaxNormFlag = flag.Float64("train-max-norm", 1, "with -train-steps, clip the global gradient norm to this (0: no clipping)")
	trainMathFlag    = flag.String("train-math", "pedantic", "with -train-steps, cuBLAS GEMM math: pedantic (IEEE float32) or tf32 (TF32 tensor cores)")
	trainPublishFlag = flag.Int("train-publish-every", 1, "with -train-steps, copy the weights and moments to the host and publish an epoch every this many steps and after the last")
	trainJSONFlag    = flag.Bool("train-json", false, "with -train-steps, print one JSON object per step")
)

// A trainRecord is one step of a -train-steps run. Loss is the mean loss
// before the step.
type trainRecord struct {
	Step      int     `json:"step"`
	Loss      float64 `json:"loss"`
	GradNorm  float32 `json:"grad_norm"`
	StepNS    int64   `json:"step_ns"`
	Tokens    int     `json:"tokens"`
	Published bool    `json:"published"`
}

// runTrain fine-tunes the checkpoint in dir for -train-steps steps with
// [cudaTrainer], one window of -train-data per step.
func runTrain(dir string) (rerr error) {
	if dir == "" || *trainDataFlag == "" {
		return errors.New("-train-steps needs -model and -train-data")
	}
	if *trainSeqFlag <= 0 || *trainPublishFlag <= 0 {
		return errors.New("-train-seq and -train-publish-every must be positive")
	}
	var mathMode cublas.Math
	switch *trainMathFlag {
	case "pedantic":
		mathMode = cublas.PedanticMath
	case "tf32":
		mathMode = cublas.TF32TensorOpMath
	default:
		return fmt.Errorf("-train-math %q: want pedantic or tf32", *trainMathFlag)
	}
	lease, err := lock.Ensure(context.Background(), lock.WithLabel("llama-infer-train"))
	if err != nil {
		return fmt.Errorf("-train-steps: acquire gpu lock: %w", err)
	}
	defer func() { rerr = errors.Join(rerr, lease.Close()) }()
	fmt.Fprintf(os.Stderr, "train: revision %s\n", vcsRevision())

	tok, _, err := loadTokenizer(dir)
	if err != nil {
		return err
	}
	text, err := os.ReadFile(*trainDataFlag)
	if err != nil {
		return err
	}
	ids, err := tok.Encode(string(text))
	if err != nil {
		return fmt.Errorf("tokenize %s: %w", *trainDataFlag, err)
	}
	n := *trainSeqFlag
	windows := len(ids) / (n + 1)
	if windows == 0 {
		return fmt.Errorf("%s: %d tokens, need at least %d", *trainDataFlag, len(ids), n+1)
	}
	order := make([]int, windows)
	for i := range order {
		order[i] = i
	}
	if *trainSeedFlag != 0 {
		r := rand.New(rand.NewPCG(*trainSeedFlag, 0))
		r.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
	}

	w, cfg, err := LoadModel(dir)
	if err != nil {
		return err
	}
	cfg.MaxSeqLen = n
	s, err := newTrainRun(cfg, w, train.Config{
		LR: float32(*trainLRFlag), Beta1: 0.9, Beta2: 0.999, Eps: 1e-8,
		MaxNorm: float32(*trainMaxNormFlag),
	})
	if err != nil {
		return err
	}
	w = nil
	fmt.Fprintf(os.Stderr, "train: %d parameters, %d tokens in %d windows of %d, math %s\n",
		s.model.size, len(ids), windows, n+1, *trainMathFlag)

	dev, err := cuda.NewDevice(0)
	if err != nil {
		return err
	}
	defer func() { rerr = errors.Join(rerr, dev.Close()) }()
	c, err := newCUDATrainer(dev, s)
	if err != nil {
		return err
	}
	defer func() { rerr = errors.Join(rerr, c.Close()) }()
	if err := dev.WithContext(func() error { return c.blas.SetMathMode(mathMode) }); err != nil {
		return fmt.Errorf("cublas math mode: %w", err)
	}

	enc := json.NewEncoder(os.Stdout)
	tokens, targets := make([]int, n), make([]int, n)
	for step := range *trainStepsFlag {
		win := ids[order[step%windows]*(n+1):]
		for i := range n {
			tokens[i], targets[i] = int(win[i]), int(win[i+1])
		}
		publish := (step+1)%*trainPublishFlag == 0 || step == *trainStepsFlag-1
		start := time.Now()
		loss, norm, err := c.trainStep(tokens, targets, publish)
		if err != nil {
			return fmt.Errorf("step %d: %w", step, err)
		}
		rec := trainRecord{Step: step, Loss: loss, GradNorm: norm, StepNS: time.Since(start).Nanoseconds(), Tokens: n, Published: publish}
		if *trainJSONFlag {
			if err := enc.Encode(rec); err != nil {
				return err
			}
		} else {
			fmt.Printf("step %d loss %.6f grad_norm %.4g %.1fms\n", rec.Step, rec.Loss, rec.GradNorm, float64(rec.StepNS)/1e6)
		}
	}
	return nil
}

// newTrainRun is [newTrainServe] for a training run: it builds the
// float32 master weights directly from w, without the float64 copy, and
// gives the host no AdamW scratch, which only [trainServe.trainStep] uses.
func newTrainRun(cfg *ModelConfig, w *ModelWeights, opt train.Config) (*trainServe, error) {
	model, err := newLlamaF64(cfg, w)
	if err != nil {
		return nil, fmt.Errorf("train run: %w", err)
	}
	master := make([]float32, model.size)
	for _, t := range model.tensors(w) {
		copy(master[t.s.off:t.s.off+t.s.n], *t.t)
	}
	ring, err := mega.NewWeightShadowRing(mega.WeightShadowConfig{FuncPrefix: "llama", TotalParams: model.size, ElemBytes: 4, Banks: 2})
	if err != nil {
		return nil, fmt.Errorf("train run: %w", err)
	}
	if _, _, err := ring.PublishStep(master); err != nil {
		return nil, fmt.Errorf("train run: %w", err)
	}
	return &trainServe{
		cfg: cfg, model: model, ring: ring, opt: opt,
		master: master,
		m:      make([]float32, model.size),
		v:      make([]float32, model.size),
	}, nil
}

// trainStep is [cudaTrainer.step] with the host copy and the publish
// optional: without publish the weights and moments stay on the device
// and the host's copies go stale. It returns the loss before the step
// and the gradient's global norm.
func (c *cudaTrainer) trainStep(tokens, targets []int, publish bool) (loss float64, norm float32, err error) {
	s := c.s
	s.mu.Lock()
	defer s.mu.Unlock()
	if loss, err = c.lossAndGrad(tokens, targets); err != nil {
		return 0, 0, err
	}
	if err := c.opt.Step(c.stream); err != nil {
		return loss, 0, fmt.Errorf("cuda trainer: %w", err)
	}
	if err := c.sync(); err != nil {
		return loss, 0, fmt.Errorf("cuda trainer: %w", err)
	}
	st, err := c.opt.ReadState()
	if err != nil {
		return loss, 0, fmt.Errorf("cuda trainer: %w", err)
	}
	if st.Nonfinite != 0 {
		return loss, st.Norm, fmt.Errorf("cuda trainer: gradient norm is %v", st.Norm)
	}
	s.step++
	if !publish {
		return loss, st.Norm, nil
	}
	if err := errors.Join(c.params.CopyToHost(s.master), c.m.CopyToHost(s.m), c.v.CopyToHost(s.v)); err != nil {
		return loss, st.Norm, fmt.Errorf("cuda trainer: %w", err)
	}
	if _, _, err := s.ring.PublishStep(s.master); err != nil {
		return loss, st.Norm, fmt.Errorf("cuda trainer: %w", err)
	}
	return loss, st.Norm, nil
}

// vcsRevision returns the binary's VCS revision, with "+dirty" when the
// tree was modified, or "unknown".
func vcsRevision() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return "unknown"
	}
	rev, dirty := "unknown", ""
	for _, kv := range bi.Settings {
		switch kv.Key {
		case "vcs.revision":
			rev = kv.Value
		case "vcs.modified":
			if kv.Value == "true" {
				dirty = "+dirty"
			}
		}
	}
	return rev + dirty
}
