package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/examples/internal/llmbench"
)

// stepRunner is the part of CheckpointServeStep that device decode uses.
type stepRunner interface {
	RunStep(ctx context.Context, rows []serveRow, outputs []int) ([]int32, error)
	stepMaxRows() int
}

// deviceDecode runs one greedy request for prompt on slot 0 of step and
// returns its emissions at llmbench's timing boundary: each emission is
// measured from the start of prefill to the moment its token reaches the
// host. It stops after maxTokens tokens, or at an EOS token unless
// ignoreEOS is set. Any step error is returned; there is no fallback.
func deviceDecode(ctx context.Context, step stepRunner, topo *Topology, prompt []int32, maxTokens int, ignoreEOS bool) (llmbench.Run, error) {
	if len(prompt) == 0 {
		return llmbench.Run{}, errors.New("device decode: empty prompt")
	}
	if maxTokens <= 0 {
		return llmbench.Run{}, fmt.Errorf("device decode: max tokens %d must be positive", maxTokens)
	}
	chunk := step.stepMaxRows()
	if chunk <= 0 {
		return llmbench.Run{}, fmt.Errorf("device decode: step accepts %d rows", chunk)
	}
	var run llmbench.Run
	start := time.Now()
	var next int32
	for lo := 0; lo < len(prompt); lo += chunk {
		hi := min(lo+chunk, len(prompt))
		rows := make([]serveRow, hi-lo)
		for i := range rows {
			rows[i] = serveRow{token: prompt[lo+i], slot: 0, pos: lo + i}
		}
		var outputs []int
		if hi == len(prompt) {
			outputs = []int{len(rows) - 1}
		}
		out, err := step.RunStep(ctx, rows, outputs)
		if err != nil {
			return llmbench.Run{}, fmt.Errorf("device decode: prefill rows %d-%d: %w", lo, hi, err)
		}
		if outputs != nil {
			if len(out) != 1 {
				return llmbench.Run{}, fmt.Errorf("device decode: prefill returned %d tokens, want 1", len(out))
			}
			next = out[0]
		}
	}
	for {
		run.Emissions = append(run.Emissions, time.Since(start))
		run.Tokens = append(run.Tokens, int(next))
		if len(run.Tokens) == maxTokens || !ignoreEOS && topo.IsEOS(next) {
			return run, nil
		}
		pos := len(prompt) + len(run.Tokens) - 1
		out, err := step.RunStep(ctx, []serveRow{{token: next, slot: 0, pos: pos}}, []int{0})
		if err != nil {
			return llmbench.Run{}, fmt.Errorf("device decode: token %d: %w", len(run.Tokens), err)
		}
		if len(out) != 1 {
			return llmbench.Run{}, fmt.Errorf("device decode: token %d: step returned %d tokens, want 1", len(run.Tokens), len(out))
		}
		next = out[0]
	}
}

// deviceBench runs warmup discarded requests and then runs measured
// requests of the same prompt in one process, with the weights loaded once.
func deviceBench(ctx context.Context, step stepRunner, topo *Topology, prompt []int32, maxTokens int, ignoreEOS bool, warmup, runs int) (*llmbench.Process, error) {
	if runs <= 0 {
		return nil, fmt.Errorf("device bench: runs %d must be positive", runs)
	}
	p := &llmbench.Process{Arm: "mk", Prompt: make([]int, len(prompt))}
	for i, t := range prompt {
		p.Prompt[i] = int(t)
	}
	for i := 0; i < warmup+runs; i++ {
		r, err := deviceDecode(ctx, step, topo, prompt, maxTokens, ignoreEOS)
		if err != nil {
			return nil, err
		}
		if i >= warmup {
			p.Warm = append(p.Warm, r)
		}
	}
	if err := p.Validate(); err != nil {
		return nil, fmt.Errorf("device bench: %w", err)
	}
	return p, nil
}

// readPromptIDs reads a JSON array of token ids, or an object whose
// "prompt_tokens" field is one.
func readPromptIDs(path string) ([]int32, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read prompt ids: %w", err)
	}
	var ids []int32
	if err := json.Unmarshal(b, &ids); err != nil {
		var obj struct {
			PromptTokens []int32 `json:"prompt_tokens"`
		}
		if err2 := json.Unmarshal(b, &obj); err2 != nil {
			return nil, fmt.Errorf("parse prompt ids %s: want a JSON array or {\"prompt_tokens\": [...]}: %w", path, err)
		}
		ids = obj.PromptTokens
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("prompt ids %s: no tokens", path)
	}
	return ids, nil
}

// deviceInferFlags are the mk infer flags that -device reads.
type deviceInferFlags struct {
	model, config, prompt, promptIDs, out string
	maxTokens, warmup, runs               int
	ignoreEOS                             bool
}

// runDeviceInfer is mk infer -device: greedy decode on the device serving
// step only. The checkpoint is loaded once, straight to the device. A
// device error fails the command; nothing runs on the host instead.
// Flags that ask for host-only features are refused.
func runDeviceInfer(fs *flag.FlagSet, f deviceInferFlags, stdout io.Writer) error {
	refuse := map[string]bool{
		"temp": true, "top-k": true, "top-p": true, "min-p": true,
		"rep-penalty": true, "freq-penalty": true, "pres-penalty": true, "seed": true,
		"ep": true, "ep-rank": true, "synthetic-dir": true, "preset": true,
	}
	var err error
	fs.Visit(func(fl *flag.Flag) {
		switch {
		case err != nil:
		case refuse[fl.Name]:
			err = fmt.Errorf("infer -device: -%s is not supported: the device step decodes greedily on one rank", fl.Name)
		case fl.Name == "spec-k" && fl.Value.String() != "0":
			err = fmt.Errorf("infer -device: -spec-k %s is not supported: the device step does not speculate", fl.Value)
		}
	})
	if err != nil {
		return err
	}
	if f.model == "" {
		return errors.New("infer -device: -model is required")
	}
	topo, err := LoadCheckpointTopology(f.model, f.config)
	if err != nil {
		return err
	}
	var prompt []int32
	if f.promptIDs != "" {
		if prompt, err = readPromptIDs(f.promptIDs); err != nil {
			return err
		}
	}
	maxSeq := max(len(prompt), len(f.prompt)) + f.maxTokens + 1
	step, err := NewCheckpointServeStep(f.model, topo, 1, maxSeq)
	if err != nil {
		return fmt.Errorf("infer -device: %w", err)
	}
	defer step.Close()
	if prompt == nil {
		prompt = step.Tokenizer().Encode(f.prompt)
		if len(prompt) == 0 {
			return errors.New("infer -device: prompt encodes to no tokens")
		}
	}
	p, err := deviceBench(context.Background(), step, step.Topology(), prompt, f.maxTokens, f.ignoreEOS, f.warmup, f.runs)
	if err != nil {
		return err
	}
	if f.out != "" {
		if err := os.MkdirAll(f.out, 0o755); err != nil {
			return fmt.Errorf("infer -device: %w", err)
		}
		w, err := os.Create(filepath.Join(f.out, llmbench.ProcessFile))
		if err != nil {
			return fmt.Errorf("infer -device: %w", err)
		}
		if err := llmbench.WriteProcess(w, p); err != nil {
			w.Close()
			return fmt.Errorf("infer -device: write %s: %w", llmbench.ProcessFile, err)
		}
		if err := w.Close(); err != nil {
			return fmt.Errorf("infer -device: %w", err)
		}
	}
	_, err = fmt.Fprintf(stdout, "mk infer -device: %d prompt tokens, %d runs of %d tokens: TTFT %.3f ms, TPOT %.3f ms (medians)\n",
		len(prompt), len(p.Warm), len(p.Warm[0].Tokens),
		float64(p.TTFT())/1e6, float64(p.TPOT())/1e6)
	return err
}
