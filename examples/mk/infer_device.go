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
	"slices"
	"time"

	"github.com/tmc/lib/examples/internal/llmbench"
)

// stepRunner is the part of CheckpointServeStep that device decode uses.
type stepRunner interface {
	RunStep(ctx context.Context, rows []serveRow, outputs []int) ([]int32, error)
	RunStepLogits(ctx context.Context, rows []serveRow, outputs []int, logits []float32) ([]int32, error)
	stepMaxRows() int
}

// deviceDecode runs one greedy request for prompt on slot 0 of step and
// returns its emissions at the boundary of Luminal's benchmark, which
// llmbench uses: a token is emitted once the model has ingested it, so
// each emission is measured from the start of prefill to the end of the
// decode step that consumes its token. TTFT therefore includes prefill and
// one decode step, and the last token costs one more step whose output is
// discarded. Decoding stops after maxTokens tokens, or at an EOS token
// unless ignoreEOS is set. Any step error is returned; there is no
// fallback.
//
// When logits is non-nil, each emitted token's logits row (the row it is
// the argmax of) is appended to *logits. That adds a copy per step, so a
// timed run passes nil.
func deviceDecode(ctx context.Context, step stepRunner, topo *Topology, prompt []int32, maxTokens int, ignoreEOS bool, logits *[][]float32) (llmbench.Run, error) {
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
	run1 := func(rows []serveRow, outputs []int) ([]int32, error) {
		if logits == nil || len(outputs) == 0 {
			return step.RunStep(ctx, rows, outputs)
		}
		row := make([]float32, len(outputs)*topo.VocabSize)
		out, err := step.RunStepLogits(ctx, rows, outputs, row)
		if err == nil {
			*logits = append(*logits, row)
		}
		return out, err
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
		out, err := run1(rows, outputs)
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
		pos := len(prompt) + len(run.Tokens)
		out, err := run1([]serveRow{{token: next, slot: 0, pos: pos}}, []int{0})
		if err != nil {
			return llmbench.Run{}, fmt.Errorf("device decode: token %d: %w", len(run.Tokens), err)
		}
		if len(out) != 1 {
			return llmbench.Run{}, fmt.Errorf("device decode: token %d: step returned %d tokens, want 1", len(run.Tokens), len(out))
		}
		run.Emissions = append(run.Emissions, time.Since(start))
		run.Tokens = append(run.Tokens, int(next))
		if len(run.Tokens) == maxTokens || !ignoreEOS && topo.IsEOS(next) {
			if logits != nil {
				// The last step's row chose a token that is never emitted.
				*logits = (*logits)[:len(run.Tokens)]
			}
			return run, nil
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
		r, err := deviceDecode(ctx, step, topo, prompt, maxTokens, ignoreEOS, nil)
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
	model, config, prompt, promptIDs, out, logitsOut string
	parityRef                                        string
	maxTokens, warmup, runs                          int
	ignoreEOS                                        bool
	computeDType                                     string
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
	var ref *ParityReferenceFile
	if f.parityRef != "" {
		promptSet := false
		fs.Visit(func(fl *flag.Flag) { promptSet = promptSet || fl.Name == "prompt" })
		if ref, prompt, err = loadDeviceParityReference(f, prompt, promptSet); err != nil {
			return fmt.Errorf("infer -device: %w", err)
		}
	}
	maxSeq := max(len(prompt), len(f.prompt)) + f.maxTokens + 1
	if f.computeDType != "" {
		dt, err := ParseDType(f.computeDType)
		if err != nil {
			return fmt.Errorf("infer -device: -compute-dtype: %w", err)
		}
		topo.ComputeDType = dt
	}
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
	if f.logitsOut != "" {
		if err := os.MkdirAll(filepath.Dir(f.logitsOut), 0o755); err != nil {
			return fmt.Errorf("infer -device: %w", err)
		}
		if err := writeDeviceLogits(context.Background(), step, step.Topology(), prompt, f.maxTokens, f.ignoreEOS, p, f.logitsOut); err != nil {
			return err
		}
	}
	parity := checkDeviceParity(ref, p, f.maxTokens)
	if f.out != "" {
		b, err := json.MarshalIndent(parity, "", "  ")
		if err != nil {
			return fmt.Errorf("infer -device: %w", err)
		}
		if err := os.WriteFile(filepath.Join(f.out, "parity.json"), append(b, '\n'), 0o644); err != nil {
			return fmt.Errorf("infer -device: %w", err)
		}
	}
	if _, err := fmt.Fprintf(stdout, "mk infer -device: %d prompt tokens, %d runs of %d tokens: TTFT %.3f ms, TPOT %.3f ms (medians), %s\n",
		len(prompt), len(p.Warm), len(p.Warm[0].Tokens),
		float64(p.TTFT())/1e6, float64(p.TPOT())/1e6, parity.Qualification); err != nil {
		return err
	}
	if ref != nil && !parity.Passed {
		return fmt.Errorf("infer -device: parity against %s failed: %s", f.parityRef, parity.FailureReason)
	}
	return nil
}

// deviceParity is the outcome of mk infer -device -parity-ref, written to
// parity.json beside llmbench.json.
type deviceParity struct {
	// Qualification is QualNativeVerified only when a reference was given
	// and every measured run passed Gate 1's margin rule against it;
	// otherwise it is QualSyntheticKernel.
	Qualification string `json:"qualification"`
	Reference     string `json:"reference_revision,omitempty"`
	Runs          int    `json:"runs_checked"`
	Tokens        int    `json:"tokens_per_run"`
	Passed        bool   `json:"passed"`
	DivergenceAt  []int  `json:"divergence_at,omitempty"` // per run; -1 for none
	FailureReason string `json:"failure_reason,omitempty"`
}

// loadDeviceParityReference reads f.parityRef, refuses it unless it was
// made from the checkpoint f.model and covers the request, and returns
// it with the prompt to decode: the reference's.
func loadDeviceParityReference(f deviceInferFlags, prompt []int32, promptSet bool) (*ParityReferenceFile, []int32, error) {
	ref, err := LoadParityReferenceFile(f.parityRef)
	if err != nil {
		return nil, nil, err
	}
	if err := checkReferenceDigests(f.model, ref); err != nil {
		return nil, nil, err
	}
	if len(ref.Prompts) != 1 {
		return nil, nil, fmt.Errorf("parity reference has %d prompts, want 1", len(ref.Prompts))
	}
	rp := ref.Prompts[0].IDs
	switch {
	case prompt != nil && !slices.Equal(prompt, rp):
		return nil, nil, errors.New("-prompt-ids differ from the parity reference's prompt")
	case promptSet:
		return nil, nil, errors.New("-prompt cannot be used with -parity-ref; the reference's prompt is decoded")
	case !f.ignoreEOS:
		return nil, nil, errors.New("-parity-ref needs -ignore-eos, as the reference generated past EOS")
	case f.maxTokens > ref.NewTokens:
		return nil, nil, fmt.Errorf("-max-tokens %d exceeds the reference's %d tokens", f.maxTokens, ref.NewTokens)
	}
	return ref, slices.Clone(rp), nil
}

// checkDeviceParity applies Gate 1's margin rule to every measured run
// of p against ref's single prompt, for n tokens.
func checkDeviceParity(ref *ParityReferenceFile, p *llmbench.Process, n int) deviceParity {
	d := deviceParity{Qualification: QualSyntheticKernel}
	if ref == nil {
		return d
	}
	d.Reference, d.Runs, d.Tokens, d.Passed = ref.Model, len(p.Warm), n, true
	for i, r := range p.Warm {
		got := make([]int32, len(r.Tokens))
		for j, t := range r.Tokens {
			got[j] = int32(t)
		}
		div, reason := checkGreedyParity(ref.Prompts[0], got, n, DefaultTop2LogitTieMargin)
		d.DivergenceAt = append(d.DivergenceAt, div)
		if reason != "" && d.Passed {
			d.Passed, d.FailureReason = false, fmt.Sprintf("run %d %s", i, reason)
		}
	}
	if d.Passed {
		d.Qualification = QualNativeVerified
	}
	return d
}

// writeDeviceLogits runs one more, untimed request that captures every
// generated token's logits row and writes the rows to path in llmbench's
// raw float32 format, for llmbench gate. Its tokens must equal those of
// the measured runs in p.
func writeDeviceLogits(ctx context.Context, step stepRunner, topo *Topology, prompt []int32, maxTokens int, ignoreEOS bool, p *llmbench.Process, path string) error {
	var rows [][]float32
	r, err := deviceDecode(ctx, step, topo, prompt, maxTokens, ignoreEOS, &rows)
	if err != nil {
		return err
	}
	if !slices.Equal(r.Tokens, p.Warm[0].Tokens) {
		return errors.New("infer -device: the logits request generated different tokens from the measured runs")
	}
	w, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("infer -device: %w", err)
	}
	if err := llmbench.WriteLogits(w, rows); err != nil {
		w.Close()
		return fmt.Errorf("infer -device: write logits: %w", err)
	}
	return w.Close()
}
