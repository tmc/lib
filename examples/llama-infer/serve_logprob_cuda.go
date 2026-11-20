//go:build !darwin && !tpu

package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

var (
	serveLogprobMode = flag.String("serve-logprobs", "", "record the log-probability of every token the serving step draws, in mode raw (softmax at T=1) or processed (the distribution the sampler drew from); the plain bf16 and f16 serving step only")
	serveLogprobLog  = flag.String("serve-logprob-log", "", "with -serve-logprobs, write one JSON line per output row of each step to this file")
)

// mutantLogprobRow, set only by tests, scores output row i of a step from
// the logits row of output i+1: the misalignment of a token and the
// logits that predicted it.
var mutantLogprobRow bool

// A serveLogprobs records, after each step, the log-probability of the
// token of every output row. It reads the step's own logits buffer after
// the step has synchronized, before the next step can overwrite it, and
// scores the token the device drew; nothing is recomputed. For a sampled
// row it checks that the support the sampler reports (SampleRows' stats)
// is the support the score was taken over.
type serveLogprobs struct {
	mode  logprob.Mode
	vocab int
	stats cuda.Slice[uint32]
	// logits and words stage a step's output rows on the host.
	logits []float32
	words  []uint32
	// last holds the rows of the last step.
	last []serveRowLogprob
}

// A serveRowLogprob is the log-probability of one output row's token.
type serveRowLogprob struct {
	StepID uint64 `json:"step_id"`
	Row    int    `json:"row"`
	Slot   int    `json:"slot"`
	// Pos is the position of the drawn token: one past the row's.
	Pos      int              `json:"pos"`
	Prompt   bool             `json:"prompt,omitempty"`
	Mode     logprob.Mode     `json:"mode"`
	Sampling logprob.Sampling `json:"sampling"`
	Position logprob.Position `json:"position"`
	// DeviceKept is the support size SampleRows reported, -1 for a
	// greedy row.
	DeviceKept int `json:"device_kept"`
}

// newServeLogprobs returns the recorder of s, or nil when -serve-logprobs
// is off. The caller holds the device context.
func newServeLogprobs(s *serveStep) (*serveLogprobs, error) {
	mode := logprob.Mode(*serveLogprobMode)
	switch mode {
	case "":
		return nil, nil
	case "raw", "processed":
	default:
		return nil, fmt.Errorf("-serve-logprobs %q: want raw or processed", mode)
	}
	switch {
	case s.fp8:
		return nil, errors.New("-serve-logprobs: fp8 serving keeps unscaled logits; not supported")
	case s.tp != nil:
		return nil, errors.New("-serve-logprobs: tensor-parallel serving is not supported")
	case s.mega != nil:
		return nil, errors.New("-serve-logprobs: megakernel serving is not supported")
	}
	lp := &serveLogprobs{mode: mode, vocab: s.cfg.VocabSize}
	lp.stats = cuda.AllocIn[uint32](s.arena, "serve-logprob-stats", serveOutputRows*cudasample.SampleStatWords)
	if err := s.arena.Err(); err != nil {
		return nil, fmt.Errorf("-serve-logprobs: %w", err)
	}
	if err := openServeLogprobLog(); err != nil {
		return nil, fmt.Errorf("-serve-logprobs: %w", err)
	}
	return lp, nil
}

// The -serve-logprob-log file is shared by every serving step of the
// process (a green split has two).
var serveLogprobOut struct {
	once sync.Once
	err  error
	mu   sync.Mutex
	w    *bufio.Writer
}

func openServeLogprobLog() error {
	o := &serveLogprobOut
	o.once.Do(func() {
		if *serveLogprobLog == "" {
			return
		}
		f, err := os.Create(*serveLogprobLog)
		if err != nil {
			o.err = err
			return
		}
		o.w = bufio.NewWriter(f)
	})
	return o.err
}

// writeServeLogprobs appends rows to the -serve-logprob-log file, if any.
func writeServeLogprobs(rows []serveRowLogprob) error {
	o := &serveLogprobOut
	if o.w == nil {
		return nil
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	for _, r := range rows {
		b, err := json.Marshal(r)
		if err != nil {
			return err
		}
		o.w.Write(append(b, '\n'))
	}
	return o.w.Flush()
}

// statsPtr is the stats argument of SampleRows: lp's buffer, or null.
func (lp *serveLogprobs) statsPtr() driver.DevicePtr {
	if lp == nil {
		return 0
	}
	return lp.stats.Ptr()
}

// afterStep records the output rows of a step that has synchronized:
// rows and outputs are the step's, sample its output rows' sampling
// parameters (nil when every row is greedy) and tokens the tokens it
// drew. The caller holds the device context.
func (lp *serveLogprobs) afterStep(s *serveStep, stepID uint64, rows []serveRow, outputs []int, sample []cudasample.SampleRowParams, tokens []int32) error {
	n := len(outputs)
	lp.last = lp.last[:0]
	if n == 0 {
		return nil
	}
	if cap(lp.logits) < n*lp.vocab {
		lp.logits = make([]float32, serveOutputRows*lp.vocab)
		lp.words = make([]uint32, serveOutputRows*cudasample.SampleStatWords)
	}
	logits, words := lp.logits[:n*lp.vocab], lp.words[:n*cudasample.SampleStatWords]
	if err := s.logits.Slice(0, n*lp.vocab).CopyToHost(logits); err != nil {
		return fmt.Errorf("logprobs: %w", err)
	}
	if sample != nil {
		if err := lp.stats.Slice(0, len(words)).CopyToHost(words); err != nil {
			return fmt.Errorf("logprobs: %w", err)
		}
	}
	for i, o := range outputs {
		var p cudasample.SampleRowParams
		if i < len(sample) {
			p = sample[i]
		}
		samp := logprob.Sampling{Method: "argmax"}
		if p.Temperature > 0 {
			samp = logprob.Sampling{Method: "sample", Temperature: p.Temperature, TopK: int(p.TopK), TopP: p.TopP, MinP: p.MinP, Seed: p.Seed}
		}
		src := i
		if mutantLogprobRow && i+1 < n {
			src = i + 1
		}
		row := rows[o]
		sc := logprob.Scorer{Vocab: lp.vocab, Mode: lp.mode, Sampling: samp}
		pos, err := sc.Score(logits[src*lp.vocab:(src+1)*lp.vocab], row.pos+1, tokens[i])
		if err != nil {
			return fmt.Errorf("logprobs: step %d row %d: %w", stepID, i, err)
		}
		pos.StepID, pos.Row, pos.Phase = stepID, i, "decode"
		if row.prompt {
			pos.Phase = "prefill"
		}
		rec := serveRowLogprob{StepID: stepID, Row: i, Slot: row.slot, Pos: row.pos + 1, Prompt: row.prompt, Mode: lp.mode, Sampling: samp, DeviceKept: -1}
		if p.Temperature > 0 {
			st := cudasample.DecodeSampleStats(words[i*cudasample.SampleStatWords:])
			rec.DeviceKept = st.Kept
			kept := pos.Kept
			if lp.mode != "processed" {
				if kept, err = keptOf(logits[src*lp.vocab:(src+1)*lp.vocab], samp); err != nil {
					return fmt.Errorf("logprobs: step %d row %d: %w", stepID, i, err)
				}
			}
			if !st.Written || st.Kept != kept {
				pos.Flags = append(pos.Flags, "support-mismatch")
			}
		}
		rec.Position = pos
		lp.last = append(lp.last, rec)
	}
	return writeServeLogprobs(lp.last)
}

// keptOf is the size of the support samp draws from in row.
func keptOf(row []float32, samp logprob.Sampling) (int, error) {
	r, err := cudasample.LogProbsCPU(row, cudasample.SequenceSampleParams{Temperature: samp.Temperature, TopK: samp.TopK, TopP: samp.TopP, MinP: samp.MinP})
	if err != nil {
		return 0, err
	}
	return r.Kept, nil
}

// teacherForce scores tokens[from:] on slot, reading tokens[:len-1] into
// the slot's cache at positions start.. in steps of the given kind:
// chunk > 1 reads up to chunk tokens a step with every row an output (a
// prefill), and chunk 1 reads one token a step (a forced decode). batch
// rows, if any, are added to every step after the scored rows, so the
// scored rows share the step with them. tokens[0] sits at position
// start. The positions returned are relative to tokens: position p holds
// tokens[p], scored from the logits after tokens[:p]. It scores the
// recorded tokens, never the ones the step draws.
func (s *serveStep) teacherForce(ctx context.Context, slot, start int, tokens []int32, from, chunk int, batch []serveRow, sc logprob.Scorer) ([]logprob.Position, error) {
	if from < 1 || from > len(tokens) {
		return nil, fmt.Errorf("teacher force from %d of %d tokens", from, len(tokens))
	}
	chunk = max(1, min(chunk, serveOutputRows))
	vocab := s.cfg.VocabSize
	rows := make([][]float32, len(tokens)-1)
	for p := 0; p < len(tokens)-1; p += chunk {
		n := min(chunk, len(tokens)-1-p)
		step := make([]serveRow, 0, n+len(batch))
		outputs := make([]int, n)
		for i := range n {
			step = append(step, serveRow{token: tokens[p+i], slot: slot, pos: start + p + i, prompt: chunk > 1})
			outputs[i] = i
		}
		step = append(step, batch...)
		if _, err := s.run(ctx, step, outputs); err != nil {
			return nil, err
		}
		host := make([]float32, n*vocab)
		if err := s.dev.WithContext(func() error { return s.logits.Slice(0, n*vocab).CopyToHost(host) }); err != nil {
			return nil, err
		}
		for i := range n {
			rows[p+i] = host[i*vocab : (i+1)*vocab]
		}
	}
	return sc.TeacherForce(rows, tokens, from)
}
