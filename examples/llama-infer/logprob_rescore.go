package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"sync"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

var (
	logprobRescoreIn      = flag.String("logprob-rescore", "", "teacher-force the token sequences of the logprob records in this JSONL file through the float64 reference forward pass (-path checkpoint), write reference records to -logprob-out, then exit")
	logprobRescoreOut     = flag.String("logprob-out", "", "with -logprob-rescore, the JSONL file to write reference records to")
	logprobRescoreWorkers = flag.Int("logprob-rescore-workers", 1, "with -logprob-rescore, the number of records to score at once")
)

// runLogprobRescore is the -logprob-rescore mode.
func runLogprobRescore(modelPath string) error {
	if modelPath == "" {
		return errors.New("-logprob-rescore needs -path")
	}
	if *logprobRescoreOut == "" {
		return errors.New("-logprob-rescore needs -logprob-out")
	}
	in, err := os.Open(*logprobRescoreIn)
	if err != nil {
		return err
	}
	recs, err := logprob.ReadRecords(in)
	in.Close()
	if err != nil {
		return fmt.Errorf("%s: %w", *logprobRescoreIn, err)
	}
	if len(recs) == 0 {
		return fmt.Errorf("%s: no records", *logprobRescoreIn)
	}
	w, cfg, err := LoadModel(modelPath)
	if err != nil {
		return err
	}
	digest, err := checkpointDigest(modelPath)
	if err != nil {
		return err
	}
	out, err := os.Create(*logprobRescoreOut)
	if err != nil {
		return err
	}
	// Records are independent; score up to -logprob-rescore-workers at
	// once and write them in input order.
	refs := make([]*logprob.Record, len(recs))
	errs := make([]error, len(recs))
	sem := make(chan struct{}, max(1, *logprobRescoreWorkers))
	var wg sync.WaitGroup
	for i, rec := range recs {
		wg.Go(func() {
			sem <- struct{}{}
			defer func() { <-sem }()
			refs[i], errs[i] = rescoreRef64(w, cfg, rec)
		})
	}
	wg.Wait()
	for i, ref := range refs {
		if errs[i] != nil {
			out.Close()
			return fmt.Errorf("record %d: %w", i, errs[i])
		}
		ref.Model = logprob.Model{ID: modelPath, Weights: digest}
		if err := logprob.WriteRecord(out, ref); err != nil {
			out.Close()
			return err
		}
	}
	return out.Close()
}

// rescoreRef64 teacher-forces rec's tokens through the float64 reference
// and returns the reference record of every position from 1 on, in rec's
// mode and sampling settings. It never generates: the scored tokens are
// rec's. The logits are rounded to float32 and scored by the same
// [logprob.Scorer] as every other path.
func rescoreRef64(w *ModelWeights, cfg *ModelConfig, rec *logprob.Record) (*logprob.Record, error) {
	toks := rec.Sequence.TokenIDs
	if len(toks) < 2 {
		return nil, fmt.Errorf("sequence of %d tokens has nothing to score", len(toks))
	}
	ref, err := newRef64(w, cfg)
	if err != nil {
		return nil, err
	}
	rows := make([][]float32, len(toks)-1)
	for p, t := range toks[:len(toks)-1] {
		logits, err := ref.step(t, p)
		if err != nil {
			return nil, err
		}
		row := make([]float32, len(logits))
		for i, v := range logits {
			row[i] = float32(v)
		}
		rows[p] = row
	}
	// A completion's record claims the generated tokens, from the prompt
	// boundary on; score exactly those, so a dropped value shows as
	// missing and the prompt does not. A record that scores any prompt
	// position, or none, gets the whole sequence.
	from := 1
	if pl := rec.Sequence.PromptLen; len(rec.Pos) > 0 && pl > 0 && rec.Pos[0].Pos >= pl {
		from = pl
	}
	sc := logprob.Scorer{Vocab: cfg.VocabSize, Mode: rec.Mode, Sampling: rec.Sampling}
	pos, err := sc.TeacherForce(rows, toks, from)
	if err != nil {
		return nil, err
	}
	return &logprob.Record{
		Schema:   logprob.Schema,
		Engine:   logprob.Engine{Name: "llama-infer", Path: "cpu-ref64"},
		Sequence: rec.Sequence,
		Sampling: rec.Sampling,
		Mode:     rec.Mode,
		DType:    logprob.DType{Logits: "float32(float64)", LogSumExp: "float64"},
		Pos:      pos,
	}, nil
}

// checkpointDigest returns the digest of the logical tensors of the
// checkpoint in dir: each tensor's name, dtype, shape and stored bytes,
// whatever shard holds it.
func checkpointDigest(dir string) (*logprob.WeightsDigest, error) {
	sw, err := safetensors.OpenSharded(dir)
	if err != nil {
		return nil, fmt.Errorf("open safetensors: %w", err)
	}
	defer sw.Close()
	var ts []logprob.TensorDigest
	for name := range sw.Shard {
		t, err := sw.Tensor(name)
		if err != nil {
			return nil, fmt.Errorf("tensor %s: %w", name, err)
		}
		ts = append(ts, logprob.DigestTensor(name, string(t.Dtype), t.Shape, t.Data))
	}
	return logprob.DigestTensors(ts)
}
