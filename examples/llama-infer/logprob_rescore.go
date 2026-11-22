package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	osuser "os/user"
	"path/filepath"
	"runtime"
	"sync"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

var (
	logprobRescoreIn      = flag.String("logprob-rescore", "", "teacher-force the token sequences of the logprob records in this JSONL file through the float64 reference forward pass (-path checkpoint), write reference records to -logprob-out, then exit")
	logprobRescoreOut     = flag.String("logprob-out", "", "with -logprob-rescore, the JSONL file to write reference records to")
	logprobRescoreWorkers = flag.Int("logprob-rescore-workers", 1, "with -logprob-rescore, the number of records to score at once")
	logprobPlant          = flag.String("logprob-plant", "", "with -logprob-rescore, plant a known error in the reference to measure a gate's detection power: weight_row_scale:LAYER:ROW:E multiplies row ROW of layer LAYER's down projection by 1+E")
)

// logprobRuntime returns the runtime versions a record names.
func logprobRuntime() map[string]string {
	return map[string]string{"go": runtime.Version()}
}

// writeIdentity returns the user and host names the residual check
// looks for, so that no record carries them: the current user and the
// hostname. It reads no environment. Tests replace it to inject an
// identity.
var writeIdentity = func() (user, host string) {
	if u, err := osuser.Current(); err == nil {
		user = u.Username
	}
	host, _ = os.Hostname()
	return user, host
}

// checkLogprobRecord validates rec and runs the residual identity check
// a writer must pass: no free-form string names this user or host.
func checkLogprobRecord(rec *logprob.Record) error {
	if err := rec.Validate(); err != nil {
		return err
	}
	user, host := writeIdentity()
	return rec.CheckIdentity(user, host)
}

// plantRowScale applies a -logprob-plant spec to w and returns its
// description.
func plantRowScale(w *ModelWeights, cfg *ModelConfig, spec string) (string, error) {
	var layer, row int
	var e float64
	if _, err := fmt.Sscanf(spec, "weight_row_scale:%d:%d:%g", &layer, &row, &e); err != nil {
		return "", fmt.Errorf("-logprob-plant %q: want weight_row_scale:LAYER:ROW:E", spec)
	}
	if layer < 0 || layer >= len(w.Layers) || row < 0 || row >= cfg.HiddenSize {
		return "", fmt.Errorf("-logprob-plant %q: layer or row out of range", spec)
	}
	n := cfg.IntermediateSize
	d := w.Layers[layer].WDown[row*n : (row+1)*n]
	if len(d) != n {
		return "", fmt.Errorf("-logprob-plant %q: down projection is not %d x %d", spec, cfg.HiddenSize, n)
	}
	for i := range d {
		d[i] *= float32(1 + e)
	}
	return fmt.Sprintf("weight_row_scale tensor model.layers.%d.mlp.down_proj.weight row %d e %g", layer, row, e), nil
}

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
	planted := ""
	if *logprobPlant != "" {
		if planted, err = plantRowScale(w, cfg, *logprobPlant); err != nil {
			return err
		}
		// The planted weights are not the checkpoint's: claim no digest.
		digest = nil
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
		ref.Model = logprob.Model{ID: filepath.Base(filepath.Clean(modelPath)), Weights: digest}
		ref.Runtime = logprobRuntime()
		if err := checkLogprobRecord(ref); err != nil {
			out.Close()
			return fmt.Errorf("record %d: %w", i, err)
		}
		if planted != "" {
			ref.Engine.Path += "+plant(" + planted + ")"
		}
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
		DType:    logprob.DType{Logits: "f32", LogSumExp: "f64"},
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
