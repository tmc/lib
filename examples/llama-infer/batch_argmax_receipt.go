package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

type batchArgmaxReceiptOptions struct {
	base, candidate, pins, out string
	vocab, warmup, rounds      int
	seed                       uint64
	threshold                  float64
}

var measureBatchArgmaxReceiptCUDA func(context.Context, batchArgmaxReceiptOptions) (*receipt.Receipt, batchArgmaxReceiptTrials, error)

func runBatchArgmaxReceipt(ctx context.Context, args []string, out, stderr io.Writer) error {
	fs := flag.NewFlagSet("batch-argmax-receipt", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var o batchArgmaxReceiptOptions
	fs.StringVar(&o.base, "base", "", "audited production baseline CUBIN")
	fs.StringVar(&o.candidate, "candidate", "", "audited replacement CUBIN")
	fs.StringVar(&o.pins, "artifact-sha256s", "", "audited baseline and candidate digests in that order")
	fs.StringVar(&o.out, "out-dir", "", "new private directory for the kernel receipt and raw trials")
	fs.IntVar(&o.vocab, "vocab", 0, "actual serving vocabulary")
	fs.IntVar(&o.warmup, "warmup", 20, "untimed launches per arm")
	fs.IntVar(&o.rounds, "rounds", 200, "paired CUDA-event rounds")
	fs.Uint64Var(&o.seed, "seed", 1, "PCG trial and bootstrap seed")
	fs.Float64Var(&o.threshold, "min-speedup", 1.02, "required lower bound on paired speedup")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 || o.base == "" || o.candidate == "" || o.pins == "" || o.out == "" ||
		o.vocab < 2 || o.vocab > 4<<20 || o.warmup < 0 || o.warmup > 10_000 || o.rounds < 10 || o.rounds > 10_000 ||
		o.threshold <= 1 || math.IsNaN(o.threshold) || math.IsInf(o.threshold, 0) {
		return errors.New("BatchArgmax receipt requires audited arms, a new output directory, actual vocabulary, 10–10000 rounds and speedup threshold above one")
	}
	if _, err := os.Lstat(o.out); !errors.Is(err, os.ErrNotExist) {
		return errors.New("BatchArgmax receipt requires an unused output directory")
	}
	if measureBatchArgmaxReceiptCUDA == nil {
		return errors.New("BatchArgmax kernel receipt requires Linux CUDA; no host timing fallback")
	}
	r, trials, err := measureBatchArgmaxReceiptCUDA(ctx, o)
	if err != nil {
		return err
	}
	data, err := r.MarshalIndent()
	if err != nil {
		return err
	}
	trials.ReceiptSHA256 = receipt.DigestBytes(data)
	raw, err := json.MarshalIndent(trials, "", "  ")
	if err != nil {
		return err
	}
	if err := os.Mkdir(o.out, 0700); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(o.out, "trials.json"), append(raw, '\n'), 0600); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(o.out, "kernelreceipt.json"), data, 0600); err != nil {
		return err
	}
	if _, err := out.Write(data); err != nil {
		return err
	}
	if r.Verdict != receipt.Pass {
		return errors.New("BatchArgmax kernel receipt did not pass")
	}
	return nil
}

type batchArgmaxReceiptTrials struct {
	Schema        string            `json:"schema"`
	Device        string            `json:"gpu_uuid"`
	Baseline      string            `json:"baseline_cubin_sha256"`
	Candidate     string            `json:"candidate_cubin_sha256"`
	ReceiptSHA256 string            `json:"kernel_receipt_sha256"`
	Expected      [2]int32          `json:"expected_tokens"`
	Tokens        [2][2]int32       `json:"observed_tokens"`
	Rounds        []batchArgmaxPair `json:"rounds,omitempty"`
}

type batchArgmaxPair struct {
	Fixture        int      `json:"input_fixture"`
	CandidateFirst bool     `json:"candidate_first"`
	ElapsedNS      [2]int64 `json:"baseline_candidate_elapsed_ns"`
}

func measureBatchArgmaxPairs(o batchArgmaxReceiptOptions, prepare func(int) error, reset func() error, measure func(int) (int32, time.Duration, error)) ([]batchArgmaxPair, *receipt.Timing, error) {
	want := batchArgmaxCampaignExpected(o.vocab)
	var post receipt.PostParity
	rng := receipt.NewPCG(o.seed)
	pairs := make([]batchArgmaxPair, o.rounds)
	base, candidate := make([]float64, o.rounds), make([]float64, o.rounds)
	for i := range pairs {
		p := &pairs[i]
		p.Fixture = i % 2
		if err := prepare(p.Fixture); err != nil {
			return nil, nil, fmt.Errorf("prepare timing round %d: %w", i+1, err)
		}
		first := rng.IntN(2)
		p.CandidateFirst = first == 1
		for _, arm := range [2]int{first, 1 - first} {
			if err := reset(); err != nil {
				return nil, nil, fmt.Errorf("reset L2 persistence before timing round %d arm %d: %w", i+1, arm, err)
			}
			token, d, err := measure(arm)
			if err != nil {
				return nil, nil, fmt.Errorf("timing round %d arm %d: %w", i+1, arm, err)
			}
			if token != want[p.Fixture] {
				return nil, nil, fmt.Errorf("timing round %d arm %d: BatchArgmax token %d, want %d", i+1, arm, token, want[p.Fixture])
			}
			if arm == 1 {
				post.Checked++
				post.Passed++
			}
			if d <= 0 {
				return nil, nil, fmt.Errorf("timing round %d arm %d has a nonpositive CUDA event duration", i+1, arm)
			}
			p.ElapsedNS[arm] = d.Nanoseconds()
		}
		base[i], candidate[i] = float64(p.ElapsedNS[0])/1000, float64(p.ElapsedNS[1])/1000
	}
	b, c, speedup, ci, verdict, err := receipt.SummarizePairedTiming(base, candidate,
		receipt.DefaultBootstrapResamples, o.threshold, rng)
	if err != nil {
		return nil, nil, err
	}
	if verdict == receipt.Pass && (c >= b || speedup <= 1) {
		// Admission requires both aggregate duration and paired improvement;
		// do not write a contradictory PASS receipt.
		return nil, nil, errors.New("paired speedup disagrees with the per-arm medians")
	}
	timing := &receipt.Timing{
		N: int64(o.vocab), Warmup: o.warmup, Rounds: o.rounds, Seed: o.seed,
		OrderRandomization: receipt.OrderInterleavedPCG64, BootstrapResamples: receipt.DefaultBootstrapResamples,
		BaselineMedianUs: b, CandidateMedianUs: c, MedianSpeedup: speedup, CI95: ci,
		Threshold: o.threshold, Verdict: verdict, PersistenceReset: true, PostParity: &post,
	}
	return pairs, timing, nil
}

var errBatchArgmaxReceiptOwnersRetained = errors.New("BatchArgmax CUDA owners retained until process exit")

// A failed stream close leaves quiescence unknown. Do not destroy objects
// that might still be used by the stream.
type batchArgmaxReceiptOwners struct {
	streamClose func() error
	release     []func() error
}

func (o *batchArgmaxReceiptOwners) close() error {
	if o.streamClose != nil {
		if err := o.streamClose(); err != nil {
			return errors.Join(errBatchArgmaxReceiptOwnersRetained, err)
		}
	}
	var err error
	for i := len(o.release) - 1; i >= 0; i-- {
		err = errors.Join(err, o.release[i]())
	}
	return err
}
