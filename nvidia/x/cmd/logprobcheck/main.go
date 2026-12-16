// Logprobcheck compares per-token log-probability records.
//
// Usage:
//
//	logprobcheck rescore [-gate gate.json] ref.jsonl got.jsonl
//	logprobcheck zerodiff a.jsonl b.jsonl
//	logprobcheck firstdiv [-threshold t] ref.jsonl got.jsonl
//	logprobcheck split3 [-prefill-threshold t] [-decode-threshold t] ref.jsonl prefill.jsonl decode.jsonl
//	logprobcheck calibrate -o gate.json aa-ref.jsonl aa-got.jsonl [null-ref.jsonl null-got.jsonl ...]
//	logprobcheck localize [-tol t] ref-trace.json got-trace.json
//	logprobcheck tensor -shape R,C [-dtype f32|bf16|f16|fp8e4m3fn|q8_1] [-logits] [-receipt-out r.json] ref.bin cand.bin
//	logprobcheck router [-experts 384] [-topk 6] [-receipt-out r.json] ref.log cand.log
//	logprobcheck binflip -quant q8_1|fp8e4m3fn -shape R,C [-eps 1e-5] [-cand cand.bin] ref.bin
//
// Records are JSONL files of logprob-evidence/v0 records (package
// github.com/tmc/lib/nvidia/x/nn/logprob); the records of two files are
// paired in order and must be of the same token sequences.
// examples/llama-infer writes them: -logprob-rescore teacher-forces
// recorded sequences through the float64 reference. All records of a
// file are pooled into one comparison, so statistics are over every
// scored position; a pooled position is record<<32 | pos.
//
// Rescore reports the |Δ log p| summary (N, mean, p99, max, count over
// the threshold) and, separately, the zero-difference result. A position
// missing from either record fails. Without -gate the threshold is 0.
//
// Calibrate builds a gate from an A/A pair and null replicates of the
// same N; see logprob.Calibrate.
//
// Each mode prints a JSON report on standard output. The exit status is
// 0 when the comparison passes, 1 when it fails, and 2 on bad input.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

func main() {
	code, err := runCLI(os.Args[1:], os.Stdout)
	if err != nil {
		fmt.Fprintf(os.Stderr, "logprobcheck: %v\n", err)
		if code == 0 {
			code = 2
		}
		os.Exit(code)
	}
	if code != 0 {
		os.Exit(code)
	}
}

var errUsage = errors.New("usage: logprobcheck rescore|zerodiff|firstdiv|split3|calibrate|power|localize|tensor|router|binflip [flags] files...")

func run(args []string, stdout io.Writer) (bool, error) {
	code, err := runCLI(args, stdout)
	if err != nil {
		return false, err
	}
	return code == 0, nil
}

func runCLI(args []string, stdout io.Writer) (int, error) {
	if len(args) == 0 {
		return 2, errUsage
	}
	switch args[0] {
	case "tensor":
		return runTensorCmd(args[1:], stdout)
	case "router":
		return runRouterCmd(args[1:], stdout)
	case "binflip":
		return runBinFlipCmd(args[1:], stdout)
	}
	pass, err := runLogprob(args, stdout)
	if err != nil {
		return 2, err
	}
	if !pass {
		return 1, nil
	}
	return 0, nil
}

func runLogprob(args []string, stdout io.Writer) (bool, error) {
	if len(args) == 0 {
		return false, errUsage
	}
	fs := flag.NewFlagSet(args[0], flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var (
		gatePath  = fs.String("gate", "", "gate JSON from calibrate")
		threshold = fs.Float64("threshold", 0, "|Δ log p| threshold")
		preThr    = fs.Float64("prefill-threshold", 0, "split3: |prefill - ref| threshold")
		decThr    = fs.Float64("decode-threshold", 0, "split3: |decode - prefill| threshold")
		tol       = fs.Float64("tol", 0, "localize: activation tolerance")
		out       = fs.String("o", "", "calibrate, power: gate JSON to write")
		plant     = fs.String("plant", "", "power: the planted error's name, such as weight_row_scale")
	)
	if err := fs.Parse(args[1:]); err != nil {
		return false, err
	}
	files := fs.Args()
	report := func(v any, pass bool) (bool, error) {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return pass, enc.Encode(v)
	}
	switch args[0] {
	case "rescore":
		if len(files) != 2 {
			return false, errUsage
		}
		a, err := alignFiles(files[0], files[1])
		if err != nil {
			return false, err
		}
		gate := logprob.Gate{Threshold: 0, N: len(a.Pairs) + len(a.Missing)}
		if *gatePath != "" {
			if gate, err = readGate(*gatePath); err != nil {
				return false, err
			}
		}
		res, err := gate.Check(a)
		if err != nil {
			return false, err
		}
		z := logprob.ZeroDiff(a)
		return report(struct {
			Tolerance logprob.Result     `json:"tolerance"`
			Exact     logprob.ZeroResult `json:"exact"`
			Counts    logprob.Counts     `json:"counts"`
			Gate      logprob.Gate       `json:"gate"`
			// WeightsUnverified counts record pairs without both digests.
			WeightsUnverified int `json:"weights_unverified"`
			// Reading is what the verdict means: not qualified when a
			// position is flagged, else what a PASS means at the gate's
			// detection power.
			Reading string `json:"reading"`
		}{res, z, logprob.CountsOf(z, res), gate, a.Unverified, res.Reading(gate)}, res.Pass)
	case "zerodiff":
		if len(files) != 2 {
			return false, errUsage
		}
		a, err := alignFiles(files[0], files[1])
		if err != nil {
			return false, err
		}
		z := logprob.ZeroDiff(a)
		return report(z, z.Pass)
	case "firstdiv":
		if len(files) != 2 {
			return false, errUsage
		}
		refs, gots, err := readPair(files[0], files[1])
		if err != nil {
			return false, err
		}
		type entry struct {
			Record   int    `json:"record"`
			Sequence string `json:"sequence,omitempty"`
			Flagged  []int  `json:"flagged,omitempty"`
			logprob.FirstDivResult
		}
		var out []entry
		pass := true
		for i := range refs {
			a, err := logprob.Align(refs[i], gots[i])
			if err != nil {
				return false, fmt.Errorf("record %d: %w", i, err)
			}
			fd := logprob.FirstDiv(a, *threshold)
			pass = pass && fd.Pattern == "none" && len(a.Flagged) == 0
			out = append(out, entry{i, refs[i].Sequence.ID, a.Flagged, fd})
		}
		return report(out, pass)
	case "split3":
		if len(files) != 3 {
			return false, errUsage
		}
		recs := make([][]*logprob.Record, 3)
		for i, f := range files {
			var err error
			if recs[i], err = readFile(f); err != nil {
				return false, err
			}
		}
		if len(recs[1]) != len(recs[0]) || len(recs[2]) != len(recs[0]) {
			return false, fmt.Errorf("split3: %d, %d and %d records", len(recs[0]), len(recs[1]), len(recs[2]))
		}
		var results []*logprob.Split3Result
		pass := true
		for i := range recs[0] {
			r, err := logprob.Split3(recs[0][i], recs[1][i], recs[2][i], *preThr, *decThr)
			if err != nil {
				return false, fmt.Errorf("record %d: %w", i, err)
			}
			pass = pass && len(r.Missing) == 0 && len(r.Flagged) == 0 && r.Classes["agree"] == len(r.Rows)
			results = append(results, r)
		}
		return report(results, pass)
	case "calibrate":
		if *out == "" || len(files) < 2 || len(files)%2 != 0 {
			return false, errUsage
		}
		var pairs []*logprob.Aligned
		for i := 0; i < len(files); i += 2 {
			a, err := alignFiles(files[i], files[i+1])
			if err != nil {
				return false, err
			}
			pairs = append(pairs, a)
		}
		g, err := logprob.Calibrate(pairs[0], pairs[1:]...)
		if err != nil {
			return false, err
		}
		b, err := json.MarshalIndent(g, "", "  ")
		if err != nil {
			return false, err
		}
		if err := os.WriteFile(*out, append(b, '\n'), 0o644); err != nil {
			return false, err
		}
		return report(g, true)
	case "power":
		// power -gate gate.json -plant weight_row_scale -o gate.json e1 ref1 got1 e2 ref2 got2 ...
		if *gatePath == "" || *out == "" || *plant == "" || len(files) == 0 || len(files)%3 != 0 {
			return false, errUsage
		}
		gate, err := readGate(*gatePath)
		if err != nil {
			return false, err
		}
		var sizes []float64
		var planted []*logprob.Aligned
		for i := 0; i < len(files); i += 3 {
			e, err := strconv.ParseFloat(files[i], 64)
			if err != nil {
				return false, fmt.Errorf("planted size %q: %w", files[i], err)
			}
			a, err := alignFiles(files[i+1], files[i+2])
			if err != nil {
				return false, err
			}
			sizes, planted = append(sizes, e), append(planted, a)
		}
		if gate.Detection, err = gate.Measure(*plant, sizes, planted); err != nil {
			return false, err
		}
		b, err := json.MarshalIndent(gate, "", "  ")
		if err != nil {
			return false, err
		}
		if err := os.WriteFile(*out, append(b, '\n'), 0o644); err != nil {
			return false, err
		}
		return report(struct {
			Detection *logprob.Detection `json:"detection"`
			Reading   string             `json:"reading"`
		}{gate.Detection, gate.Reading()}, true)
	case "localize":
		if len(files) != 2 {
			return false, errUsage
		}
		var tr [2][]logprob.Trace
		for i, f := range files {
			b, err := os.ReadFile(f)
			if err != nil {
				return false, err
			}
			if err := json.Unmarshal(b, &tr[i]); err != nil {
				return false, fmt.Errorf("%s: %w", f, err)
			}
		}
		if len(tr[0]) != len(tr[1]) {
			return false, fmt.Errorf("localize: %d and %d positions", len(tr[0]), len(tr[1]))
		}
		// The earliest position with a divergence, and its blame.
		for i := range tr[0] {
			b, err := logprob.Localize(tr[0][i], tr[1][i], *tol)
			if err != nil {
				return false, fmt.Errorf("position %d: %w", tr[0][i].Pos, err)
			}
			if b.Verdict != "none" {
				return report(b, false)
			}
		}
		return report(logprob.Blame{Pos: -1, Verdict: "none"}, true)
	}
	return false, errUsage
}

func readFile(name string) ([]*logprob.Record, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	recs, err := logprob.ReadRecords(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	if len(recs) == 0 {
		return nil, fmt.Errorf("%s: no records", name)
	}
	return recs, nil
}

// alignFiles pairs the records of two files in order and pools them into
// one comparison. Positions of record i are offset by i<<32 so they stay
// distinct and ordered.
func alignFiles(refName, gotName string) (*logprob.Aligned, error) {
	refs, gots, err := readPair(refName, gotName)
	if err != nil {
		return nil, err
	}
	all := new(logprob.Aligned)
	for i := range refs {
		a, err := logprob.Align(refs[i], gots[i])
		if err != nil {
			return nil, fmt.Errorf("record %d: %w", i, err)
		}
		off := i << 32
		for _, p := range a.Pairs {
			p.Pos += off
			all.Pairs = append(all.Pairs, p)
		}
		for _, m := range a.Missing {
			all.Missing = append(all.Missing, m+off)
		}
		for _, f := range a.Flagged {
			all.Flagged = append(all.Flagged, f+off)
		}
		all.Unverified += a.Unverified
		all.Inputs = append(all.Inputs, a.Inputs...)
	}
	return all, nil
}

func readPair(refName, gotName string) (refs, gots []*logprob.Record, err error) {
	if refs, err = readFile(refName); err != nil {
		return nil, nil, err
	}
	if gots, err = readFile(gotName); err != nil {
		return nil, nil, err
	}
	if len(refs) != len(gots) {
		return nil, nil, fmt.Errorf("%s has %d records, %s has %d", refName, len(refs), gotName, len(gots))
	}
	// Pair by sequence.id, in ref's order: two record sets need not list
	// their sequences in the same order.
	byID := make(map[string]*logprob.Record, len(gots))
	for _, g := range gots {
		if byID[g.Sequence.ID] != nil {
			return nil, nil, fmt.Errorf("%s: sequence %q appears twice", gotName, g.Sequence.ID)
		}
		byID[g.Sequence.ID] = g
	}
	paired := make([]*logprob.Record, len(refs))
	seen := make(map[string]bool, len(refs))
	for i, r := range refs {
		if seen[r.Sequence.ID] {
			return nil, nil, fmt.Errorf("%s: sequence %q appears twice", refName, r.Sequence.ID)
		}
		seen[r.Sequence.ID] = true
		if paired[i] = byID[r.Sequence.ID]; paired[i] == nil {
			return nil, nil, fmt.Errorf("sequence %q is in %s, not %s", r.Sequence.ID, refName, gotName)
		}
	}
	return refs, paired, nil
}

func readGate(name string) (logprob.Gate, error) {
	var g logprob.Gate
	b, err := os.ReadFile(name)
	if err != nil {
		return g, err
	}
	if err := json.Unmarshal(b, &g); err != nil {
		return g, fmt.Errorf("%s: %w", name, err)
	}
	return g, nil
}
