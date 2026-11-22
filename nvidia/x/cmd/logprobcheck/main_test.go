package main

import (
	"bytes"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

func record(tokens []int32, lps []float64) *logprob.Record {
	r := &logprob.Record{Schema: logprob.Schema, Mode: "raw", Sequence: logprob.Sequence{ID: "s", TokenIDs: tokens, PromptLen: 2}}
	for i, lp := range lps {
		p := logprob.Position{Pos: i + 1, Token: tokens[i+1]}
		p.SetLogProb(lp)
		r.Pos = append(r.Pos, p)
	}
	return r
}

func write(t *testing.T, name string, recs ...*logprob.Record) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	var buf bytes.Buffer
	for _, r := range recs {
		if err := logprob.WriteRecord(&buf, r); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestRun(t *testing.T) {
	toks := []int32{1, 2, 3, 4, 5, 6}
	base := []float64{-1, -2, -0.5, -3, -0.25}
	shift := slices.Clone(base)
	for i := range shift {
		shift[i] += 1e-3
	}
	jump := slices.Clone(base)
	jump[3] -= 0.5
	jump[4] -= 0.5
	ref := write(t, "ref.jsonl", record(toks, base))
	same := write(t, "same.jsonl", record(toks, base))
	shifted := write(t, "shift.jsonl", record(toks, shift))
	jumped := write(t, "jump.jsonl", record(toks, jump))
	dropped := record(toks, base)
	dropped.Pos = slices.Delete(dropped.Pos, 2, 3)
	drop := write(t, "drop.jsonl", dropped)
	empty := record(toks, base)
	empty.Pos = nil
	emptyFile := write(t, "empty.jsonl", empty)
	// Power is measured on a held-out input, a different prompt: the
	// gate was calibrated on toks's.
	held := []int32{9, 8, 3, 4, 5, 6}
	heldRef := write(t, "held-ref.jsonl", record(held, base))
	heldJumped := write(t, "held-jump.jsonl", record(held, jump))
	heldShifted := write(t, "held-shift.jsonl", record(held, shift))
	other := write(t, "other.jsonl", record([]int32{1, 2, 9, 4, 5, 6}, base))
	gate := filepath.Join(t.TempDir(), "gate.json")

	tests := []struct {
		name    string
		args    []string
		pass    bool
		wantErr bool
		check   func(t *testing.T, out []byte)
	}{
		{name: "zerodiff-same", args: []string{"zerodiff", ref, same}, pass: true},
		{name: "zerodiff-shift", args: []string{"zerodiff", ref, shifted}},
		{name: "rescore-drop", args: []string{"rescore", ref, drop}},
		{name: "rescore-empty", args: []string{"rescore", ref, emptyFile}},
		{name: "rescore-regenerated", args: []string{"rescore", ref, other}, wantErr: true},
		{name: "calibrate", args: []string{"calibrate", "-o", gate, ref, shifted}, pass: true},
		{name: "rescore-gated-shift", args: []string{"rescore", "-gate", gate, ref, shifted}, pass: true,
			check: func(t *testing.T, out []byte) {
				var v struct {
					Exact  logprob.ZeroResult
					Counts logprob.Counts
				}
				if err := json.Unmarshal(out, &v); err != nil {
					t.Fatal(err)
				}
				if v.Counts != (logprob.Counts{Exact: 0, PassTolerance: 5, Fail: 0}) {
					t.Errorf("counts %+v, want 0 exact, 5 within tolerance, 0 failing", v.Counts)
				}
				if v.Exact.Pass {
					t.Error("zero-difference passes a shifted record; it must be reported apart from the tolerance")
				}
			}},
		{name: "rescore-gated-jump", args: []string{"rescore", "-gate", gate, ref, jumped},
			check: func(t *testing.T, out []byte) { wantReading(t, out, "detection power not measured") }},
		{name: "power-on-calibration-input", args: []string{"power", "-gate", gate, "-plant", "weight_row_scale", "-o", gate, "1", ref, jumped}, wantErr: true},
		{name: "power", args: []string{"power", "-gate", gate, "-plant", "weight_row_scale", "-o", gate, "1", heldRef, heldJumped, "0.001", heldRef, heldShifted}, pass: true,
			check: func(t *testing.T, out []byte) {
				var v struct{ Detection logprob.Detection }
				if err := json.Unmarshal(out, &v); err != nil {
					t.Fatal(err)
				}
				d := v.Detection
				if d.Floor == nil || *d.Floor != 1 || d.N != 5 || !slices.Equal(d.Missed, []float64{0.001}) {
					t.Errorf("detection %+v, want floor 1 at N=5, 0.001 missed", d)
				}
			}},
		{name: "rescore-powered", args: []string{"rescore", "-gate", gate, ref, shifted}, pass: true,
			check: func(t *testing.T, out []byte) {
				wantReading(t, out, "rules out weight_row_scale errors of e >= 1 at N=5")
			}},
		{name: "firstdiv-shift", args: []string{"firstdiv", ref, shifted},
			check: func(t *testing.T, out []byte) { wantPattern(t, out, "from-start", 1) }},
		{name: "firstdiv-jump", args: []string{"firstdiv", "-threshold", "1e-2", ref, jumped},
			check: func(t *testing.T, out []byte) { wantPattern(t, out, "jump", 4) }},
		{name: "split3", args: []string{"split3", "-prefill-threshold", "1e-2", "-decode-threshold", "1e-2", ref, shifted, jumped}},
		{name: "usage", args: []string{"bogus"}, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var out bytes.Buffer
			pass, err := run(tt.args, &out)
			if (err != nil) != tt.wantErr {
				t.Fatalf("err = %v, want error %v", err, tt.wantErr)
			}
			if err == nil && pass != tt.pass {
				t.Errorf("pass = %v, want %v\n%s", pass, tt.pass, out.Bytes())
			}
			if tt.check != nil {
				tt.check(t, out.Bytes())
			}
		})
	}
}

func wantPattern(t *testing.T, out []byte, pattern string, pos int) {
	t.Helper()
	var v []logprob.FirstDivResult
	if err := json.Unmarshal(out, &v); err != nil {
		t.Fatal(err)
	}
	if len(v) != 1 || v[0].Pattern != pattern || v[0].Pos != pos {
		t.Errorf("firstdiv = %+v, want %s at %d", v, pattern, pos)
	}
	if math.IsNaN(v[0].Delta) {
		t.Error("NaN delta")
	}
}

func wantReading(t *testing.T, out []byte, want string) {
	t.Helper()
	var v struct{ Reading string }
	if err := json.Unmarshal(out, &v); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(v.Reading, want) {
		t.Errorf("reading %q, want %q", v.Reading, want)
	}
}

func TestPairByID(t *testing.T) {
	toks := []int32{1, 2, 3}
	a, b := record(toks, []float64{-1, -2}), record(toks, []float64{-1, -2.5})
	a.Sequence.ID, b.Sequence.ID = "a", "b"
	a2, b2 := *a, *b
	b2.Pos = append([]logprob.Position(nil), a.Pos...)
	ref := write(t, "ref.jsonl", a, b)
	// The same sequences in the other order: a matches, b differs.
	got := write(t, "got.jsonl", &b2, &a2)
	var out bytes.Buffer
	pass, err := run([]string{"zerodiff", ref, got}, &out)
	if err != nil || pass {
		t.Fatalf("zerodiff pass=%v err=%v, want a failure on sequence b", pass, err)
	}
	var z logprob.ZeroResult
	if err := json.Unmarshal(out.Bytes(), &z); err != nil {
		t.Fatal(err)
	}
	if z.Unequal != 1 || z.N != 4 {
		t.Errorf("zerodiff %+v, want 1 of 4 unequal", z)
	}
	dup := write(t, "dup.jsonl", a, a)
	if _, err := run([]string{"zerodiff", ref, dup}, &out); err == nil {
		t.Error("duplicate sequence id accepted")
	}
}

// TestPromptBoundary is the regression for a pair whose records declare
// different prompt boundaries: testdata/prompt-other.jsonl differs from
// prompt-ref.jsonl only in sequence.prompt_len. One input digest cannot
// describe the pair, so no mode may admit it.
func TestPromptBoundary(t *testing.T) {
	ref, other := filepath.Join("testdata", "prompt-ref.jsonl"), filepath.Join("testdata", "prompt-other.jsonl")
	gate := filepath.Join(t.TempDir(), "gate.json")
	for _, args := range [][]string{
		{"rescore", ref, other},
		{"zerodiff", ref, other},
		{"firstdiv", ref, other},
		{"split3", ref, ref, other},
		{"calibrate", "-o", gate, ref, other},
	} {
		var out bytes.Buffer
		pass, err := run(args, &out)
		if err == nil || pass || !strings.Contains(err.Error(), "prompt_len 1 vs 2") {
			t.Errorf("%v: pass=%v err=%v, want a prompt_len refusal", args, pass, err)
		}
	}
	var out bytes.Buffer
	if pass, err := run([]string{"rescore", ref, ref}, &out); err != nil || !pass {
		t.Errorf("rescore of prompt-ref.jsonl with itself: pass=%v err=%v", pass, err)
	}
}

// TestSupportMismatch is the regression for a scored position flagged
// support-mismatch: testdata/support-mismatch.jsonl differs from
// prompt-ref.jsonl only in that flag. The row stays in the output, but
// no scored comparison passes with it, in either record, and calibrate
// refuses it as a baseline.
func TestSupportMismatch(t *testing.T) {
	ref, bad := filepath.Join("testdata", "prompt-ref.jsonl"), filepath.Join("testdata", "support-mismatch.jsonl")
	for _, args := range [][]string{
		{"rescore", ref, bad},
		{"rescore", bad, ref},
		{"zerodiff", ref, bad},
		{"firstdiv", ref, bad},
		{"split3", ref, ref, bad},
		{"split3", bad, ref, ref},
	} {
		var out bytes.Buffer
		pass, err := run(args, &out)
		if err != nil || pass {
			t.Errorf("%v: pass=%v err=%v, want a failing verdict", args, pass, err)
			continue
		}
		if !strings.Contains(out.String(), `"flagged": [`) {
			t.Errorf("%v: output does not list the flagged row:\n%s", args, out.String())
		}
	}

	var out bytes.Buffer
	if _, err := run([]string{"rescore", ref, bad}, &out); err != nil {
		t.Fatal(err)
	}
	var res struct {
		Tolerance struct{ Pass bool }
		Exact     struct{ Pass bool }
		Counts    struct{ Exact, Flagged int }
		Reading   string
	}
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if res.Tolerance.Pass || res.Exact.Pass || res.Counts.Exact != 1 || res.Counts.Flagged != 1 || !strings.HasPrefix(res.Reading, "not qualified") {
		t.Errorf("rescore of the flagged row: %+v, want both verdicts failed, the row counted exact and flagged, and a not-qualified reading", res)
	}

	gate := filepath.Join(t.TempDir(), "gate.json")
	for _, args := range [][]string{
		{"calibrate", "-o", gate, ref, bad},
		{"calibrate", "-o", gate, ref, ref, ref, bad},
	} {
		pass, err := run(args, io.Discard)
		if err == nil || pass || !strings.Contains(err.Error(), "support-mismatch") {
			t.Errorf("%v: pass=%v err=%v, want a support-mismatch refusal", args, pass, err)
		}
		if _, err := os.Stat(gate); err == nil {
			t.Errorf("%v wrote a gate", args)
		}
	}
}
