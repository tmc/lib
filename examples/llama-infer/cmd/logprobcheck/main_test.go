package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

func record(tokens []int32, lps []float64) *logprob.Record {
	r := &logprob.Record{Schema: logprob.Schema, Mode: "raw", Sequence: logprob.Sequence{TokenIDs: tokens, PromptLen: 2}}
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
		{name: "power", args: []string{"power", "-gate", gate, "-plant", "row_scale", "-o", gate, "1", ref, jumped, "0.001", ref, shifted}, pass: true,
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
			check: func(t *testing.T, out []byte) { wantReading(t, out, "rules out row_scale errors of e >= 1 at N=5") }},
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
