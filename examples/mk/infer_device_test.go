package main

import (
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// fakeStep returns, for each requested output row, 100 plus that row's
// position, and records every call.
type fakeStep struct {
	rows  int
	calls [][]serveRow
	outs  [][]int
	fail  int // fail on this call number (1-based); 0 never fails
}

func (f *fakeStep) stepMaxRows() int { return f.rows }

func (f *fakeStep) RunStep(_ context.Context, rows []serveRow, outputs []int) ([]int32, error) {
	f.calls = append(f.calls, slices.Clone(rows))
	f.outs = append(f.outs, slices.Clone(outputs))
	if len(f.calls) == f.fail {
		return nil, errors.New("injected device fault")
	}
	var toks []int32
	for _, o := range outputs {
		toks = append(toks, 100+int32(rows[o].pos))
	}
	return toks, nil
}

// RunStepLogits writes, for each output, a row that is one-hot at the
// token RunStep returns for it.
func (f *fakeStep) RunStepLogits(ctx context.Context, rows []serveRow, outputs []int, logits []float32) ([]int32, error) {
	toks, err := f.RunStep(ctx, rows, outputs)
	if err != nil {
		return nil, err
	}
	vocab := len(logits) / len(outputs)
	clear(logits)
	for i, tok := range toks {
		logits[i*vocab+int(tok)] = 1
	}
	return toks, nil
}

func TestDeviceDecodeLogits(t *testing.T) {
	f := &fakeStep{rows: 2}
	topo := denseTopology()
	var rows [][]float32
	run, err := deviceDecode(context.Background(), f, topo, []int32{1, 2, 3}, 4, true, &rows)
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != len(run.Tokens) {
		t.Fatalf("%d logits rows for %d tokens", len(rows), len(run.Tokens))
	}
	for i, row := range rows {
		if len(row) != topo.VocabSize {
			t.Fatalf("row %d has %d values, want %d", i, len(row), topo.VocabSize)
		}
		if am := slices.Index(row, slices.Max(row)); am != run.Tokens[i] {
			t.Fatalf("row %d argmax %d, token %d", i, am, run.Tokens[i])
		}
	}
}

func TestDeviceDecode(t *testing.T) {
	topo := denseTopology()
	topo.EOSTokenIDs = []int32{109}
	prompt := []int32{1, 2, 3, 4, 5, 6, 7}
	tests := []struct {
		name      string
		maxTokens int
		ignoreEOS bool
		want      []int
	}{
		{"max tokens", 2, false, []int{106, 107}},
		{"stops at eos", 10, false, []int{106, 107, 108, 109}},
		{"ignore eos", 5, true, []int{106, 107, 108, 109, 110}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := &fakeStep{rows: 3}
			run, err := deviceDecode(context.Background(), f, topo, prompt, tt.maxTokens, tt.ignoreEOS, nil)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(run.Tokens, tt.want) {
				t.Fatalf("tokens = %v, want %v", run.Tokens, tt.want)
			}
			if err := run.Validate(); err != nil && len(run.Tokens) > 1 {
				t.Fatalf("run: %v", err)
			}
			// Prefill: chunks of 3, 3, 1 rows at positions 0..6, output only on the last.
			for i, want := range [][]int{{0, 1, 2}, {3, 4, 5}, {6}} {
				var pos []int
				for _, r := range f.calls[i] {
					pos = append(pos, r.pos)
				}
				if !slices.Equal(pos, want) {
					t.Fatalf("prefill call %d positions = %v, want %v", i, pos, want)
				}
				if (i == 2) != (len(f.outs[i]) == 1) {
					t.Fatalf("prefill call %d outputs = %v", i, f.outs[i])
				}
			}
			// Decode feeds each token back at the next position, and each
			// token is ingested, the last one included, before it is emitted.
			for i, c := range f.calls[3:] {
				if len(c) != 1 || c[0].pos != len(prompt)+i || int(c[0].token) != run.Tokens[i] {
					t.Fatalf("decode call %d = %+v, want token %d at %d", i, c, run.Tokens[i], len(prompt)+i)
				}
			}
			if len(f.calls) != 3+len(tt.want) {
				t.Fatalf("%d step calls, want %d", len(f.calls), 3+len(tt.want))
			}
			for i := 1; i < len(run.Emissions); i++ {
				if run.Emissions[i] < run.Emissions[i-1] {
					t.Fatalf("emissions not ordered: %v", run.Emissions)
				}
			}
		})
	}
}

func TestDeviceDecodeFailsOnDeviceError(t *testing.T) {
	for _, fail := range []int{1, 3, 5} {
		f := &fakeStep{rows: 4, fail: fail}
		_, err := deviceDecode(context.Background(), f, denseTopology(), []int32{1, 2, 3, 4, 5}, 8, true, nil)
		if err == nil || !strings.Contains(err.Error(), "injected device fault") {
			t.Errorf("fault on call %d: err = %v, want the device error", fail, err)
		}
	}
}

func TestDeviceBench(t *testing.T) {
	f := &fakeStep{rows: 8}
	p, err := deviceBench(context.Background(), f, denseTopology(), []int32{1, 2, 3}, 4, true, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Warm) != 3 {
		t.Fatalf("%d measured runs, want 3 (warmup discarded)", len(p.Warm))
	}
	if len(f.calls) != 5*(1+4) {
		t.Fatalf("%d step calls, want %d for 5 requests", len(f.calls), 5*5)
	}
	if !slices.Equal(p.Prompt, []int{1, 2, 3}) || p.Arm != "mk" {
		t.Fatalf("process = %+v", p)
	}
}

func TestReadPromptIDs(t *testing.T) {
	dir := t.TempDir()
	tests := []struct {
		name, body string
		want       []int32
		ok         bool
	}{
		{"array", `[1, 2, 3]`, []int32{1, 2, 3}, true},
		{"object", `{"prompt_tokens": [4, 5]}`, []int32{4, 5}, true},
		{"empty", `[]`, nil, false},
		{"bad", `{"prompt": "x"}`, nil, false},
		{"not json", `1,2`, nil, false},
	}
	for _, tt := range tests {
		path := filepath.Join(dir, tt.name+".json")
		if err := os.WriteFile(path, []byte(tt.body), 0o644); err != nil {
			t.Fatal(err)
		}
		got, err := readPromptIDs(path)
		if (err == nil) != tt.ok || !slices.Equal(got, tt.want) {
			t.Errorf("%s: got %v, %v; want %v, ok=%v", tt.name, got, err, tt.want, tt.ok)
		}
	}
}

func TestInferDeviceRefusals(t *testing.T) {
	dir := t.TempDir()
	if err := WriteSyntheticCheckpointDir(dir, denseTopology(), 1); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		args []string
		want string
	}{
		{[]string{"-device", "-model", dir, "-spec-k", "4"}, "-spec-k 4"},
		{[]string{"-device", "-model", dir, "-temp", "0.7"}, "-temp"},
		{[]string{"-device", "-model", dir, "-ep", "2"}, "-ep"},
		{[]string{"-device"}, "-model is required"},
		{[]string{"-model", dir, "-runs", "3"}, "-runs requires -device"},
		{[]string{"-model", dir, "-prompt-ids", "x.json"}, "-prompt-ids requires -device"},
		{[]string{"-model", dir, "-logits-out", "x.f32"}, "-logits-out requires -device"},
	}
	for _, tt := range tests {
		err := runInferCmd(tt.args, io.Discard, io.Discard)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("infer %v: err = %v, want %q", tt.args, err, tt.want)
		}
	}
}
