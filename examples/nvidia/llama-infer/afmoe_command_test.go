package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"
)

func TestAfmoeCommandRejectsIncompleteOptions(t *testing.T) {
	for _, opt := range []afmoeRunOptions{{}, {Model: "unused", TokenIDs: "1", Steps: 128, Context: 128}, {Model: "unused", TokenIDs: "1", Steps: 128, Context: 131072, Scatter: "fp32-then-bf16"}} {
		if err := runAfmoeMini(opt); err == nil {
			t.Fatal("unprepared command accepted")
		}
	}
}

func TestAfmoeDefaultGateBeforeCUDA(t *testing.T) {
	old := *modelPath
	defer func() { *modelPath = old }()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), afmoeMiniFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	*modelPath = dir
	t.Setenv("LLAMA_AFMOE_NATIVE_ENABLE", "")
	routed, err := routeAfmoeFromFlags()
	if !routed || err == nil || !strings.Contains(err.Error(), "gated") {
		t.Fatalf("default AFMoE guard routed=%v error=%v", routed, err)
	}
}

var updateGolden = flag.Bool("update", false, "rewrite testdata golden files")

// TestAfmoeEngineSteps runs the AFMoE engine-step path over a stub decoder.
// The drain advances the clock by 1000ns and each forward by 7ns, so a row
// that included a drain or missed a prompt position would show it.
func TestAfmoeEngineSteps(t *testing.T) {
	prompt := []int32{5, 6, 7}
	var clock int64
	var resets, drains int
	type call struct {
		token  int32
		pos    int
		sample bool
	}
	var calls []call
	reset := func() error { resets++; calls = nil; return nil }
	drain := func() error { drains++; clock += 1000; return nil }
	forward := func(token int32, pos int, sample bool) (int32, error) {
		calls = append(calls, call{token, pos, sample})
		clock += 7
		if !sample {
			return -1, nil
		}
		return int32(100 + pos), nil
	}
	var out bytes.Buffer
	if err := runAfmoeEngineSteps(&out, prompt, 128, 256, reset, drain, forward, func() time.Time { return time.Unix(0, clock) }); err != nil {
		t.Fatal(err)
	}
	if resets != 2 || drains != 2*128+2 || len(calls) != 3+127 {
		t.Fatalf("resets=%d drains=%d measured forwards=%d", resets, drains, len(calls))
	}
	for i, c := range calls {
		want := call{prompt[min(i, 2)], i, i >= 2}
		if i > 2 {
			want.token = int32(100 + i - 1)
		}
		if c != want {
			t.Fatalf("forward %d = %+v, want %+v", i, c, want)
		}
	}
	var rows []engineStep
	for line := range strings.Lines(out.String()) {
		data, ok := strings.CutPrefix(line, "ENGINE_STEP ")
		if !ok {
			continue
		}
		dec := json.NewDecoder(strings.NewReader(data))
		dec.DisallowUnknownFields()
		var row engineStep
		if err := dec.Decode(&row); err != nil {
			t.Fatalf("row %q: %v", line, err)
		}
		rows = append(rows, row)
	}
	if len(rows) != 128 {
		t.Fatalf("got %d rows, want 128", len(rows))
	}
	for i, row := range rows {
		want := engineStep{engineStepBoundary, "decode", i, 3 + i, 7, int32(102 + i)}
		if i == 0 {
			want.Phase, want.WallNS = "prefill", 21
		}
		if row != want {
			t.Fatalf("row %d = %+v, want %+v", i, row, want)
		}
	}
	got := regexp.MustCompile(`(?m)^Ready Time   : .*$`).ReplaceAllString(out.String(), "Ready Time   : X after startup")
	const golden = "testdata/afmoe-engine-steps.golden"
	if *updateGolden {
		if err := os.WriteFile(golden, []byte(got), 0644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(golden)
	if err != nil {
		t.Fatal(err)
	}
	if got != string(want) {
		t.Errorf("output differs from %s; rerun with -update and review the diff", golden)
	}
}

// TestAfmoeEngineStepValidation checks that the AFMoE route applies the
// dense path's -engine-step-times rules before opening the checkpoint.
func TestAfmoeEngineStepValidation(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), afmoeMiniFixture(t), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("LLAMA_AFMOE_NATIVE_ENABLE", "1")
	// Parse each command line into a flag set sharing the program's flag
	// values, so routeAfmoeFromFlags sees only these flags as set.
	commandLine := flag.CommandLine
	saved := map[string]string{}
	commandLine.VisitAll(func(f *flag.Flag) { saved[f.Name] = f.Value.String() })
	t.Cleanup(func() {
		flag.CommandLine = commandLine
		commandLine.VisitAll(func(f *flag.Flag) {
			if !strings.HasPrefix(f.Name, "test.") {
				f.Value.Set(saved[f.Name])
			}
		})
	})
	base := []string{"-model", dir, "-weight-dtype=bf16", "-afmoe-scatter=fp32-then-bf16", "-max-context=256"}
	for _, tt := range []struct {
		name string
		args []string
		want string // substring of the error; "" means the dense validator's
	}{
		{"valid", []string{"-engine-step-times", "-steps=128", "-token-ids=1,2"}, "open afmoe shards"},
		{"steps", []string{"-engine-step-times", "-steps=127", "-token-ids=1,2"}, ""},
		{"tokens", []string{"-engine-step-times", "-steps=128"}, ""},
		{"default-steps", []string{"-engine-step-times", "-token-ids=1,2"}, ""},
		{"off", []string{"-steps=127", "-token-ids=1,2"}, "open afmoe shards"},
		{"warmup-false", []string{"-engine-step-times", "-steps=128", "-token-ids=1,2", "-warmup=false"}, "requires -warmup=true"},
		{"unsupported", []string{"-engine-step-times", "-steps=128", "-token-ids=1,2", "-draft=3"}, "does not support -draft"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fs := flag.NewFlagSet("llama-infer", flag.ContinueOnError)
			commandLine.VisitAll(func(f *flag.Flag) {
				if strings.HasPrefix(f.Name, "test.") {
					return
				}
				if err := f.Value.Set(f.DefValue); err != nil {
					t.Fatal(err)
				}
				fs.Var(f.Value, f.Name, f.Usage)
			})
			if err := fs.Parse(append(base, tt.args...)); err != nil {
				t.Fatal(err)
			}
			flag.CommandLine = fs
			// With no shards beside config.json, an accepted request
			// fails opening it, before CUDA.
			routed, err := routeAfmoeFromFlags()
			if !routed || err == nil {
				t.Fatalf("routed=%v err=%v", routed, err)
			}
			dense := validateEngineStepOptions(engineStepOptionsFromFlags())
			switch {
			case tt.want == "":
				if dense == nil || err.Error() != dense.Error() {
					t.Fatalf("afmoe err=%v, dense err=%v", err, dense)
				}
			case !strings.Contains(err.Error(), tt.want) || (tt.want != "requires -warmup=true" && strings.Contains(err.Error(), "-engine-step-times")):
				t.Fatalf("err=%v, want %q", err, tt.want)
			}
		})
	}
}

func TestAfmoePrefillEnv(t *testing.T) {
	tests := []struct {
		name                       string
		serial, exact, mma, legacy string
		wantErr                    string
	}{
		{name: "default"},
		{name: "exact", exact: "1"},
		{name: "mma", mma: "1"},
		{name: "legacy mma", legacy: "1"},
		{name: "exact mma off", exact: "1", mma: "0"},
		{name: "serial", serial: "1"},
		{name: "serial mma", serial: "1", mma: "1", wantErr: "LLAMA_AFMOE_SERIAL_PREFILL=1"},
		{name: "exact mma", exact: "1", mma: "1", wantErr: "LLAMA_AFMOE_PREFILL_EXACT=1"},
		{name: "exact legacy mma", exact: "1", legacy: "1", wantErr: "LLAMA_AFMOE_PREFILL_EXACT=1"},
		{name: "bad exact", exact: "2", wantErr: "LLAMA_AFMOE_PREFILL_EXACT must be 0 or 1"},
		{name: "bad mma", mma: "yes", wantErr: "LLAMA_AFMOE_PREFILL_MMA must be 0 or 1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("LLAMA_AFMOE_SERIAL_PREFILL", tt.serial)
			t.Setenv("LLAMA_AFMOE_PREFILL_EXACT", tt.exact)
			t.Setenv("LLAMA_AFMOE_PREFILL_MMA", tt.mma)
			t.Setenv("AFMOE_PREFILL_MMA", tt.legacy)
			_, _, _, err := afmoePrefillEnv()
			if tt.wantErr == "" {
				if err != nil {
					t.Fatalf("afmoePrefillEnv: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("afmoePrefillEnv error = %v, want containing %q", err, tt.wantErr)
			}
		})
	}
}
