package servestrategy

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/fuzztape"
)

// TestServepairHelperProcess acts as a fake servepair binary when
// invoked by servepair_eval_test.go with SERVESTRATEGY_SERVEPAIR_HELPER=1.
func TestServepairHelperProcess(t *testing.T) {
	if os.Getenv("SERVESTRATEGY_SERVEPAIR_HELPER") != "1" {
		return
	}
	// Find "--" separating go test flags from fake servepair arguments.
	var args []string
	for i, a := range os.Args {
		if a == "--" {
			args = os.Args[i+1:]
			break
		}
	}

	fs := flag.NewFlagSet("servepair", flag.ContinueOnError)
	timeMode := fs.Bool("time", false, "")
	model := fs.String("model", "", "")
	bin := fs.String("bin", "", "")
	candBin := fs.String("cand-bin", "", "")
	bench := fs.String("bench", "", "")
	traceArgs := fs.String("trace-args", "", "")
	seed := fs.Uint64("seed", 0, "")
	rounds := fs.Int("rounds", 5, "")
	metric := fs.String("metric", "p99", "")
	minSpeedup := fs.Float64("min-speedup", 1.02, "")
	tpotTol := fs.Float64("tpot-tol", 0.05, "")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintf(os.Stderr, "parse flags: %v\n", err)
		os.Exit(2)
	}
	_ = bin
	_ = candBin
	_ = bench
	_ = rounds
	_ = metric
	_ = minSpeedup
	_ = tpotTol

	if !*timeMode || *model == "" || *traceArgs == "" || fs.NArg() != 2 {
		fmt.Fprintf(os.Stderr, "invalid servepair invocation: time=%v model=%q trace=%q narg=%d\n", *timeMode, *model, *traceArgs, fs.NArg())
		os.Exit(2)
	}
	baseBytes, err := os.ReadFile(fs.Arg(0))
	if err != nil {
		fmt.Fprintf(os.Stderr, "read base: %v\n", err)
		os.Exit(2)
	}
	candBytes, err := os.ReadFile(fs.Arg(1))
	if err != nil {
		fmt.Fprintf(os.Stderr, "read cand: %v\n", err)
		os.Exit(2)
	}
	_ = baseBytes

	mode := os.Getenv("SERVESTRATEGY_HELPER_MODE")
	switch mode {
	case "pass-goodput":
		fmt.Printf(`{"mode":"time","pass":true,"goodput":42.5,"median_speedup":1.12,"trace_args":%q}`+"\n", *traceArgs)
		os.Exit(0)
	case "exit0-speedup-only":
		fmt.Printf(`{"mode":"time","pass":true,"median_speedup":1.25,"trace_args":%q}`+"\n", *traceArgs)
		os.Exit(0)
	case "pass-choice-scored":
		// Deterministic goodput derived from candidate flags and seed.
		cand := string(candBytes)
		score := 10.0
		if strings.Contains(cand, "-serve-slots=16") {
			score += 6
		} else if strings.Contains(cand, "-serve-slots=4") {
			score += 3
		}
		if strings.Contains(cand, "-serve-prefix-cache=true") {
			score += 5
		}
		if strings.Contains(cand, "-serve-prefill-rows=1024") {
			score += 4
		}
		score += float64(*seed%5) * 0.1
		out, _ := json.Marshal(map[string]any{
			"mode":           "time",
			"pass":           true,
			"goodput":        score,
			"median_speedup": score / 10.0,
		})
		fmt.Printf("%s\n", out)
		os.Exit(0)
	case "reject-exit1":
		fmt.Printf(`{"mode":"time","pass":false,"reason":"candidate rejected: output mismatch"}` + "\n")
		os.Exit(1)
	case "reject-exit1-empty":
		os.Exit(1)
	case "reject-exit1-badjson":
		fmt.Printf("{broken json\n")
		os.Exit(1)
	case "reject-exit1-passtrue":
		fmt.Printf(`{"mode":"time","pass":true,"goodput":10}` + "\n")
		os.Exit(1)
	case "infra-exit2":
		fmt.Fprintln(os.Stderr, "servepair: baseline server failed to start")
		os.Exit(2)
	case "exit0-badjson":
		fmt.Printf("not valid json\n")
		os.Exit(0)
	case "exit0-trailing":
		fmt.Printf(`{"mode":"time","pass":true,"goodput":10} {"extra":1}` + "\n")
		os.Exit(0)
	case "exit0-passfalse":
		fmt.Printf(`{"mode":"time","pass":false,"goodput":10,"reason":"inconsistent"}` + "\n")
		os.Exit(0)
	case "exit0-wrongmode":
		fmt.Printf(`{"mode":"parity","pass":true,"goodput":10}` + "\n")
		os.Exit(0)
	case "exit0-raw":
		fmt.Printf("%s\n", os.Getenv("SERVESTRATEGY_HELPER_RAW"))
		os.Exit(0)
	case "hang-sleep":
		time.Sleep(60 * time.Second)
		os.Exit(0)
	case "hang-with-child":
		// Spawn a sleeping child in the same process group and atomically publish its PID.
		pidFile := os.Getenv("SERVESTRATEGY_HELPER_PIDFILE")
		child := exec.Command("sleep", "60")
		if err := child.Start(); err != nil {
			fmt.Fprintf(os.Stderr, "start child: %v\n", err)
			os.Exit(2)
		}
		if pidFile != "" {
			tmp := pidFile + ".tmp"
			_ = os.WriteFile(tmp, []byte(strconv.Itoa(child.Process.Pid)), 0o600)
			_ = os.Rename(tmp, pidFile)
		}
		time.Sleep(60 * time.Second)
		os.Exit(0)
	default:
		fmt.Fprintf(os.Stderr, "unknown helper mode %q\n", mode)
		os.Exit(2)
	}
}

func helperServepairConfig(t *testing.T, tempDir, mode string, extraEnv ...string) ServepairConfig {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	baseFlags, err := Baseline().Flags()
	if err != nil {
		t.Fatalf("Baseline.Flags: %v", err)
	}
	env := []string{
		"SERVESTRATEGY_SERVEPAIR_HELPER=1",
		"SERVESTRATEGY_HELPER_MODE=" + mode,
	}
	env = append(env, extraEnv...)
	return ServepairConfig{
		Servepair:     exe,
		BaseArgs:      []string{"-test.run=^TestServepairHelperProcess$", "--"},
		BaselineFlags: baseFlags,
		Model:         "/models/llama-3.2-1b",
		EngineBin:     "llama-infer",
		Bench:         "cudaprof servebench",
		TraceArgs: map[string]string{
			"search-digest":  "-synth long-session -tasks 8 -seed 1",
			"confirm-digest": "-synth long-session -tasks 8 -seed 2",
		},
		Rounds:     3,
		Metric:     "p99",
		MinSpeedup: 1.02,
		TPOTTol:    0.05,
		TempDir:    tempDir,
		Env:        env,
	}
}

func assertNoTempLeaks(t testing.TB, dir string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir(%s): %v", dir, err)
	}
	if len(entries) != 0 {
		names := make([]string, len(entries))
		for i, e := range entries {
			names[i] = e.Name()
		}
		t.Fatalf("leaked temp entries in %s: %v", dir, names)
	}
}

func TestNewServepairEvaluatorValidation(t *testing.T) {
	tempDir := t.TempDir()
	valid := helperServepairConfig(t, tempDir, "pass-goodput")

	tests := []struct {
		name   string
		mutate func(*ServepairConfig)
	}{
		{name: "empty binary", mutate: func(c *ServepairConfig) { c.Servepair = "" }},
		{name: "missing binary", mutate: func(c *ServepairConfig) { c.Servepair = "/nonexistent/servepair-missing-bin" }},
		{name: "empty baseline flags", mutate: func(c *ServepairConfig) { c.BaselineFlags = "  # comment only\n" }},
		{name: "reserved -model in baseline", mutate: func(c *ServepairConfig) { c.BaselineFlags = "-precision=bf16 -model=/other\n" }},
		{name: "reserved --path in baseline", mutate: func(c *ServepairConfig) { c.BaselineFlags = "-precision=bf16 --path=/other\n" }},
		{name: "reserved -serve in baseline", mutate: func(c *ServepairConfig) { c.BaselineFlags = "-precision=bf16 -serve\n" }},
		{name: "reserved -http in baseline", mutate: func(c *ServepairConfig) { c.BaselineFlags = "-precision=bf16 -http=127.0.0.1:9999\n" }},
		{name: "reserved -serve-step-log in baseline", mutate: func(c *ServepairConfig) { c.BaselineFlags = "-precision=bf16 -serve-step-log=/tmp/s\n" }},
		{name: "empty model", mutate: func(c *ServepairConfig) { c.Model = "" }},
		{name: "empty trace map", mutate: func(c *ServepairConfig) { c.TraceArgs = nil }},
		{name: "empty trace key", mutate: func(c *ServepairConfig) { c.TraceArgs = map[string]string{"": "-synth long"} }},
		{name: "empty trace value", mutate: func(c *ServepairConfig) { c.TraceArgs = map[string]string{"d1": "  "} }},
		{name: "negative rounds", mutate: func(c *ServepairConfig) { c.Rounds = -1 }},
		{name: "unknown metric", mutate: func(c *ServepairConfig) { c.Metric = "p95" }},
		{name: "negative min speedup", mutate: func(c *ServepairConfig) { c.MinSpeedup = -0.5 }},
		{name: "NaN min speedup", mutate: func(c *ServepairConfig) { c.MinSpeedup = math.NaN() }},
		{name: "tpot_tol >= 1", mutate: func(c *ServepairConfig) { c.TPOTTol = 1.0 }},
		{name: "negative timeout", mutate: func(c *ServepairConfig) { c.Timeout = -time.Second }},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := valid
			tt.mutate(&cfg)
			ev, err := NewServepairEvaluator(cfg)
			if err == nil || ev != nil {
				t.Fatalf("NewServepairEvaluator = (%v, %v), want error", ev != nil, err)
			}
		})
	}
}

func TestServepairEvaluatorOutcomes(t *testing.T) {
	base := Baseline()
	baseFlags, err := base.Flags()
	if err != nil {
		t.Fatalf("Baseline.Flags: %v", err)
	}
	trial := Trial{Trace: "search-digest", Seed: 7}

	t.Run("exit codes and JSON parsing", func(t *testing.T) {
		tests := []struct {
			name          string
			mode          string
			raw           string
			wantPass      bool
			wantScore     float64
			wantErr       bool
			wantErrSubstr string
		}{
			{name: "exit0 goodput", mode: "pass-goodput", wantPass: true, wantScore: 42.5},
			{name: "exit0 median_speedup only refused", mode: "exit0-speedup-only", wantErr: true, wantErrSubstr: "goodput"},
			{name: "exit0 raw median_speedup only refused", mode: "exit0-raw", raw: `{"pass":true,"median_speedup":1.25}`, wantErr: true, wantErrSubstr: "goodput"},
			{name: "exit0 null goodput with median_speedup refused", mode: "exit0-raw", raw: `{"mode":"time","pass":true,"goodput":null,"median_speedup":1.25}`, wantErr: true, wantErrSubstr: "goodput"},
			{name: "exit0 zero goodput with median_speedup refused", mode: "exit0-raw", raw: `{"mode":"time","pass":true,"goodput":0,"median_speedup":1.25}`, wantErr: true, wantErrSubstr: "goodput"},
			{name: "exit0 negative goodput with median_speedup refused", mode: "exit0-raw", raw: `{"mode":"time","pass":true,"goodput":-2.5,"median_speedup":1.25}`, wantErr: true, wantErrSubstr: "goodput"},
			{name: "exit1 rejected with json", mode: "reject-exit1", wantPass: false},
			{name: "exit1 rejected empty stdout", mode: "reject-exit1-empty", wantPass: false},
			{name: "exit1 malformed json errors", mode: "reject-exit1-badjson", wantErr: true},
			{name: "exit1 pass=true errors", mode: "reject-exit1-passtrue", wantErr: true},
			{name: "exit2 infra error", mode: "infra-exit2", wantErr: true},
			{name: "exit0 malformed json", mode: "exit0-badjson", wantErr: true},
			{name: "exit0 trailing garbage", mode: "exit0-trailing", wantErr: true},
			{name: "exit0 pass=false", mode: "exit0-passfalse", wantErr: true},
			{name: "exit0 wrong mode", mode: "exit0-wrongmode", wantErr: true},
			{name: "exit0 zero goodput", mode: "exit0-raw", raw: `{"mode":"time","pass":true,"goodput":0}`, wantErr: true, wantErrSubstr: "goodput"},
			{name: "exit0 negative goodput", mode: "exit0-raw", raw: `{"mode":"time","pass":true,"goodput":-2.5}`, wantErr: true, wantErrSubstr: "goodput"},
			{name: "exit0 NaN goodput", mode: "exit0-raw", raw: `{"mode":"time","pass":true,"goodput":NaN,"median_speedup":1.25}`, wantErr: true},
			{name: "exit0 Inf goodput", mode: "exit0-raw", raw: `{"mode":"time","pass":true,"goodput":Infinity,"median_speedup":1.25}`, wantErr: true},
			{name: "exit0 missing goodput", mode: "exit0-raw", raw: `{"mode":"time","pass":true}`, wantErr: true, wantErrSubstr: "goodput"},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				td := t.TempDir()
				var extra []string
				if tc.raw != "" {
					extra = append(extra, "SERVESTRATEGY_HELPER_RAW="+tc.raw)
				}
				ev, err := NewServepairEvaluator(helperServepairConfig(t, td, tc.mode, extra...))
				if err != nil {
					t.Fatalf("NewServepairEvaluator: %v", err)
				}
				got, err := ev(t.Context(), Choice{Strategy: base, Flags: baseFlags}, trial)
				assertNoTempLeaks(t, td)
				if (err != nil) != tc.wantErr {
					t.Fatalf("err = %v, wantErr = %v (got=%+v)", err, tc.wantErr, got)
				}
				if tc.wantErr {
					if tc.wantErrSubstr != "" && !strings.Contains(err.Error(), tc.wantErrSubstr) {
						t.Fatalf("err = %q, want substring %q", err.Error(), tc.wantErrSubstr)
					}
					return
				}
				if got.Passed != tc.wantPass || got.Score != tc.wantScore {
					t.Fatalf("got = %+v, want Passed=%v Score=%g", got, tc.wantPass, tc.wantScore)
				}
			})
		}
	})

	t.Run("candidate reserved flags and invalid trials refused", func(t *testing.T) {
		td := t.TempDir()
		ev, err := NewServepairEvaluator(helperServepairConfig(t, td, "pass-goodput"))
		if err != nil {
			t.Fatalf("NewServepairEvaluator: %v", err)
		}
		cases := []struct {
			name   string
			choice Choice
			trial  Trial
		}{
			{name: "reserved -model", choice: Choice{Flags: "-precision=bf16 -model=/evil\n"}, trial: trial},
			{name: "reserved --path", choice: Choice{Flags: "-precision=bf16 --path=/evil\n"}, trial: trial},
			{name: "reserved -serve", choice: Choice{Flags: "-precision=bf16 -serve=true\n"}, trial: trial},
			{name: "reserved -http", choice: Choice{Flags: "-precision=bf16 -http=:8080\n"}, trial: trial},
			{name: "reserved -serve-step-log", choice: Choice{Flags: "-precision=bf16 -serve-step-log=/tmp/x\n"}, trial: trial},
			{name: "empty flags and strategy", choice: Choice{}, trial: trial},
			{name: "lossy tolerance", choice: Choice{Strategy: base, Flags: baseFlags, Tol: Lossy("weight_dtype")}, trial: trial},
			{name: "empty trace", choice: Choice{Strategy: base, Flags: baseFlags}, trial: Trial{Trace: "", Seed: 1}},
			{name: "unknown trace", choice: Choice{Strategy: base, Flags: baseFlags}, trial: Trial{Trace: "unknown-digest", Seed: 1}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				got, err := ev(t.Context(), tc.choice, tc.trial)
				assertNoTempLeaks(t, td)
				if err == nil {
					t.Fatalf("got %+v, want error", got)
				}
			})
		}

		// Commented-out reserved flags must remain permitted.
		got, err := ev(t.Context(), Choice{Flags: "# -model=/comment\n" + baseFlags}, trial)
		assertNoTempLeaks(t, td)
		if err != nil || !got.Passed || got.Score != 42.5 {
			t.Fatalf("commented flag line failed: got (%+v, %v)", got, err)
		}
	})

	t.Run("config timeout aborts and cleans temp dir", func(t *testing.T) {
		td := t.TempDir()
		cfg := helperServepairConfig(t, td, "hang-sleep")
		cfg.Timeout = 100 * time.Millisecond
		ev, err := NewServepairEvaluator(cfg)
		if err != nil {
			t.Fatalf("NewServepairEvaluator: %v", err)
		}
		start := time.Now()
		got, err := ev(t.Context(), Choice{Strategy: base, Flags: baseFlags}, trial)
		elapsed := time.Since(start)
		assertNoTempLeaks(t, td)
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("err = %v, want context.DeadlineExceeded (got=%+v)", err, got)
		}
		if elapsed > 5*time.Second {
			t.Fatalf("timeout took %v, want prompt kill", elapsed)
		}
	})
}

func TestServepairEvaluatorWithMeasureAndEvolve(t *testing.T) {
	base := Baseline()
	s4 := Baseline()
	s4.Slots = 4
	hw := GB10()
	search := Trial{Trace: "search-digest", Seed: 1}
	confirm := Trial{Trace: "confirm-digest", Seed: 2}

	td := t.TempDir()
	ev, err := NewServepairEvaluator(helperServepairConfig(t, td, "pass-choice-scored"))
	if err != nil {
		t.Fatalf("NewServepairEvaluator: %v", err)
	}

	mGot, err := Measure(t.Context(), base, []Choice{{Strategy: base}, {Strategy: s4}}, hw, 2, search, confirm, ev)
	assertNoTempLeaks(t, td)
	if err != nil || mGot == nil {
		t.Fatalf("Measure with servepair evaluator: got %+v, err %v", mGot, err)
	}
	if mGot.Choice.Strategy.Slots != 4 || mGot.Search.Score <= 10 || !mGot.Confirmation.Passed {
		t.Fatalf("unexpected Measure result: %+v", mGot)
	}

	eGot, err := Evolve(t.Context(), base, []Choice{{Strategy: base}}, hw,
		EvolveConfig{Budget: 4, KeepBest: 2, GenerationSize: 2, RestartStagnation: 2, Seed: 7},
		search, confirm, ev)
	assertNoTempLeaks(t, td)
	if err != nil || eGot == nil {
		t.Fatalf("Evolve with servepair evaluator: got %+v, err %v", eGot, err)
	}
	if !eGot.Confirmation.Passed || eGot.Confirmation.Score <= 0 {
		t.Fatalf("unexpected Evolve result: %+v", eGot)
	}
}

func TestServepairScoreDirect(t *testing.T) {
	f64 := func(v float64) *float64 { return &v }
	for _, tc := range []struct {
		name    string
		goodput *float64
		wantErr bool
	}{
		{name: "valid positive", goodput: f64(12.5)},
		{name: "missing nil", goodput: nil, wantErr: true},
		{name: "zero", goodput: f64(0), wantErr: true},
		{name: "negative", goodput: f64(-1), wantErr: true},
		{name: "NaN", goodput: f64(math.NaN()), wantErr: true},
		{name: "posInf", goodput: f64(math.Inf(1)), wantErr: true},
		{name: "negInf", goodput: f64(math.Inf(-1)), wantErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := servepairScore(servepairReport{Mode: "time", Pass: true, Goodput: tc.goodput})
			if (err != nil) != tc.wantErr {
				t.Fatalf("servepairScore = (%g, %v), wantErr=%v", got, err, tc.wantErr)
			}
			if tc.wantErr && !strings.Contains(err.Error(), "goodput") {
				t.Fatalf("err = %q, want substring \"goodput\"", err.Error())
			}
		})
	}
}

func TestServepairEvaluatorFuzztapeFaults(t *testing.T) {
	base := Baseline()
	baseFlags, err := base.Flags()
	if err != nil {
		t.Fatalf("Baseline.Flags: %v", err)
	}

	type faultState struct {
		tempDir string
	}

	modes := []struct {
		mode    string
		raw     string
		wantErr bool
		passed  bool
	}{
		{mode: "pass-goodput", passed: true},
		{mode: "exit0-speedup-only", wantErr: true},
		{mode: "exit0-raw", raw: `{"mode":"time","pass":true,"goodput":null,"median_speedup":1.25}`, wantErr: true},
		{mode: "reject-exit1", passed: false},
		{mode: "reject-exit1-empty", passed: false},
		{mode: "infra-exit2", wantErr: true},
		{mode: "exit0-badjson", wantErr: true},
		{mode: "exit0-raw", raw: `{"mode":"time","pass":true,"goodput":0,"median_speedup":1.25}`, wantErr: true},
		{mode: "exit0-raw", raw: `{"mode":"time","pass":true,"goodput":NaN,"median_speedup":1.25}`, wantErr: true},
	}

	m := fuzztape.Machine[*faultState]{
		Init: func(ft *fuzztape.T) *faultState {
			return &faultState{tempDir: ft.TempDir()}
		},
		Ops: []fuzztape.Op[*faultState]{
			{Name: "subprocess-outcome", Apply: func(ft *fuzztape.T, s *faultState) {
				tc := modes[ft.IntN(len(modes))]
				var extra []string
				if tc.raw != "" {
					extra = append(extra, "SERVESTRATEGY_HELPER_RAW="+tc.raw)
				}
				ev, err := NewServepairEvaluator(helperServepairConfig(t, s.tempDir, tc.mode, extra...))
				if err != nil {
					ft.Fatalf("NewServepairEvaluator: %v", err)
				}
				got, err := ev(t.Context(), Choice{Strategy: base, Flags: baseFlags}, Trial{Trace: "search-digest", Seed: uint64(ft.IntN(100))})
				if (err != nil) != tc.wantErr {
					ft.Fatalf("mode %s: err=%v wantErr=%v got=%+v", tc.mode, err, tc.wantErr, got)
				}
				if !tc.wantErr && got.Passed != tc.passed {
					ft.Fatalf("mode %s: Passed=%v want %v", tc.mode, got.Passed, tc.passed)
				}
			}},
			{Name: "reserved-flag-refusal", Apply: func(ft *fuzztape.T, s *faultState) {
				ev, err := NewServepairEvaluator(helperServepairConfig(t, s.tempDir, "pass-goodput"))
				if err != nil {
					ft.Fatalf("NewServepairEvaluator: %v", err)
				}
				flagName := servepairReservedFlags[ft.IntN(len(servepairReservedFlags))]
				_, err = ev(t.Context(), Choice{Flags: baseFlags + " -" + flagName + "=bad\n"}, Trial{Trace: "search-digest", Seed: 1})
				if err == nil {
					ft.Fatalf("reserved flag -%s was accepted", flagName)
				}
			}},
			{Name: "unknown-trace-refusal", Apply: func(ft *fuzztape.T, s *faultState) {
				ev, err := NewServepairEvaluator(helperServepairConfig(t, s.tempDir, "pass-goodput"))
				if err != nil {
					ft.Fatalf("NewServepairEvaluator: %v", err)
				}
				_, err = ev(t.Context(), Choice{Strategy: base, Flags: baseFlags}, Trial{Trace: "missing-trace", Seed: 1})
				if err == nil {
					ft.Fatalf("unknown trace was accepted")
				}
			}},
		},
		Check: func(ft *fuzztape.T, s *faultState) {
			entries, err := os.ReadDir(s.tempDir)
			if err != nil {
				ft.Fatalf("ReadDir: %v", err)
			}
			if len(entries) != 0 {
				ft.Fatalf("leaked %d temp dirs", len(entries))
			}
		},
		MaxOps: 3,
	}
	// Each run applies about three ops. The 4 runs once used under -race
	// left one of the three undrawn often enough to fail runAllOps by chance.
	runAllOps(t, m, 10)
}
