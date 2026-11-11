package main

import (
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
)

func TestTestSettingsValues(t *testing.T) {
	tests := []struct {
		name string
		env  map[string]string
		want map[string]any
		err  string
	}{
		{"none", nil, map[string]any{}, ""},
		{"bool", map[string]string{"LLAMA_SERVE_EAGER": "1"}, map[string]any{"serve.eager": true}, ""},
		{"bool word", map[string]string{"LLAMA_SERVE_PDL": "TRUE"}, map[string]any{"serve.pdl": true}, ""},
		{"default true off", map[string]string{"LLAMA_SERVE_IKET_GEMM_TIMESTAMPS": "0"}, map[string]any{"trace.iket_gemm_timestamps": false}, ""},
		{"first name wins", map[string]string{"LLAMA_SERVE_PAGEABLE_IO": "0", "LLAMA_SERVE_PAGEABLE": "1"}, map[string]any{"serve.pageable_io": false}, ""},
		{"second name alone", map[string]string{"LLAMA_SERVE_SYNC_DETOK": "1"}, map[string]any{"serve.sync_detokenize": true}, ""},
		{"empty is unset", map[string]string{"LLAMA_SERVE_DTYPE": "", "LLAMA_SERVE_WEIGHTS": "fp8"}, map[string]any{"serve.weight_dtype": "fp8"}, ""},
		{"autotune off", map[string]string{"LLAMA_CUBLASLT_AUTOTUNE": "0"}, map[string]any{"serve.cublaslt_autotune": false}, ""},
		{"int", map[string]string{"LLAMA_SERVE_IKET_RING": "4"}, map[string]any{"trace.iket_ring_slots": 4}, ""},
		{"rows raise burst and allocation", map[string]string{"LLAMA_SERVE_PREFILL_ROWS": "1000"},
			map[string]any{"serve.prefill_rows": 1000, "serve.burst_prefill_tokens": 1000, "serve.max_alloc_rows": 1024}, ""},
		{"burst kept above rows", map[string]string{"LLAMA_SERVE_PREFILL_ROWS": "256", "LLAMA_SERVE_BURST_PREFILL_TOKENS": "512"},
			map[string]any{"serve.prefill_rows": 256, "serve.burst_prefill_tokens": 512}, ""},
		{"otlp turns on iket", map[string]string{"LLAMA_SERVE_OTLP_OUT": "x.jsonl"},
			map[string]any{"trace.iket_otlp_out": "x.jsonl", "trace.iket_enabled": true, "trace.iket_substages": true}, ""},
		{"bad bool", map[string]string{"LLAMA_SERVE_EAGER": "yes"}, nil, "LLAMA_SERVE_EAGER=\"yes\" for serve.eager"},
		{"bad int", map[string]string{"LLAMA_SERVE_PREFILL_ROWS": "many"}, nil, "serve.prefill_rows"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := testSettingsValues(func(k string) (string, bool) { v, ok := tt.env[k]; return v, ok })
			switch {
			case tt.err != "":
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Errorf("error %v, want one containing %q", err, tt.err)
				}
			case err != nil:
				t.Fatal(err)
			case !maps.Equal(got, tt.want):
				t.Errorf("values %v, want %v", got, tt.want)
			}
		})
	}
}

// TestTestEnvSelectsItsSetting sets each registered TestEnv name alone and
// checks that it selects its setting with a value the manager accepts.
func TestTestEnvSelectsItsSetting(t *testing.T) {
	sample := map[string]string{"bool": "1", "int": "1024", "string": "x"}
	n := 0
	for _, spec := range servesettings.Specs() {
		for _, name := range spec.TestEnv {
			n++
			raw := sample[spec.Type]
			switch spec.Key {
			case "serve.weight_dtype":
				raw = "fp8"
			case "trace.iket_ring_slots":
				raw = "4"
			case "serve.green_decode_sms":
				raw = "25%"
			}
			got, err := testSettingsValues(func(k string) (string, bool) { return raw, k == name })
			if err != nil {
				t.Errorf("%s: %v", name, err)
				continue
			}
			if got[spec.Key] == nil {
				t.Errorf("%s does not select %s: %v", name, spec.Key, got)
				continue
			}
			// A setting that needs another one alone is refused for that
			// reason only; any other refusal is a value of the wrong form.
			if _, err := servesettings.New(servesettings.Options{Bootstrap: got}); err != nil && !strings.Contains(err.Error(), " requires ") {
				t.Errorf("%s=%s: settings %v refused: %v", name, raw, got, err)
			}
		}
	}
	if n < 20 {
		t.Fatalf("only %d TestEnv names in the registry", n)
	}
}

func TestNativeTestEnvRouted(t *testing.T) {
	files := make(map[string][]byte)
	paths, err := filepath.Glob("*_test.go")
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range paths {
		data, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		files[p] = data
	}
	bad, n, err := unroutedTestEnv(files)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range bad {
		t.Error(b)
	}
	if n < 50 {
		t.Errorf("found %d serving environment names in the tests; the scan is not reading them", n)
	}
}

func TestUnroutedTestEnv(t *testing.T) {
	tests := []struct {
		name, src string
		bad       int
	}{
		{"registered", `package p;func f(t T){t.Setenv("LLAMA_SERVE_EAGER","1")}`, 0},
		{"read by a test", `package p;import "os";func f(t T){t.Setenv("LLAMA_SERVE_GATE","1");_=os.Getenv("LLAMA_SERVE_GATE")}`, 0},
		{"set but never read", `package p;func f(t T){t.Setenv("LLAMA_SERVE_NOT_A_SETTING","1")}`, 1},
		{"in a map", `package p;var m=map[string]string{"LLAMA_SERVE_NOT_A_SETTING":"1"}`, 1},
		{"other prefix", `package p;var m="LLAMA_MODEL_PATH"`, 0},
		{"inside a longer string", `package p;var m="LLAMA_SERVE_NOT_A_SETTING=1"`, 0},
	}
	for _, tt := range tests {
		bad, _, err := unroutedTestEnv(map[string][]byte{"x_test.go": []byte(tt.src)})
		if err != nil {
			t.Fatal(err)
		}
		if len(bad) != tt.bad {
			t.Errorf("%s: %q, want %d", tt.name, bad, tt.bad)
		}
	}
}
