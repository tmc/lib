package receipt

import (
	"encoding/hex"
	"encoding/json"
	"strings"
	"testing"
)

var redactID = Identity{Home: "/home/someone", User: "someone", Host: "dgx-someone.example"}

// TestEnvRedactionVector is the shared redaction vector (SLICE1 §20.5).
func TestEnvRedactionVector(t *testing.T) {
	environ := map[string]string{
		"LLAMA_MODEL":           "/home/someone/models/x.gguf",
		"CUDA_HOME":             "/home/someone/cuda-13.5",
		"GPU_LOCK_LABEL":        "someone@dgx-someone",
		"LLAMA_URL":             "http://someone:pw@10.1.2.3:8080/v1",
		"NSA_DIRECT_MAX_BLOCKS": "16",
		"PATH":                  "/home/someone/bin",
	}
	prefixes := []string{"CUDA_", "GPU_", "LLAMA_", "NSA_"}
	o, err := ObserveEnv(environ, prefixes, nil, redactID)
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(o)
	if err != nil {
		t.Fatal(err)
	}
	for _, leak := range []string{"someone", "10.1.2.3"} {
		if strings.Contains(string(data), leak) {
			t.Errorf("record contains %q: %s", leak, data)
		}
	}
	if o.Values["NSA_DIRECT_MAX_BLOCKS"] != "16" || len(o.Values) != 1 || len(o.Hashed) != 4 {
		t.Errorf("values %v, hashed %v", o.Values, o.Hashed)
	}
	if err := ResidualCheck(o, redactID); err != nil {
		t.Errorf("residual check of the record: %v", err)
	}
	other, err := HashEnv("/Users/other/models/x.gguf", Identity{Home: "/Users/other", User: "other", Host: "mac.example"})
	if err != nil || other != o.Hashed["LLAMA_MODEL"] {
		t.Errorf("LLAMA_MODEL hash %s, under another identity %s (%v)", o.Hashed["LLAMA_MODEL"], other, err)
	}
	for _, tt := range []struct{ in, want string }{
		{"/home/someone/cuda-13.5", "~/cuda-13.5"},
		{"http://someone:pw@10.1.2.3:8080/v1", "http://<host>/v1"},
		{"someone@dgx-someone", "<user>@dgx-<user>"},
		{"git@github.com:org/repo", "<host>:org/repo"},
		{"/root/x", "~/x"},
		{"addr 192.168.0.1 and [fe80::1]", "addr <ip> and <ip>"},
		{"DGX-SOMEONE.example/x", "DGX-<user>.example/x"},
	} {
		if got, err := NormalizeEnv(tt.in, redactID); err != nil || got != tt.want {
			t.Errorf("NormalizeEnv(%q) = %q, %v; want %q", tt.in, got, err, tt.want)
		}
	}
	// M29: step 4 replaces every occurrence of the username and hostname,
	// so normalization covers x-someone-x; the residual check that fails
	// closed is the one producers run on strings they do not normalize
	// (notes, details, labels: SLICE1 §20.4).
	if got, err := NormalizeEnv("x-someone-x", redactID); err != nil || got != "x-<user>-x" {
		t.Errorf("NormalizeEnv(x-someone-x) = %q, %v", got, err)
	}
	if err := ResidualCheck(map[string]string{"detail": "x-someone-x"}, redactID); err == nil {
		t.Error("residual check passed x-someone-x")
	}
}

func TestEnvObservedValidate(t *testing.T) {
	d := DigestBytes([]byte("x"))
	tests := []struct {
		name   string
		o      EnvObserved
		pinned Env
		want   string
	}{
		{"ok", EnvObserved{Norm: EnvNormV1, Values: map[string]string{"CUDA_VISIBLE_DEVICES": "0"}, Hashed: map[string]string{"CUDA_HOME": d}}, Env{"NSA_CHUNK_Q": "<default>"}, ""},
		{"norm", EnvObserved{Norm: "v2"}, nil, "norm"},
		{"both", EnvObserved{Norm: EnvNormV1, Values: map[string]string{"CUDA_VISIBLE_DEVICES": "0"}, Hashed: map[string]string{"CUDA_VISIBLE_DEVICES": d}}, nil, "both values and hashed"},
		{"value-off-list", EnvObserved{Norm: EnvNormV1, Values: map[string]string{"CUDA_HOME": "~/cuda"}}, nil, "not allowlisted"},
		{"value-pattern", EnvObserved{Norm: EnvNormV1, Values: map[string]string{"CUDA_VISIBLE_DEVICES": "GPU-1234"}}, nil, "not allowlisted"},
		{"bad-digest", EnvObserved{Norm: EnvNormV1, Hashed: map[string]string{"CUDA_HOME": "~/cuda"}}, nil, "invalid digest"},
		{"pinned", EnvObserved{Norm: EnvNormV1, Hashed: map[string]string{"NSA_CHUNK_Q": d}}, Env{"NSA_CHUNK_Q": "8"}, "also pinned"},
	}
	for _, tt := range tests {
		err := tt.o.validate("candidate", tt.pinned)
		if (tt.want == "") != (err == nil) || (err != nil && !strings.Contains(err.Error(), tt.want)) {
			t.Errorf("%s: %v, want %q", tt.name, err, tt.want)
		}
	}
	// M31: a pinned key off the allowlist, or with a non-matching value.
	for _, e := range []Env{{"LLAMA_MODEL": "x.gguf"}, {"NSA_CHUNK_Q": "/home/x"}} {
		if err := validatePinned("candidate", e); err == nil {
			t.Errorf("pinned %v accepted", e)
		}
	}
}

// TestEnvObservedReceipt checks a run subject's env_observed through
// Validate and that it stays outside the gate digest.
func TestEnvObservedReceipt(t *testing.T) {
	f := newFixture(t)
	r := f.receipt()
	before, _ := ExpectedCheckDigest(r, CheckDeviceParity)
	r.Candidate.EnvObserved = &EnvObserved{Prefixes: []string{"CUDA_"}, Norm: EnvNormV1, Values: map[string]string{"CUDA_VISIBLE_DEVICES": "0"}}
	if err := r.Validate(); err != nil {
		t.Fatal(err)
	}
	if after, _ := ExpectedCheckDigest(r, CheckDeviceParity); after != before {
		t.Error("env_observed moved the gate digest")
	}
	r.Candidate.Env = Env{"LLAMA_MODEL": "x"}
	if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "env_allow_v1") {
		t.Errorf("off-list pinned env: %v", err)
	}
	r = f.receipt()
	r.Candidate.Init = InitArgs{json.RawMessage(`{"dim":"Q"}`)}
	if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "candidate.init[0]") {
		t.Errorf("undeclared init dim: %v", err)
	}
	r = f.receipt()
	r.Oracles[1].Program.Init = InitArgs{json.RawMessage(`{"dim":"B","x":1}`)}
	if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "program.init[0]") {
		t.Errorf("malformed oracle init: %v", err)
	}
}

func TestResidualCheck(t *testing.T) {
	id := Identity{User: "abe", Host: "fade.example"}
	ok := map[string]any{
		"sha256":       "sha256:" + strings.Repeat("abe", 21) + "f",
		"digest":       strings.Repeat("fade", 16),
		"logprob_bits": "abeabe",
		"note":         "fine",
	}
	if err := ResidualCheck(ok, id); err != nil {
		t.Errorf("digest-typed strings: %v", err)
	}
	for name, v := range map[string]any{
		"value":       map[string]string{"note": "built by abe"},
		"key":         map[string]int{"abe": 1},
		"short-host":  []string{"on FADE"},
		"hex-payload": map[string]string{"bytes_hex": hex.EncodeToString([]byte("/home/abe/x"))},
		"pattern-hex": map[string]string{"pattern_hex": hex.EncodeToString([]byte("fade"))},
	} {
		if err := ResidualCheck(v, id); err == nil {
			t.Errorf("%s: no error", name)
		} else if strings.Contains(err.Error(), "abe") || strings.Contains(err.Error(), "fade") {
			t.Errorf("%s: error echoes the identity: %v", name, err)
		}
	}
}

func TestEnvAllowed(t *testing.T) {
	tests := []struct {
		key, value string
		want       bool
	}{
		{"LLAMA_INFER_FP8_KV", "", true},
		{"LLAMA_INFER_PAGED_KV", "1", true},
		{"LLAMA_INFER_LONG_CONTEXT", "2", false},
		{"LLAMA_INFER_PAGED_KV_SEQS", "64", true},
		{"LLAMA_INFER_PAGED_KV_SEQS", "", false},
		{"LLAMA_SERVE_GREEN_DECODE_SMS", "8x", false},
		{"LLAMA_SERVE_DTYPE", "fp8", true},
		{"LLAMA_SERVE_DTYPE", "fp32", false},
		{"LLAMA_SERVE_DTYPE_X", "bf16", false}, // exact keys, not prefixes
		{"CUDA_VISIBLE_DEVICES", "0,1", true},
		{"CUDA_HOME", "/usr/local/cuda", false},
	}
	for _, tt := range tests {
		if got := EnvAllowed(tt.key, tt.value); got != tt.want {
			t.Errorf("EnvAllowed(%q, %q) = %v, want %v", tt.key, tt.value, got, tt.want)
		}
	}
}
