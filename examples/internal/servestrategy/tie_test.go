package servestrategy

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// llamaInfer is examples/llama-infer, whose refusals and constants this
// package restates because it cannot import package main.
const llamaInfer = "../../llama-infer"

func readSource(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(llamaInfer, name))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// TestSourceTies ties each restated refusal and mirrored constant to
// its source. If one fails, the server changed: update the restatement
// (legal.go) from the new source, not this test.
func TestSourceTies(t *testing.T) {
	for _, tie := range []struct {
		reason Reason
		file   string
		want   string // a regular expression
	}{
		{ReasonGenericPrefix, "serving_backend.go", `serve\.prefix_cache requires bfloat16 serving weights, not %s`},
		{ReasonBF16PagedPrefix, "serving_backend_linux.go", `if engine\.weights\.DType\(\) == WeightBF16 \{\s+if pagedPrefixEnabled\(\) \{\s+return nil, errors\.New\("cuda serving backend: LLAMA_INFER_PAGED_PREFIX=1 is unsupported with bfloat16 weights"\)`},
		{ReasonPagedPrefixKV, "serving_backend_linux.go", `LLAMA_INFER_PAGED_PREFIX=1 needs an engine compiled with LLAMA_INFER_PAGED_KV=1`},
		{ReasonGenericTP, "serving_backend_linux.go", `serve\.tensor_parallel=%d requires bfloat16 serving weights`},
		{ReasonPD, "serve_pd.go", `case s\.Model\.TensorParallel > 1:\s+return errors\.New\("serve\.pd_roles: tensor_parallel=2 already uses both GPUs"\)\s+case s\.Model\.WeightDType != "bf16":`},
		{ReasonPD, "serve_pd.go", `case s\.Model\.PagedKV \|\| s\.Model\.FP8KV:\s+return errors\.New\("serve\.pd_roles: the KV hand-off supports only the dense bfloat16 cache"\)`},
		{ReasonPDGPUs, "serve_pd_cuda.go", `if count < 2 \{\s+return nil, nil, fmt\.Errorf\("serve\.pd_roles: %d CUDA device visible, need 2", count\)`},
		{"fp8-serving-backend", "engine_other.go", `so no run silently changes precision\.\s+precision := cfg\.Precision\s+if fp8Serve \{\s+precision = "bf16"`},
		{"serve-pool-blocks", "serve_prefix_cache.go", `servePrefixPoolBlocks = 256\b`},
		{"serve-output-rows", "serve_loop.go", `const serveOutputRows = 2 \* serveDecodeRows\b`},
		{"serve-decode-rows", "serve_burst_prefill.go", `serveDecodeRows\s+= 64\b`},
		{"serve-split-blocks", "serve_cuda.go", `const serveSplitBlocks = 512\b`},
		{"serve-workspace", "serve_cuda.go", `serveWorkspaceBytes\s+= 32 << 20\b`},
		{"serve-io-out", "serve_cuda.go", `ioTokens = iota\s+ioSlots\s+ioPos\s+ioOutputs\s+ioTiles[^\n]*\s+ioSingle[^\n]*\s+ioOut\s`},
	} {
		re := regexp.MustCompile(tie.want)
		src := readSource(t, tie.file)
		m := re.FindString(src)
		if m == "" {
			t.Errorf("%s: %s no longer matches %q", tie.reason, tie.file, tie.want)
			continue
		}
		// The tie must see a one-byte change to what it matched.
		k := len(m) - 2
		mutated := strings.Replace(src, m, m[:k]+"#"+m[k+1:], 1)
		if re.MatchString(mutated) {
			t.Errorf("%s: the tie on %s still matches after %q became %q", tie.reason, tie.file, m[k:k+1], "#")
		}
	}
}

// TestGreenIgnoredTie ties ReasonGenericGreen to its cause: only the
// bfloat16 backend opens a green context, and the generic backend's
// refusals do not mention the split. When either changes, the reason
// must become a server refusal or go.
func TestGreenIgnoredTie(t *testing.T) {
	files, err := filepath.Glob(filepath.Join(llamaInfer, "*.go"))
	if err != nil {
		t.Fatal(err)
	}
	var callers []string
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if regexp.MustCompile(`[^c] openServeGreen\(|= openServeGreen\(`).Match(b) {
			callers = append(callers, filepath.Base(f))
		}
	}
	if strings.Join(callers, ",") != "serve_backend_cuda.go" {
		t.Errorf("openServeGreen called from %v, want serve_backend_cuda.go only", callers)
	}
	src := readSource(t, "serving_backend.go")
	i := strings.Index(src, "func checkGenericServing(")
	j := strings.Index(src[i:], "\n}\n")
	if body := src[i : i+j]; strings.Contains(body, "Green") {
		t.Errorf("checkGenericServing now mentions the green split; make ReasonGenericGreen a server refusal")
	}
}
