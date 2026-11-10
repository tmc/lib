package tracecheck

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

func fixture() []cudaotlp.Span {
	trace := cudaotlp.DeterministicTraceID("tracecheck")
	span := func(name, kind string, start, end uint64, attrs map[string]any) cudaotlp.Span {
		a := map[string]any{"span_kind": kind}
		for k, v := range attrs {
			a[k] = v
		}
		return cudaotlp.Span{TraceID: trace, SpanID: cudaotlp.DeterministicSpanID(name, kind), Name: name, Start: start, End: end, Attrs: a}
	}
	return []cudaotlp.Span{
		span("capture", "capture", 1, 100, nil),
		span("step 0", "step", 10, 20, map[string]any{"serve.decode_rows": 4}),
		span("step 1", "step", 20, 30, map[string]any{"serve.decode_rows": 4}),
		span("step 2", "step", 30, 30, nil),
	}
}

func count(n int) *int { return &n }

func TestCheck(t *testing.T) {
	tests := []struct {
		name  string
		claim Claim
		want  string // substring of the error, or "" for none
	}{
		{"count holds", Claim{Name: "c", Kind: "step", Count: count(3)}, ""},
		{"count off", Claim{Name: "c", Kind: "step", Count: count(4)}, `claim "c": 3 spans, report says 4`},
		{"count zero holds", Claim{Name: "c", Kind: "kernel", Count: count(0)}, ""},
		{"by name", Claim{Name: "c", Span: "capture", Count: count(1), Timed: true}, ""},
		{"kind and name", Claim{Name: "c", Kind: "step", Span: "capture", Count: count(0)}, ""},
		{"key on all", Claim{Name: "c", Kind: "step", Span: "step 0", Keys: []string{"serve.decode_rows"}}, ""},
		{"key missing", Claim{Name: "c", Kind: "step", Keys: []string{"serve.decode_rows"}}, "serve.decode_rows missing on 1 of 3 spans"},
		{"timed missing", Claim{Name: "c", Kind: "step", Timed: true}, "no timings on 1 of 3 spans"},
		{"timed holds", Claim{Name: "c", Kind: "capture", Timed: true}, ""},
		{"vacuous keys", Claim{Name: "c", Kind: "kernel", Keys: []string{"kernel.role"}}, "selects no spans"},
		{"vacuous timed", Claim{Name: "c", Kind: "kernel", Timed: true}, "selects no spans"},
		{"unregistered key", Claim{Name: "c", Kind: "step", Keys: []string{"serve.bogus"}}, `unregistered key "serve.bogus"`},
		{"unregistered kind", Claim{Name: "c", Kind: "stepp", Count: count(0)}, `unregistered span kind "stepp"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := Check(fixture(), []Claim{tt.claim})
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("Check: %v, want nil", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Errorf("Check: %v, want %q", err, tt.want)
			}
		})
	}
}

func TestCheckReportsEveryFailure(t *testing.T) {
	err := Check(fixture(), []Claim{
		{Name: "a", Kind: "step", Count: count(2), Keys: []string{"serve.decode_rows"}, Timed: true},
		{Name: "b", Kind: "capture", Count: count(1)},
		{Name: "c", Kind: "kernel", Count: count(5)},
	})
	if err == nil {
		t.Fatal("Check passed false claims")
	}
	lines := strings.Split(err.Error(), "\n")
	want := []string{
		`claim "a": 3 spans, report says 2`,
		`claim "a": serve.decode_rows missing on 1 of 3 spans`,
		`claim "a": no timings on 1 of 3 spans`,
		`claim "c": 0 spans, report says 5`,
	}
	if strings.Join(lines, "\n") != strings.Join(want, "\n") {
		t.Errorf("Check:\n%s\nwant:\n%s", err, strings.Join(want, "\n"))
	}
}

func TestReadClaims(t *testing.T) {
	tests := []struct {
		name, in string
		want     string // substring of the error, or "" for none
	}{
		{"ok", `[{"name":"steps","kind":"step","count":3,"keys":["serve.decode_rows"],"timed":true}]`, ""},
		{"by span name", `[{"name":"cap","span":"capture","timed":true}]`, ""},
		{"empty", `[]`, "no claims"},
		{"not json", `{`, "read claims"},
		{"unknown field", `[{"name":"x","kind":"step","cnt":3}]`, "unknown field"},
		{"no name", `[{"kind":"step","count":3}]`, "no name"},
		{"no selector", `[{"name":"x","count":3}]`, "selects no kind or span name"},
		{"claims nothing", `[{"name":"x","kind":"step"}]`, "claims nothing"},
		{"negative count", `[{"name":"x","kind":"step","count":-1}]`, "negative count"},
		{"bad kind", `[{"name":"x","kind":"bogus","count":1}]`, "unregistered span kind"},
		{"bad key", `[{"name":"x","kind":"step","keys":["iket.bogus"]}]`, "unregistered key"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ReadClaims(strings.NewReader(tt.in))
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("ReadClaims: %v, want nil", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Errorf("ReadClaims: %v, want %q", err, tt.want)
			}
		})
	}
}

func TestReadSpans(t *testing.T) {
	dir := t.TempDir()
	var jsonl, otlp bytes.Buffer
	if err := cudaotlp.WriteSpansJSONL(&jsonl, fixture()); err != nil {
		t.Fatal(err)
	}
	if err := cudaotlp.WriteTracesJSON(&otlp, fixture(), nil); err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string][]byte{"spans.jsonl": jsonl.Bytes(), "traces.json": otlp.Bytes()} {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(dir, name)
			if err := os.WriteFile(path, data, 0o644); err != nil {
				t.Fatal(err)
			}
			spans, err := ReadSpans(path)
			if err != nil {
				t.Fatal(err)
			}
			if err := Check(spans, []Claim{{Name: "steps", Kind: "step", Count: count(3)}, {Name: "rows", Span: "step 1", Keys: []string{"serve.decode_rows"}, Timed: true}}); err != nil {
				t.Error(err)
			}
		})
	}
	bad := filepath.Join(dir, "bad")
	if err := os.WriteFile(bad, []byte("not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadSpans(bad); err == nil {
		t.Error("ReadSpans accepted a file that is not JSON")
	}
}
