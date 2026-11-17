package telemetry_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"io"
	"runtime"
	"strings"
	"testing"
)

func cpuContextDigest(raw []byte) string {
	h := sha256.Sum256(raw)
	return hex.EncodeToString(h[:])
}

func cpuContextFixture() (telemetry.OperatorCPUContext, telemetry.WorkloadSource) {
	raw := []byte(`{"schemaVersion":1,"deviceProperties":[],"traceEvents":[]}`)
	code := []byte("constructed code fact, not a member relation")
	trace := telemetry.OperatorReference{SHA256: cpuContextDigest(raw), Locator: "traceEvents"}
	c := telemetry.OperatorCPUContext{Version: 1, RunID: "run", TraceSource: telemetry.WorkloadSource{Provider: "pytorch", Version: "2.10.0", RunID: "run"}, Trace: trace,
		Artifacts: map[string][]byte{trace.SHA256: raw, cpuContextDigest(code): code}, CodeFacts: []telemetry.OperatorReference{{SHA256: cpuContextDigest(code), Locator: "generated/cpp"}}}
	return c, telemetry.WorkloadSource{Provider: "application", Version: "operator-cpu-context-v1", RunID: "run"}
}

func TestOperatorCPUContextRoundTrip(t *testing.T) {
	c, source := cpuContextFixture()
	var wire bytes.Buffer
	if err := telemetry.WriteOperatorCPUContext(&wire, c, telemetry.WorkloadLimits{}); err != nil {
		t.Fatal(err)
	}
	export, got, err := telemetry.ReadOperatorCPUContext(bytes.NewReader(wire.Bytes()), source, telemetry.WorkloadLimits{})
	if err != nil {
		t.Fatal(err)
	}
	if export.RawSHA256 != cpuContextDigest(wire.Bytes()) || !bytes.Equal(export.Raw, wire.Bytes()) || got.Trace != c.Trace || got.TraceSource.Version != "2.10.0" || got.CodeFacts[0] != c.CodeFacts[0] || !bytes.Equal(got.Artifacts[c.Trace.SHA256], c.Artifacts[c.Trace.SHA256]) {
		t.Fatal("CPU context lost raw bytes, identity or separate code facts")
	}
	c.Artifacts[c.Trace.SHA256][0] = 'x'
	if got.Artifacts[got.Trace.SHA256][0] != '{' {
		t.Fatal("decoded payload aliases caller metadata")
	}
}

func TestOperatorCPUContextRefusals(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*telemetry.OperatorCPUContext)
	}{
		{"version", func(c *telemetry.OperatorCPUContext) { c.Version = 2 }},
		{"run", func(c *telemetry.OperatorCPUContext) { c.TraceSource.RunID = "other" }},
		{"old trace", func(c *telemetry.OperatorCPUContext) { c.TraceSource.Version = "2.7.0" }},
		{"engine", func(c *telemetry.OperatorCPUContext) { c.TraceSource.Engine = "invented" }},
		{"provider", func(c *telemetry.OperatorCPUContext) { c.TraceSource.Provider = "application" }},
		{"raw hash", func(c *telemetry.OperatorCPUContext) { c.Artifacts[c.Trace.SHA256][0] = 'x' }},
		{"missing trace", func(c *telemetry.OperatorCPUContext) { delete(c.Artifacts, c.Trace.SHA256) }},
		{"missing code", func(c *telemetry.OperatorCPUContext) { delete(c.Artifacts, c.CodeFacts[0].SHA256) }},
		{"unreferenced", func(c *telemetry.OperatorCPUContext) {
			c.Artifacts[cpuContextDigest([]byte("extra"))] = []byte("extra")
		}},
		{"locator", func(c *telemetry.OperatorCPUContext) { c.Trace.Locator = " " }},
		{"rank", func(c *telemetry.OperatorCPUContext) { n := -1; c.TraceSource.Rank = &n }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, source := cpuContextFixture()
			tc.change(&c)
			var out bytes.Buffer
			if err := telemetry.WriteOperatorCPUContext(&out, c, telemetry.WorkloadLimits{}); err == nil || out.Len() != 0 {
				t.Fatal("invalid CPU context was written")
			}
			raw, err := json.Marshal(c)
			if err != nil {
				t.Fatal(err)
			}
			if _, _, err := telemetry.ReadOperatorCPUContext(bytes.NewReader(raw), source, telemetry.WorkloadLimits{}); err == nil {
				t.Fatal("invalid CPU context was read")
			}
		})
	}
}

type cpuContextShortWriter struct{}

func (cpuContextShortWriter) Write(p []byte) (int, error) { return len(p) - 1, nil }

func TestOperatorCPUContextLimitsAndProfiles(t *testing.T) {
	c, source := cpuContextFixture()
	for _, limits := range []telemetry.WorkloadLimits{{MaxBytes: 100}, {MaxMetrics: 1}, {MaxStringBytes: 3}, {MaxBytes: -1}} {
		if err := telemetry.WriteOperatorCPUContext(io.Discard, c, limits); err == nil {
			t.Fatal("CPU context limit ignored")
		}
	}
	if err := telemetry.WriteOperatorCPUContext(cpuContextShortWriter{}, c, telemetry.WorkloadLimits{}); !errors.Is(err, io.ErrShortWrite) {
		t.Fatal(err)
	}
	if err := telemetry.WriteOperatorCPUContext(nil, c, telemetry.WorkloadLimits{}); err == nil {
		t.Fatal("nil writer accepted")
	}
	raw, _ := json.Marshal(c)
	for _, bad := range []string{strings.Replace(string(raw), `"version":1`, `"version":1,"version":1`, 1), strings.TrimSuffix(string(raw), "}") + `,"groups":[]}`, string(raw) + `{}`} {
		if _, _, err := telemetry.ReadOperatorCPUContext(strings.NewReader(bad), source, telemetry.WorkloadLimits{}); err == nil {
			t.Fatal("ambiguous or native metadata accepted as CPU context")
		}
	}
	if _, _, err := telemetry.ReadOperatorContext(bytes.NewReader(raw), source, telemetry.WorkloadLimits{}); err == nil {
		t.Fatal("native reader accepted CPU profile")
	}
	source.Version = "operator-context-v1"
	if _, _, err := telemetry.ReadOperatorCPUContext(bytes.NewReader(raw), source, telemetry.WorkloadLimits{}); err == nil {
		t.Fatal("CPU reader accepted native profile")
	}
}

func TestOperatorCPUContextHashAllocationBound(t *testing.T) {
	// The offending input and ordinary contexts are allocated before warmup
	// and measurement. These are a few direct writer calls, not parser fuzzing.
	large := strings.Repeat("a", 1<<20)
	trace, _ := cpuContextFixture()
	trace.Trace.SHA256 = large
	trace.Artifacts = nil
	code, _ := cpuContextFixture()
	code.CodeFacts[0].SHA256 = large
	evidence, _ := cpuContextFixture()
	evidence.Evidence = []telemetry.OperatorReference{{SHA256: large, Locator: "application"}}
	key, _ := cpuContextFixture()
	key.Artifacts[large] = nil
	for _, tc := range []struct {
		name string
		c    telemetry.OperatorCPUContext
	}{
		{"trace without artifacts", trace},
		{"code fact", code},
		{"evidence", evidence},
		{"artifact key", key},
	} {
		t.Run(tc.name, func(t *testing.T) {
			limits := telemetry.WorkloadLimits{MaxBytes: 16 << 10}
			if err := telemetry.WriteOperatorCPUContext(io.Discard, tc.c, limits); err == nil {
				t.Fatal("oversized hash accepted during warmup")
			}
			runtime.GC()
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			for range 3 {
				if err := telemetry.WriteOperatorCPUContext(io.Discard, tc.c, limits); err == nil {
					t.Fatal("oversized hash accepted")
				}
			}
			runtime.ReadMemStats(&after)
			runtime.KeepAlive(tc.c)
			if n := after.TotalAlloc - before.TotalAlloc; n > 64<<10 {
				t.Fatalf("SHA256 validation allocated %d bytes for three refused writes, want at most 65536", n)
			}
		})
	}
}
