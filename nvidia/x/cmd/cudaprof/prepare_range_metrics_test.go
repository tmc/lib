package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestPrepareRangeMetrics(t *testing.T) {
	if _, ok := lookupCommand("prepare-range-metrics"); !ok {
		t.Fatal("command is not registered")
	}
	const session = "1234567890abcdef1234567890abcdef"
	for _, test := range []struct {
		name    string
		flags   []string
		backend stubMetrics
		want    string
	}{
		{name: "one pass"},
		{name: "two passes", backend: stubMetrics{passes: 2}, want: "requires one"},
		{name: "unknown chip", flags: []string{"-chip", "OTHER"}, want: "not supported"},
		{name: "wrong CUPTI", flags: []string{"-cupti-version", "1"}, want: "does not match"},
		{name: "zero session", flags: []string{"-session", strings.Repeat("0", 32)}, want: "nonzero lowercase"},
		{name: "wrongly qualified metric", backend: stubMetrics{lacks: map[string]bool{metricInstructions: true}}, want: "INVALID_PARAMETER"},
	} {
		t.Run(test.name, func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "metrics")
			args := []string{"-session", session, "-chip", "STUB", "-cupti-version", fmt.Sprint(stubCUPTI),
				"-metrics", metricInstructions, "-out-dir", dir}
			args = append(args, test.flags...)
			var out bytes.Buffer
			err := runPrepareRangeMetrics(args, &out, test.backend)
			if test.want != "" {
				if err == nil || !strings.Contains(err.Error(), test.want) {
					t.Fatalf("error = %v, want %q", err, test.want)
				}
				if _, err := os.Stat(dir); !os.IsNotExist(err) {
					t.Fatalf("invalid plan wrote a directory: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			var plan preparedRangeMetrics
			if err := json.Unmarshal(out.Bytes(), &plan); err != nil || plan.Session != session ||
				plan.Entry != tpServingMetricEntry || plan.Passes != 1 || plan.Environment["CUDAPROF_METRICS"] != dir ||
				plan.Environment["CUDAPROF_SESSION"] != session {
				t.Fatalf("plan = %+v, %v", plan, err)
			}
			for path, digest := range plan.Files {
				raw, err := os.ReadFile(filepath.Join(dir, path))
				if err != nil || fmt.Sprintf("%x", sha256.Sum256(raw)) != digest {
					t.Fatalf("planned file %s differs: %v", path, err)
				}
			}
			raw, err := os.ReadFile(filepath.Join(dir, "request.txt"))
			if err != nil {
				t.Fatal(err)
			}
			if !strings.HasPrefix(string(raw), "sets 1\nskip 0\nbudget_ppm 1000000\ngap 1\nexclude ") {
				t.Fatalf("unexpected native request %q", raw)
			}
			filter, err := regexp.CompilePOSIX(strings.TrimSuffix(strings.SplitN(string(raw), "exclude ", 2)[1], "\n"))
			if err != nil {
				t.Fatal(err)
			}
			for _, name := range []string{"", "S", "ServeEmbe", "ServeEmbedX", "ServeArgmax", "XServeEmbed", "_Z10ServeEmbedPf", "serveEmbed"} {
				if !filter.MatchString(name) {
					t.Errorf("would sample unrelated symbol %q", name)
				}
			}
			if filter.MatchString(tpServingMetricEntry) {
				t.Fatal("target ServeEmbed was excluded")
			}
			if err := runPrepareRangeMetrics(args, &out, test.backend); err == nil {
				t.Fatal("overwrote the prepared directory")
			}
		})
	}
}
