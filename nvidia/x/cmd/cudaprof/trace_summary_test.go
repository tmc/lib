package main

import (
	"bytes"
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func TestTraceCatalogAndParsers(t *testing.T) {
	var out bytes.Buffer
	if err := runTraceQuery([]string{"-list", "-json"}, &out); err != nil {
		t.Fatal(err)
	}
	var envelope traceViewResult
	if err := json.Unmarshal(out.Bytes(), &envelope); err != nil {
		t.Fatal(err)
	}
	if envelope.Schema != "cudaprof.query-catalog.v1" || !strings.Contains(out.String(), "recorded-gaps") || !strings.Contains(out.String(), "required_evidence") {
		t.Fatal(out.String())
	}
	for _, args := range [][]string{{"-list", "extra"}, {"arbitrarySQL", "missing"}, {"inventory"}} {
		if err := runTraceQuery(args, &out); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
	for _, args := range [][]string{{"-view=other", "missing"}, {"-iteration-marker=[", "missing"}, {}} {
		if err := runTraceSummary(args, &out); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
}
func TestTraceSummaryEscaping(t *testing.T) {
	path := t.TempDir() + "/summary.html"
	result := traceViewResult{State: "partial", View: "overview", Input: "<script>alert(1)</script>", Evidence: map[string]string{"raw_symbol": "<img src=x onerror=alert(1)>"}}
	if err := writeTraceSummaryHTML(path, result); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), "<script>") || strings.Contains(string(data), "<img src=") || !strings.Contains(string(data), "partial") {
		t.Fatalf("unsafe HTML: %s", data)
	}
}
func TestTraceSummaryCollectorGate(t *testing.T) {
	path := t.TempDir() + "/partial.pprof"
	writeTestCaptureFile(t, path, testCapture(nil, map[string]any{"run_completeness": "partial"}))
	var out bytes.Buffer
	if err := runTraceSummary([]string{"-json", path}, &out); err != nil {
		t.Fatal(err)
	}
	var result traceViewResult
	if err := json.Unmarshal(out.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if result.State != "unavailable" || !strings.Contains(out.String(), "unavailable") {
		t.Fatal(out.String())
	}
}

func TestTraceSummaryPresentation(t *testing.T) {
	for _, tc := range []struct {
		state string
		show  bool
	}{
		{"observed: retained", true},
		{"unavailable: dropped records", false},
	} {
		t.Run(tc.state, func(t *testing.T) {
			result := traceViewResult{
				Input:          "partial.pprof",
				Qualifications: map[string]string{"collector": "partial"},
				Limits:         []string{"missing counters"},
				Evidence: compactSummary{
					NumericEvidence: tc.state,
					Requests:        []compactRequest{{FirstDelivery: new(int64)}},
					Shapes:          []compactShape{{Symbol: compactText("matmul<T>"), Count: 1, Sum: 0}},
				},
			}
			path := t.TempDir() + "/trace.html"
			if err := writeTraceSummaryHTML(path, result); err != nil {
				t.Fatal(err)
			}
			page, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if tc.show && !strings.Contains(string(page), "<td>0</td><td>Unavailable</td>") {
				t.Fatal("zero first delivery and unavailable spacing must remain distinct")
			}
			if got := strings.Contains(string(page), "<td>0</td>"); got != tc.show {
				t.Fatalf("numeric cells shown = %v, want %v", got, tc.show)
			}
			for _, want := range []string{tc.state, "missing counters", "Full evidence", "viewport"} {
				if !strings.Contains(string(page), want) {
					t.Errorf("missing %q", want)
				}
			}
			var out bytes.Buffer
			if err := writeTraceView(&out, result, false); err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(out.String(), "collector: partial") || !strings.Contains(out.String(), "Limit: missing counters") {
				t.Error(out.String())
			}
			out.Reset()
			if err := writeTraceView(&out, result, true); err != nil {
				t.Fatal(err)
			}
			want, err := json.MarshalIndent(result, "", "  ")
			if err != nil || out.String() != string(want)+"\n" {
				t.Fatal("machine output changed")
			}
		})
	}
}
