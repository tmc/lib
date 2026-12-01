package qwen35

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

// TestSelfOptLifecycleReceipt checks completed native evidence without starting CUDA.
func TestSelfOptLifecycleReceipt(t *testing.T) {
	dir := os.Getenv("QWEN35_SELFOPT_RECEIPT")
	if dir == "" {
		t.Skip("set QWEN35_SELFOPT_RECEIPT to the completed native run directory")
	}
	read := func(name string) []byte {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	decode := func(name string, out any) {
		t.Helper()
		if err := json.Unmarshal(read(name), out); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
	}

	var capture struct {
		Exit     *int   `json:"exit_code"`
		Success  bool   `json:"capture_success"`
		State    string `json:"run_completeness"`
		Finalize string `json:"finalize_trigger"`
		Records  int    `json:"activity_records"`
		Dropped  *int   `json:"dropped_records"`
	}
	decode("baseline.pprof.status.json", &capture)
	if capture.Exit == nil || *capture.Exit != 0 || !capture.Success || capture.State != "complete" || capture.Finalize != "exit_group" ||
		capture.Records <= 0 || capture.Dropped == nil || *capture.Dropped != 0 {
		t.Fatalf("incomplete or lossy capture: %+v", capture)
	}
	var advice advise.Report
	decode("baseline-advice.json", &advice)
	if !selfOptHotspot(&advice) {
		t.Fatal("advice lacks timed evidence for the owned projection")
	}
	if control := string(read("native-graph-test.log")); !strings.Contains(control, "--- PASS: TestSelfOptNativeGraph (") {
		t.Fatal("native refusal and restore control did not pass")
	}

	type result struct {
		Model  string  `json:"model"`
		Prompt []int   `json:"prompt_tokens"`
		Tokens []int   `json:"generated_tokens"`
		Rate   float64 `json:"decode_tok_s"`
		Graph  bool    `json:"cuda_graph"`
	}
	var baseline result
	var naturalRollback bool
	for _, arm := range []string{"A1", "B1", "B2", "A2"} {
		var got result
		decode(arm+".json", &got)
		if got.Model == "" || len(got.Prompt) == 0 || len(got.Tokens) != 64 || !got.Graph || got.Rate <= 0 {
			t.Fatalf("%s: incomplete model, token, graph or timing evidence", arm)
		}
		if arm == "A1" {
			baseline = got
		}
		if got.Model != baseline.Model || !slices.Equal(got.Prompt, baseline.Prompt) || !slices.Equal(got.Tokens, baseline.Tokens) {
			t.Fatalf("%s: model, prompt or greedy tokens differ", arm)
		}
		t.Logf("%s decode %.6f tok/s", arm, got.Rate)
		log := string(read(arm + ".stderr"))
		if arm[0] == 'A' {
			if strings.Contains(log, "qwen35 self-opt:") {
				t.Fatalf("%s: disabled arm entered self-opt", arm)
			}
			continue
		}
		naturalRollback = naturalRollback || hasSelfOptRollback(log)
	}
	if !naturalRollback {
		t.Fatal("no live admission followed by timing-triggered rollback")
	}
}

func hasSelfOptRollback(log string) bool {
	const prefix = "qwen35 self-opt: "
	staged := make(map[string]bool)
	admitted := make(map[string]bool)
	installed := make(map[string]bool)
	for line := range strings.SplitSeq(log, "\n") {
		_, event, ok := strings.Cut(line, prefix)
		if !ok {
			continue
		}
		fields := strings.Fields(event)
		if len(fields) < 3 {
			continue
		}
		ratio, _ := strconv.ParseFloat(strings.TrimPrefix(fields[2], "speedup="), 64)
		switch {
		case fields[0] == "staged" && strings.Contains(event, "ReductionChecked:true") &&
			strings.Contains(event, "LayoutEventsCTA0:"):
			digest, err := hex.DecodeString(strings.TrimPrefix(fields[len(fields)-1], "cubin="))
			staged[fields[1]] = err == nil && len(digest) == 32
		case fields[0] == "detached" && strings.HasPrefix(fields[1], "candidate=") && strings.HasSuffix(event, "error=<nil>"):
			name := strings.TrimPrefix(fields[1], "candidate=")
			// The engine logs the observed ratio rounded to four places.
			admitted[name] = staged[name] && ratio >= 1.02
		case fields[0] == "installed" && admitted[fields[1]] && ratio >= 1.02:
			installed[fields[1]] = true
		case fields[0] == "rolled" && fields[1] == "back" && installed[fields[2]] &&
			strings.Contains(event, "candidate regressed in an ABBA block"):
			return true
		}
	}
	return false
}

func TestSelfOptRollbackEvidence(t *testing.T) {
	const (
		stage   = "qwen35 self-opt: staged paired proof={ReductionChecked:true LayoutEventsCTA0:40} cubin=1010101010101010101010101010101010101010101010101010101010101010\n"
		admit   = "qwen35 self-opt: detached candidate=paired speedup=1.05 error=<nil>\n"
		install = "qwen35 self-opt: installed paired speedup=1.05\n"
		restore = "qwen35 self-opt: rolled back paired speedup=0.95 error=qwen35: self-opt candidate regressed in an ABBA block (0.90)\n"
	)
	for _, test := range []struct {
		name, log string
		want      bool
	}{
		{"live regression", stage + admit + install + restore, true},
		{"forced swap", stage + install + restore, false},
		{"unstaged", admit + install + restore, false},
		{"uninstalled", stage + admit + restore, false},
		{"out of order", stage + admit + restore + install, false},
		{"zero canary", stage + admit + install + strings.ReplaceAll(restore, "candidate regressed in an ABBA block", "degenerate canary input"), false},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := hasSelfOptRollback(test.log); got != test.want {
				t.Fatalf("rollback evidence = %v, want %v", got, test.want)
			}
		})
	}
}
