package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

// adviseHistoryEnv names the directory holding the recorded captures of
// advise's historical harmful cases. The captures are too large for git;
// their digests are pinned below, so a different file fails instead of
// passing. With CUDAPROF_ADVISE_HISTORY_REQUIRED=1 an unset directory
// fails instead of skipping, so a run that must replay the cases cannot
// pass by skipping them.
const adviseHistoryEnv = "CUDAPROF_ADVISE_HISTORY"

// TestAdviseHistoricalHarm replays advise on the recorded captures behind
// three findings that misled readers, each since fixed. Each assertion was
// checked to fail with its fix semantically reverted; the commits no longer
// revert cleanly, because the code they changed has moved.
func TestAdviseHistoricalHarm(t *testing.T) {
	dir := os.Getenv(adviseHistoryEnv)
	if dir == "" {
		if os.Getenv(adviseHistoryEnv+"_REQUIRED") == "1" {
			t.Fatalf("%s is required", adviseHistoryEnv)
		}
		t.Skipf("%s not set; these cases need the recorded ds4 captures", adviseHistoryEnv)
	}
	tests := []struct {
		name    string
		fix     string
		capture string
		sha256  string
		check   func(*testing.T, *advise.Report)
	}{
		{
			// advise read only the pprof projection, which has no
			// timestamps, and told the reader to re-capture a capture whose
			// journal held them.
			name:    "unread journal",
			fix:     "bb9daa299",
			capture: "go_prefill.pprof",
			sha256:  "e50b1a1ffd91ad5cb59245732c1934e24810adae89878ac481cb935e28283d0e",
			check: func(t *testing.T, r *advise.Report) {
				if n := countRule(r, "unmeasured-sequence"); n != 0 {
					t.Errorf("%d unmeasured-sequence findings: advise says the duty cycle is unmeasured on a capture whose journal measures it", n)
				}
				if countRule(r, "opaque-duty")+countRule(r, "capture-idle") == 0 {
					t.Error("no duty-cycle finding (opaque-duty or capture-idle): the journal was not read")
				}
			},
		},
		{
			// On a ds4 capture at 24% duty the ranking sent readers to
			// micro-kernel batching; the oracle launched 48% more kernels
			// and was faster. The original Go capture is not retained; the
			// C oracle's prefill capture, at 27.4% duty, stands in for it.
			name:    "low duty ranking",
			fix:     "cd567a9f8",
			capture: "c_prefill.pprof",
			sha256:  "04a51322a4391327c37c99d1c7635fa304bab05a1a146693fcef4423f63b332c",
			check: func(t *testing.T, r *advise.Report) {
				for _, it := range r.Items {
					if it.Location.Kernel != "" {
						t.Fatalf("kernel finding %s on %q ranks above any statement of the device's busy share", it.Rule, it.Location.Kernel)
					}
					if it.Rule == "capture-idle" && it.Severity == advise.SeverityReadFirst && it.ShareOfProfile > 0 && it.ShareOfProfile < 50 {
						return
					}
				}
				t.Fatal("no Read-first capture-idle finding states the busy share below 50%")
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(dir, tt.capture)
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			sum := sha256.Sum256(data)
			if got := hex.EncodeToString(sum[:]); got != tt.sha256 {
				t.Fatalf("%s: sha256 %s, want %s", tt.capture, got, tt.sha256)
			}
			out := captureStdout(t, func() error { return runAdviseCommand([]string{"--format=json", path}) })
			var r advise.Report
			if err := json.Unmarshal([]byte(out), &r); err != nil {
				t.Fatalf("decode advise JSON: %v", err)
			}
			tt.check(t, &r)
		})
	}
}

func countRule(r *advise.Report, rule string) int {
	n := 0
	var walk func([]advise.Item)
	walk = func(items []advise.Item) {
		for _, it := range items {
			if it.Rule == rule {
				n++
			}
			walk(it.Patterns)
		}
	}
	walk(r.Items)
	return n
}
