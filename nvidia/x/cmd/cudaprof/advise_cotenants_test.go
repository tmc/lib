package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

// idleJournal is a capture timeline busy for a tenth of its span, which
// advise reports as capture-idle.
func idleJournal() []byte {
	b := newJournalBuilder()
	start := uint64(10_000)
	for i := uint32(1); i <= 20; i++ {
		b.kernel(start, start+1_000, i)
		b.api(start-3_000, start-2_000, i)
		start += 10_000
	}
	return b.finalize()
}

func TestAdviseCotenants(t *testing.T) {
	neighbour := cudaprof.IsolationObservation{Process: cudaprof.Process{Host: "host", PID: 4242, Start: "boot:456"}, GPU: "GPU-a", First: 1_500_000, Last: 1_500_000}
	for _, tt := range []struct {
		name    string
		outside []cudaprof.IsolationObservation
		state   string
		noted   bool
	}{
		{"none", nil, "none", false},
		{"present", []cudaprof.IsolationObservation{neighbour}, "present", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			status, files := cotenantCapture(t, tt.outside, nil)
			files["capture.journal"] = idleJournal()
			path := filepath.Join(t.TempDir(), "capture.pprof")
			f, err := os.Create(path)
			if err != nil {
				t.Fatal(err)
			}
			if err := cudaprof.Write(f, testCapture(files, status)); err != nil {
				t.Fatal(err)
			}
			f.Close()
			out := captureStdout(t, func() error { return runAdviseCommand([]string{"--format=json", path}) })
			var r advise.Report
			if err := json.Unmarshal([]byte(out), &r); err != nil {
				t.Fatalf("decode advise JSON: %v", err)
			}
			if r.Cotenants == nil || r.Cotenants.State != tt.state {
				t.Fatalf("advise cotenants = %+v, want %s", r.Cotenants, tt.state)
			}
			idle := 0
			for _, it := range r.Items {
				if it.Rule != "capture-idle" {
					continue
				}
				idle++
				if got := strings.Contains(it.Finding, "pid 4242 on GPU-a"); got != tt.noted {
					t.Errorf("capture-idle names the co-tenant: %v, want %v:\n%s", got, tt.noted, it.Finding)
				}
			}
			if idle == 0 {
				t.Fatal("no capture-idle finding: the fixture tests nothing")
			}
		})
	}
}
