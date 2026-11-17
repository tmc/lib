package timeline

import (
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"testing"
)

// TestDecodeJournalProcess checks that each journal's summary names the
// process generation whose records it holds, so that an activity's Journal
// leads to its process, and that a journal holding two generations' records
// names neither.
func TestDecodeJournalProcess(t *testing.T) {
	two := append(obsjournaltest.NewProcess(51, 2).Kernel(30, 40, 3).Finalize(),
		obsjournaltest.NewProcess(52, 1).Kernel(50, 60, 4).Finalize()...)
	// One pid loaded twice is two generations.
	reloaded := append(obsjournaltest.NewProcess(61, 1).Kernel(70, 80, 5).Finalize(),
		obsjournaltest.NewProcess(61, 2).Kernel(90, 95, 6).Finalize()...)
	got, err := Decode(map[string][]byte{
		"capture.journal":                     obsjournaltest.NewProcess(41, 1).Kernel(10, 20, 1).Finalize(),
		"worker-process-42-7-capture.journal": obsjournaltest.NewProcess(42, 7).Kernel(100, 200, 2).Finalize(),
		"worker-two-capture.journal":          two,
		"worker-reloaded-capture.journal":     reloaded,
	}, MaxRecords, 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	type id struct{ process, generation uint64 }
	want := map[string]id{
		"capture.journal":                     {41, 1},
		"worker-process-42-7-capture.journal": {42, 7},
		"worker-two-capture.journal":          {},
		"worker-reloaded-capture.journal":     {},
	}
	if len(got.Journals) != len(want) {
		t.Fatalf("decoded %d journals, want %d", len(got.Journals), len(want))
	}
	for _, j := range got.Journals {
		if w, ok := want[j.Name]; !ok || (id{j.Process, j.Generation}) != w {
			t.Errorf("journal %s: process %d generation %d, want %+v", j.Name, j.Process, j.Generation, w)
		}
	}
	// The activity of pid 42 is found through its journal.
	process := make(map[string]uint64)
	for _, j := range got.Journals {
		process[j.Name] = j.Process
	}
	for _, a := range got.Activities {
		if a.Correlation == 2 && process[a.Journal] != 42 {
			t.Errorf("activity with correlation 2 is in journal %s of process %d, want 42", a.Journal, process[a.Journal])
		}
	}
}
