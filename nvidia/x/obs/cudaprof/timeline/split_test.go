package timeline

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
)

// TestSplitProcesses checks that a capture of several worker processes
// splits into one capture per generation with device work, each of whose
// timelines holds only that generation's activities.
func TestSplitProcesses(t *testing.T) {
	cap := obsjournaltest.Capture(map[string][]byte{
		// The launcher ran no CUDA.
		"capture.journal":                     obsjournaltest.NewProcess(10, 1).Finalize(),
		"worker-process-12-1-capture.journal": obsjournaltest.NewProcess(12, 1).Activity("kernel", 1, 300, 400, 1).Finalize(),
		"worker-process-11-1-capture.journal": obsjournaltest.NewProcess(11, 1).Activity("kernel", 0, 100, 200, 1).Activity("kernel", 0, 250, 260, 2).Finalize(),
	}, obsjournaltest.CompleteStatus())
	got, err := SplitProcesses(cap)
	if err != nil {
		t.Fatal(err)
	}
	type want struct {
		process uint64
		devices []uint32
		events  int
	}
	wants := []want{{11, []uint32{0}, 2}, {12, []uint32{1}, 1}}
	if len(got) != len(wants) {
		t.Fatalf("got %d processes, want %d", len(got), len(wants))
	}
	for i, w := range wants {
		p := got[i]
		if p.Process != w.process || p.Generation != 1 || !slices.Equal(p.Devices, w.devices) {
			t.Errorf("process %d: got pid %d generation %d devices %v, want pid %d devices %v", i, p.Process, p.Generation, p.Devices, w.process, w.devices)
		}
		streams, _ := Events(p.Capture)
		n := 0
		for _, evs := range streams {
			n += len(evs)
		}
		if n != w.events {
			t.Errorf("pid %d: timeline has %d events, want %d", p.Process, n, w.events)
		}
	}
	if _, ok := cap.Files["worker-process-12-1-capture.journal"]; !ok {
		t.Error("split modified the original capture's files")
	}
}

func TestSplitProcessesRefusesMixedJournal(t *testing.T) {
	mixed := append(obsjournaltest.NewProcess(61, 1).Kernel(70, 80, 5).Finalize(),
		obsjournaltest.NewProcess(61, 2).Kernel(90, 95, 6).Finalize()...)
	cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": mixed}, obsjournaltest.CompleteStatus())
	_, err := SplitProcesses(cap)
	if err == nil || !strings.Contains(err.Error(), "more than one process generation") {
		t.Fatalf("SplitProcesses = %v, want a refusal of the mixed journal", err)
	}
}
