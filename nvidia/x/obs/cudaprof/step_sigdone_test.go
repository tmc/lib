package cudaprof

import "testing"

func TestFinalizeOnSIGTERMIgnoresStaleWatcher(t *testing.T) {
	p := &StepProfiler{cfg: StepConfig{SuppressSIGTERMReraise: true}}
	current := make(chan struct{})
	p.sigDone = current
	p.finalizeOnSIGTERM(make(chan struct{}))
	if p.sigDone != current {
		t.Fatal("stale watcher stopped the current watcher")
	}
	if p.hasFinalized {
		t.Fatal("stale watcher finalized the profiler")
	}
}
