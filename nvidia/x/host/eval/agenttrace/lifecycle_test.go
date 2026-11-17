package agenttrace

import (
	"bytes"
	"fmt"
	"sync"
	"testing"
)

// TestLifecycleTimeOrder checks that events emitted concurrently are
// written in time order: the scorer takes the window start from the
// first line, so an event stamped earlier but written later would fall
// outside the window.
func TestLifecycleTimeOrder(t *testing.T) {
	var buf bytes.Buffer
	w := NewLifecycleWriter(&buf, "test", 8)
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range 500 {
				req := &lifecycleRequest{ExperimentRequestID: fmt.Sprintf("r%d-%d", g, i)}
				w.emit("CLIENT_ADMIT", req, map[string]any{"warmup": false, "pad": bytes.Repeat([]byte{'x'}, i%64)})
			}
		}()
	}
	wg.Wait()
	if err := w.Err(); err != nil {
		t.Fatal(err)
	}
	evs, err := ReadLifecycle(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if len(evs) != 8*500 {
		t.Fatalf("read %d events, want %d", len(evs), 8*500)
	}
	for i := 1; i < len(evs); i++ {
		if evs[i].TsNs < evs[i-1].TsNs {
			t.Fatalf("line %d (ts %d) is earlier than line %d (ts %d)", i+1, evs[i].TsNs, i, evs[i-1].TsNs)
		}
	}
}
