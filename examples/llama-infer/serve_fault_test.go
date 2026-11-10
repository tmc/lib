//go:build faultbench && !llamaaot && !tpu

package main

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/faultbench"
)

func TestServeFaultSource(t *testing.T) {
	src := serveCompileSource()
	got, err := serveFaultSource(src)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(got, "\n") != strings.Count(src, "\n") {
		t.Error("the hold added lines; kernel line numbers moved")
	}
	if strings.Count(got, "__device__ unsigned long long serve_hold_ns;") != 1 {
		t.Error("serve_hold_ns is not defined once")
	}
	if a, b := strings.Count(got, "__global__"), strings.Count(src, "__global__"); a != b {
		t.Errorf("%d kernels, want %d", a, b)
	}
	for _, name := range serveHoldKernels {
		sig := `extern "C" __global__ void ` + name + "("
		body := got[strings.Index(got, sig):]
		body = body[strings.Index(body, "{")+1:]
		if !strings.HasPrefix(body, " serve_hold();") {
			t.Errorf("%s does not hold first: %.60q", name, body)
		}
	}
	// The hold must be defined before its first use.
	if strings.Index(got, "serve_hold_ns;") > strings.Index(got, " serve_hold();") {
		t.Error("serve_hold used before it is defined")
	}
	if _, err := serveFaultSource(strings.Replace(src, "ServeSwiGLUFP8(", "ServeSwiGLUF8(", 1)); err == nil {
		t.Error("source without ServeSwiGLUFP8 patched")
	}
}

func TestParseServeFaults(t *testing.T) {
	tests := []struct {
		name string
		data string
		ok   bool
	}{
		{"empty", `{}`, true},
		{"spin", `{"faultbench_spin_ns":20000}`, true},
		{"unknown field", `{"faultbench_spin":1}`, false},
		{"negative", `{"faultbench_sync_every":-1}`, false},
		{"not json", `spin`, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := parseServeFaults([]byte(tt.data)); (err == nil) != tt.ok {
				t.Errorf("parseServeFaults(%s) = %v, want ok %v", tt.data, err, tt.ok)
			}
		})
	}
}

// TestServeFaultHooks checks each hook against the hook file the planter
// writes for its fault, and that the other hooks stay off.
func TestServeFaultHooks(t *testing.T) {
	load := func(f faultbench.Fault) *serveFaults {
		t.Helper()
		data, err := json.Marshal(faultbench.HookFor(f))
		if err != nil {
			t.Fatal(err)
		}
		s, err := parseServeFaults(data)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	syncs := func(s *serveFaults, n int) (due []int) {
		for i := 1; i <= n; i++ {
			if s.syncDue() {
				due = append(due, i)
			}
		}
		return due
	}
	for _, f := range []faultbench.Fault{{Class: faultbench.NoFault}, {Class: faultbench.L2Neighbour, Size: 48}, {Class: faultbench.DelayedKernel, Size: 5000}} {
		s := load(f)
		if s.recapture(8) || len(syncs(s, 8)) != 0 || s.promptRows(512) != 512 {
			t.Errorf("%v changed serving outside the hold", f)
		}
	}
	if s := load(faultbench.Fault{Class: faultbench.LazyCapture, Size: 8}); !s.recapture(8) || s.recapture(16) || s.recapture(4) {
		t.Error("lazy-capture/8 recaptures the wrong rows")
	}
	if got := syncs(load(faultbench.Fault{Class: faultbench.ExtraSync, Size: 4}), 9); len(got) != 2 || got[0] != 4 || got[1] != 8 {
		t.Errorf("extra-sync/4 synced on steps %v, want [4 8]", got)
	}
	if got := syncs(load(faultbench.Fault{Class: faultbench.ExtraSync, Size: 1}), 3); len(got) != 3 {
		t.Errorf("extra-sync/1 synced on steps %v, want every step", got)
	}
	s := load(faultbench.Fault{Class: faultbench.WrongChunk, Size: 128})
	if s.promptRows(512) != 128 || s.promptRows(100) != 100 {
		t.Errorf("wrong-chunk/128 gives %d and %d, want 128 and 100", s.promptRows(512), s.promptRows(100))
	}
	if load(faultbench.Fault{Class: faultbench.DelayedKernel, Size: 5000}).hook.SpinNanos != 5000 {
		t.Error("delayed-kernel/5000 does not hold 5000 ns")
	}
	var none *serveFaults
	if none.recapture(8) || none.syncDue() || none.promptRows(7) != 7 || none.setHold(nil) != nil {
		t.Error("nil faults plant something")
	}
}
