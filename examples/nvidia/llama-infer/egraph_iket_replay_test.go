package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// TestEgraphIKETReplay checks that a decode step priced as replayed, with
// the L2 size read from the device and a measured L2 rate, is priced at
// that rate only when the step's bytes fit in L2, and says which level it
// chose and why.
func TestEgraphIKETReplay(t *testing.T) {
	probed := func(bytes int64) cudadevicetable.Profile {
		p := mustProfile(t, "GB10")
		p.L2Bytes = cudadevicetable.Value{Value: bytes, Source: cudadevicetable.Probed, Instrument: "DevAttrL2CacheSize"}
		return p
	}
	// predicted returns the step span's memory level and the kernel
	// spans' predicted times, in order.
	predicted := func(t *testing.T, opt egraphOptions) (string, string, []int64) {
		t.Helper()
		cfg := llama32_1B
		opt.Attn, opt.AttnSplits, opt.IKET = true, -1, true
		eg := newBoundIKETDecoder(t, &cfg, opt)
		ik := eg.ik
		ik.traceID = egraphSpanID("test", "trace", 0)
		ts, err := ik.timings(eg, fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 + uint64(i)*10 }))
		if err != nil {
			t.Fatal(err)
		}
		var level, reason string
		var ns []int64
		for _, s := range ik.spans(eg, 0, 9, ts) {
			switch s.Attrs["span_kind"] {
			case cudaotlp.SpanKindStep:
				level, _ = s.Attrs["egraph.memory_level"].(string)
				reason, _ = s.Attrs["egraph.memory_level_reason"].(string)
			case cudaotlp.SpanKindKernel:
				if s.Attrs["kernel.category"] == "egraph_generated" {
					n, _ := s.Attrs["egraph.predicted_ns"].(int64)
					ns = append(ns, n)
				}
			}
		}
		return level, reason, ns
	}
	_, _, first := predicted(t, egraphOptions{Profile: probed(24 << 20)})
	if len(first) == 0 {
		t.Fatal("no generated kernel span carries a predicted time")
	}
	tests := []struct {
		name   string
		l2     int64
		level  string
		reason string
		faster bool // every kernel predicted faster than a first pass
	}{
		{"step over L2", 24 << 20, cudalower.LevelDRAM, "over the L2 capacity of 25165824", false},
		{"step within L2", 1 << 40, cudalower.LevelL2, "within the L2 capacity", true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			level, reason, ns := predicted(t, egraphOptions{Profile: probed(tt.l2), L2GBps: 1e6})
			if level != tt.level || !strings.Contains(reason, tt.reason) {
				t.Errorf("step priced at %q (%q), want %q (%q)", level, reason, tt.level, tt.reason)
			}
			if len(ns) != len(first) {
				t.Fatalf("%d predicted kernels, want %d", len(ns), len(first))
			}
			for i := range ns {
				if tt.faster && ns[i] >= first[i] {
					t.Errorf("kernel %d: %d ns replayed, not less than %d ns in a first pass", i, ns[i], first[i])
				}
				if !tt.faster && ns[i] != first[i] {
					t.Errorf("kernel %d: %d ns, want the first pass's %d ns", i, ns[i], first[i])
				}
			}
		})
	}
}

// TestEgraphIKETReplayNeedsProbedL2 checks that an L2 rate without an L2
// size read from this device is refused, not priced with the datasheet's,
// which for GB10 was probed on another host.
func TestEgraphIKETReplayNeedsProbedL2(t *testing.T) {
	ik := newEgraphIKET(mustProfile(t, "GB10"), egraphIKETDelay{})
	if err := ik.replay(1000); err == nil || !strings.Contains(err.Error(), "no L2 size read from the device") {
		t.Errorf("replay with a datasheet L2 size: error %v", err)
	}
}
