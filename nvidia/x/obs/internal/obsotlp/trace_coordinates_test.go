package obsotlp_test

import (
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsotlp"
	"testing"
)

func TestIKETThreeDimensionalCoordinates(t *testing.T) {
	tr := &iket.Trace{StringTable: []string{"attention"}, LocationTable: []iket.Location{{CTAID: [3]int{3, 7, 2}, WarpID: 1}}, Launches: []iket.Launch{{KernelName: "ServeAttention8", Ranges: []iket.Range{{RangeNameIdx: 0, WarpLocIdxs: []int{0}, StartTs: 100, EndTs: 200}}}}}
	raw, err := json.Marshal(tr)
	if err != nil {
		t.Fatal(err)
	}
	for _, src := range []any{tr, raw} {
		spans, _, err := obsotlp.IKETChildSpans(obsotlp.DeterministicTraceID("test"), obsotlp.DeterministicSpanID("kernel"), src, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		if len(spans) != 1 {
			t.Fatal(len(spans))
		}
		for k, want := range map[string]int{"cta_x": 3, "cta_y": 7, "cta_z": 2, "block_id": 3} {
			if spans[0].Attrs[k] != want {
				t.Fatalf("%T %s=%v want %d", src, k, spans[0].Attrs[k], want)
			}
		}
	}
	legacy := &obsotlp.IKETTrace{RegionTable: map[int]string{0: "attention"}, LocationTable: map[int]obsotlp.IKETLocation{0: {Block: 3}}, Launches: map[string]obsotlp.IKETLaunch{"0": {KernelName: "ServeAttention8", Ranges: []obsotlp.IKETRange{{LocationID: 0, StartTs: 100, EndTs: 200, RegionID: 0}}}}}
	spans, _, err := obsotlp.IKETChildSpans(obsotlp.DeterministicTraceID("test"), obsotlp.DeterministicSpanID("kernel"), legacy, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := spans[0].Attrs["cta_y"]; ok {
		t.Fatal("missing y coordinate became measured row zero")
	}
}
