package main

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestCompareClockSamplesDoNotPredictDuration(t *testing.T) {
	status := func(startSM, stopSM uint32) map[string]any {
		s := phaseStatus(1000, 2000)
		var edges []any
		for i, sm := range []uint32{startSM, stopSM} {
			edges = append(edges, map[string]any{
				"sequence": i + 1, "timestamp": 1000 + i*1000,
				"edge": []string{"start", "stop"}[i], "api": []string{"cuProfilerStart", "cuProfilerStop"}[i],
				"gpu": map[string]any{
					"sampled_at": 1, "lag_nanos": 4000,
					"devices": []any{map[string]any{"index": 0, "sm_clock_mhz": sm}},
				},
			})
		}
		s["phase_receipt"].(map[string]any)["edges"] = edges
		return s
	}
	recs := []rec{{subtype: "kernel", name: "k", start: 1100, end: 1200}}
	c, err := compareCaptures(compareCapture(recs, status(1000, 2000)), compareCapture(recs, status(2000, 500)), nil, nil, compareOptions{phase: -1})
	if err != nil {
		t.Fatal(err)
	}
	if c.Base.WindowNanos != 1000 || c.Target.WindowNanos != 1000 || len(c.Ops) != 1 {
		t.Fatalf("work/window changed: base %+v, target %+v", c.Base, c.Target)
	}
	op := c.Ops[0]
	if op.BaseLaunches != 1 || op.TargetLaunches != 1 || op.BaseSummedNanos != 100 || op.TargetSummedNanos != 100 || op.BaseMedianNanos != 100 || op.TargetMedianNanos != 100 || op.DeltaMedianNanos != 0 {
		t.Fatalf("raw duration ratio is not 1: %+v", op)
	}
	want := []ClockRatio{{"start", 1000, 2000, 2}, {"stop", 2000, 500, 0.25}}
	if !reflect.DeepEqual(c.ClockRatios, want) {
		t.Fatalf("descriptive clock ratios = %+v, want %+v", c.ClockRatios, want)
	}
	var text bytes.Buffer
	if err := c.write(&text); err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	for _, output := range []string{text.String(), string(data)} {
		if strings.Contains(output, "device time differs by that ratio") {
			t.Error("edge sample was turned into a timing claim")
		}
		if !strings.Contains(output, "sampled conditions only; edge readings do not establish sustained clocks, latency scaling or a critical path") {
			t.Error("missing sampled-condition caveat")
		}
	}
	var decoded Comparison
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(decoded.ClockRatios, want) {
		t.Errorf("JSON clock ratios = %+v, want %+v", decoded.ClockRatios, want)
	}
}
