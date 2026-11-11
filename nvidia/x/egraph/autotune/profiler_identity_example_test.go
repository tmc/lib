package autotune_test

import (
	"encoding/json"
	"fmt"

	"github.com/tmc/lib/nvidia/x/egraph/autotune"
)

func ExampleOnlineCostModel_RecordObservation_scheduleIdentity() {
	m := autotune.NewOnlineCostModel()
	c := autotune.ScheduleCandidate{Name: "two-stage", Target: "sm_90a", Stages: 2}
	// Supplied example data, not a GPU measurement or source/device attestation.
	if err := m.RecordObservation("shape", c, autotune.StallProfile{}, autotune.RangeMetrics{DurationNS: 10000}); err != nil {
		fmt.Println(err)
		return
	}
	c.Stages = 3
	err := m.RecordObservation("shape", c, autotune.StallProfile{}, autotune.RangeMetrics{})
	fmt.Println("conflicting name rejected:", err != nil)
	c.Name = "three-stage"
	err = m.RecordObservation("shape", c, autotune.StallProfile{}, autotune.RangeMetrics{})
	fmt.Println("new name accepted:", err == nil)
	// Output:
	// conflicting name rejected: true
	// new name accepted: true
}

func ExampleOnlineCostModel_UnmarshalJSON_legacyCache() {
	data := []byte(`{"shapes":{"shape":{"has_observations":true,"candidates":{"a":{"candidate":{"name":"a","stages":3},"observations":2,"latency_observations":1,"ema_latency_us":10}}}}}`)
	original := string(data)
	var model autotune.OnlineCostModel
	err := json.Unmarshal(data, &model)
	fmt.Println("legacy cache rejected:", err != nil)
	fmt.Println("input retained:", string(data) == original)
	// Keep the old bytes and collect fresh observations into a new model;
	// do not manufacture a binding from the old final candidate.
	// Output:
	// legacy cache rejected: true
	// input retained: true
}
