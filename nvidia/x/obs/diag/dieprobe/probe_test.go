package dieprobe

import (
	"slices"
	"testing"
)

func TestArmOrder(t *testing.T) {
	for process := range 3 {
		order := armOrder(process)
		for i := 0; i < len(order); i += 4 {
			if order[i] != order[i+3] || order[i+1] != order[i+2] || order[i] == order[i+1] {
				t.Fatalf("process %d does not alternate arms: %v", process, order)
			}
		}
	}
}

func TestAddProcesses(t *testing.T) {
	run := func(a, b float64) receipt {
		return receipt{DomainCount: 2, Measurements: []measurement{{Workload: "chase", Layout: "near", Unit: "ns", Samples: []float64{a, b}}}}
	}
	runs := []receipt{run(1, 3), run(4, 6), run(7, 9)}
	got, err := addProcesses(runs)
	if err != nil {
		t.Fatal(err)
	}
	if m := got.Measurements[0]; m.Median != 5 || !slices.Equal(m.ProcessMedians, []float64{2, 5, 8}) {
		t.Fatalf("measurement = %+v", m)
	}
	if _, err := addProcesses(runs[:2]); err == nil {
		t.Fatal("accepted two processes")
	}
	runs[1].Measurements[0].Samples[0] = 0
	if _, err := addProcesses(runs); err == nil {
		t.Fatal("accepted a zero timing")
	}
}

func TestNullDrift(t *testing.T) {
	r := receipt{DomainCount: 2, Measurements: []measurement{
		{Workload: "chase", Layout: "domain-0/same-die", Bytes: 65536, ProcessMedians: []float64{100, 100, 100}},
		{Workload: "chase", Layout: "domain-0/same-die-null", Bytes: 65536, ProcessMedians: []float64{101, 99, 104}},
	}}
	if err := nullDrift(r, 0.05); err != nil {
		t.Fatal(err)
	}
	r.Measurements[1].ProcessMedians[1] = 120
	if err := nullDrift(r, 0.05); err == nil {
		t.Fatal("emitted record despite null drift")
	}
	r.DomainCount = 1
	if err := nullDrift(r, 0.05); err == nil {
		t.Fatal("admitted a single-domain record")
	}
}
