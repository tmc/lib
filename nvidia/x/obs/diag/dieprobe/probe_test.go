package dieprobe

import (
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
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
		return receipt{DomainCountReported: true, DomainCount: 2, Measurements: []measurement{{Workload: "chase", Layout: "near", Unit: "ns", Samples: []float64{a, b}}}}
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
	r := receipt{DomainCountReported: true, DomainCount: 2, Measurements: []measurement{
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

type domainAttribute func(driver.DeviceAttribute) (int32, error)

func (f domainAttribute) Attribute(a driver.DeviceAttribute) (int32, error) { return f(a) }

func TestReadDomainCount(t *testing.T) {
	for _, tt := range []struct {
		name     string
		n        int32
		result   error
		reported bool
		wantErr  bool
	}{
		{"unreported", 0, driver.ErrInvalidValue, false, false},
		{"unsupported", 0, driver.ErrNotSupported, false, false},
		{"reported zero", 0, nil, true, false},
		{"reported two", 2, nil, true, false},
		{"failed", 0, errors.New("driver failure"), false, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			n, reported, err := readDomainCount(domainAttribute(func(a driver.DeviceAttribute) (int32, error) {
				if a != driver.DevAttrLocalityDomainCount {
					t.Fatalf("queried %v", a)
				}
				return tt.n, tt.result
			}))
			if n != int(tt.n) || reported != tt.reported || (err != nil) != tt.wantErr {
				t.Fatalf("got (%d, %t, %v)", n, reported, err)
			}
		})
	}
}

func TestUnreportedSmokeReceipt(t *testing.T) {
	r := receipt{SMs: [][]uint32{{2, 7}}}
	if err := nullDrift(r, 0.05); err == nil {
		t.Fatal("unreported count admitted for per-domain measurements")
	}
	smoke, err := smokeReceipt(r)
	if err != nil {
		t.Fatal(err)
	}
	smoke, err = addProcesses([]receipt{smoke, smoke, smoke})
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(smoke)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(b, &fields); err != nil {
		t.Fatal(err)
	}
	if string(fields["domain_count_reported"]) != "false" || string(fields["smoke_sm_count"]) != "2" {
		t.Fatalf("unexpected smoke JSON: %s", b)
	}
	for _, field := range []string{"sm_ids", "green_sm_ids", "measurements", "fabric_by_process"} {
		if _, ok := fields[field]; ok {
			t.Errorf("smoke JSON contains %q", field)
		}
	}
	r.Measurements = []measurement{{}}
	if _, err := smokeReceipt(r); err == nil {
		t.Fatal("smoke accepted per-domain measurements")
	}
}
