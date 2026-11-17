package smtopology

import (
	"bytes"
	"strings"
	"testing"
	"time"
)

// testRecord returns a valid record of a 48 SM device whose neighbours
// are coupled.
func testRecord(t *testing.T) Record {
	t.Helper()
	m := Reduce(synthetic(48, 3, 0.01, func(v, i int) float64 {
		if v/2 == i/2 {
			return 2
		}
		return 1
	}), "x")
	date := time.Date(2026, 11, 12, 0, 0, 0, 0, time.UTC)
	measured := Provenance{Source: "measured", Instrument: "smt_icache", Date: date, Commit: "0123abc", Raw: "samples.jsonl"}
	l := Summarize(m)
	l.Level, l.Footprint, l.Unit, l.Provenance = "x", 200000, "device ns per pass", measured
	return Record{
		Version: RecordVersion, Scope: MachineScope,
		Conditions: Conditions{CUDADriver: 13050, NVRTC: "13.0", Platform: "linux/arm64", Processes: 3},
		Devices: []DeviceRecord{{
			Index: 0, Scope: Scope,
			Device: Device{Name: "Test Device", ComputeCapability: "12.1", Architecture: "sm_121", SMs: 48, Provenance: Provenance{Source: "driver", Instrument: "cuDeviceGetName", Date: date}},
			Resources: []Resource{{
				Name: ICache, Unit: "sm", Method: "two blocks", Levels: []Level{l},
				Limits: []Limit{FindLimit(Pair{0, 1}, []int{200000}, []Matrix{m})},
			}},
			Placement: &Placement{Order: make([]int, 48), Launches: 10, Same: 10, Provenance: measured},
			Green:     &Green{MinPartition: 2, Alignment: 2, Provenance: Provenance{Source: "driver", Instrument: "cuDeviceGetDevResource", Date: date}},
			Values: []UnitValues{{
				Name: "l2 hit load", Unit: "sm", ValueUnit: "device ns per load", Method: "a chain", Provenance: measured,
				Values: []UnitValue{{Unit: 0, N: 10, Spread: Spread{Median: 120, Min: 119, Max: 121}}, {Unit: 1, N: 10, Spread: Spread{Median: 140, Min: 140, Max: 140}}},
			}},
			NotMeasured: []string{"launch landing gap per SM"},
		}},
	}
}

func TestRecordRoundTrip(t *testing.T) {
	r := testRecord(t)
	r.Devices[0].Resources[0].Limits[0].What = "a pair"
	r.Devices[0].Resources[0].Limits[0].Provenance = r.Devices[0].Resources[0].Levels[0].Provenance
	data, err := r.Encode()
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeRecord(data)
	if err != nil {
		t.Fatal(err)
	}
	again, err := got.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(data, again) {
		t.Errorf("record changed in a round trip:\n%s\n%s", data, again)
	}
	if l := got.Devices[0].Resources[0].Levels[0]; len(l.Sets) != 24 || l.Coupled != 48 || l.ControlsHit != 48 {
		t.Errorf("decoded level has %d sets from %d coupled pairs, %d controls hit", len(l.Sets), l.Coupled, l.ControlsHit)
	}
	if lim := got.Devices[0].Resources[0].Limits[0]; lim.Above != 200000 || lim.Below != 0 {
		t.Errorf("limit %+v", lim)
	}
	for _, scope := range []string{MachineScope, Scope} {
		if !strings.Contains(string(data), `"scope": "`+scope+`"`) {
			t.Errorf("the encoded record does not say %q", scope)
		}
	}
	// A second device is a second entry, not a change of shape.
	second := r.Devices[0]
	second.Index = 1
	r.Devices = append(r.Devices, second)
	if _, err := r.Encode(); err != nil {
		t.Errorf("two devices: %v", err)
	}
	r.Devices[1].Index = 0
	if _, err := r.Encode(); err == nil {
		t.Error("Encode accepted two devices with one index")
	}
}

func TestDecodeRecordStrict(t *testing.T) {
	r := testRecord(t)
	r.Devices[0].Resources[0].Limits = nil
	good, err := r.Encode()
	if err != nil {
		t.Fatal(err)
	}
	edit := func(old, new string) []byte {
		if !bytes.Contains(good, []byte(old)) {
			t.Fatalf("record lacks %q", old)
		}
		return bytes.Replace(good, []byte(old), []byte(new), 1)
	}
	tests := []struct {
		name string
		data []byte
		want string
	}{
		{"unknown field", edit(`"scope":`, `"gpus": 8, "scope":`), "unknown field"},
		{"unknown nested field", edit(`"sms": 48,`, `"sms": 48, "dies": 2,`), "unknown field"},
		{"trailing data", append(bytes.Clone(good), "{}"...), "data after the record"},
		{"other version", edit(`"version": 1`, `"version": 2`), "version 2"},
		{"other scope", edit(Scope, "valid for every device of this model"), "scope"},
		{"other machine scope", edit(MachineScope, "valid for every machine"), "scope"},
		{"no commit", edit(`"commit": "0123abc",`, ``), "commit"},
		{"no raw file", edit(`"raw": "samples.jsonl"`, `"raw": ""`), "raw file"},
		{"SM in two sets", edit("\"sets\": [\n\t\t\t\t\t\t\t\t[\n\t\t\t\t\t\t\t\t\t0,\n\t\t\t\t\t\t\t\t\t1", "\"sets\": [\n\t\t\t\t\t\t\t\t[\n\t\t\t\t\t\t\t\t\t2,\n\t\t\t\t\t\t\t\t\t1"), "two sets"},
		{"value for an SM the device lacks", edit(`"unit": 1,`, `"unit": 48,`), "unit 48"},
		{"value out of order", edit(`"median": 120,`, `"median": 118,`), "values"},
		{"no green alignment", edit(`"sm_coscheduled_alignment": 2`, `"sm_coscheduled_alignment": 0`), "green"},
		{"short placement", edit(`"launches_same": 10`, `"launches_same": 11`), "placement"},
		{"threshold below one", edit(`"threshold": 1.0`, `"threshold": 0.0`), "threshold"},
		{"more coupled than measured", edit(`"coupled": 48`, `"coupled": 4800`), "coupled"},
		{"not JSON", []byte("{"), "decode record"},
	}
	for _, tt := range tests {
		_, err := DecodeRecord(tt.data)
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: error %v, want one containing %q", tt.name, err, tt.want)
		}
	}
	if _, err := DecodeRecord(good); err != nil {
		t.Errorf("the unedited record: %v", err)
	}
}

func TestValidateEmptyLevel(t *testing.T) {
	r := testRecord(t)
	r.Devices[0].Resources[0].Limits = nil
	l := &r.Devices[0].Resources[0].Levels[0]
	// Nothing coupled is a result: an empty list of sets, not a missing one.
	l.Sets, l.Nested, l.Coupled = [][]int{}, nil, 0
	if err := r.Validate(); err != nil {
		t.Errorf("a level with nothing coupled: %v", err)
	}
	l.Sets = nil
	if err := r.Validate(); err == nil {
		t.Error("Validate accepted a level with no list of sets")
	}
	// Values alone are a record; a device with neither is not.
	r.Devices[0].Resources = nil
	if err := r.Validate(); err != nil {
		t.Errorf("a device with values and no resource: %v", err)
	}
	r.Devices[0].Values = nil
	if err := r.Validate(); err == nil {
		t.Error("Validate accepted a device with no resource and no values")
	}
	r.Devices = nil
	if err := r.Validate(); err == nil {
		t.Error("Validate accepted a record with no device")
	}
}

func TestFindLimit(t *testing.T) {
	at := func(ratio float64) Matrix {
		return Matrix{Units: 2, Cells: map[Pair]Cell{{0, 1}: {N: 1, Ratio: Spread{Median: ratio}, Null: Spread{Median: 1.01}}}}
	}
	// Footprints out of order; the threshold is 1.03 throughout.
	l := FindLimit(Pair{0, 1}, []int{300, 100, 200, 400}, []Matrix{at(1.5), at(1.0), at(1.02), at(2)})
	if l.Below != 200 || l.Above != 300 || len(l.Ratios) != 4 {
		t.Errorf("limit %+v, want uncoupled at 200 and coupled at 300", l)
	}
	if l := FindLimit(Pair{0, 1}, []int{100, 200}, []Matrix{at(1), at(1.01)}); l.Above != 0 || l.Below != 200 {
		t.Errorf("never coupled: %+v", l)
	}
	if l := FindLimit(Pair{1, 0}, []int{100}, []Matrix{at(2)}); len(l.Ratios) != 0 {
		t.Errorf("an unmeasured pair has points: %+v", l)
	}
}
