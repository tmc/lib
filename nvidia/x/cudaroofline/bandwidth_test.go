package cudaroofline

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// testBandwidthRecord is a constructed GB10 record: 48 SMs, a k-SM sweep in
// groups of 8, and two bytes-in-flight settings on the full device.
func testBandwidthRecord() BandwidthRecord {
	return BandwidthRecord{
		Version:      BandwidthRecordVersion,
		Host:         "spark-test",
		Device:       "NVIDIA GB10",
		Architecture: "sm_121",
		Residency:    DeviceResident,
		Driver:       13000,
		Commit:       "0123456789abcdef0123456789abcdef01234567",
		Date:         time.Date(2026, 11, 10, 12, 0, 0, 0, time.UTC),
		Method:       "constructed test record",
		TotalSMs:     48,
		BufferBytes:  4 << 30,
		GBps:         200,
		Sweep: []BandwidthPoint{
			{SMs: 8, BytesInFlightPerSM: 65536, Runs: 5, MinGBps: 100, MedianGBps: 110, MaxGBps: 112},
			{SMs: 16, BytesInFlightPerSM: 65536, Runs: 5, MinGBps: 180, MedianGBps: 192, MaxGBps: 195},
			{SMs: 32, BytesInFlightPerSM: 65536, Runs: 5, MinGBps: 196, MedianGBps: 198, MaxGBps: 199},
			{SMs: 48, BytesInFlightPerSM: 32768, Runs: 5, MinGBps: 190, MedianGBps: 195, MaxGBps: 196},
			{SMs: 48, BytesInFlightPerSM: 65536, Runs: 5, MinGBps: 198, MedianGBps: 200, MaxGBps: 201},
		},
	}
}

func TestBandwidthRecordValidate(t *testing.T) {
	if err := testBandwidthRecord().Validate(); err != nil {
		t.Fatalf("valid record: %v", err)
	}
	for _, tt := range []struct {
		name   string
		mutate func(*BandwidthRecord)
		want   string
	}{
		{"version", func(r *BandwidthRecord) { r.Version = 2 }, "version"},
		{"no host", func(r *BandwidthRecord) { r.Host = " " }, "no host"},
		{"no commit", func(r *BandwidthRecord) { r.Commit = "" }, "no commit"},
		{"no method", func(r *BandwidthRecord) { r.Method = "" }, "no method"},
		{"no device", func(r *BandwidthRecord) { r.Device = "" }, "no device"},
		{"bad arch", func(r *BandwidthRecord) { r.Architecture = "gb10" }, "architecture"},
		{"bad residency", func(r *BandwidthRecord) { r.Residency = "pinned" }, "residency"},
		{"no driver", func(r *BandwidthRecord) { r.Driver = 0 }, "driver"},
		{"no date", func(r *BandwidthRecord) { r.Date = time.Time{} }, "no date"},
		{"no sweep", func(r *BandwidthRecord) { r.Sweep = nil }, "empty sweep"},
		{"point beyond device", func(r *BandwidthRecord) { r.Sweep[0].SMs = 49 }, "sweep point 0"},
		{"unordered point", func(r *BandwidthRecord) { r.Sweep[1].MinGBps = 193 }, "out of order"},
		{"no full-device point", func(r *BandwidthRecord) { r.Sweep = r.Sweep[:3] }, "no sweep point on all 48 SMs"},
		// The headline must be the sweep's best, not a number typed in.
		{"headline above sweep", func(r *BandwidthRecord) { r.GBps = 273 }, "not the best full-device median"},
		{"headline from partition", func(r *BandwidthRecord) { r.Sweep[2].MedianGBps, r.Sweep[2].MaxGBps = 205, 206; r.GBps = 205 }, "not the best full-device median"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := testBandwidthRecord()
			tt.mutate(&r)
			err := r.Validate()
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Validate = %v, want error containing %q", err, tt.want)
			}
		})
	}
}

func TestBandwidthRecordSaturatingSMs(t *testing.T) {
	r := testBandwidthRecord()
	for _, tt := range []struct {
		frac float64
		want int
		ok   bool
	}{
		{0.5, 8, true},
		{0.95, 16, true},
		{0.99, 32, true},
		{1.0, 48, true},
		{1.01, 0, false},
	} {
		got, ok := r.SaturatingSMs(tt.frac)
		if got != tt.want || ok != tt.ok {
			t.Errorf("SaturatingSMs(%v) = %d, %v, want %d, %v", tt.frac, got, ok, tt.want, tt.ok)
		}
	}
}

func TestBandwidthRecordRoundTrip(t *testing.T) {
	r := testBandwidthRecord()
	data, err := r.Encode()
	if err != nil {
		t.Fatal(err)
	}
	got, err := DecodeBandwidthRecord(data)
	if err != nil {
		t.Fatal(err)
	}
	if got.GBps != r.GBps || !got.Date.Equal(r.Date) || len(got.Sweep) != len(r.Sweep) || got.Commit != r.Commit {
		t.Fatalf("round trip = %+v, want %+v", got, r)
	}
	unknown := strings.Replace(string(data), `"version"`, `"extra": 1, "version"`, 1)
	if _, err := DecodeBandwidthRecord([]byte(unknown)); err == nil {
		t.Fatal("decoded a record with an unknown field")
	}
	bad := r
	bad.GBps = 300
	if _, err := bad.Encode(); err == nil {
		t.Fatal("encoded an invalid record")
	}
}

func TestReadBandwidthRecords(t *testing.T) {
	dir := t.TempDir()
	if got, err := ReadBandwidthRecords(filepath.Join(dir, "missing")); err != nil || len(got) != 0 {
		t.Fatalf("missing dir: %v, %v", got, err)
	}
	old, recent := testBandwidthRecord(), testBandwidthRecord()
	old.Date = old.Date.AddDate(0, -1, 0)
	old.Sweep[4].MinGBps, old.Sweep[4].MedianGBps, old.GBps = 175, 180, 195
	other := testBandwidthRecord()
	other.Host = "spark-other"
	other.Date = other.Date.AddDate(0, 1, 0)
	for name, r := range map[string]BandwidthRecord{"old.json": old, "recent.json": recent, "other.json": other} {
		data, err := r.Encode()
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	records, err := ReadBandwidthRecords(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(records) != 3 {
		t.Fatalf("read %d records, want 3", len(records))
	}
	got, ok := SelectBandwidthRecord(records, "spark-test", "nvidia  gb10", DeviceResident)
	if !ok || !got.Date.Equal(recent.Date) || got.Host != "spark-test" {
		t.Fatalf("Select(spark-test) = %+v, %v, want the newest spark-test record", got, ok)
	}
	if got, ok := SelectBandwidthRecord(records, "", "NVIDIA GB10", DeviceResident); !ok || got.Host != "spark-other" {
		t.Fatalf("Select(any host) = %q, %v, want spark-other", got.Host, ok)
	}
	if _, ok := SelectBandwidthRecord(records, "", "NVIDIA GB10", HostPageTableResident); ok {
		t.Fatal("selected a device-resident record for host-page-table residency")
	}
	if err := os.WriteFile(filepath.Join(dir, "broken.json"), []byte(`{"version": 1}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadBandwidthRecords(dir); err == nil || !strings.Contains(err.Error(), "broken.json") {
		t.Fatalf("ReadBandwidthRecords with an invalid file = %v, want an error naming it", err)
	}
}

// TestNewHostModelDividesByMeasured checks that a model built with a record
// divides by the record's bandwidth and says so, and that one built without
// says nominal.
func TestNewHostModelDividesByMeasured(t *testing.T) {
	r := testBandwidthRecord()
	const bytes, ns = 100_000_000, 1_000_000 // 100 GB/s
	for _, tt := range []struct {
		name    string
		records []BandwidthRecord
		host    string
		wantGB  float64
		basis   CeilingBasis
	}{
		{"measured", []BandwidthRecord{r}, "spark-test", 200, HostMeasuredCeiling},
		{"other host", []BandwidthRecord{r}, "spark-other", 239.6, NominalCeiling},
		{"no records", nil, "spark-test", 239.6, NominalCeiling},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m, err := NewHostModel(tt.host, "NVIDIA GB10", "sm_121", DeviceResident, tt.records)
			if err != nil {
				t.Fatal(err)
			}
			if err := ValidateCeiling(m.Ceiling); err != nil {
				t.Fatal(err)
			}
			if m.Ceiling.PeakMemoryGBps != tt.wantGB || m.Ceiling.MemoryBasis() != tt.basis {
				t.Fatalf("ceiling %v GB/s %s, want %v %s", m.Ceiling.PeakMemoryGBps, m.Ceiling.MemoryBasis(), tt.wantGB, tt.basis)
			}
			pt := m.Evaluate("stream", 1, bytes, ns)
			if pt.LimitingAxis != MemoryLimited || pt.CeilingBasis != tt.basis {
				t.Fatalf("point axis %q basis %q, want memory %q", pt.LimitingAxis, pt.CeilingBasis, tt.basis)
			}
			if want := 100 / tt.wantGB; !near(pt.Efficiency, want) {
				t.Fatalf("efficiency %v, want %v (100 GB/s over %v)", pt.Efficiency, want, tt.wantGB)
			}
		})
	}
	// An architecture the device table does not name falls back to the
	// architecture's nominal row, and a record still replaces it.
	l4 := r
	l4.Device, l4.Architecture, l4.Host = "NVIDIA RTX 4000 Ada", "sm_89", "ada"
	m, err := NewHostModel("ada", l4.Device, "sm_89", DeviceResident, []BandwidthRecord{l4})
	if err != nil {
		t.Fatal(err)
	}
	if m.Ceiling.PeakMemoryGBps != 200 || m.Ceiling.L2BandwidthGBps != 0 || m.Ceiling.MemoryBasis() != HostMeasuredCeiling {
		t.Fatalf("sm_89 with record: %+v", m.Ceiling)
	}
	if pt := m.Evaluate("fma", 1e12, 1, 1e9); pt.LimitingAxis != ComputeLimited || pt.CeilingBasis != NominalCeiling {
		t.Fatalf("compute-bound point basis %q on axis %q, want nominal compute", pt.CeilingBasis, pt.LimitingAxis)
	}
	if pt := m.Evaluate("idle", 0, 0, 0); pt.CeilingBasis != "" {
		t.Fatalf("no-limit point basis %q, want empty", pt.CeilingBasis)
	}
}

func near(a, b float64) bool {
	d := a - b
	return d < 1e-9 && d > -1e-9
}

func TestWithBandwidthRecordMismatch(t *testing.T) {
	c, err := LookupDeviceCeiling("NVIDIA GB10", DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name   string
		mutate func(*BandwidthRecord)
	}{
		{"device", func(r *BandwidthRecord) { r.Device = "NVIDIA L4" }},
		{"arch", func(r *BandwidthRecord) { r.Architecture = "sm_89" }},
		{"residency", func(r *BandwidthRecord) { r.Residency = HostPageTableResident }},
		{"invalid", func(r *BandwidthRecord) { r.Commit = "" }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := testBandwidthRecord()
			tt.mutate(&r)
			if _, err := c.WithBandwidthRecord(r); err == nil {
				t.Fatal("applied a record that does not describe the ceiling")
			}
		})
	}
	got, err := c.WithBandwidthRecord(testBandwidthRecord())
	if err != nil {
		t.Fatal(err)
	}
	got.PeakMemoryGBps = 239.6
	if err := ValidateCeiling(got); err == nil {
		t.Fatal("ValidateCeiling accepted a peak that disagrees with its record")
	}
}

// TestMeasuredCeilingJSON checks that a measured ceiling survives the JSON
// round trip a caller makes when it passes the ceiling to another tool (as
// cudaprof's kernel report input does): it still validates, still divides
// by the measured value, and still says it was measured on this host.
func TestMeasuredCeilingJSON(t *testing.T) {
	c, err := LookupDeviceCeiling("NVIDIA GB10", DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	if c, err = c.WithBandwidthRecord(testBandwidthRecord()); err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	var got Ceiling
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	if err := ValidateCeiling(got); err != nil {
		t.Fatalf("decoded measured ceiling: %v", err)
	}
	if got.PeakMemoryGBps != 200 || got.MemoryBasis() != HostMeasuredCeiling || got.MemoryRecord.Host != "spark-test" {
		t.Fatalf("decoded ceiling %v GB/s %s, want 200 host_measured from spark-test", got.PeakMemoryGBps, got.MemoryBasis())
	}
	// Editing the decoded peak away from its record must not validate.
	got.PeakMemoryGBps = 273
	if err := ValidateCeiling(got); err == nil {
		t.Fatal("ValidateCeiling accepted a decoded peak that disagrees with its record")
	}
}
