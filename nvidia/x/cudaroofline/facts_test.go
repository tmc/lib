package cudaroofline

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

func gb10Facts(t *testing.T) cudadevicetable.Facts {
	t.Helper()
	fs, err := cudadevicetable.ReadFacts("../cudadevicetable/testdata/facts-gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	return fs[0]
}

func TestFactsBandwidthRecords(t *testing.T) {
	f := gb10Facts(t)
	recs, err := FactsBandwidthRecords(f)
	if err != nil {
		t.Fatal(err)
	}
	if len(recs) != 2 {
		t.Fatalf("%d records, want a device-resident and a host-page-table one", len(recs))
	}
	dev, host := recs[0], recs[1]
	if dev.Residency != DeviceResident || dev.GBps != f.StreamRead.GBps || len(dev.Sweep) != len(f.StreamRead.Sweep) || dev.BufferBytes != 4<<30 {
		t.Errorf("device record = %s %v GB/s, %d points", dev.Residency, dev.GBps, len(dev.Sweep))
	}
	pageable, _ := f.Mapping(cudadevicetable.ModePageable)
	if host.Residency != HostPageTableResident || host.GBps != pageable.Read.MedianGBps || host.BufferBytes != pageable.Bytes {
		t.Errorf("host record = %s %v GB/s over %d bytes", host.Residency, host.GBps, host.BufferBytes)
	}
	for _, r := range recs {
		if r.Device != "NVIDIA GB10" || r.Architecture != "sm_121" || r.TotalSMs != 48 || r.Driver != 13050 || r.Commit == "" || r.Host == "" {
			t.Errorf("record identity = %+v", r)
		}
		if err := r.Validate(); err != nil {
			t.Error(err)
		}
	}

	// The records are what NewHostModel divides by, at each residency.
	for _, tt := range []struct {
		residency Residency
		want      float64
	}{{DeviceResident, dev.GBps}, {HostPageTableResident, host.GBps}} {
		m, err := NewHostModel(f.Conditions.Host, f.Device.Name, f.Device.Architecture, tt.residency, recs)
		if err != nil {
			t.Fatal(err)
		}
		if m.Ceiling.PeakMemoryGBps != tt.want || m.Ceiling.MemoryBasis() != HostMeasuredCeiling {
			t.Errorf("%s ceiling = %v GB/s (%s), want the record's %v", tt.residency, m.Ceiling.PeakMemoryGBps, m.Ceiling.MemoryBasis(), tt.want)
		}
	}
}

func TestFactsBandwidthRecordsAbsentSections(t *testing.T) {
	f := gb10Facts(t)
	f.StreamRead = nil
	recs, err := FactsBandwidthRecords(f)
	if err != nil || len(recs) != 1 || recs[0].Residency != HostPageTableResident {
		t.Errorf("without a stream read: %d records, %v", len(recs), err)
	}
	// The registered probe failed on the GB10 and timed nothing.
	f.HostMappings = f.HostMappings[:1]
	recs, err = FactsBandwidthRecords(f)
	if err != nil || len(recs) != 0 {
		t.Errorf("with no timed section: %d records, %v; want none", len(recs), err)
	}
	f.Version = 0
	if _, err := FactsBandwidthRecords(f); err == nil || !strings.Contains(err.Error(), "version") {
		t.Errorf("invalid record: %v", err)
	}
}

// TestFactsBandwidthRecordsPreferPageable gives a record two working
// mappings at different rates. One host-page-table record comes out, and
// it is the pageable read's.
func TestFactsBandwidthRecordsPreferPageable(t *testing.T) {
	f := gb10Facts(t)
	pageable, _ := f.Mapping(cudadevicetable.ModePageable)
	registered := pageable
	registered.Mode = cudadevicetable.ModeRegistered
	read := *pageable.Read
	read.MedianGBps, read.MinGBps, read.MaxGBps = 2*read.MedianGBps, 2*read.MinGBps, 2*read.MaxGBps
	registered.Read = &read
	f.HostMappings = []cudadevicetable.HostMapping{registered, pageable}

	recs, err := FactsBandwidthRecords(f)
	if err != nil {
		t.Fatal(err)
	}
	var host []BandwidthRecord
	for _, r := range recs {
		if r.Residency == HostPageTableResident {
			host = append(host, r)
		}
	}
	if len(host) != 1 || host[0].GBps != pageable.Read.MedianGBps {
		t.Errorf("host records = %+v, want one at the pageable read's %v GB/s", host, pageable.Read.MedianGBps)
	}
}

// TestFactsDoNotMakeACeiling records the limit of a device record: it has
// no compute peak, so an architecture with no listed ceiling is still
// refused.
func TestFactsDoNotMakeACeiling(t *testing.T) {
	f := gb10Facts(t)
	f.Device = cudadevicetable.Identity{Name: "NVIDIA Test Device", ComputeCapability: "13.9", Architecture: "sm_139"}
	recs, err := FactsBandwidthRecords(f)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := NewHostModel(f.Conditions.Host, f.Device.Name, f.Device.Architecture, DeviceResident, recs); err == nil {
		t.Fatal("NewHostModel built a ceiling for an architecture with no compute peak")
	}
	// With a peak of the caller's own, the record supplies the memory axis.
	c := Ceiling{Architecture: "sm_139", Residency: DeviceResident, Device: f.Device.Name, PeakTFLOPS: 1, PeakMemoryGBps: 1, ComputeProvenance: Unverified, MemoryProvenance: Unverified}
	c, err = c.WithBandwidthRecord(recs[0])
	if err != nil {
		t.Fatal(err)
	}
	if c.PeakMemoryGBps != recs[0].GBps || c.MemoryProvenance != Measured {
		t.Errorf("ceiling = %v GB/s (%s)", c.PeakMemoryGBps, c.MemoryProvenance)
	}
}

// TestFactsBandwidthRecordsNeedAHostLabel checks that a record with no host
// label, which is how -measure writes one by default, is refused rather
// than filed under an empty host.
func TestFactsBandwidthRecordsNeedAHostLabel(t *testing.T) {
	f := gb10Facts(t)
	f.Conditions.Host = ""
	if _, err := FactsBandwidthRecords(f); err == nil || !strings.Contains(err.Error(), "no host label") {
		t.Fatalf("FactsBandwidthRecords with no host label: err = %v", err)
	}
}
