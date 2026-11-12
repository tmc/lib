package cudaroofline

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

// FactsBandwidthRecords returns the bandwidth records a device record
// holds, for [NewHostModel] and [Ceiling.WithBandwidthRecord]: a
// [DeviceResident] one from its stream read, and a [HostPageTableResident]
// one from the read it timed through a read-only file mapping. A section
// the record lacks yields no record, so the result may be empty.
//
// The records make a memory ceiling only. A [Ceiling] also needs a compute
// peak, which a device record does not measure, so an architecture
// [LookupCeiling] does not list is still refused by NewHostModel; build its
// ceiling with a peak of your own and apply the record with
// WithBandwidthRecord.
func FactsBandwidthRecords(f cudadevicetable.Facts) ([]BandwidthRecord, error) {
	if err := f.Validate(); err != nil {
		return nil, fmt.Errorf("cudaroofline: %w", err)
	}
	if f.Conditions.Host == "" {
		return nil, fmt.Errorf("cudaroofline: record of %s has no host label, and bandwidth records are kept per host", f.Device.Name)
	}
	base := BandwidthRecord{
		Version:      BandwidthRecordVersion,
		Host:         f.Conditions.Host,
		Device:       f.Device.Name,
		Architecture: f.Device.Architecture,
		Driver:       f.Conditions.CUDADriver,
		Commit:       f.Conditions.Commit,
		Date:         f.Conditions.Date,
		TotalSMs:     f.SMs(),
	}
	point := func(p cudadevicetable.ReadPoint) BandwidthPoint {
		return BandwidthPoint{
			SMs: p.SMs, BytesInFlightPerSM: p.BytesInFlightPerSM, Runs: p.Runs,
			MedianGBps: p.MedianGBps, MinGBps: p.MinGBps, MaxGBps: p.MaxGBps,
		}
	}
	var out []BandwidthRecord
	if s := f.StreamRead; s != nil {
		r := base
		switch Residency(s.Residency) {
		case DeviceResident, HostPageTableResident:
			r.Residency = Residency(s.Residency)
		default:
			return nil, fmt.Errorf("cudaroofline: device record: stream read at residency %q", s.Residency)
		}
		r.Method, r.BufferBytes = s.Method, s.BufferBytes
		for _, p := range s.Sweep {
			r.Sweep = append(r.Sweep, point(p))
		}
		r.GBps = r.BestFullDevice()
		out = append(out, r)
	}
	// One record per residency: the pageable read is the one that goes
	// through host page tables by definition, so it is preferred.
	for _, mode := range []string{cudadevicetable.ModePageable, cudadevicetable.ModeRegistered} {
		h, ok := f.Mapping(mode)
		if !ok || h.Read == nil {
			continue
		}
		r := base
		r.Residency = HostPageTableResident
		r.Method, r.BufferBytes = h.Method, h.Bytes
		r.Sweep = []BandwidthPoint{point(*h.Read)}
		r.GBps = r.BestFullDevice()
		out = append(out, r)
		break
	}
	for _, r := range out {
		if err := r.Validate(); err != nil {
			return nil, err
		}
	}
	return out, nil
}
