package cudaroofline

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

// CeilingBasis says whether a limit was measured on the host the model
// describes, or is the package's table value for the part.
type CeilingBasis string

const (
	// NominalCeiling is a table value: a datasheet figure, or a measurement
	// taken on some other unit of the same product. Its provenance says
	// which; either way nothing was measured on this host.
	NominalCeiling CeilingBasis = "nominal"

	// HostMeasuredCeiling is a value from a [BandwidthRecord] taken on this
	// host.
	HostMeasuredCeiling CeilingBasis = "host_measured"
)

// BandwidthRecordVersion is the version of the encoded [BandwidthRecord].
// Decoding refuses any other version.
const BandwidthRecordVersion = 1

// BandwidthRecordEnv names the environment variable that overrides
// [BandwidthRecordDir].
const BandwidthRecordEnv = "CUDAROOFLINE_CEILINGS"

// A BandwidthRecord is a streaming-read bandwidth ceiling measured on one
// host, with what is needed to tell whether it still applies: the device,
// the driver, the commit of the measuring code, the date and the method.
//
// GBps is not an input. It is the best full-device median in Sweep, and
// [BandwidthRecord.Validate] refuses a record where it is anything else, so a
// hand-edited headline cannot outrun its own evidence.
type BandwidthRecord struct {
	Version      int       `json:"version"`
	Host         string    `json:"host"`
	Device       string    `json:"device"` // product name as NVML reports it
	DeviceUUID   string    `json:"device_uuid,omitempty"`
	Architecture string    `json:"architecture"` // e.g. "sm_121"
	Residency    Residency `json:"residency"`
	Driver       int       `json:"driver"` // cuDriverGetVersion, e.g. 13000
	Commit       string    `json:"commit"` // revision of the measuring code
	Date         time.Time `json:"date"`
	Method       string    `json:"method"` // kernel, buffer size, timing
	TotalSMs     int       `json:"total_sms"`
	BufferBytes  uint64    `json:"buffer_bytes"`
	GBps         float64   `json:"gbps"`

	// Sweep holds one point per (SMs, bytes in flight) configuration
	// measured. Points with SMs == TotalSMs ran unpartitioned; the others
	// ran in a green context of that many SMs.
	Sweep []BandwidthPoint `json:"sweep"`
}

// A BandwidthPoint is the bandwidth of one configuration of the streaming
// read kernel, over Runs timed runs.
type BandwidthPoint struct {
	SMs                int     `json:"sms"`
	BytesInFlightPerSM int     `json:"bytes_in_flight_per_sm"`
	Runs               int     `json:"runs"`
	MedianGBps         float64 `json:"median_gbps"`
	MinGBps            float64 `json:"min_gbps"`
	MaxGBps            float64 `json:"max_gbps"`
}

// BestFullDevice returns the highest median among the points that ran on
// every SM, or zero if there are none.
func (r BandwidthRecord) BestFullDevice() float64 {
	best := 0.0
	for _, p := range r.Sweep {
		if p.SMs == r.TotalSMs {
			best = max(best, p.MedianGBps)
		}
	}
	return best
}

// SaturatingSMs returns the fewest SMs whose best median reaches frac of the
// record's GBps, and false if no swept point does.
func (r BandwidthRecord) SaturatingSMs(frac float64) (int, bool) {
	n := 0
	for _, p := range r.Sweep {
		if p.MedianGBps >= frac*r.GBps && (n == 0 || p.SMs < n) {
			n = p.SMs
		}
	}
	return n, n > 0
}

// Validate reports whether r is complete and self-consistent.
func (r BandwidthRecord) Validate() error {
	if r.Version != BandwidthRecordVersion {
		return fmt.Errorf("cudaroofline: bandwidth record version %d, want %d", r.Version, BandwidthRecordVersion)
	}
	for _, f := range []struct{ name, v string }{
		{"host", r.Host}, {"device", r.Device}, {"commit", r.Commit}, {"method", r.Method},
	} {
		if strings.TrimSpace(f.v) == "" {
			return fmt.Errorf("cudaroofline: bandwidth record: no %s", f.name)
		}
	}
	if !isCanonicalSMArch(r.Architecture) {
		return fmt.Errorf("cudaroofline: bandwidth record: architecture %q", r.Architecture)
	}
	if r.Residency != DeviceResident && r.Residency != HostPageTableResident {
		return fmt.Errorf("cudaroofline: bandwidth record: residency %q", r.Residency)
	}
	if r.Driver <= 0 {
		return fmt.Errorf("cudaroofline: bandwidth record: driver %d", r.Driver)
	}
	if r.Date.IsZero() {
		return errors.New("cudaroofline: bandwidth record: no date")
	}
	if r.TotalSMs <= 0 || r.BufferBytes == 0 {
		return fmt.Errorf("cudaroofline: bandwidth record: %d SMs, %d buffer bytes", r.TotalSMs, r.BufferBytes)
	}
	if len(r.Sweep) == 0 {
		return errors.New("cudaroofline: bandwidth record: empty sweep")
	}
	for i, p := range r.Sweep {
		if p.SMs <= 0 || p.SMs > r.TotalSMs || p.BytesInFlightPerSM <= 0 || p.Runs <= 0 {
			return fmt.Errorf("cudaroofline: bandwidth record: sweep point %d: %+v", i, p)
		}
		for _, v := range []float64{p.MinGBps, p.MedianGBps, p.MaxGBps} {
			if !finitePositive(v) {
				return fmt.Errorf("cudaroofline: bandwidth record: sweep point %d: bandwidth %v", i, v)
			}
		}
		if p.MinGBps > p.MedianGBps || p.MedianGBps > p.MaxGBps {
			return fmt.Errorf("cudaroofline: bandwidth record: sweep point %d: min %v median %v max %v out of order", i, p.MinGBps, p.MedianGBps, p.MaxGBps)
		}
	}
	best := r.BestFullDevice()
	if best == 0 {
		return fmt.Errorf("cudaroofline: bandwidth record: no sweep point on all %d SMs", r.TotalSMs)
	}
	if r.GBps != best {
		return fmt.Errorf("cudaroofline: bandwidth record: gbps %v is not the best full-device median %v", r.GBps, best)
	}
	return nil
}

func finitePositive(v float64) bool {
	return v > 0 && !math.IsNaN(v) && !math.IsInf(v, 0)
}

// Encode writes r as indented JSON with a trailing newline.
func (r BandwidthRecord) Encode() ([]byte, error) {
	if err := r.Validate(); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(r, "", "\t")
	if err != nil {
		return nil, fmt.Errorf("cudaroofline: encode bandwidth record: %w", err)
	}
	return append(b, '\n'), nil
}

// DecodeBandwidthRecord decodes and validates one record. Unknown fields
// are an error: a field this version does not know may change what the
// others mean.
func DecodeBandwidthRecord(data []byte) (BandwidthRecord, error) {
	var r BandwidthRecord
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&r); err != nil {
		return BandwidthRecord{}, fmt.Errorf("cudaroofline: decode bandwidth record: %w", err)
	}
	if err := r.Validate(); err != nil {
		return BandwidthRecord{}, err
	}
	return r, nil
}

// BandwidthRecordDir returns the directory that holds this host's bandwidth
// records: $CUDAROOFLINE_CEILINGS if set, otherwise
// tmc-lib/cudaroofline/ceilings under [os.UserConfigDir].
func BandwidthRecordDir() (string, error) {
	if d := os.Getenv(BandwidthRecordEnv); d != "" {
		return d, nil
	}
	d, err := os.UserConfigDir()
	if err != nil {
		return "", fmt.Errorf("cudaroofline: bandwidth record dir: %w", err)
	}
	return filepath.Join(d, "tmc-lib", "cudaroofline", "ceilings"), nil
}

// ReadBandwidthRecords decodes every *.json file in dir. A missing dir
// holds no records and is not an error; a file that does not decode is.
func ReadBandwidthRecords(dir string) ([]BandwidthRecord, error) {
	names, err := filepath.Glob(filepath.Join(dir, "*.json"))
	if err != nil {
		return nil, fmt.Errorf("cudaroofline: read bandwidth records: %w", err)
	}
	var out []BandwidthRecord
	for _, name := range names {
		data, err := os.ReadFile(name)
		if err != nil {
			return nil, fmt.Errorf("cudaroofline: read bandwidth records: %w", err)
		}
		r, err := DecodeBandwidthRecord(data)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		out = append(out, r)
	}
	return out, nil
}

// SelectBandwidthRecord returns the newest record for device at residency,
// taken on host if host is not empty.
func SelectBandwidthRecord(records []BandwidthRecord, host, device string, residency Residency) (BandwidthRecord, bool) {
	var best BandwidthRecord
	found := false
	for _, r := range records {
		if normalizeDevice(r.Device) != normalizeDevice(device) || r.Residency != residency {
			continue
		}
		if host != "" && r.Host != host {
			continue
		}
		if !found || r.Date.After(best.Date) {
			best, found = r, true
		}
	}
	return best, found
}

// WithBandwidthRecord returns c with its memory bandwidth replaced by r's.
// r must describe the same architecture, residency and, when c names one,
// device. The returned ceiling's memory limit is Measured with basis
// [HostMeasuredCeiling]. If c's memory provenance was not Measured, its L2
// bandwidth shared that unmeasured provenance and is dropped rather than
// relabelled.
func (c Ceiling) WithBandwidthRecord(r BandwidthRecord) (Ceiling, error) {
	if err := r.Validate(); err != nil {
		return Ceiling{}, err
	}
	if r.Architecture != c.Architecture {
		return Ceiling{}, fmt.Errorf("cudaroofline: bandwidth record for %s, ceiling for %s", r.Architecture, c.Architecture)
	}
	if r.Residency != c.Residency {
		return Ceiling{}, fmt.Errorf("cudaroofline: bandwidth record at %q residency, ceiling at %q", r.Residency, c.Residency)
	}
	if c.Device != "" && normalizeDevice(c.Device) != normalizeDevice(r.Device) {
		return Ceiling{}, fmt.Errorf("cudaroofline: bandwidth record for %q, ceiling for %q", r.Device, c.Device)
	}
	if c.MemoryProvenance != Measured {
		c.L2BandwidthGBps = 0
	}
	c.PeakMemoryGBps = r.GBps
	c.MemoryProvenance = Measured
	r.Sweep = slices.Clone(r.Sweep)
	c.MemoryRecord = &r
	return c, nil
}

// MemoryBasis reports whether c's memory limit was measured on this host.
func (c Ceiling) MemoryBasis() CeilingBasis {
	if c.MemoryRecord != nil {
		return HostMeasuredCeiling
	}
	return NominalCeiling
}

// basisFor returns the basis of the limit on axis. Compute limits have no
// host records, so they are always nominal.
func (c Ceiling) basisFor(axis LimitingAxis) CeilingBasis {
	switch axis {
	case MemoryLimited:
		return c.MemoryBasis()
	case ComputeLimited:
		return NominalCeiling
	}
	return ""
}

// NewHostModel returns a model for device (as NVML names it) of
// architecture arch at residency, dividing by this host's measured
// bandwidth when records hold one for it and by the nominal table value
// when they do not. [Ceiling.MemoryBasis] on the result says which. The
// nominal ceiling is the device's entry when the table names the device,
// and otherwise the architecture's, which exists only for an architecture
// of one product (see [LookupCeiling]).
func NewHostModel(host, device, arch string, residency Residency, records []BandwidthRecord) (*Model, error) {
	c, err := LookupDeviceCeiling(device, residency)
	if err != nil {
		if c, err = LookupCeiling(arch, residency); err != nil {
			return nil, err
		}
	}
	if r, ok := SelectBandwidthRecord(records, host, device, residency); ok {
		if c, err = c.WithBandwidthRecord(r); err != nil {
			return nil, err
		}
	}
	return NewModelWithCeiling(c), nil
}
