// Copyright 2026 The Authors. All rights reserved.

package obsmodel

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
)

// DeviceCeilingRecordVersion is the schema version of [DeviceCeilingRecord].
const DeviceCeilingRecordVersion = 1

// CeilingMeasurement records one hardware ceiling measurement with its exact
// method, provenance, and optional reconciliation notes.
type CeilingMeasurement struct {
	Value      float64    `json:"value"`
	Unit       string     `json:"unit"`
	Method     string     `json:"method"`
	Provenance Provenance `json:"provenance"`
	Notes      string     `json:"notes,omitempty"`
}

func (m CeilingMeasurement) validate(name, unit string) error {
	if math.IsNaN(m.Value) || math.IsInf(m.Value, 0) || m.Value < 0 {
		return fmt.Errorf("cudaroofline: %s value %v must be finite and non-negative", name, m.Value)
	}
	if m.Value == 0 && m.Provenance == "" {
		return nil
	}
	if err := validProvenance(m.Provenance); err != nil {
		return fmt.Errorf("cudaroofline: %s provenance: %w", name, err)
	}
	if m.Value > 0 && m.Unit != unit {
		return fmt.Errorf("cudaroofline: %s unit %q, want %q", name, m.Unit, unit)
	}
	if m.Value > 0 && m.Provenance == Unmeasured {
		return fmt.Errorf("cudaroofline: %s positive value cannot have unmeasured provenance", name)
	}
	if m.Value > 0 && strings.TrimSpace(m.Method) == "" {
		return fmt.Errorf("cudaroofline: %s requires a non-empty method", name)
	}
	return nil
}

// DeviceCeilingRecord is a versioned per-device measured hardware ceiling
// receipt written by `cudaprof ceiling` and consumed by [Ceiling.WithDeviceCeilingRecord].
type DeviceCeilingRecord struct {
	Version       int       `json:"version"`
	Host          string    `json:"host"`
	Device        string    `json:"device"`
	Architecture  string    `json:"architecture"`
	SMCount       int       `json:"sm_count"`
	Driver        string    `json:"driver,omitempty"`
	CUDAVersion   string    `json:"cuda_version,omitempty"`
	Commit        string    `json:"commit"`
	Date          string    `json:"date"`
	Residency     Residency `json:"residency"`
	ClocksSMMHz   uint32    `json:"clocks_sm_mhz,omitempty"`
	MaxSMClockMHz uint32    `json:"max_sm_clock_mhz,omitempty"`
	PowerW        float64   `json:"power_w,omitempty"`

	BF16Tensor    CeilingMeasurement `json:"bf16_tensor"`
	FP32FMA       CeilingMeasurement `json:"fp32_fma"`
	DRAMRead      CeilingMeasurement `json:"dram_read"`
	DRAMWrite     CeilingMeasurement `json:"dram_write"`
	DRAMCopy      CeilingMeasurement `json:"dram_copy"`
	DRAMTriad     CeilingMeasurement `json:"dram_triad"`
	L2Read        CeilingMeasurement `json:"l2_read"`
	LaunchLatency CeilingMeasurement `json:"launch_latency"`
}

// Validate checks that r has required provenance metadata and valid finite
// measurements. Positive measurements use TFLOP/s for compute, GB/s
// for bandwidth, and us for launch latency.
func (r DeviceCeilingRecord) Validate() error {
	if r.Version != DeviceCeilingRecordVersion {
		return fmt.Errorf("cudaroofline: ceiling record version %d, want %d", r.Version, DeviceCeilingRecordVersion)
	}
	if strings.TrimSpace(r.Device) == "" {
		return errors.New("cudaroofline: ceiling record requires device")
	}
	if !isCanonicalSMArch(r.Architecture) {
		return fmt.Errorf("cudaroofline: ceiling record requires canonical sm_XY architecture, got %q", r.Architecture)
	}
	if r.SMCount <= 0 {
		return fmt.Errorf("cudaroofline: ceiling record sm_count %d must be positive", r.SMCount)
	}
	if strings.TrimSpace(r.Commit) == "" {
		return errors.New("cudaroofline: ceiling record requires commit")
	}
	switch r.Residency {
	case DeviceResident, HostPageTableResident:
	default:
		return fmt.Errorf("cudaroofline: ceiling record unknown residency %q", r.Residency)
	}
	checks := []struct {
		name, unit string
		m          CeilingMeasurement
	}{
		{"bf16_tensor", "TFLOP/s", r.BF16Tensor},
		{"fp32_fma", "TFLOP/s", r.FP32FMA},
		{"dram_read", "GB/s", r.DRAMRead},
		{"dram_write", "GB/s", r.DRAMWrite},
		{"dram_copy", "GB/s", r.DRAMCopy},
		{"dram_triad", "GB/s", r.DRAMTriad},
		{"l2_read", "GB/s", r.L2Read},
		{"launch_latency", "us", r.LaunchLatency},
	}
	for _, ch := range checks {
		if err := ch.m.validate(ch.name, ch.unit); err != nil {
			return err
		}
	}
	if r.DRAMRead.Value <= 0 {
		return errors.New("cudaroofline: ceiling record requires positive dram_read")
	}
	return nil
}

// Encode serializes r as indented JSON after validating it.
func (r DeviceCeilingRecord) Encode() ([]byte, error) {
	if err := r.Validate(); err != nil {
		return nil, err
	}
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

// DecodeDeviceCeilingRecord parses and validates a [DeviceCeilingRecord] JSON document.
func DecodeDeviceCeilingRecord(data []byte) (DeviceCeilingRecord, error) {
	var r DeviceCeilingRecord
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&r); err != nil {
		return DeviceCeilingRecord{}, fmt.Errorf("cudaroofline: decode ceiling record: %w", err)
	}
	if err := dec.Decode(new(json.RawMessage)); err != io.EOF {
		return DeviceCeilingRecord{}, errors.New("cudaroofline: trailing data after ceiling record")
	}
	if err := r.Validate(); err != nil {
		return DeviceCeilingRecord{}, err
	}
	return r, nil
}

// ToCeiling converts r into a validated [Ceiling]. Tensor peaks require
// the maximum SM clock. A sampled clock cannot establish that maximum.
func (r DeviceCeilingRecord) ToCeiling() (Ceiling, error) {
	if err := r.Validate(); err != nil {
		return Ceiling{}, err
	}
	recCopy := r
	c := Ceiling{
		Architecture:      r.Architecture,
		Residency:         r.Residency,
		Device:            r.Device,
		DeviceName:        r.Device,
		MaxSMClockMHz:     r.MaxSMClockMHz,
		PeakMemoryGBps:    r.DRAMRead.Value,
		MemoryProvenance:  r.DRAMRead.Provenance,
		DRAMWriteGBps:     r.DRAMWrite.Value,
		DRAMCopyGBps:      r.DRAMCopy.Value,
		L2BandwidthGBps:   r.L2Read.Value,
		LaunchLatencyUs:   r.LaunchLatency.Value,
		ComputeProvenance: Unmeasured,
		DeviceRecord:      &recCopy,
	}
	if r.FP32FMA.Value > 0 {
		c.PeakTFLOPS = r.FP32FMA.Value
		c.ComputeProvenance = r.FP32FMA.Provenance
	}
	if r.BF16Tensor.Value > 0 {
		cite := r.BF16Tensor.Method
		if r.BF16Tensor.Notes != "" {
			cite += "; " + r.BF16Tensor.Notes
		}
		c.PrecisionPeaks = map[Precision]PrecisionPeak{
			BF16Tensor: {
				PeakTFLOPS: r.BF16Tensor.Value,
				Provenance: r.BF16Tensor.Provenance,
				Citation:   cite,
			},
		}
	}
	if err := ValidateCeiling(c); err != nil {
		return Ceiling{}, err
	}
	return c, nil
}
