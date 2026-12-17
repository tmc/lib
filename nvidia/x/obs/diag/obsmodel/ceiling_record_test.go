// Copyright 2026 The Authors. All rights reserved.

package obsmodel

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestDeviceCeilingRecordUnits(t *testing.T) {
	base := *testGB10Model(t).Ceiling.DeviceRecord
	base.DRAMTriad = base.DRAMRead
	var r DeviceCeilingRecord
	for _, tt := range []struct {
		field       string
		measurement *CeilingMeasurement
		unit        string
	}{
		{"bf16_tensor", &r.BF16Tensor, "GFLOP/s"},
		{"fp32_fma", &r.FP32FMA, "TOPS"},
		{"dram_read", &r.DRAMRead, "MB/s"},
		{"dram_write", &r.DRAMWrite, "Gb/s"},
		{"dram_copy", &r.DRAMCopy, ""},
		{"dram_triad", &r.DRAMTriad, "GiB/s"},
		{"l2_read", &r.L2Read, "TB/s"},
		{"launch_latency", &r.LaunchLatency, "ms"},
	} {
		t.Run(tt.field, func(t *testing.T) {
			r = base
			tt.measurement.Unit = tt.unit
			data, err := json.Marshal(r)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := DecodeDeviceCeilingRecord(data); err == nil || !strings.Contains(err.Error(), tt.field) {
				t.Errorf("decode with unit %q: got %v, want error for %s", tt.unit, err, tt.field)
			}
		})
	}
}

func TestDeviceCeilingRecordMissingMaxClock(t *testing.T) {
	r := *testGB10Model(t).Ceiling.DeviceRecord
	r.MaxSMClockMHz = 0
	for _, clock := range []uint32{0, 1410} {
		r.ClocksSMMHz = clock
		if _, err := r.ToCeiling(); err == nil {
			t.Errorf("accepted precision peaks without a maximum clock (current %d MHz)", clock)
		}
	}
	r.BF16Tensor = CeilingMeasurement{}
	c, err := r.ToCeiling()
	if err != nil {
		t.Fatal(err)
	}
	if c.MaxSMClockMHz != 0 || c.DeviceRecord.ClocksSMMHz != r.ClocksSMMHz {
		t.Errorf("got max %d, current %d MHz; want unknown max, current %d MHz", c.MaxSMClockMHz, c.DeviceRecord.ClocksSMMHz, r.ClocksSMMHz)
	}
}

func TestDecodeDeviceCeilingRecordTrailingData(t *testing.T) {
	data, err := testGB10Model(t).Ceiling.DeviceRecord.Encode()
	if err != nil {
		t.Fatal(err)
	}
	for _, extra := range []string{"{}", "junk"} {
		if _, err := DecodeDeviceCeilingRecord(append(data, extra...)); err == nil {
			t.Errorf("accepted trailing %q", extra)
		}
	}
}
