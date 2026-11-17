package streamread

import (
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestConfig(t *testing.T) {
	for _, tt := range []struct {
		c      Config
		flight int
		ok     bool
	}{
		{Config{Block: 256, BlocksPerSM: 4, Unroll: 1}, 16 << 10, true},
		{Config{Block: 256, BlocksPerSM: 8, Unroll: 16}, 512 << 10, true},
		{Config{Block: 1024, BlocksPerSM: 2, Unroll: 4}, 128 << 10, true},
		{Config{Block: 250, BlocksPerSM: 4, Unroll: 1}, 0, false},
		{Config{Block: 2048, BlocksPerSM: 1, Unroll: 1}, 0, false},
		{Config{Block: 256, BlocksPerSM: 0, Unroll: 1}, 0, false},
		{Config{Block: 256, BlocksPerSM: 4, Unroll: 3}, 0, false},
	} {
		err := tt.c.Validate()
		if (err == nil) != tt.ok {
			t.Errorf("%+v: Validate = %v, want ok %v", tt.c, err, tt.ok)
		}
		if tt.ok && tt.c.BytesInFlightPerSM() != tt.flight {
			t.Errorf("%+v: BytesInFlightPerSM = %d, want %d", tt.c, tt.c.BytesInFlightPerSM(), tt.flight)
		}
	}
	if got := (Config{Block: 256, BlocksPerSM: 4, Unroll: 8}).Grid(48); got != 192 {
		t.Errorf("Grid(48) = %d, want 192", got)
	}
}

// TestSourceDefinesEveryKernel checks that each Unroll a Config may name has
// a kernel in Source, so Validate cannot pass a config Run cannot launch.
func TestSourceDefinesEveryKernel(t *testing.T) {
	for _, u := range Unrolls {
		if !strings.Contains(Source, "STREAM_READ("+itoa(u)+")") {
			t.Errorf("Source defines no %s", KernelName(u))
		}
	}
	for _, c := range DefaultConfigs() {
		if err := c.Validate(); err != nil {
			t.Errorf("default config %+v: %v", c, err)
		}
	}
}

func itoa(n int) string { return strings.TrimPrefix(KernelName(n), "stream_read_u") }

func TestSMCounts(t *testing.T) {
	for _, tt := range []struct {
		name                   string
		total, granule, groups int
		want                   []int
	}{
		// GB10: 48 SMs, the driver makes 4 groups of 8.
		{"gb10", 48, 8, 4, []int{8, 16, 24, 32, 48}},
		{"gb10 ignoring coscheduling", 48, 8, 6, []int{8, 16, 24, 32, 40, 48}},
		// L4: 58 SMs in groups of 2, no group limit reported.
		{"l4", 58, 2, 29, []int{2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58}},
		{"no groups", 48, 8, 0, []int{48}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := SMCounts(tt.total, tt.granule, tt.groups)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, tt.want) {
				t.Fatalf("SMCounts = %v, want %v", got, tt.want)
			}
		})
	}
	if _, err := SMCounts(0, 8, 4); err == nil {
		t.Error("SMCounts(0 SMs) succeeded")
	}
}

func TestSummary(t *testing.T) {
	for _, tt := range []struct {
		in          []float64
		lo, med, hi float64
		ok          bool
	}{
		{[]float64{3, 1, 2}, 1, 2, 3, true},
		{[]float64{4, 1, 3, 2}, 1, 2.5, 4, true},
		{[]float64{7}, 7, 7, 7, true},
		{nil, 0, 0, 0, false},
		{[]float64{1, 0}, 0, 0, 0, false},
	} {
		lo, med, hi, err := Summary(tt.in)
		if (err == nil) != tt.ok || lo != tt.lo || med != tt.med || hi != tt.hi {
			t.Errorf("Summary(%v) = %v %v %v %v, want %v %v %v ok %v", tt.in, lo, med, hi, err, tt.lo, tt.med, tt.hi, tt.ok)
		}
	}
}

func TestNewRecord(t *testing.T) {
	h := Host{Name: "gpu-host", Device: "NVIDIA GB10", Architecture: "sm_121", Driver: 13000, TotalSMs: 48, Commit: "20b2486a8"}
	sw := Sweep{BufferBytes: 4 << 30, Runs: 5, Configs: DefaultConfigs()}
	pts := []obsmodel.BandwidthPoint{
		{SMs: 8, BytesInFlightPerSM: 65536, Runs: 5, MinGBps: 90, MedianGBps: 95, MaxGBps: 96},
		{SMs: 48, BytesInFlightPerSM: 32768, Runs: 5, MinGBps: 220, MedianGBps: 225, MaxGBps: 226},
		{SMs: 48, BytesInFlightPerSM: 65536, Runs: 5, MinGBps: 229, MedianGBps: 231, MaxGBps: 232},
	}
	r, err := NewRecord(h, sw, time.Date(2026, 11, 10, 9, 0, 0, 0, time.FixedZone("PST", -8*3600)), pts)
	if err != nil {
		t.Fatal(err)
	}
	if r.GBps != 231 || r.Date.Location() != time.UTC || !strings.Contains(r.Method, "4096 MiB") {
		t.Fatalf("record = %+v", r)
	}
	if _, err := NewRecord(h, sw, time.Now(), pts[:1]); err == nil {
		t.Fatal("NewRecord accepted a sweep with no full-device point")
	}
	h.Commit = ""
	if _, err := NewRecord(h, sw, time.Now(), pts); err == nil {
		t.Fatal("NewRecord accepted a record with no commit")
	}
}
