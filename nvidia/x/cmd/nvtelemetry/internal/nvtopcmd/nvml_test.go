package nvtopcmd

import (
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
)

func TestArchName(t *testing.T) {
	tests := []struct {
		arch nvml.DeviceArchitecture
		want opt[string]
	}{
		{2, some("Kepler")},
		{10, some("Blackwell")},
		{13, some("Rubin")},
		{15, some("NPU3")},
		{14, opt[string]{}},
		{0xffffffff, opt[string]{}}, // NVML_DEVICE_ARCH_UNKNOWN
	}
	for _, tt := range tests {
		if got := archName(tt.arch); got != tt.want {
			t.Errorf("archName(%d) = %+v, want %+v", tt.arch, got, tt.want)
		}
	}
}

func TestNVLinkVersion(t *testing.T) {
	// NVML's enumeration: 1.0, 2.0, 2.2, 3.0, 3.1, 4.0, 5.0, 6.0.
	// Unknown versions pass through.
	want := []uint32{0, 1, 2, 2, 3, 3, 4, 5, 6, 9}
	for raw, w := range want {
		if got := nvlinkVersion(uint32(raw)); got != w {
			t.Errorf("nvlinkVersion(%d) = %d, want %d", raw, got, w)
		}
	}
}

func TestNVLinkRate(t *testing.T) {
	t0 := time.Date(2026, 9, 24, 12, 0, 0, 0, time.UTC)
	tests := []struct {
		name string
		a, b nvlinkSample
		want opt[uint64]
	}{
		{"first", nvlinkSample{}, nvlinkSample{tx: 100, at: t0}, opt[uint64]{}},
		{"rate", nvlinkSample{tx: 100, rx: 50, at: t0}, nvlinkSample{tx: 300, rx: 250, at: t0.Add(2 * time.Second)}, some[uint64](200)},
		{"reset", nvlinkSample{tx: 300, rx: 50, at: t0}, nvlinkSample{tx: 10, rx: 150, at: t0.Add(time.Second)}, some[uint64](100)},
		{"no time", nvlinkSample{tx: 1, at: t0}, nvlinkSample{tx: 2, at: t0}, opt[uint64]{}},
	}
	for _, tt := range tests {
		if got := nvlinkRate(tt.a, tt.b); got != tt.want {
			t.Errorf("%s: nvlinkRate = %+v, want %+v", tt.name, got, tt.want)
		}
	}
}

// fields returns the values nvlinkCounters.read would read for two
// links: the data counters, each link's flit and data CRC errors, and
// the ECC errors. A negative value is one NVML did not report.
func fields(v ...int64) []nvml.FieldValue {
	f := make([]nvml.FieldValue, len(v))
	for i, x := range v {
		if x < 0 {
			f[i].NvmlReturn = nvml.ErrNotSupported
			continue
		}
		f[i].Value.Data[0] = uint64(x)
	}
	return f
}

func TestNVLinkCountersUpdate(t *testing.T) {
	t0 := time.Date(2026, 9, 24, 12, 0, 0, 0, time.UTC)
	none := opt[nvlinkErrors]{}
	steps := []struct {
		v    []nvml.FieldValue
		rate opt[uint64]
		errs opt[nvlinkErrors]
	}{
		// The first read sets the error baselines.
		{fields(100, 100, 5, 1, 5, 1, 50), opt[uint64]{}, some(nvlinkErrors{})},
		{fields(200, 300, 6, 1, 7, 2, 49), some[uint64](300), some(nvlinkErrors{flit: 3, crc: 1})},
		// A link that does not answer leaves its sum unchanged.
		{fields(300, 400, -1, 1, 9, 9, 52), some[uint64](200), some(nvlinkErrors{flit: 3, crc: 8, ecc: 2})},
		// A failed read keeps the counts but restarts the rate.
		{nil, opt[uint64]{}, some(nvlinkErrors{flit: 3, crc: 8, ecc: 2})},
		{fields(500, 400, 6, 1, 7, 2, 50), opt[uint64]{}, some(nvlinkErrors{flit: 3, crc: 1})},
		{fields(600, 500, 6, 1, 7, 2, 50), some[uint64](200), some(nvlinkErrors{flit: 3, crc: 1})},
	}
	var c nvlinkCounters
	for i, st := range steps {
		rate, errs := c.update(st.v, 2, t0.Add(time.Duration(i)*time.Second))
		if rate != st.rate || errs != st.errs {
			t.Errorf("step %d: update = %+v, %+v; want %+v, %+v", i, rate, errs, st.rate, st.errs)
		}
	}

	c = nvlinkCounters{}
	if _, errs := c.update(fields(1, 1, -1, -1, -1, -1, -1), 2, t0); errs != none {
		t.Errorf("no error counters: errs = %+v, want none", errs)
	}
}

func TestNVLinkPartialRate(t *testing.T) {
	now := time.Unix(100, 0)
	var c nvlinkCounters
	for i, tc := range []struct {
		tx, rx int64
		want   opt[uint64]
	}{
		{-1, -1, opt[uint64]{}},
		{100, 300, opt[uint64]{}},
		{110, 320, some[uint64](30)},
		{120, -1, opt[uint64]{}},
		{130, 360, opt[uint64]{}},
		{140, 380, some[uint64](30)},
		{-1, 400, opt[uint64]{}},
		{160, 420, opt[uint64]{}},
		{160, 420, some[uint64](0)},
	} {
		rate, _ := c.update(fields(tc.tx, tc.rx), 1, now)
		if rate != tc.want {
			t.Errorf("step %d: rate = %+v, want %+v", i, rate, tc.want)
		}
		now = now.Add(time.Second)
	}
}

func TestReadFields(t *testing.T) {
	v := []nvml.FieldValue{
		{FieldId: nvml.FieldDevNvlinkThroughputDataTx, ScopeId: ^uint32(0)},
		{FieldId: nvml.FieldDevClocksEventReasonSwPowerCap},
	}
	v[1].Value.Data[0] = 1234
	err := readFields(v, func(n int32, p *nvml.FieldValue) error {
		if n != 2 || p != &v[0] || p.FieldId != nvml.FieldDevNvlinkThroughputDataTx || p.ScopeId != ^uint32(0) {
			t.Fatalf("bad field request %d, %+v", n, v)
		}
		if p.NvmlReturn != nvml.ErrNotSupported {
			p.NvmlReturn = nvml.Success
		}
		return nil
	})
	if err != nil || v[0].NvmlReturn != nvml.Success || v[1].NvmlReturn != nvml.ErrUnknown || v[1].Value.Uint64() != 0 {
		t.Fatalf("readFields = %+v, %v", v, err)
	}
}

func TestReadFieldsIdentity(t *testing.T) {
	const all = ^uint32(0)
	for _, tt := range []struct {
		name      string
		id, scope uint32
		want      opt[uint64]
	}{
		{"matching", nvml.FieldDevNvlinkThroughputDataRx, all, some[uint64](200)},
		{"wrong field", nvml.FieldDevNvlinkThroughputDataTx, all, opt[uint64]{}},
		{"wrong port", nvml.FieldDevNvlinkThroughputDataRx, 3, opt[uint64]{}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			v := []nvml.FieldValue{
				{FieldId: nvml.FieldDevNvlinkThroughputDataTx, ScopeId: all},
				{FieldId: nvml.FieldDevNvlinkThroughputDataRx, ScopeId: all},
			}
			err := readFields(v, func(int32, *nvml.FieldValue) error {
				for i := range v {
					v[i].NvmlReturn = nvml.Success
					v[i].Value.Data[0] = 200
				}
				v[1].FieldId, v[1].ScopeId = tt.id, tt.scope
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if v[0].NvmlReturn != nvml.Success || v[0].Value.Uint64() != 200 {
				t.Errorf("valid TX reply lost: %+v", v[0])
			}
			var c nvlinkCounters
			now := time.Unix(100, 0)
			c.update(fields(100, 100), 0, now)
			if got, _ := c.update(v, 0, now.Add(time.Second)); got != tt.want {
				t.Errorf("rate = %+v, want %+v", got, tt.want)
			}
			if got, _ := c.update(fields(300, 300), 0, now.Add(2*time.Second)); got != tt.want {
				t.Errorf("next rate = %+v, want %+v", got, tt.want)
			}
		})
	}
}
