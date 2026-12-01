package telemetry

import (
	"math"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/nvml"
)

type fieldMock func([]nvml.FieldValue) error

func (m fieldMock) FieldValues(n int32, p *nvml.FieldValue) error {
	return m(unsafe.Slice(p, n))
}

func TestNVLinkAndC2CFields(t *testing.T) {
	var f fieldSampler
	f.addNVLink(3)
	f.addC2C(2)
	count := len(f.specs)
	if count != 86 {
		t.Fatalf("field count = %d, want 86", count)
	}
	seen := make(map[[2]uint32]int)
	mock := fieldMock(func(fields []nvml.FieldValue) error {
		for i := range fields {
			v := &fields[i]
			seen[[2]uint32{v.FieldId, v.ScopeId}]++
			v.ValueType = nvml.ValueTypeUnsignedLongLong
			v.Value.Data[0] = math.MaxUint64
			if v.FieldId == nvml.FieldDevNvlinkCountFecHistory15 {
				v.NvmlReturn = nvml.ErrNotSupported
			}
		}
		return nil
	})
	caps := make(CapabilitySet)
	rs := f.sample(mock, nil, caps)
	if len(rs) != count || rs[0].IntValue != math.MaxUint64 {
		t.Fatalf("first result count/value: %d, %v", len(rs), rs[0])
	}
	if caps["nvlink_2_fec_15"] != ReasonUnsupported {
		t.Fatalf("FEC missing status: %v", caps["nvlink_2_fec_15"])
	}
	rs = f.sample(mock, nil, caps)
	if len(rs) != count-3 {
		t.Fatalf("second results = %d, want %d", len(rs), count-3)
	}
	for _, pair := range []struct {
		id, scope uint32
		calls     int
	}{
		{nvml.FieldDevNvlinkCountFecHistory15, 2, 1},
		{nvml.FieldDevNvlinkThroughputRawTx, math.MaxUint32, 2},
		{nvml.FieldDevC2CLinkErrorIntr, 1, 2},
	} {
		if got := seen[[2]uint32{pair.id, pair.scope}]; got != pair.calls {
			t.Fatalf("field %d/%d called %d times, want %d", pair.id, pair.scope, got, pair.calls)
		}
	}
}
