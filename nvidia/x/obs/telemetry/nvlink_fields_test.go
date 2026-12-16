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
			v.NvmlReturn = nvml.Success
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

func TestFieldSamplerPartialReply(t *testing.T) {
	var f fieldSampler
	f.add(nvml.FieldDevNvlinkThroughputDataTx, math.MaxUint32, "tx", "KiB")
	f.add(nvml.FieldDevNvswitchConnectedLinkCount, 0, "switch", "links")
	caps := make(CapabilitySet)
	for i, tc := range []struct {
		answer bool
		value  uint64
	}{
		{true, 59}, {false, 0}, {true, 0},
	} {
		mock := fieldMock(func(fields []nvml.FieldValue) error {
			if i == 0 {
				fields[1].NvmlReturn = nvml.ErrNotSupported
			}
			v := &fields[0]
			if v.ScopeId != math.MaxUint32 || v.FieldId != nvml.FieldDevNvlinkThroughputDataTx || v.Value.Uint64() != 0 {
				t.Fatalf("query %d: stale payload or wrong field: %+v", i, v)
			}
			if tc.answer && v.NvmlReturn != nvml.ErrNotSupported {
				v.NvmlReturn = nvml.Success
				v.ValueType = nvml.ValueTypeUnsignedLongLong
				v.Value.Data[0] = tc.value
			}
			return nil
		})
		got := f.sample(mock, nil, caps)
		if len(got) == 0 || len(f.specs) != 1 || caps["switch"] != ReasonUnsupported {
			t.Fatalf("query %d: readings %v, pending %v, caps %v", i, got, f.specs, caps)
		}
		r := got[0]
		if tc.answer {
			if r.Evidence != EvidenceMeasured || !r.IsInt || r.IntValue != tc.value || caps["tx"] != "available" {
				t.Errorf("query %d: got %+v, want measured %d", i, r, tc.value)
			}
		} else if r.Evidence != EvidenceUnavailable || r.IsInt || r.UnavailableReason != ReasonQueryFailure || caps["tx"] != ReasonQueryFailure {
			t.Errorf("query %d: unanswered field reported as %+v", i, r)
		}
	}
}

func TestFieldSamplerResponseIdentity(t *testing.T) {
	var f fieldSampler
	f.add(nvml.FieldDevNvlinkThroughputDataTx, 0, "tx0", "KiB")
	f.add(nvml.FieldDevNvlinkThroughputDataTx, 1, "tx1", "KiB")
	f.add(nvml.FieldDevNvlinkThroughputDataRx, 1, "rx1", "KiB")
	caps := make(CapabilitySet)
	for i := range 2 {
		mock := fieldMock(func(fields []nvml.FieldValue) error {
			if len(fields) != 3 || fields[0].ScopeId != 0 || fields[1].FieldId != nvml.FieldDevNvlinkThroughputDataTx {
				t.Fatalf("bad request on attempt %d: %v", i, fields)
			}
			for j := range fields {
				fields[j].NvmlReturn = nvml.Success
				fields[j].ValueType = nvml.ValueTypeUnsignedLongLong
				fields[j].Value.Data[0] = uint64(5 + j)
			}
			if i == 0 {
				fields[0].ScopeId = 1
				fields[1].FieldId = nvml.FieldDevNvlinkThroughputDataRx
				fields[1].NvmlReturn = nvml.ErrNotSupported
			}
			return nil
		})
		got := f.sample(mock, nil, caps)
		if len(got) != 3 || len(f.specs) != 3 {
			t.Fatalf("lost fields after changed identity: readings %v, pending %v", got, f.specs)
		}
		for j, r := range got {
			if i == 0 && j < 2 {
				if r.Evidence != EvidenceUnavailable || r.UnavailableReason != ReasonQueryFailure {
					t.Errorf("mismatched reply: %+v", r)
				}
			} else if r.Evidence != EvidenceMeasured || r.IntValue != uint64(5+j) {
				t.Errorf("valid reply: %+v", r)
			}
		}
	}
}
