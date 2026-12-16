package telemetry

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/nvml"
)

type fieldDevice interface {
	FieldValues(int32, *nvml.FieldValue) error
}

type fieldSpec struct {
	id, scope  uint32
	name, unit string
}

type fieldSampler struct {
	specs  []fieldSpec
	values []nvml.FieldValue
}

func (f *fieldSampler) add(id, scope uint32, name, unit string) {
	f.specs = append(f.specs, fieldSpec{id, scope, name, unit})
	f.values = append(f.values, nvml.FieldValue{})
}

func (f *fieldSampler) sample(d fieldDevice, dst []Reading, caps CapabilitySet) []Reading {
	next := 0
	for start := 0; start < len(f.specs); {
		end := min(start+64, len(f.specs))
		// An untouched field is neither a measured zero nor proof that
		// the field is unsupported. Keep it for the next sample.
		values := f.values[start:end]
		for i, spec := range f.specs[start:end] {
			values[i] = nvml.FieldValue{FieldId: spec.id, ScopeId: spec.scope, NvmlReturn: nvml.ErrUnknown}
		}
		err := d.FieldValues(int32(len(values)), &values[0])
		for i, spec := range f.specs[start:end] {
			status := err
			if status == nil {
				// A reply for another port cannot establish either
				// the value or support of the requested field.
				v := &values[i]
				switch {
				case v.FieldId != spec.id || v.ScopeId != spec.scope:
					status = nvml.ErrUnknown
				case v.NvmlReturn != nvml.Success:
					status = v.NvmlReturn
				}
			}
			caps.record(spec.name, status)
			dst = append(dst, fieldReading(spec, values[i], status))
			if !nvmlUnsupported(status) {
				f.specs[next] = spec
				next++
			}
		}
		start = end
	}
	f.specs = f.specs[:next]
	return dst
}

func fieldReading(s fieldSpec, v nvml.FieldValue, err error) Reading {
	if err != nil {
		return counterReading(s.name, s.unit, 0, err)
	}
	switch v.ValueType {
	case nvml.ValueTypeDouble:
		return gaugeReading(s.name, s.unit, v.Value.Float64(), nil)
	case nvml.ValueTypeSignedLongLong:
		return gaugeReading(s.name, s.unit, float64(v.Value.Int64()), nil)
	case nvml.ValueTypeSignedInt:
		return gaugeReading(s.name, s.unit, float64(v.Value.Int32()), nil)
	case nvml.ValueTypeUnsignedInt:
		return counterReading(s.name, s.unit, uint64(v.Value.Uint32()), nil)
	case nvml.ValueTypeUnsignedLong:
		return counterReading(s.name, s.unit, v.Value.UnsignedLong(), nil)
	case nvml.ValueTypeUnsignedLongLong:
		return counterReading(s.name, s.unit, v.Value.Uint64(), nil)
	case nvml.ValueTypeUnsignedShort:
		return counterReading(s.name, s.unit, uint64(v.Value.Uint16()), nil)
	default:
		return counterReading(s.name, s.unit, 0, fmt.Errorf("unknown field value type %d", v.ValueType))
	}
}

func (f *fieldSampler) addNVLink(count uint64) {
	traffic := []fieldSpec{
		{id: nvml.FieldDevNvlinkThroughputDataTx, name: "data_tx_kib", unit: "KiB"},
		{id: nvml.FieldDevNvlinkThroughputDataRx, name: "data_rx_kib", unit: "KiB"},
		{id: nvml.FieldDevNvlinkThroughputRawTx, name: "raw_tx_kib", unit: "KiB"},
		{id: nvml.FieldDevNvlinkThroughputRawRx, name: "raw_rx_kib", unit: "KiB"},
	}
	for _, s := range traffic {
		f.add(s.id, math.MaxUint32, "nvlink_total_"+s.name, s.unit)
	}
	for port := uint32(0); port < uint32(min(count, 72)); port++ {
		prefix := fmt.Sprintf("nvlink_%d_", port)
		for _, s := range traffic {
			f.add(s.id, port, prefix+s.name, s.unit)
		}
		for bin := uint32(0); bin <= 15; bin++ {
			f.add(nvml.FieldDevNvlinkCountFecHistory0+bin, port, fmt.Sprintf("%sfec_%d", prefix, bin), "count")
		}
		f.add(nvml.FieldDevNvlinkCountEffectiveBer, port, prefix+"effective_ber", "nvml_ber")
		f.add(nvml.FieldDevNvlinkCountRawBerV2, port, prefix+"raw_ber", "nvml_ber")
		f.add(nvml.FieldDevNvlinkCountLinkRecoveryEvents, port, prefix+"recovery_events", "count")
		f.add(nvml.FieldDevNvlinkGetSpeed, port, prefix+"speed", "MB/s")
	}
}

func (f *fieldSampler) addC2C(count uint64) {
	for port := uint32(0); port < uint32(min(count, 72)); port++ {
		prefix := fmt.Sprintf("c2c_%d_", port)
		f.add(nvml.FieldDevC2CLinkGetStatus, port, prefix+"status", "state")
		f.add(nvml.FieldDevC2CLinkGetMaxBw, port, prefix+"max_bandwidth", "MB/s")
		f.add(nvml.FieldDevC2CLinkErrorIntr, port, prefix+"error_intr", "count")
		f.add(nvml.FieldDevC2CLinkErrorReplay, port, prefix+"error_replay", "count")
		f.add(nvml.FieldDevC2CLinkErrorReplayB2B, port, prefix+"error_replay_b2b", "count")
	}
}
