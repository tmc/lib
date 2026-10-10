package nvtelemetry

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/nvml"
)

// NVMLSampler acquires live hardware telemetry from NVIDIA GPUs through NVML.
type NVMLSampler struct {
	devices  []nvml.Device
	metadata []DeviceMetadata
	clock    Clock
}

// NewNVMLSampler creates a sampler for the given devices. If devices is empty,
// it queries all available NVML devices.
func NewNVMLSampler(clock Clock, devices ...nvml.Device) (*NVMLSampler, error) {
	if clock == nil {
		clock = RealClock{}
	}
	s := &NVMLSampler{
		clock: clock,
	}

	if len(devices) == 0 {
		count, err := nvml.DeviceGetCount()
		if err != nil {
			return nil, fmt.Errorf("device get count: %w", err)
		}
		for i := uint32(0); i < count; i++ {
			d, err := nvml.NewDeviceByIndex(i)
			if err != nil {
				return nil, fmt.Errorf("device handle by index %d: %w", i, err)
			}
			devices = append(devices, d)
		}
	}

	driverVersion, _ := nvml.SystemGetDriverVersion()
	libVersion, _ := nvml.SystemGetNVMLVersion()

	s.devices = devices
	s.metadata = make([]DeviceMetadata, len(devices))
	for i, d := range devices {
		uuid, _ := d.UUID()
		name, _ := d.Name()
		idx, _ := d.Index()
		var archStr string
		if arch, err := d.Architecture(); err == nil {
			archStr = fmt.Sprintf("0x%x", uint32(arch))
		}
		var powerLimit uint32
		if pl, err := d.EnforcedPowerLimit(); err == nil {
			powerLimit = pl
		}
		var maxSM uint32
		if sm, err := d.MaxCustomerBoostClock(nvml.ClockSm); err == nil {
			maxSM = sm
		}
		var maxMem uint32
		if mem, err := d.MaxCustomerBoostClock(nvml.ClockMem); err == nil {
			maxMem = mem
		}
		currentMig, _, migErr := d.MigMode()

		s.metadata[i] = DeviceMetadata{
			UUID:              uuid,
			Index:             int(idx),
			Model:             name,
			Architecture:      archStr,
			DriverVersion:     driverVersion,
			LibraryVersion:    libVersion,
			PowerLimitMW:      powerLimit,
			MaxSMClockMHz:     maxSM,
			MaxMemoryClockMHz: maxMem,
			MIGEnabled:        migErr == nil && currentMig == 1,
			FieldCapabilities: []string{
				MetricGPUUtilization,
				MetricMemoryUtilization,
				MetricMemoryUsedBytes,
				MetricMemoryTotalBytes,
				MetricPowerUsageMW,
				MetricTotalEnergyMJ,
				MetricTemperatureC,
				MetricSMClockMHz,
				MetricMemoryClockMHz,
				MetricClocksEventReasons,
			},
		}
	}

	return s, nil
}

// Devices returns metadata for all sampled devices.
func (s *NVMLSampler) Devices() []DeviceMetadata {
	out := make([]DeviceMetadata, len(s.metadata))
	copy(out, s.metadata)
	return out
}

// Sample polls telemetry readings across all devices.
func (s *NVMLSampler) Sample(ctx context.Context) ([]Reading, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	mono := s.clock.NowMonotonic()
	wall := s.clock.NowUnix()

	var readings []Reading
	for i, d := range s.devices {
		meta := s.metadata[i]
		uuid := meta.UUID

		addReading := func(name, unit string, val float64, intVal uint64, isInt bool, err error) {
			r := Reading{
				Name:               name,
				Unit:               unit,
				Backend:            "nvml",
				DeviceUUID:         uuid,
				TimestampMonotonic: mono,
				TimestampUnix:      wall,
			}
			if err != nil {
				r.Evidence = EvidenceUnavailable
				r.UnavailableReason = ClassifyNVMLError(err)
			} else {
				r.Evidence = EvidenceMeasured
				r.Value = val
				r.IntValue = intVal
				r.IsInt = isInt
			}
			readings = append(readings, r)
		}

		// GPU & Memory utilization
		util, err := d.UtilizationRates()
		addReading(MetricGPUUtilization, UnitPercent, float64(util.Gpu), 0, false, err)
		addReading(MetricMemoryUtilization, UnitPercent, float64(util.Memory), 0, false, err)

		// Memory info
		mem, err := d.MemoryInfo()
		addReading(MetricMemoryUsedBytes, UnitBytes, float64(mem.Used), mem.Used, true, err)
		addReading(MetricMemoryTotalBytes, UnitBytes, float64(mem.Total), mem.Total, true, err)

		// Power
		power, err := d.PowerUsage()
		addReading(MetricPowerUsageMW, UnitMilliwatts, float64(power), uint64(power), true, err)

		// Energy
		energy, err := d.TotalEnergyConsumption()
		addReading(MetricTotalEnergyMJ, UnitMillijoules, float64(energy), energy, true, err)

		// Temperature
		temp, err := d.Temperature(nvml.TemperatureGpu)
		addReading(MetricTemperatureC, UnitCelsius, float64(temp), uint64(temp), true, err)

		// Clocks
		smClock, err := d.ClockInfo(nvml.ClockSm)
		addReading(MetricSMClockMHz, UnitMHz, float64(smClock), uint64(smClock), true, err)

		memClock, err := d.ClockInfo(nvml.ClockMem)
		addReading(MetricMemoryClockMHz, UnitMHz, float64(memClock), uint64(memClock), true, err)

		// Clock event reasons
		reasons, err := d.CurrentClocksEventReasons()
		addReading(MetricClocksEventReasons, UnitBitmask, float64(reasons), reasons, true, err)
	}

	return readings, nil
}

// ClassifyNVMLError translates NVML errors into canonical unavailable reasons.
func ClassifyNVMLError(err error) string {
	if err == nil {
		return ""
	}
	if errors.Is(err, nvml.ErrNotSupported) || errors.Is(err, nvml.ErrFunctionNotFound) {
		return ReasonUnsupported
	}
	if errors.Is(err, nvml.ErrNoPermission) {
		return ReasonPermissionDenied
	}
	if errors.Is(err, nvml.ErrGpuIsLost) {
		return ReasonGPULost
	}
	return ReasonQueryFailure
}
