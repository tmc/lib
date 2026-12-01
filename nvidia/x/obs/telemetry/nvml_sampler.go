package telemetry

import (
	"context"
	"errors"
	"fmt"
	"math"
	"time"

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
		var (
			failures []MetadataFailure
			warnings []string
		)

		uuid, uuidErr := d.UUID()
		if uuidErr != nil || uuid == "" {
			reason := ReasonQueryFailure
			if uuidErr != nil {
				reason = ClassifyNVMLError(uuidErr)
			}
			failures = append(failures, MetadataFailure{
				Property: "uuid",
				Reason:   reason,
				Error:    fmt.Sprintf("failed to query device UUID: %v", uuidErr),
			})
			warnings = append(warnings, "failed to query device UUID")
		}

		name, nameErr := d.Name()
		if nameErr != nil {
			failures = append(failures, MetadataFailure{
				Property: "name",
				Reason:   ClassifyNVMLError(nameErr),
				Error:    nameErr.Error(),
			})
		}

		idx, idxErr := d.Index()
		if idxErr != nil {
			failures = append(failures, MetadataFailure{
				Property: "index",
				Reason:   ClassifyNVMLError(idxErr),
				Error:    idxErr.Error(),
			})
		}

		var archStr string
		if arch, err := d.Architecture(); err == nil {
			archStr = fmt.Sprintf("0x%x", uint32(arch))
		} else {
			failures = append(failures, MetadataFailure{
				Property: "architecture",
				Reason:   ClassifyNVMLError(err),
				Error:    err.Error(),
			})
		}

		var powerLimit uint32
		if pl, err := d.EnforcedPowerLimit(); err == nil {
			powerLimit = pl
		} else {
			failures = append(failures, MetadataFailure{
				Property: "power_limit_mw",
				Reason:   ClassifyNVMLError(err),
				Error:    err.Error(),
			})
		}

		var maxSM uint32
		if sm, err := d.MaxCustomerBoostClock(nvml.ClockSm); err == nil {
			maxSM = sm
		} else {
			failures = append(failures, MetadataFailure{
				Property: "max_sm_clock_mhz",
				Reason:   ClassifyNVMLError(err),
				Error:    err.Error(),
			})
		}

		var maxMem uint32
		if mem, err := d.MaxCustomerBoostClock(nvml.ClockMem); err == nil {
			maxMem = mem
		} else {
			failures = append(failures, MetadataFailure{
				Property: "max_memory_clock_mhz",
				Reason:   ClassifyNVMLError(err),
				Error:    err.Error(),
			})
		}

		// MIG discovery
		migScope := MIGScopeDisabled
		migEnabled := false
		var migParentUUID string
		var migInstanceID int
		var hasMIGInstanceID bool
		var migComputeInstanceID int
		var hasMIGComputeInstanceID bool

		if isMig, err := d.IsMigDeviceHandle(); err == nil && isMig == 1 {
			migScope = MIGScopeMIGInstance
			migEnabled = true
			if parent, err := d.HandleFromMigDeviceHandle(); err == nil {
				if puuid, err := parent.UUID(); err == nil {
					migParentUUID = puuid
				}
			}
			if gi, err := d.GpuInstanceId(); err == nil {
				migInstanceID = int(gi)
				hasMIGInstanceID = true
			} else {
				failures = append(failures, MetadataFailure{
					Property: "mig_instance_id",
					Reason:   ClassifyNVMLError(err),
					Error:    err.Error(),
				})
				warnings = append(warnings, fmt.Sprintf("gpu instance id query failed: %v", err))
			}
			if ci, err := d.ComputeInstanceId(); err == nil {
				migComputeInstanceID = int(ci)
				hasMIGComputeInstanceID = true
			} else {
				failures = append(failures, MetadataFailure{
					Property: "mig_compute_instance_id",
					Reason:   ClassifyNVMLError(err),
					Error:    err.Error(),
				})
				warnings = append(warnings, fmt.Sprintf("compute instance id query failed: %v", err))
			}
		} else {
			currentMig, _, migErr := d.MigMode()
			if migErr != nil {
				if errors.Is(migErr, nvml.ErrNotSupported) || errors.Is(migErr, nvml.ErrFunctionNotFound) {
					migScope = MIGScopeUnsupported
				} else if errors.Is(migErr, nvml.ErrNoPermission) {
					migScope = MIGScopePermissionDenied
					warnings = append(warnings, fmt.Sprintf("mig mode query permission denied: %v", migErr))
				} else {
					migScope = MIGScopeUnknown
					warnings = append(warnings, fmt.Sprintf("mig mode query failed: %v", migErr))
				}
				failures = append(failures, MetadataFailure{
					Property: "mig_mode",
					Reason:   ClassifyNVMLError(migErr),
					Error:    migErr.Error(),
				})
			} else if currentMig == 1 {
				migScope = MIGScopePhysicalParent
				migEnabled = true
			} else {
				migScope = MIGScopeDisabled
				migEnabled = false
			}
		}

		status := DeviceStatusOk
		if uuid == "" {
			status = DeviceStatusUnidentifiable
		}

		// Dynamic per-field capability assessment
		fieldStatuses := make(map[string]string)
		var fieldCapabilities []string

		assessField := func(metric string, probeErr error) {
			if probeErr == nil {
				fieldStatuses[metric] = CapabilityQueryable
				fieldCapabilities = append(fieldCapabilities, metric)
			} else if errors.Is(probeErr, nvml.ErrNotSupported) || errors.Is(probeErr, nvml.ErrFunctionNotFound) {
				fieldStatuses[metric] = CapabilityUnsupported
			} else if errors.Is(probeErr, nvml.ErrNoPermission) {
				fieldStatuses[metric] = CapabilityPermissionDenied
			} else {
				fieldStatuses[metric] = CapabilityUnknown
			}
		}

		_, utilErr := d.UtilizationRates()
		assessField(MetricGPUUtilization, utilErr)
		assessField(MetricMemoryUtilization, utilErr)

		_, memErr := d.MemoryInfoV2()
		assessField(MetricMemoryUsedBytes, memErr)
		assessField(MetricMemoryTotalBytes, memErr)

		_, powerErr := d.PowerUsage()
		assessField(MetricPowerUsageMW, powerErr)

		_, energyErr := d.TotalEnergyConsumption()
		assessField(MetricTotalEnergyMJ, energyErr)

		_, tempErr := d.Temperature(nvml.TemperatureGpu)
		assessField(MetricTemperatureC, tempErr)

		_, smClockErr := d.ClockInfo(nvml.ClockSm)
		assessField(MetricSMClockMHz, smClockErr)

		_, memClockErr := d.ClockInfo(nvml.ClockMem)
		assessField(MetricMemoryClockMHz, memClockErr)

		_, eventErr := d.CurrentClocksEventReasons()
		assessField(MetricClocksEventReasons, eventErr)

		_, pcieRxErr := d.PcieThroughput(nvml.PcieUtilRxBytes)
		assessField(MetricPCIeRxBytesPerSec, pcieRxErr)

		_, pcieTxErr := d.PcieThroughput(nvml.PcieUtilTxBytes)
		assessField(MetricPCIeTxBytesPerSec, pcieTxErr)

		_, eccCorrErr := d.TotalEccErrors(nvml.MemoryErrorTypeCorrected, nvml.VolatileEcc)
		assessField("ecc_corrected_errors", eccCorrErr)

		_, eccUncorrErr := d.TotalEccErrors(nvml.MemoryErrorTypeUncorrected, nvml.VolatileEcc)
		assessField("ecc_uncorrected_errors", eccUncorrErr)

		s.metadata[i] = DeviceMetadata{
			UUID:                    uuid,
			Index:                   int(idx),
			Model:                   name,
			Architecture:            archStr,
			DriverVersion:           driverVersion,
			LibraryVersion:          libVersion,
			PowerLimitMW:            powerLimit,
			MaxSMClockMHz:           maxSM,
			MaxMemoryClockMHz:       maxMem,
			MIGEnabled:              migEnabled,
			MIGParentUUID:           migParentUUID,
			MIGInstanceID:           migInstanceID,
			HasMIGInstanceID:        hasMIGInstanceID,
			MIGComputeInstanceID:    migComputeInstanceID,
			HasMIGComputeInstanceID: hasMIGComputeInstanceID,
			MIGScope:                migScope,
			Status:                  status,
			Warnings:                warnings,
			MetadataFailures:        failures,
			FieldCapabilities:       fieldCapabilities,
			FieldStatuses:           fieldStatuses,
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

		addReadingWithBounds := func(name, unit string, val float64, intVal uint64, isInt bool, err error, qStart, qEnd int64) {
			r := Reading{
				Name:               name,
				Unit:               unit,
				Backend:            "nvml",
				DeviceUUID:         uuid,
				TimestampMonotonic: mono,
				TimestampUnix:      wall,
				QueryStartNanos:    qStart,
				QueryEndNanos:      qEnd,
				HasQueryBounds:     true,
				HasSourceTimestamp: false,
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

		// GPU & Memory utilization (shared NVML query)
		qStart := s.clock.NowMonotonic()
		util, utilErr := d.UtilizationRates()
		qEnd := s.clock.NowMonotonic()
		addReadingWithBounds(MetricGPUUtilization, UnitPercent, float64(util.Gpu), 0, false, utilErr, qStart, qEnd)
		addReadingWithBounds(MetricMemoryUtilization, UnitPercent, float64(util.Memory), 0, false, utilErr, qStart, qEnd)

		// Memory info (shared NVML query)
		qStart = s.clock.NowMonotonic()
		mem, memErr := d.MemoryInfoV2()
		qEnd = s.clock.NowMonotonic()
		addReadingWithBounds(MetricMemoryUsedBytes, UnitBytes, float64(mem.Used), mem.Used, true, memErr, qStart, qEnd)
		addReadingWithBounds(MetricMemoryTotalBytes, UnitBytes, float64(mem.Total), mem.Total, true, memErr, qStart, qEnd)

		// Power
		qStart = s.clock.NowMonotonic()
		power, powerErr := d.PowerUsage()
		qEnd = s.clock.NowMonotonic()
		addReadingWithBounds(MetricPowerUsageMW, UnitMilliwatts, float64(power), uint64(power), true, powerErr, qStart, qEnd)

		// Energy
		qStart = s.clock.NowMonotonic()
		energy, energyErr := d.TotalEnergyConsumption()
		qEnd = s.clock.NowMonotonic()
		addReadingWithBounds(MetricTotalEnergyMJ, UnitMillijoules, float64(energy), energy, true, energyErr, qStart, qEnd)

		// Temperature
		qStart = s.clock.NowMonotonic()
		temp, tempErr := d.Temperature(nvml.TemperatureGpu)
		qEnd = s.clock.NowMonotonic()
		addReadingWithBounds(MetricTemperatureC, UnitCelsius, float64(temp), uint64(temp), true, tempErr, qStart, qEnd)

		// Clocks
		qStart = s.clock.NowMonotonic()
		smClock, smErr := d.ClockInfo(nvml.ClockSm)
		qEnd = s.clock.NowMonotonic()
		addReadingWithBounds(MetricSMClockMHz, UnitMHz, float64(smClock), uint64(smClock), true, smErr, qStart, qEnd)

		qStart = s.clock.NowMonotonic()
		memClock, memClockErr := d.ClockInfo(nvml.ClockMem)
		qEnd = s.clock.NowMonotonic()
		addReadingWithBounds(MetricMemoryClockMHz, UnitMHz, float64(memClock), uint64(memClock), true, memClockErr, qStart, qEnd)

		// Clock event reasons
		qStart = s.clock.NowMonotonic()
		reasons, reasonsErr := d.CurrentClocksEventReasons()
		qEnd = s.clock.NowMonotonic()
		addReadingWithBounds(MetricClocksEventReasons, UnitBitmask, float64(reasons), reasons, true, reasonsErr, qStart, qEnd)

		// PCIe RX/TX throughput (NVML reports 1 KB/s granularity -> bytes_per_sec)
		qStart = s.clock.NowMonotonic()
		pcieRxKB, pcieRxErr := d.PcieThroughput(nvml.PcieUtilRxBytes)
		qEnd = s.clock.NowMonotonic()
		pcieRxBytes := uint64(pcieRxKB) * 1024
		addReadingWithBounds(MetricPCIeRxBytesPerSec, UnitBytesPerSec, float64(pcieRxBytes), pcieRxBytes, true, pcieRxErr, qStart, qEnd)

		qStart = s.clock.NowMonotonic()
		pcieTxKB, pcieTxErr := d.PcieThroughput(nvml.PcieUtilTxBytes)
		qEnd = s.clock.NowMonotonic()
		pcieTxBytes := uint64(pcieTxKB) * 1024
		addReadingWithBounds(MetricPCIeTxBytesPerSec, UnitBytesPerSec, float64(pcieTxBytes), pcieTxBytes, true, pcieTxErr, qStart, qEnd)

		// Volatile ECC counters
		qStart = s.clock.NowMonotonic()
		eccCorr, eccCorrErr := d.TotalEccErrors(nvml.MemoryErrorTypeCorrected, nvml.VolatileEcc)
		qEnd = s.clock.NowMonotonic()
		addReadingWithBounds("ecc_corrected_errors", "count", float64(eccCorr), eccCorr, true, eccCorrErr, qStart, qEnd)

		qStart = s.clock.NowMonotonic()
		eccUncorr, eccUncorrErr := d.TotalEccErrors(nvml.MemoryErrorTypeUncorrected, nvml.VolatileEcc)
		qEnd = s.clock.NowMonotonic()
		addReadingWithBounds("ecc_uncorrected_errors", "count", float64(eccUncorr), eccUncorr, true, eccUncorrErr, qStart, qEnd)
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

// CapabilitySet reports the latest probe status of each query on one GPU.
// Unsupported queries are omitted after their first definitive rejection.
type CapabilitySet map[string]string

func (c CapabilitySet) record(name string, err error) {
	status := "available"
	if err != nil {
		status = ClassifyNVMLError(err)
	}
	c[name] = status
}

func nvmlUnsupported(err error) bool {
	return errors.Is(err, nvml.ErrNotSupported) || errors.Is(err, nvml.ErrFunctionNotFound)
}

func counterReading(name, unit string, value uint64, err error) Reading {
	r := gaugeReading(name, unit, float64(value), err)
	if err == nil {
		r.IntValue, r.IsInt = value, true
	}
	return r
}

func gaugeReading(name, unit string, value float64, err error) Reading {
	r := Reading{Name: name, Unit: unit, Backend: "nvml", Evidence: EvidenceMeasured, Value: value}
	if err != nil {
		r.Value = 0
		r.Evidence = EvidenceUnavailable
		r.UnavailableReason = ClassifyNVMLError(err)
	}
	return r
}

type nvmlQuery struct {
	name string
	read func([]Reading) ([]Reading, error)
}

type extendedDevice struct {
	meta                  DeviceMetadata
	caps                  CapabilitySet
	fast, medium          []nvmlQuery
	topology, fields      fieldSampler
	gpm                   *gpmSampler
	gpmProbe              func() (*gpmSampler, error)
	utilization           func() (nvml.Utilization, error)
	fieldDevice           fieldDevice
	nvlinkReady, c2cReady bool
	linkQueries           func(uint64)
	process               processSampler
	xidProbe              func() (XIDSource, error)
}

func pollQueries(queries []nvmlQuery, dst []Reading, caps CapabilitySet) ([]nvmlQuery, []Reading) {
	pending := queries[:0]
	for _, q := range queries {
		var err error
		dst, err = q.read(dst)
		caps.record(q.name, err)
		if !nvmlUnsupported(err) {
			pending = append(pending, q)
		}
	}
	return pending, dst
}

func addCounter[T ~uint32 | ~uint64](queries *[]nvmlQuery, name, unit string, read func() (T, error)) {
	*queries = append(*queries, nvmlQuery{name, func(dst []Reading) ([]Reading, error) {
		v, err := read()
		return append(dst, counterReading(name, unit, uint64(v), err)), err
	}})
}

func addScaled[T ~uint32 | ~uint64](queries *[]nvmlQuery, name, unit string, scale float64, read func() (T, error)) {
	*queries = append(*queries, nvmlQuery{name, func(dst []Reading) ([]Reading, error) {
		v, err := read()
		return append(dst, gaugeReading(name, unit, float64(v)*scale, err)), err
	}})
}

func newExtendedDevice(d nvml.Device, meta DeviceMetadata) *extendedDevice {
	s := &extendedDevice{meta: meta, caps: make(CapabilitySet), utilization: d.UtilizationRates, fieldDevice: d}
	fast, medium := &s.fast, &s.medium
	s.gpmProbe = func() (*gpmSampler, error) {
		device := d
		var migID *uint32
		if meta.HasMIGInstanceID {
			parent, err := d.HandleFromMigDeviceHandle()
			if err != nil {
				return nil, err
			}
			device = parent
			id := uint32(meta.MIGInstanceID)
			migID = &id
		}
		ok, err := device.GpmSupported()
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, nvml.ErrNotSupported
		}
		return newGPMSampler(device, migID)
	}
	addCounter(medium, "mig_enabled", "bool", func() (uint32, error) {
		current, _, err := d.MigMode()
		return current, err
	})
	addScaled(fast, "power_usage_w", "W", 0.001, d.PowerUsage)
	addScaled(medium, "power_management_limit_w", "W", 0.001, d.PowerManagementLimit)
	addScaled(medium, "enforced_power_limit_w", "W", 0.001, d.EnforcedPowerLimit)
	addScaled(fast, "total_energy_j", "J", 0.001, d.TotalEnergyConsumption)
	addCounter(fast, MetricTemperatureC, UnitCelsius, func() (uint32, error) { return d.Temperature(nvml.TemperatureGpu) })
	s.fields.add(nvml.FieldDevMemoryTemp, 0, "memory_temperature_c", UnitCelsius)
	s.topology.add(nvml.FieldDevNvlinkLinkCount, 0, "nvlink_links_total", "count")
	s.topology.add(nvml.FieldDevC2CLinkCount, 0, "c2c_link_count", "count")
	s.linkQueries = func(count uint64) { s.addLinkQueries(d, count) }

	for _, clock := range []struct {
		name string
		kind nvml.ClockType
	}{
		{"sm", nvml.ClockSm}, {"memory", nvml.ClockMem}, {"graphics", nvml.ClockGraphics},
	} {
		addCounter(fast, clock.name+"_clock_mhz", UnitMHz, func() (uint32, error) { return d.ClockInfo(clock.kind) })
		addCounter(medium, clock.name+"_max_clock_mhz", UnitMHz, func() (uint32, error) { return d.MaxClockInfo(clock.kind) })
	}
	throttle := throttleQuery(d)
	*fast = append(*fast, nvmlQuery{"throttle", func(dst []Reading) ([]Reading, error) {
		mask, err := throttle()
		return throttleReadings(dst, mask, err), err
	}})
	*fast = append(*fast, nvmlQuery{"memory", func(dst []Reading) ([]Reading, error) {
		m, err := d.MemoryInfoV2()
		return append(dst,
			counterReading("memory_used_bytes", UnitBytes, m.Used, err),
			counterReading("memory_free_bytes", UnitBytes, m.Free, err),
			counterReading("memory_reserved_bytes", UnitBytes, m.Reserved, err),
			counterReading("memory_total_bytes", UnitBytes, m.Total, err),
		), err
	}}, nvmlQuery{"bar1", func(dst []Reading) ([]Reading, error) {
		m, err := d.BAR1MemoryInfo()
		return append(dst,
			counterReading("bar1_used_bytes", UnitBytes, m.Bar1Used, err),
			counterReading("bar1_free_bytes", UnitBytes, m.Bar1Free, err),
			counterReading("bar1_total_bytes", UnitBytes, m.Bar1Total, err),
		), err
	}})
	for _, video := range []struct {
		name string
		read func() (uint32, uint32, error)
	}{
		{"encoder_utilization", d.EncoderUtilization}, {"decoder_utilization", d.DecoderUtilization},
	} {
		addCounter(fast, video.name, UnitPercent, func() (uint32, error) {
			value, _, err := video.read()
			return value, err
		})
	}
	for _, pcie := range []struct {
		name      string
		direction nvml.PcieUtilCounter
	}{
		{MetricPCIeRxBytesPerSec, nvml.PcieUtilRxBytes}, {MetricPCIeTxBytesPerSec, nvml.PcieUtilTxBytes},
	} {
		addCounter(fast, pcie.name, UnitBytesPerSec, func() (uint64, error) {
			kib, err := d.PcieThroughput(pcie.direction)
			return uint64(kib) * 1024, err
		})
	}
	addCounter(medium, "pcie_replay", "count", d.PcieReplayCounter)
	for _, link := range []struct {
		name         string
		current, max func() (uint32, error)
	}{
		{"generation", d.CurrPcieLinkGeneration, d.MaxPcieLinkGeneration},
		{"width", d.CurrPcieLinkWidth, d.MaxPcieLinkWidth},
	} {
		current, maximum := cachedUint32(link.current), cachedUint32(link.max)
		*medium = append(*medium, nvmlQuery{"pcie_" + link.name, func(dst []Reading) ([]Reading, error) {
			c, ce := current()
			m, me := maximum()
			both := errors.Join(ce, me)
			var degraded uint64
			if c < m {
				degraded = 1
			}
			dst = append(dst, counterReading("pcie_"+link.name, "count", uint64(c), ce),
				counterReading("pcie_max_"+link.name, "count", uint64(m), me),
				counterReading("pcie_"+link.name+"_degraded", "bool", degraded, both))
			// A single unsupported subquery must not disable the other.
			if nvmlUnsupported(ce) && nvmlUnsupported(me) {
				return dst, nvml.ErrNotSupported
			}
			if ce != nil && me != nil {
				return dst, fmt.Errorf("pcie %s: %v", link.name, both)
			}
			return dst, nil
		}})
	}
	s.addECC(d)
	s.process = newProcessSampler(d)
	return s
}

func cachedUint32(read func() (uint32, error)) func() (uint32, error) {
	var unsupported error
	return func() (uint32, error) {
		if unsupported != nil {
			return 0, unsupported
		}
		value, err := read()
		if nvmlUnsupported(err) {
			unsupported = err
		}
		return value, err
	}
}

func (s *extendedDevice) addECC(d nvml.Device) {
	for _, lifetime := range []struct {
		name string
		kind nvml.EccCounterType
	}{
		{"volatile", nvml.VolatileEcc}, {"aggregate", nvml.AggregateEcc},
	} {
		for _, severity := range []struct {
			name string
			kind nvml.MemoryErrorType
		}{
			{"corrected", nvml.MemoryErrorTypeCorrected}, {"uncorrected", nvml.MemoryErrorTypeUncorrected},
		} {
			name := "ecc_" + lifetime.name + "_" + severity.name
			addCounter(&s.medium, name, "count", func() (uint64, error) { return d.TotalEccErrors(severity.kind, lifetime.kind) })
			s.medium = append(s.medium, nvmlQuery{name + "_detailed", func(dst []Reading) ([]Reading, error) {
				v, err := d.DetailedEccErrors(severity.kind, lifetime.kind)
				return append(dst,
					counterReading(name+"_l1", "count", v.L1Cache, err),
					counterReading(name+"_l2", "count", v.L2Cache, err),
					counterReading(name+"_register_file", "count", v.RegisterFile, err),
					counterReading(name+"_device_memory", "count", v.DeviceMemory, err),
				), err
			}})
			addCounter(&s.medium, name+"_dram", "count", func() (uint64, error) {
				var v uint64
				err := d.MemoryErrorCounter(severity.kind, lifetime.kind, nvml.MemoryLocationDeviceMemory, &v)
				return v, err
			})
		}
	}
	s.medium = append(s.medium, nvmlQuery{"ecc_sram", func(dst []Reading) ([]Reading, error) {
		v := nvml.EccSramErrorStatus{Version: nvml.EccSramErrorStatusV1Version}
		err := d.SramEccErrorStatus(&v)
		return append(dst,
			counterReading("ecc_volatile_corrected_sram", "count", v.VolatileCor, err),
			counterReading("ecc_volatile_uncorrected_sram_parity", "count", v.VolatileUncParity, err),
			counterReading("ecc_volatile_uncorrected_sram_secded", "count", v.VolatileUncSecDed, err),
			counterReading("ecc_aggregate_corrected_sram", "count", v.AggregateCor, err),
			counterReading("ecc_aggregate_uncorrected_sram_parity", "count", v.AggregateUncParity, err),
			counterReading("ecc_aggregate_uncorrected_sram_secded", "count", v.AggregateUncSecDed, err),
		), err
	}})
	s.medium = append(s.medium, nvmlQuery{"remapped_rows", func(dst []Reading) ([]Reading, error) {
		corrected, uncorrected, pending, failure, err := d.RemappedRows()
		return append(dst,
			counterReading("remapped_rows_correctable", "count", uint64(corrected), err),
			counterReading("remapped_rows_uncorrectable", "count", uint64(uncorrected), err),
			counterReading("remapped_rows_pending", "bool", uint64(pending), err),
			counterReading("remapped_rows_failure", "bool", uint64(failure), err),
		), err
	}})
	addCounter(&s.medium, "retired_pages_pending", "bool", func() (uint32, error) {
		var v nvml.EnableState
		err := d.RetiredPagesPendingStatus(&v)
		return uint32(v), err
	})
}

func (s *extendedDevice) addLinkQueries(d nvml.Device, count uint64) {
	count = min(count, 72)
	states := make([]func() (uint32, error), count)
	for port := range uint32(count) {
		states[port] = cachedUint32(func() (uint32, error) {
			state, err := d.NvLinkState(port)
			return uint32(state), err
		})
		for _, counter := range []struct {
			name string
			id   nvml.NvLinkErrorCounter
		}{
			{"replay", nvml.NvlinkErrorDlReplay}, {"recovery", nvml.NvlinkErrorDlRecovery},
			{"crc_flit", nvml.NvlinkErrorDlCrcFlit}, {"crc_data", nvml.NvlinkErrorDlCrcData},
			{"ecc", nvml.NvlinkErrorDlEccData},
		} {
			addCounter(&s.medium, fmt.Sprintf("nvlink_%d_%s", port, counter.name), "count", func() (uint64, error) {
				return d.NvLinkErrorCounter(port, counter.id)
			})
		}
	}
	s.medium = append(s.medium, nvmlQuery{"nvlink_link_states", func(dst []Reading) ([]Reading, error) {
		var active uint64
		var firstErr error
		allUnsupported := len(states) != 0
		for _, state := range states {
			value, err := state()
			if err != nil && firstErr == nil {
				firstErr = err
			}
			if !nvmlUnsupported(err) {
				allUnsupported = false
			}
			if err == nil && value == uint32(nvml.FeatureEnabled) {
				active++
			}
		}
		dst = append(dst, counterReading("nvlink_links_active", "count", active, firstErr),
			counterReading("nvlink_links_inactive", "count", count-active, firstErr))
		if allUnsupported {
			return dst, nvml.ErrNotSupported
		}
		if nvmlUnsupported(firstErr) {
			return dst, fmt.Errorf("partial nvlink states: %v", firstErr)
		}
		return dst, firstErr
	}})
}

type processDevice interface {
	ComputeRunningProcessesInto([]nvml.ProcessInfo) (int, error)
	GraphicsRunningProcessesInto([]nvml.ProcessInfo) (int, error)
	ProcessesUtilization(uint64) ([]nvml.ProcessUtilizationInfoV1, error)
}

type runningProcesses struct {
	name   string
	read   func([]nvml.ProcessInfo) (int, error)
	buffer []nvml.ProcessInfo
}

type processSampler struct {
	running     [2]runningProcesses
	utilization func(uint64) ([]nvml.ProcessUtilizationInfoV1, error)
	lastSeen    uint64
}

func newProcessSampler(d processDevice) processSampler {
	return processSampler{
		running: [2]runningProcesses{
			{"compute", d.ComputeRunningProcessesInto, make([]nvml.ProcessInfo, 64)},
			{"graphics", d.GraphicsRunningProcessesInto, make([]nvml.ProcessInfo, 64)},
		},
		utilization: d.ProcessesUtilization,
	}
}

// GPUProcess records a live compute or graphics context and its memory.
type GPUProcess struct {
	Kind            string
	Info            nvml.ProcessInfo
	MemoryAvailable bool
}

func (p *processSampler) sample(out *GPUCollection, caps CapabilitySet) {
	for i := range p.running {
		r := &p.running[i]
		if r.read == nil {
			continue
		}
		n, err := r.read(r.buffer)
		if errors.Is(err, nvml.ErrInsufficientSize) && len(r.buffer) < 65536 {
			r.buffer = make([]nvml.ProcessInfo, 2*len(r.buffer))
			n, err = r.read(r.buffer)
		}
		if err == nil && (n < 0 || n > len(r.buffer)) {
			err = fmt.Errorf("process count %d exceeds buffer of %d", n, len(r.buffer))
		}
		caps.record("process_"+r.name, err)
		if nvmlUnsupported(err) {
			r.read = nil
		}
		if err != nil {
			continue
		}
		for _, info := range r.buffer[:n] {
			out.Processes = append(out.Processes, GPUProcess{r.name, info, info.UsedGpuMemory != math.MaxUint64})
		}
	}
	if p.utilization == nil {
		return
	}
	samples, err := p.utilization(p.lastSeen)
	if errors.Is(err, nvml.ErrNotFound) {
		err = nil
	}
	caps.record("process_utilization", err)
	if nvmlUnsupported(err) {
		p.utilization = nil
	}
	if err != nil {
		return
	}
	start := len(out.ProcessUtilization)
	for _, sample := range samples {
		if sample.TimeStamp > p.lastSeen {
			out.ProcessUtilization = append(out.ProcessUtilization, sample)
		}
	}
	for _, sample := range out.ProcessUtilization[start:] {
		p.lastSeen = max(p.lastSeen, sample.TimeStamp)
	}
}

func (s *extendedDevice) sampleFast(out *GPUCollection, now time.Time) {
	s.fast, out.Readings = pollQueries(s.fast, out.Readings, s.caps)
	if s.gpmProbe != nil {
		var err error
		s.gpm, err = s.gpmProbe()
		s.caps.record("gpm", err)
		if err == nil || nvmlUnsupported(err) {
			s.gpmProbe = nil
		}
	}
	if s.gpm != nil {
		metrics, err := s.gpm.sample(now)
		s.caps.record("gpm", err)
		if nvmlUnsupported(err) {
			out.Err = errors.Join(out.Err, s.gpm.close())
			s.gpm = nil
		}
		for _, metric := range metrics {
			var status error
			if metric.NvmlReturn != nvml.Success {
				status = metric.NvmlReturn
			}
			s.caps.record(nvml.GpmMetricId(metric.MetricId).String(), status)
			out.GPM = append(out.GPM, metric)
		}
		if len(metrics) != 0 {
			s.gpm.discardUnsupported()
			if s.gpm.params.NumMetrics == 0 {
				s.caps.record("gpm", nvml.ErrNotSupported)
				out.Err = errors.Join(out.Err, s.gpm.close())
				s.gpm = nil
			}
		}
	}
	if s.gpm == nil && s.utilization != nil {
		v, err := s.utilization()
		s.caps.record("utilization_fallback", err)
		if nvmlUnsupported(err) {
			s.utilization = nil
		}
		for _, r := range []Reading{
			gaugeReading(MetricGPUUtilization, UnitPercent, float64(v.Gpu), err),
			gaugeReading(MetricMemoryUtilization, UnitPercent, float64(v.Memory), err),
		} {
			r.Backend = "nvml_utilization_rates_fallback"
			out.Readings = append(out.Readings, r)
		}
	}
}

func (s *extendedDevice) sampleMedium(out *GPUCollection) {
	start := len(out.Readings)
	out.Readings = s.topology.sample(s.fieldDevice, out.Readings, s.caps)
	for _, r := range out.Readings[start:] {
		if r.Evidence != EvidenceMeasured || !r.IsInt {
			continue
		}
		switch r.Name {
		case "nvlink_links_total":
			if !s.nvlinkReady {
				s.nvlinkReady = true
				if r.IntValue > 0 {
					s.fields.addNVLink(r.IntValue)
				}
				s.linkQueries(r.IntValue)
			}
		case "c2c_link_count":
			if !s.c2cReady {
				s.c2cReady = true
				s.fields.addC2C(r.IntValue)
			}
		}
	}
	topology := s.topology.specs[:0]
	for _, spec := range s.topology.specs {
		if s.caps[spec.name] != "available" {
			topology = append(topology, spec)
		}
	}
	s.topology.specs = topology
	out.Readings = s.fields.sample(s.fieldDevice, out.Readings, s.caps)
	s.medium, out.Readings = pollQueries(s.medium, out.Readings, s.caps)
	s.process.sample(out, s.caps)
}
