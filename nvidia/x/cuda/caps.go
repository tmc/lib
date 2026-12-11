package cuda

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
)

// MemoryModel describes a CUDA device's host-device memory architecture.
type MemoryModel uint8

const (
	// MemoryDiscrete indicates dedicated device VRAM (PCIe/SXM, e.g. T4, A100, H100, L40S, RTX 4090/5090, B200).
	// Check DeviceCaps.HasHMM for Linux HMM pageable memory access.
	MemoryDiscrete MemoryModel = iota
	// MemoryCoherentC2C indicates NVLink-C2C ATS coherent memory (GH200, GB200, GB300):
	// Integrated == 0 && PageableMemoryAccess && HostPageTables.
	MemoryCoherentC2C
	// MemoryIntegrated indicates shared SoC RAM (GB10, Jetson Orin, Thor): Integrated == 1.
	MemoryIntegrated
)

// String returns a human-readable name for the memory model.
func (m MemoryModel) String() string {
	switch m {
	case MemoryDiscrete:
		return "discrete"
	case MemoryCoherentC2C:
		return "coherent-c2c"
	case MemoryIntegrated:
		return "integrated"
	default:
		return fmt.Sprintf("MemoryModel(%d)", m)
	}
}

// DeviceCaps holds live hardware capabilities queried from a CUDA device.
type DeviceCaps struct {
	SM                     SM
	Name                   string
	SMCount                int
	L2CacheBytes           int64
	TotalMemBytes          uint64
	MaxSharedPerBlock      int // DevAttrMaxSharedMemoryPerBlock
	MaxSharedPerBlockOptin int // DevAttrMaxSharedMemoryPerBlockOptin
	MaxSharedPerSM         int // DevAttrMaxSharedMemoryPerMultiprocessor
	MaxThreadsPerSM        int
	MaxBlocksPerSM         int
	MemoryModel            MemoryModel
	HasHMM                 bool // MemoryDiscrete && PageableMemoryAccess && !HostPageTables
	UnifiedAddressing      bool
	PageableMemoryAccess   bool
	HostPageTables         bool
	ConcurrentManaged      bool // DevAttrConcurrentManagedAccess
	MulticastSupported     bool // DevAttrMulticastSupported
	ClusterLaunch          bool // SM.AtLeast(9, 0)
}

type capsSource struct {
	name     func() (string, error)
	totalMem func() (uint64, error)
	sm       func() (SM, error)
	attr     func(driver.DeviceAttribute) (int, error)
}

// Caps queries live hardware capabilities from the CUDA device.
func (d *Device) Caps() (DeviceCaps, error) {
	if d == nil {
		return DeviceCaps{}, fmt.Errorf("cuda: nil device")
	}
	return deviceCapsFrom(capsSource{
		name:     d.Name,
		totalMem: d.TotalMem,
		sm:       d.SM,
		attr:     d.Attribute,
	})
}

func deviceCapsFrom(src capsSource) (DeviceCaps, error) {
	sm, err := src.sm()
	if err != nil {
		return DeviceCaps{}, err
	}
	name, err := src.name()
	if err != nil {
		return DeviceCaps{}, err
	}
	totalMem, err := src.totalMem()
	if err != nil {
		return DeviceCaps{}, err
	}

	smCount, err := src.attr(driver.DevAttrMultiprocessorCount)
	if err != nil {
		return DeviceCaps{}, err
	}
	l2Bytes, err := src.attr(driver.DevAttrL2CacheSize)
	if err != nil {
		return DeviceCaps{}, err
	}
	maxSharedBlock, err := src.attr(driver.DevAttrMaxSharedMemoryPerBlock)
	if err != nil {
		return DeviceCaps{}, err
	}
	maxSharedOptin, err := src.attr(driver.DevAttrMaxSharedMemoryPerBlockOptin)
	if err != nil {
		return DeviceCaps{}, err
	}
	maxSharedSM, err := src.attr(driver.DevAttrMaxSharedMemoryPerMultiprocessor)
	if err != nil {
		return DeviceCaps{}, err
	}
	maxThreadsSM, err := src.attr(driver.DevAttrMaxThreadsPerMultiprocessor)
	if err != nil {
		return DeviceCaps{}, err
	}
	maxBlocksSM, err := src.attr(driver.DevAttrMaxBlocksPerMultiprocessor)
	if err != nil {
		return DeviceCaps{}, err
	}
	integrated, err := src.attr(driver.DevAttrIntegrated)
	if err != nil {
		return DeviceCaps{}, err
	}
	unifiedAddr, err := src.attr(driver.DevAttrUnifiedAddressing)
	if err != nil {
		return DeviceCaps{}, err
	}
	pageable, err := src.attr(driver.DevAttrPageableMemoryAccess)
	if err != nil {
		return DeviceCaps{}, err
	}
	hostPageTables, err := src.attr(driver.DevAttrPageableMemoryAccessUsesHostPageTables)
	if err != nil {
		return DeviceCaps{}, err
	}
	concurrentManaged, err := optionalAttr(src.attr, driver.DevAttrConcurrentManagedAccess)
	if err != nil {
		return DeviceCaps{}, err
	}
	multicast, err := optionalAttr(src.attr, driver.DevAttrMulticastSupported)
	if err != nil {
		return DeviceCaps{}, err
	}

	memModel := MemoryDiscrete
	switch {
	case integrated != 0:
		memModel = MemoryIntegrated
	case pageable != 0 && hostPageTables != 0:
		memModel = MemoryCoherentC2C
	}
	hasHMM := memModel == MemoryDiscrete && pageable != 0 && hostPageTables == 0

	return DeviceCaps{
		SM:                     sm,
		Name:                   name,
		SMCount:                smCount,
		L2CacheBytes:           int64(l2Bytes),
		TotalMemBytes:          totalMem,
		MaxSharedPerBlock:      maxSharedBlock,
		MaxSharedPerBlockOptin: maxSharedOptin,
		MaxSharedPerSM:         maxSharedSM,
		MaxThreadsPerSM:        maxThreadsSM,
		MaxBlocksPerSM:         maxBlocksSM,
		MemoryModel:            memModel,
		HasHMM:                 hasHMM,
		UnifiedAddressing:      unifiedAddr != 0,
		PageableMemoryAccess:   pageable != 0,
		HostPageTables:         hostPageTables != 0,
		ConcurrentManaged:      concurrentManaged != 0,
		MulticastSupported:     multicast != 0,
		ClusterLaunch:          sm.AtLeast(9, 0),
	}, nil
}

// optionalAttr queries a driver attribute introduced in newer CUDA toolkits,
// treating ErrInvalidValue and ErrNotSupported as 0 so older drivers degrade cleanly.
func optionalAttr(query func(driver.DeviceAttribute) (int, error), attr driver.DeviceAttribute) (int, error) {
	v, err := query(attr)
	if err != nil {
		if errors.Is(err, driver.ErrInvalidValue) || errors.Is(err, driver.ErrNotSupported) {
			return 0, nil
		}
		return 0, err
	}
	return v, nil
}
