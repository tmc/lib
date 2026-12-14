package cudatest

import (
	"errors"
	"fmt"
	"os"
	"regexp"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// IdleStatus classifies whether a CUDA device is free of competing compute
// processes according to NVML.
type IdleStatus uint8

const (
	// IdleVerified indicates NVML confirmed no other compute processes are
	// running on the device.
	IdleVerified IdleStatus = iota
	// IdleContended indicates NVML observed at least one other compute process
	// running on the device.
	IdleContended
	// IdleUnverified indicates NVML could not verify idleness (e.g., libnvidia-ml
	// unavailable, NVML ErrNotSupported, MPS proxy, or container PID-namespace mismatch).
	IdleUnverified
)

// String returns a human-readable name for the idle status.
func (s IdleStatus) String() string {
	switch s {
	case IdleVerified:
		return "verified"
	case IdleContended:
		return "contended"
	case IdleUnverified:
		return "unverified"
	default:
		return fmt.Sprintf("IdleStatus(%d)", s)
	}
}

// IdleReport is the structured result of [CheckDeviceIdle].
type IdleReport struct {
	Status    IdleStatus
	OtherPIDs []uint32
	Reason    string
}

// CheckDeviceIdle queries NVML for compute processes running on dev and
// classifies whether dev is idle ([IdleVerified]), contended ([IdleContended]),
// or unverified ([IdleUnverified]). If the CUDA device cannot be matched
// to an NVML device by UUID or PCI address, it returns [IdleUnverified].
func CheckDeviceIdle(dev *cuda.Device) IdleReport {
	if dev == nil {
		return IdleReport{Status: IdleUnverified, Reason: "nil device"}
	}
	return checkDeviceIdle(dev.Raw(), idleOperations{
		load:      nvml.Load,
		init:      nvml.Init,
		shutdown:  nvml.Shutdown,
		uuid:      driver.Device.UuidV2,
		pciBusID:  driver.Device.PCIBusId,
		byUUID:    nvml.NewDeviceByUUID,
		byPCI:     nvml.NewDeviceByPciBusId,
		pciInfo:   nvml.Device.PciInfo,
		migMode:   nvml.Device.MigMode,
		processes: nvml.Device.ComputeRunningProcesses,
	})
}

type idleOperations struct {
	load      func(string) error
	init      func() error
	shutdown  func() error
	uuid      func(driver.Device) (driver.Uuid, error)
	pciBusID  func(driver.Device) (string, error)
	byUUID    func(string) (nvml.Device, error)
	byPCI     func(string) (nvml.Device, error)
	pciInfo   func(nvml.Device) (nvml.PciInfo, error)
	migMode   func(nvml.Device) (uint32, uint32, error)
	processes func(nvml.Device, []nvml.ProcessInfo) ([]nvml.ProcessInfo, error)
}

func checkDeviceIdle(dev driver.Device, ops idleOperations) IdleReport {
	if err := ops.load(""); err != nil {
		return IdleReport{Status: IdleUnverified, Reason: fmt.Sprintf("NVML unavailable: %v", err)}
	}
	if err := ops.init(); err != nil {
		return IdleReport{Status: IdleUnverified, Reason: fmt.Sprintf("NVML init failed: %v", err)}
	}
	defer ops.shutdown()

	nvDev, err := ops.lookup(dev)
	if err != nil {
		return IdleReport{Status: IdleUnverified, Reason: fmt.Sprintf("NVML device lookup failed: %v", err)}
	}

	procs, err := ops.processes(nvDev, make([]nvml.ProcessInfo, 0, 16))
	return classifyIdleProcesses(uint32(os.Getpid()), procs, err, pidExistsInNamespace)
}

// NVML accepts partial PCI addresses. Require domain, bus, device and function.
var fullPCIAddress = regexp.MustCompile(`(?i)^([0-9a-f]{4})?[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]$`)

func (ops idleOperations) lookup(dev driver.Device) (nvml.Device, error) {
	// CUDA_VISIBLE_DEVICES can reorder CUDA ordinals independently of NVML.
	// cuDeviceGetUuid_v2 identifies a MIG instance even when its parent and
	// siblings share the same PCI address. Never discard a known UUID.
	if id, err := ops.uuid(dev); err == nil && id != (driver.Uuid{}) {
		b := id.Bytes
		s := fmt.Sprintf("%x-%x-%x-%x-%x", b[:4], b[4:6], b[6:8], b[8:10], b[10:])
		d, err := ops.byUUID("GPU-" + s)
		if errors.Is(err, nvml.ErrNotFound) {
			d, err = ops.byUUID("MIG-" + s)
		}
		if err != nil {
			return 0, fmt.Errorf("UUID %s: %w", s, err)
		}
		if d == 0 {
			return 0, fmt.Errorf("UUID %s returned a null handle", s)
		}
		return d, nil
	}

	pci, err := ops.pciBusID(dev)
	if err != nil {
		return 0, fmt.Errorf("CUDA PCI address: %w", err)
	}
	if !fullPCIAddress.MatchString(pci) {
		return 0, fmt.Errorf("invalid CUDA PCI address %q", pci)
	}
	d, err := ops.byPCI(pci)
	if err != nil {
		return 0, fmt.Errorf("PCI address %s: %w", pci, err)
	}
	if d == 0 {
		return 0, fmt.Errorf("PCI address %s returned a null handle", pci)
	}
	info, err := ops.pciInfo(d)
	if err != nil {
		return 0, fmt.Errorf("NVML PCI address: %w", err)
	}
	// NVML may pad the domain to eight digits while CUDA uses four.
	got, _, _ := strings.Cut(string(info.BusId[:]), "\x00")
	if !fullPCIAddress.MatchString(got) || !strings.EqualFold(strings.TrimLeft(got, "0"), strings.TrimLeft(pci, "0")) {
		return 0, fmt.Errorf("NVML PCI address %q differs from CUDA %q", got, pci)
	}
	mode, _, err := ops.migMode(d)
	if errors.Is(err, nvml.ErrNotSupported) {
		return d, nil
	}
	if err != nil {
		return 0, fmt.Errorf("query MIG mode: %w", err)
	}
	if mode != nvml.DeviceMigDisable {
		return 0, fmt.Errorf("PCI address %s cannot distinguish MIG instances", pci)
	}
	return d, nil
}

func classifyIdleProcesses(selfPID uint32, procs []nvml.ProcessInfo, err error, pidExists func(uint32) bool) IdleReport {
	if err != nil {
		if errors.Is(err, nvml.ErrNotSupported) {
			return IdleReport{
				Status: IdleUnverified,
				Reason: "NVML ComputeRunningProcesses returned ErrNotSupported",
			}
		}
		return IdleReport{
			Status: IdleUnverified,
			Reason: fmt.Sprintf("NVML ComputeRunningProcesses failed: %v", err),
		}
	}
	if len(procs) == 0 {
		return IdleReport{Status: IdleVerified}
	}

	seenSelf := false
	var others []uint32
	for _, p := range procs {
		if p.Pid == selfPID {
			seenSelf = true
			continue
		}
		others = append(others, p.Pid)
	}
	if len(others) == 0 {
		return IdleReport{Status: IdleVerified}
	}
	if !seenSelf && len(others) == 1 && pidExists != nil && !pidExists(others[0]) {
		return IdleReport{
			Status: IdleUnverified,
			Reason: fmt.Sprintf("NVML reported pid %d not visible in current PID namespace (container or MPS)", others[0]),
		}
	}
	return IdleReport{
		Status:    IdleContended,
		OtherPIDs: others,
		Reason:    fmt.Sprintf("NVML reported %d other compute process(es): %v", len(others), others),
	}
}
