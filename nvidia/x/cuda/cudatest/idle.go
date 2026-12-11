package cudatest

import (
	"errors"
	"fmt"
	"os"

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
// or unverified ([IdleUnverified]).
func CheckDeviceIdle(dev *cuda.Device) IdleReport {
	if dev == nil {
		return IdleReport{Status: IdleUnverified, Reason: "nil device"}
	}
	if err := nvml.Load(""); err != nil {
		return IdleReport{Status: IdleUnverified, Reason: fmt.Sprintf("NVML unavailable: %v", err)}
	}
	if err := nvml.Init(); err != nil {
		return IdleReport{Status: IdleUnverified, Reason: fmt.Sprintf("NVML init failed: %v", err)}
	}
	defer func() { _ = nvml.Shutdown() }()

	var (
		nvDev nvml.Device
		err   error
	)
	if pciBusID, pciErr := dev.Raw().PCIBusId(); pciErr == nil && pciBusID != "" {
		nvDev, err = nvml.NewDeviceByPciBusId(pciBusID)
	} else {
		err = pciErr
	}
	if err != nil {
		nvDev, err = nvml.NewDeviceByIndex(uint32(dev.Ordinal()))
		if err != nil {
			return IdleReport{Status: IdleUnverified, Reason: fmt.Sprintf("NVML device lookup failed: %v", err)}
		}
	}

	procs, err := nvDev.ComputeRunningProcesses(make([]nvml.ProcessInfo, 0, 16))
	return classifyIdleProcesses(uint32(os.Getpid()), procs, err, pidExistsInNamespace)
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
