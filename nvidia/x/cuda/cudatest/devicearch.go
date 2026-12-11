package cudatest

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// ArchFromComputeCap returns the nvcc target for a compute capability such
// as "12.1" or "10.3": the architecture-specific form (sm_121a) for Hopper
// and newer architectures, the plain form otherwise. It returns "" if cc is
// not a valid compute capability.
func ArchFromComputeCap(cc string) string {
	sm, err := cuda.ParseSM(cc)
	if err != nil {
		return ""
	}
	return sm.ArchAccelerated().Target()
}

// DeviceArchFor returns the architecture-accelerated nvcc target (e.g.
// "sm_89", "sm_90a", "sm_100a", "sm_121a") for dev.
func DeviceArchFor(dev *cuda.Device) (string, error) {
	if dev == nil {
		return "", fmt.Errorf("cudatest: nil device")
	}
	sm, err := dev.SM()
	if err != nil {
		return "", fmt.Errorf("cudatest: compute capability of device %d: %w", dev.Ordinal(), err)
	}
	return deviceArchForSM(sm)
}

func deviceArchForSM(sm cuda.SM) (string, error) {
	if target := sm.ArchAccelerated().Target(); target != "" {
		return target, nil
	}
	return "", fmt.Errorf("cudatest: invalid compute capability %d.%d", sm.Major, sm.Minor)
}

// DeviceArch returns the nvcc target of CUDA logical device 0, the device a
// harness that calls cuDeviceGet(0) launches on. It asks the CUDA driver, so
// CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER apply; nvidia-smi enumerates
// physical devices and can disagree. It fails if the driver cannot be
// loaded or queried.
func DeviceArch() (string, error) {
	return deviceArchFrom(logicalDeviceComputeCap)
}

// deviceArchFrom maps the compute capability that query reports for
// logical device 0 to an nvcc target.
func deviceArchFrom(query func() (major, minor int, err error)) (string, error) {
	major, minor, err := query()
	if err != nil {
		return "", fmt.Errorf("cudatest: compute capability of device 0: %w", err)
	}
	if major > 0 {
		if a := ArchFromComputeCap(fmt.Sprintf("%d.%d", major, minor)); a != "" {
			return a, nil
		}
	}
	return "", fmt.Errorf("cudatest: device 0 reports compute capability %d.%d", major, minor)
}

func logicalDeviceComputeCap() (major, minor int, err error) {
	if err := driver.Load(""); err != nil {
		return 0, 0, err
	}
	if err := driver.Init(0); err != nil {
		return 0, 0, err
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		return 0, 0, err
	}
	return dev.ComputeCapability()
}
