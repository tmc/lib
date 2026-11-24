package cudatest

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
)

// ArchFromComputeCap returns the nvcc target for a compute capability such
// as "12.1" or "10.3": the architecture-specific form (sm_121a) for the
// Hopper and Blackwell parts that have one, the plain form otherwise. It
// returns "" if cc is not a major.minor pair.
func ArchFromComputeCap(cc string) string {
	major, minor, ok := strings.Cut(strings.TrimSpace(cc), ".")
	if !ok || major == "" || minor == "" || strings.Trim(major+minor, "0123456789") != "" {
		return ""
	}
	switch v := major + minor; v {
	case "90", "100", "103", "120", "121":
		return "sm_" + v + "a"
	default:
		return "sm_" + v
	}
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
