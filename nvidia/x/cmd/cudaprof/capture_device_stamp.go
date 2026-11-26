package main

import (
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// singleCaptureDevice reads the physical identity of the sole device that
// CUDA exposes to the controller. A usable diagnostic report also needs
// independent isolation evidence for that GPU.
func singleCaptureDevice() (*diag.SystemInfo, error) {
	if err := driver.Init(0); err != nil {
		return nil, err
	}
	n, err := driver.DeviceGetCount()
	if err != nil {
		return nil, err
	}
	if n != 1 {
		return nil, fmt.Errorf("need exactly one CUDA-visible GPU, got %d", n)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		return nil, err
	}
	name, err := dev.Name()
	if err != nil {
		return nil, err
	}
	uuid, err := dev.Uuid()
	if err != nil {
		return nil, err
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, err
	}
	cuda, err := driver.DriverGetVersion()
	if err != nil {
		return nil, err
	}
	if err := nvml.Init(); err != nil {
		return nil, err
	}
	defer nvml.Shutdown()
	version, err := nvml.SystemGetDriverVersion()
	if err != nil {
		return nil, err
	}
	u := uuid.Bytes
	if strings.TrimSpace(name) == "" || strings.TrimSpace(version) == "" || major <= 0 || cuda <= 0 || u == [16]byte{} {
		return nil, errors.New("CUDA/NVML returned incomplete hardware identity")
	}
	return &diag.SystemInfo{
		GPUName:           strings.TrimSpace(name),
		UUID:              fmt.Sprintf("GPU-%x-%x-%x-%x-%x", u[0:4], u[4:6], u[6:8], u[8:10], u[10:16]),
		SMArch:            fmt.Sprintf("sm_%d%d", major, minor),
		DriverVersion:     strings.TrimSpace(version),
		CUDADriverVersion: fmt.Sprintf("%d.%d", cuda/1000, cuda%1000/10),
	}, nil
}
