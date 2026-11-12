package main

import (
	"encoding/json"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// captureDevice names the GPU a capture ran on.
type captureDevice struct {
	Name string `json:"name,omitempty"` // product name, e.g. "NVIDIA H200"
	Arch string `json:"arch,omitempty"` // e.g. "sm_90"
}

// captureDeviceOf returns the device cap ran on: from its
// capture-provenance.json, with the arch derived from the compute capability
// when none is recorded, then filling what is still missing from its
// SystemInfo. A capture with neither has a zero captureDevice.
func captureDeviceOf(cap *cudacapture.Capture) captureDevice {
	var dev captureDevice
	if cap == nil {
		return dev
	}
	if data, ok := cap.Files["capture-provenance.json"]; ok {
		var prov deviceProvenance
		if json.Unmarshal(data, &prov) == nil {
			dev.Name = strings.TrimSpace(prov.Device)
			dev.Arch = strings.TrimSpace(prov.Arch)
			if dev.Arch == "" {
				dev.Arch = archFromComputeCapability(prov.ComputeCapability)
			}
		}
	}
	if si := cap.SystemInfo; si != nil {
		if dev.Name == "" {
			dev.Name = strings.TrimSpace(si.GPUName)
		}
		if dev.Arch == "" {
			dev.Arch = strings.TrimSpace(si.SMArch)
		}
	}
	return dev
}

// archFromComputeCapability returns "sm_XY" for a "X.Y" compute capability,
// or "" if cc is not of that form.
func archFromComputeCapability(cc string) string {
	major, minor, ok := strings.Cut(strings.TrimSpace(cc), ".")
	if !ok || major == "" || minor == "" {
		return ""
	}
	for _, r := range major + minor {
		if r < '0' || r > '9' {
			return ""
		}
	}
	return "sm_" + major + minor
}

// memoryCeiling returns d's device-resident memory ceiling and names its
// source: the cudaroofline entry for d's product, else the entry for its
// architecture. With neither, the ceiling is zero and why says so.
func (d captureDevice) memoryCeiling() (c cudaroofline.Ceiling, source, why string) {
	if d.Name == "" && d.Arch == "" {
		return cudaroofline.Ceiling{}, "", "no device recorded"
	}
	var errs []string
	if d.Name != "" {
		c, err := cudaroofline.LookupDeviceCeiling(d.Name, cudaroofline.DeviceResident)
		if err == nil {
			return c, "device table " + c.Device, ""
		}
		errs = append(errs, err.Error())
	}
	if d.Arch != "" {
		c, err := cudaroofline.LookupCeiling(d.Arch, cudaroofline.DeviceResident)
		if err == nil {
			return c, "arch table " + c.Architecture, ""
		}
		errs = append(errs, err.Error())
	}
	return cudaroofline.Ceiling{}, "", strings.Join(errs, "; ")
}
