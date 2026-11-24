package checkpoint

import (
	"fmt"
	"slices"
)

// CheckResult reports whether a checkpoint [Manifest] is compatible with a
// candidate restore [HostInfo]. Compatible == true is permission to attempt
// restore, never evidence that a real GPU restore will succeed.
type CheckResult struct {
	Compatible bool
	Reasons    []string
	DeviceMaps []DeviceMap
}

// CheckCompatibility checks whether a checkpoint described by src may be
// restored on dst, and if so computes a deterministic 1-to-1 [DeviceMap]
// assignment from source GPUs to destination GPUs.
func CheckCompatibility(src Manifest, dst HostInfo) (CheckResult, error) {
	if err := ValidateManifest(src); err != nil {
		return CheckResult{}, fmt.Errorf("check compatibility: %w", err)
	}
	if err := validateHostInfo("dst", dst); err != nil {
		return CheckResult{}, fmt.Errorf("check compatibility: %w", err)
	}

	var reasons []string

	if src.Source.Arch != dst.Arch {
		reasons = append(reasons, fmt.Sprintf("arch mismatch: source %s, target %s", src.Source.Arch, dst.Arch))
	}
	if dst.DriverVersion.Compare(src.Source.DriverVersion) < 0 {
		reasons = append(reasons, fmt.Sprintf("driver version too old: source %s, target %s", src.Source.DriverVersion, dst.DriverVersion))
	}
	if dst.CUDAVersion < src.Source.CUDAVersion {
		reasons = append(reasons, fmt.Sprintf("cuda version too old: source %d, target %d", src.Source.CUDAVersion, dst.CUDAVersion))
	}

	dstFeatures := make(map[string]struct{}, len(dst.CPUFeatures))
	for _, f := range dst.CPUFeatures {
		dstFeatures[f] = struct{}{}
	}
	var missingFeatures []string
	for _, f := range src.Source.CPUFeatures {
		if _, ok := dstFeatures[f]; !ok {
			missingFeatures = append(missingFeatures, f)
		}
	}
	if len(missingFeatures) > 0 {
		slices.Sort(missingFeatures)
		for _, f := range missingFeatures {
			reasons = append(reasons, fmt.Sprintf("missing cpu feature %q", f))
		}
	}

	if len(dst.GPUs) < len(src.Source.GPUs) {
		reasons = append(reasons, fmt.Sprintf("insufficient gpus: source needs %d, target has %d", len(src.Source.GPUs), len(dst.GPUs)))
	}

	// Deterministic 1-to-1 GPU matching: prefer exact UUID match when available
	// and compatible, otherwise pick the first unused compatible target GPU.
	used := make([]bool, len(dst.GPUs))
	deviceMaps := make([]DeviceMap, 0, len(src.Source.GPUs))
	for i, sg := range src.Source.GPUs {
		matchIdx := -1
		for j, dg := range dst.GPUs {
			if used[j] {
				continue
			}
			if dg.UUID == sg.UUID && gpuCompatible(sg, dg) {
				matchIdx = j
				break
			}
		}
		if matchIdx < 0 {
			for j, dg := range dst.GPUs {
				if used[j] {
					continue
				}
				if gpuCompatible(sg, dg) {
					matchIdx = j
					break
				}
			}
		}
		if matchIdx < 0 {
			reasons = append(reasons, fmt.Sprintf("source gpu %d (%s, cc %s, %d bytes) has no compatible target gpu", i, sg.UUID, sg.ComputeCapability, sg.MemoryBytes))
			continue
		}
		used[matchIdx] = true
		deviceMaps = append(deviceMaps, DeviceMap{
			Old: sg.UUID,
			New: dst.GPUs[matchIdx].UUID,
		})
	}

	if len(reasons) > 0 {
		return CheckResult{
			Compatible: false,
			Reasons:    reasons,
		}, nil
	}
	return CheckResult{
		Compatible: true,
		DeviceMaps: deviceMaps,
	}, nil
}

func gpuCompatible(src, dst GPUInfo) bool {
	return dst.ComputeCapability == src.ComputeCapability && dst.MemoryBytes >= src.MemoryBytes
}
