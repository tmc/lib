package main

import (
	"errors"
	"flag"
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// deviceCeilings is what the device tables hold for one GPU. A zero field
// is unknown.
type deviceCeilings struct {
	MemBandwidthGBs float64
	NVLinkGBs       float64
	NVLinkGen       int // 0 without NVLink, or unknown
	PeakBF16TFLOPS  float64
	PeakFP8TFLOPS   float64
	Source          string // "cudaroofline NVIDIA L4" or "cudadevicetable B300 GB300"
	FP8Unknown      string // why PeakFP8TFLOPS is zero, if it is
}

// archCapability returns the compute capability arch names, such as 10, 3
// for "sm_103a".
func archCapability(arch string) (major, minor int, err error) {
	s := strings.TrimPrefix(cudadevicetable.Normalize(arch), "sm_")
	n, err := strconv.Atoi(s)
	if err != nil || n < 10 {
		return 0, 0, fmt.Errorf("no compute capability in architecture %q", arch)
	}
	return n / 10, n % 10, nil
}

// lookupDeviceCeilings returns the ceilings of device, as NVML names it, of
// architecture arch. Without a device, arch must have products that agree
// on bandwidth. The bandwidth and peaks are cudaroofline's entry for the
// product when it has one and the product is named or is arch's only one;
// otherwise the bandwidth and NVLink are cudadevicetable's datasheet
// figures, or reported ones, which Source then cites, and the peaks are
// unknown. GB10 has no NVLink, so its NVLinkGBs
// and NVLinkGen are zero; NVLinkGen is also zero where the table does not
// state the generation.
func lookupDeviceCeilings(device, arch string) (deviceCeilings, error) {
	major, minor, err := archCapability(arch)
	if err != nil {
		return deviceCeilings{}, err
	}
	p, err := cudadevicetable.LookupDevice(device, major, minor)
	if err != nil {
		return deviceCeilings{}, err
	}
	// Unnamed, the generation is the one arch's products share, if any.
	gen := p.NVLinkGen
	if device == "" {
		if tp, err := cudadevicetable.LookupProfile(p.Target); err == nil {
			gen = tp.NVLinkGen
		}
	}
	return ceilingsFor(device, p, cudadevicetable.TargetProfiles(p.Target), int(gen.Value)), nil
}

// ceilingsFor returns the ceilings of product p, which device names or
// which is the profile its architecture's products share when device is
// empty; products are all of that architecture's products and gen is the
// NVLink generation.
func ceilingsFor(device string, p cudadevicetable.Profile, products []cudadevicetable.Profile, gen int) deviceCeilings {
	d := deviceCeilings{NVLinkGBs: float64(p.NVLinkGBps.Value), NVLinkGen: gen}
	if device != "" || len(products) == 1 {
		if c, err := cudaroofline.LookupDeviceCeiling("NVIDIA "+p.Product, cudaroofline.DeviceResident); err == nil {
			m := cudaroofline.NewModelWithCeiling(c)
			d.MemBandwidthGBs = c.PeakMemoryGBps
			d.Source = "cudaroofline " + c.Device
			if pk, _, err := m.PeakTFLOPSFor(cudaroofline.BF16Tensor); err == nil {
				d.PeakBF16TFLOPS = pk
			}
			if pk, _, err := m.PeakTFLOPSFor(cudaroofline.FP8Tensor); err == nil {
				d.PeakFP8TFLOPS = pk
			} else {
				d.FP8Unknown = fmt.Sprintf("no FP8 peak for %s: %v", c.Device, err)
			}
			return d
		}
	}
	var names []string
	for _, q := range products {
		if device == "" || q.Product == p.Product {
			names = append(names, q.Product)
		}
	}
	d.MemBandwidthGBs = float64(p.MemoryGBps.Value)
	d.Source = "cudadevicetable " + strings.Join(names, " ")
	if p.MemoryGBps.Source == cudadevicetable.Reported {
		d.Source += " (reported: " + p.MemoryGBps.Note + ")"
	}
	d.FP8Unknown = fmt.Sprintf("no FP8 peak for %s: cudaroofline has no ceiling for it", strings.Join(names, " or "))
	return d
}

// targetFlags defines -arch and -device on fs. Neither has a default: a
// command costs or emits for the GPU its user names.
func targetFlags(fs *flag.FlagSet) (arch, device *string) {
	arch = fs.String("arch", "", "target SM architecture, such as sm_90a or sm_121a (or give -device)")
	device = fs.String("device", "", "GPU product as NVML names it, such as \"NVIDIA H200\"; sets -arch, and is needed when -arch's products differ")
	return arch, device
}

// resolveTarget returns the architecture arch names, or device's when arch
// is empty. With neither, or a device the tables do not hold, it is an
// error; so is a device of another architecture.
func resolveTarget(arch, device string) (string, error) {
	arch, device = strings.TrimSpace(arch), strings.TrimSpace(device)
	if device == "" {
		if arch == "" {
			return "", errors.New("no target: give -arch or -device")
		}
		return arch, nil
	}
	p, err := cudadevicetable.LookupDeviceName(device)
	if err != nil {
		return "", fmt.Errorf("target device: %w", err)
	}
	if arch != "" && cudadevicetable.Normalize(arch) != cudadevicetable.Normalize(p.Target) {
		return "", fmt.Errorf("target device %s is %s, not %s", device, p.Target, arch)
	}
	if arch == "" {
		arch = p.Target
	}
	return arch, nil
}
