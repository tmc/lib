package sass

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// DeviceProperties defines hardware execution limits and allocation granularities
// for a GPU Streaming Multiprocessor (SM).
type DeviceProperties struct {
	Architecture            string // Architecture code (e.g. "sm_90", "sm_121")
	MaxThreadsPerBlock      int    // Maximum threads per thread block (CTA)
	WarpSize                int    // Warp size in threads (always 32)
	MaxWarpsPerSM           int    // Maximum concurrent warps per SM
	MaxBlocksPerSM          int    // Maximum concurrent thread blocks per SM
	MaxRegistersPerSM       int    // Total 32-bit registers available per SM
	MaxSharedMemoryPerSM    int    // Maximum shared memory per SM in bytes
	MaxSharedMemoryPerBlock int    // Default maximum shared memory per thread block in bytes
	MaxSharedMemoryOptin    int    // Opt-in maximum shared memory per block in bytes
	RegAllocationUnit       int    // Register allocation granularity in registers per warp
	SmemAllocationUnit      int    // Shared memory allocation granularity in bytes

	// TMEMColumnsPerSM is the Tensor Memory an SM holds, in 32-bit columns
	// of 128 lanes: 512 where tcgen05 exists, 0 elsewhere. A CTA allocates
	// a power of two from 32 to 512 columns with tcgen05.alloc, so TMEM
	// caps residency at TMEMColumnsPerSM / columns blocks per SM however
	// few registers and how little shared memory the kernel uses.
	TMEMColumnsPerSM int

	// MaxClusterSize is the largest thread block cluster a kernel may
	// launch with when it opts in to non-portable sizes; 0 where clusters
	// do not exist. The portable maximum is 8 everywhere clusters exist.
	MaxClusterSize int

	// Source names the device these values were read from, or is empty when
	// they were hand-entered from a datasheet and no device has confirmed
	// them. Every field above renders identically either way, which is the
	// problem: an occupancy figure computed from an unconfirmed capacity is
	// wrong in the way that reads as right. [LookupProbedDevice] refuses the
	// unconfirmed rows for callers that cannot afford one.
	//
	// It is filled dynamically from cudadevicetable when a probed record is
	// present, so it cannot be set by editing this file.
	Source string
}

// HasTMEM reports whether the architecture has Tensor Memory (tcgen05.alloc),
// which caps resident blocks per SM independently of registers and shared
// memory. It is true when TMEMColumnsPerSM > 0 or when devicetable's probed
// target for the architecture supports tcgen05 (for example sm_107, whose
// TMEM column count is not yet measured).
func (d DeviceProperties) HasTMEM() bool {
	if d.TMEMColumnsPerSM > 0 {
		return true
	}
	base := devicetable.Normalize(d.Architecture)
	if base == "" {
		return false
	}
	for _, target := range []string{base + "a", base} {
		if t, ok := devicetable.LookupTarget(target); ok {
			if supported, err := t.Supports("tcgen05"); err == nil && supported {
				return true
			}
		}
	}
	return false
}

// Predefined device specifications for modern NVIDIA GPU architectures.
//
// Every architecture but sm_70 takes its per-SM limits -- warps, blocks,
// shared memory, Tensor Memory and the cluster limit -- from the
// [cudadevicetable] profile of its "a" target, which holds a probed value
// where a device was probed and a cited datasheet value elsewhere. What is
// written here is what that table does not hold: registers and allocation
// granularities.
var (
	// Volta V100 (SM 7.0). cudadevicetable has no sm_70 profile.
	SM70 = DeviceProperties{
		Architecture:            "sm_70",
		MaxThreadsPerBlock:      1024,
		WarpSize:                32,
		MaxWarpsPerSM:           64,
		MaxBlocksPerSM:          32,
		MaxRegistersPerSM:       65536,
		MaxSharedMemoryPerSM:    98304,
		MaxSharedMemoryPerBlock: 49152,
		MaxSharedMemoryOptin:    98304,
		RegAllocationUnit:       256,
		SmemAllocationUnit:      128,
	}

	SM75  = profileLimits("sm_75", "sm_75")    // Turing T4
	SM80  = profileLimits("sm_80", "sm_80")    // Ampere A100
	SM86  = profileLimits("sm_86", "sm_86")    // Ampere A10, RTX 30xx
	SM87  = profileLimits("sm_87", "sm_87")    // Jetson Orin
	SM89  = profileLimits("sm_89", "sm_89")    // Ada L40S, L4, RTX 40xx
	SM90  = profileLimits("sm_90", "sm_90a")   // Hopper H100, H200
	SM100 = profileLimits("sm_100", "sm_100a") // Blackwell B200, GB200
	SM103 = profileLimits("sm_103", "sm_103a") // Blackwell Ultra B300, GB300
	SM110 = profileLimits("sm_110", "sm_110a") // Jetson Thor
	SM120 = profileLimits("sm_120", "sm_120a") // Blackwell RTX PRO 6000, RTX 5090
	SM121 = profileLimits("sm_121", "sm_121a") // Blackwell GB10
)

// profileLimits returns the properties of arch with its per-SM limits read
// from the cudadevicetable profile of target. Profiles of one target share
// those limits, so the first listed product serves.
func profileLimits(arch, target string) DeviceProperties {
	p, err := devicetable.LookupProfile(target)
	if err != nil {
		panic("cudaoccupancy: " + err.Error())
	}
	const warpSize, tmemColumnBytes = 32, 128 * 4
	return DeviceProperties{
		Architecture:            arch,
		MaxThreadsPerBlock:      1024,
		WarpSize:                warpSize,
		MaxWarpsPerSM:           int(p.ThreadsPerSM.Value) / warpSize,
		MaxBlocksPerSM:          int(p.BlocksPerSM.Value),
		MaxRegistersPerSM:       65536,
		MaxSharedMemoryPerSM:    int(p.SharedPerSM.Value),
		MaxSharedMemoryPerBlock: int(p.SharedPerBlock.Value),
		MaxSharedMemoryOptin:    int(p.SharedPerBlockOptin.Value),
		RegAllocationUnit:       256,
		SmemAllocationUnit:      128,
		TMEMColumnsPerSM:        int(p.TMEMPerSM.Value) / tmemColumnBytes,
		MaxClusterSize:          int(p.ClusterSizeOptin.Value),
	}
}

// knownArchitectures maps an architecture string to its properties. A key may
// only name the architecture its value describes: "sm_90a" reaches SM90
// because a feature suffix does not change SM geometry, but no key reaches a
// different part: sm_120 was once aliased to SM121, and now has its own
// entry. Add an entry from a measurement or a cited NVIDIA table, not because
// a caller asks for it. TestEveryAliasNamesItsOwnArchitecture enforces this.
var knownArchitectures = map[string]DeviceProperties{
	"sm_70":   SM70,
	"sm70":    SM70,
	"sm_75":   SM75,
	"sm75":    SM75,
	"sm_80":   SM80,
	"sm80":    SM80,
	"sm_86":   SM86,
	"sm86":    SM86,
	"sm_87":   SM87,
	"sm87":    SM87,
	"sm_89":   SM89,
	"sm89":    SM89,
	"sm_90":   SM90,
	"sm90":    SM90,
	"sm_90a":  SM90,
	"sm90a":   SM90,
	"sm_100":  SM100,
	"sm100":   SM100,
	"sm_100a": SM100,
	"sm100a":  SM100,
	"gb200":   SM100,
	"sm_103":  SM103,
	"sm103":   SM103,
	"sm_103a": SM103,
	"sm103a":  SM103,
	"gb300":   SM103,
	"sm_110":  SM110,
	"sm110":   SM110,
	"sm_110a": SM110,
	"sm110a":  SM110,
	"sm_120":  SM120,
	"sm120":   SM120,
	"sm_120a": SM120,
	"sm120a":  SM120,
	"sm_121":  SM121,
	"sm121":   SM121,
	"sm_121a": SM121,
	"sm121a":  SM121,
	"gb10":    SM121,
}

// canonicalArch resolves arch to its canonical base architecture ("sm_NNN"),
// accepting known product aliases (e.g. "gb300") and valid CUDA feature
// suffixes ("a" for architecture-specific, "f" for family-specific).
func canonicalArch(arch string) (string, bool) {
	norm := strings.ToLower(strings.TrimSpace(arch))
	if norm == "" {
		return "", false
	}
	if dev, ok := knownArchitectures[norm]; ok {
		return dev.Architecture, true
	}
	s := strings.TrimPrefix(norm, "sm_")
	if s == norm {
		s = strings.TrimPrefix(norm, "sm")
		if s == norm {
			return "", false
		}
	}
	if n := len(s); n >= 2 && (s[n-1] == 'a' || s[n-1] == 'f') {
		s = s[:n-1]
	}
	if len(s) < 2 {
		return "", false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return "", false
		}
	}
	return "sm_" + s, true
}

func probeSource(p *devicetable.Probe) string {
	if p == nil {
		return ""
	}
	if p.Host != "" {
		return fmt.Sprintf("%s (%s, %s)", p.Device, p.Host, p.ProbedAt)
	}
	return fmt.Sprintf("%s (%s)", p.Device, p.ProbedAt)
}

func probedAttrInt(rec devicetable.Architecture, name string) (int, error) {
	v, err := rec.ProbedAttr(name)
	if err != nil {
		return 0, err
	}
	if v <= 0 {
		return 0, fmt.Errorf("cudadevicetable: %s: %q is %d, want > 0", rec.Architecture, name, v)
	}
	return int(v), nil
}

// probedProperties constructs DeviceProperties from a probed devicetable
// Architecture record. All 8 driver-exposed per-SM occupancy limits must be
// present as probed attributes; non-driver-exposed fields (allocation
// granularities, TMEM columns, cluster size) take any recorded attribute first,
// then fallback / devicetable profile values, then CUDA defaults.
func probedProperties(base string, rec devicetable.Architecture, fallback *DeviceProperties) (DeviceProperties, error) {
	if rec.Probe == nil {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: %s has no probe record", base)
	}
	warpSize, err := probedAttrInt(rec, "warpSize")
	if err != nil {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: %s probe missing warpSize: %w", base, err)
	}
	maxThreadsPerBlock, err := probedAttrInt(rec, "maxThreadsPerBlock")
	if err != nil {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: %s probe missing maxThreadsPerBlock: %w", base, err)
	}
	maxThreadsPerSM, err := probedAttrInt(rec, "maxThreadsPerMultiprocessor")
	if err != nil {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: %s probe missing maxThreadsPerMultiprocessor: %w", base, err)
	}
	maxBlocksPerSM, err := probedAttrInt(rec, "maxBlocksPerMultiprocessor")
	if err != nil {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: %s probe missing maxBlocksPerMultiprocessor: %w", base, err)
	}
	maxRegistersPerSM, err := probedAttrInt(rec, "maxRegistersPerMultiprocessor")
	if err != nil {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: %s probe missing maxRegistersPerMultiprocessor: %w", base, err)
	}
	maxSharedPerSM, err := probedAttrInt(rec, "maxSharedMemoryPerMultiprocessor")
	if err != nil {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: %s probe missing maxSharedMemoryPerMultiprocessor: %w", base, err)
	}
	maxSharedPerBlock, err := probedAttrInt(rec, "maxSharedMemoryPerBlock")
	if err != nil {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: %s probe missing maxSharedMemoryPerBlock: %w", base, err)
	}
	maxSharedOptin, err := probedAttrInt(rec, "maxSharedMemoryPerBlockOptin")
	if err != nil {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: %s probe missing maxSharedMemoryPerBlockOptin: %w", base, err)
	}

	dev := DeviceProperties{
		Architecture:            base,
		MaxThreadsPerBlock:      maxThreadsPerBlock,
		WarpSize:                warpSize,
		MaxWarpsPerSM:           maxThreadsPerSM / warpSize,
		MaxBlocksPerSM:          maxBlocksPerSM,
		MaxRegistersPerSM:       maxRegistersPerSM,
		MaxSharedMemoryPerSM:    maxSharedPerSM,
		MaxSharedMemoryPerBlock: maxSharedPerBlock,
		MaxSharedMemoryOptin:    maxSharedOptin,
		RegAllocationUnit:       256,
		SmemAllocationUnit:      128,
		Source:                  probeSource(rec.Probe),
	}

	if fallback != nil {
		if fallback.RegAllocationUnit > 0 {
			dev.RegAllocationUnit = fallback.RegAllocationUnit
		}
		if fallback.SmemAllocationUnit > 0 {
			dev.SmemAllocationUnit = fallback.SmemAllocationUnit
		}
		dev.TMEMColumnsPerSM = fallback.TMEMColumnsPerSM
		dev.MaxClusterSize = fallback.MaxClusterSize
	} else {
		// Consult devicetable profiles for fields no driver attribute exposes
		// (TMEM size, cluster opt-in) on dynamically probed architectures.
		const tmemColumnBytes = 128 * 4
		for _, target := range []string{base + "a", base} {
			p, perr := devicetable.LookupProfile(target)
			if perr != nil {
				continue
			}
			if p.TMEMPerSM.Known() && p.TMEMPerSM.Value > 0 {
				dev.TMEMColumnsPerSM = int(p.TMEMPerSM.Value) / tmemColumnBytes
			}
			if p.ClusterSizeOptin.Known() && p.ClusterSizeOptin.Value > 0 {
				dev.MaxClusterSize = int(p.ClusterSizeOptin.Value)
			} else if p.ClusterSize.Known() && p.ClusterSize.Value > 0 {
				dev.MaxClusterSize = int(p.ClusterSize.Value)
			}
			break
		}
	}

	if v, ok := rec.Attr("regAllocationUnit"); ok && v.Value > 0 {
		dev.RegAllocationUnit = int(v.Value)
	}
	if v, ok := rec.Attr("smemAllocationUnit"); ok && v.Value > 0 {
		dev.SmemAllocationUnit = int(v.Value)
	}
	if v, ok := rec.Attr("tensorMemoryPerMultiprocessor"); ok && v.Value > 0 {
		const tmemColumnBytes = 128 * 4
		dev.TMEMColumnsPerSM = int(v.Value) / tmemColumnBytes
	}
	if v, ok := rec.Attr("clusterSizeOptin"); ok && v.Value > 0 {
		dev.MaxClusterSize = int(v.Value)
	} else if dev.MaxClusterSize == 0 {
		if v, ok := rec.Attr("clusterSize"); ok && v.Value > 0 {
			dev.MaxClusterSize = int(v.Value)
		}
	}

	return dev, nil
}

// LookupProbedDevice returns device properties only for an architecture a real
// device has been probed for in cudadevicetable (either embedded in devices.json
// or supplied at runtime via devicetable.Register / $CUDADEVICETABLE_FACTS).
// Use it where a wrong value would flow onward silently -- an occupancy ceiling,
// a launch geometry, a headline ratio -- because it turns a plausible datasheet
// number into an error.
//
// [LookupDevice] remains the right call for advisory output, which is honest
// about being advisory.
func LookupProbedDevice(arch string) (DeviceProperties, error) {
	base, ok := canonicalArch(arch)
	if !ok {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: unknown architecture %q", arch)
	}
	known, hasKnown := knownArchitectures[base]
	var fb *DeviceProperties
	if hasKnown {
		fb = &known
	}
	if rec, ok := devicetable.Lookup(base); ok && rec.Probe != nil {
		return probedProperties(base, rec, fb)
	}
	if hasKnown {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: %s has not been probed: its properties are hand-entered and no device has confirmed them", arch)
	}
	return DeviceProperties{}, fmt.Errorf("cudaoccupancy: unknown architecture %q", arch)
}

// LookupDevice returns device properties for the requested architecture string.
// It accepts formats like "sm_90", "sm90", "sm_103a", "sm_103f", "SM_80",
// "gb300", etc., dynamically consuming any probed architecture from
// cudadevicetable and falling back to predefined datasheet limits otherwise.
func LookupDevice(arch string) (DeviceProperties, error) {
	base, ok := canonicalArch(arch)
	if !ok {
		if product, err := devicetable.LookupDeviceName(arch); err == nil {
			base, ok = canonicalArch(product.Target)
		}
	}
	if !ok {
		return DeviceProperties{}, fmt.Errorf("cudaoccupancy: unknown architecture %q", arch)
	}
	known, hasKnown := knownArchitectures[base]
	var fb *DeviceProperties
	if hasKnown {
		fb = &known
	}
	if rec, ok := devicetable.Lookup(base); ok && rec.Probe != nil {
		if dev, err := probedProperties(base, rec, fb); err == nil {
			return dev, nil
		}
	}
	if hasKnown {
		return known, nil
	}
	return DeviceProperties{}, fmt.Errorf("cudaoccupancy: unknown architecture %q", arch)
}
