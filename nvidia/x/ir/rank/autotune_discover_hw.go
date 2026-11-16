package rank

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// HardwareTwin models GPU device attributes used by the e-graph autotuner.
// Every number comes from [cudadevicetable]; a zero is a value the table
// does not know, and a consumer that needs it declines. The feature flags
// are the targets the PTX ISA lists for each qualifier (see handTwin).
type HardwareTwin struct {
	Target                       string  `json:"target"`
	ComputeMajor                 int     `json:"compute_major"`
	ComputeMinor                 int     `json:"compute_minor"`
	SMCount                      int     `json:"sm_count"`
	L2CacheBytes                 int64   `json:"l2_cache_bytes"`
	HBMBytes                     int64   `json:"hbm_bytes"`
	HBMBandwidthGBps             float64 `json:"hbm_bandwidth_gbps"`
	TMEMColumns                  int     `json:"tmem_columns"`
	MaxClusterCTAs               int     `json:"max_cluster_ctas"`
	SupportsTCGen05              bool    `json:"supports_tcgen05"`
	SupportsLUTDecompressB       bool    `json:"supports_lut_decompress_b"`
	SupportsSyncRestrictReadA    bool    `json:"supports_sync_restrict_read_a"`
	SupportsHardwareCvtE2M1ToF16 bool    `json:"supports_hardware_cvt_e2m1_to_f16"`
	NVLinkBandwidthGBps          float64 `json:"nvlink_bandwidth_gbps"`
}

// twinProducts names the product whose [cudadevicetable.Profile] supplies a
// target's SM count, memory size and bandwidth, NVLink bandwidth, Tensor
// Memory, cluster limit and tcgen05 support. Where the table holds a probe
// of the product, the probed values, including its L2 size, replace the
// datasheet ones. The Rubin profile is sm_107a's; sm_107f, its family
// target, uses it too.
var twinProducts = map[string]string{
	"sm_90a":  "H200",
	"sm_100a": "B200",
	"sm_103a": "GB300",
	"sm_107a": "Rubin",
	"sm_107f": "Rubin",
	"sm_120a": "RTX 5090",
	"sm_121a": "GB10",
}

// tmemColumnBytes is the size of one Tensor Memory column: 128 lanes of 32
// bits.
const tmemColumnBytes = 128 * 4

// TMEM column limits of tcgen05.alloc, from PTX ISA 9.5 §9.7.18.7.1: "If
// .exclusive is not specified, the operand nCols must be a power of 2, in
// the range [32, 512]. If .exclusive is specified, nCols must be a
// multiple of 32, in the range [32, 512] on target sm_100f, or the range
// [32, 576] on target sm_107f." ptxas 13.4 accepts an .exclusive 576 for
// sm_107a.
const (
	tmemAllocColumns          = 512
	tmemExclusiveColumnsSM107 = 576
)

// TwinForTarget returns the [HardwareTwin] for one of the supported target
// architecture identifiers: "sm_90a", "sm_100a", "sm_103a", "sm_107a",
// "sm_107f", "sm_120a", or "sm_121a".
func TwinForTarget(target string) (HardwareTwin, error) {
	t := strings.ToLower(strings.TrimSpace(target))
	twin, ok := handTwin(t)
	if !ok {
		return HardwareTwin{}, fmt.Errorf("twin for target: unsupported target %q", target)
	}
	product, ok := twinProducts[t]
	if !ok {
		return twin, nil
	}
	p, err := devicetable.LookupProfile(product)
	if err != nil {
		return HardwareTwin{}, fmt.Errorf("twin for target %s: %w", t, err)
	}
	tcgen05, err := p.Supports("tcgen05")
	if err != nil {
		return HardwareTwin{}, fmt.Errorf("twin for target %s: %w", t, err)
	}
	twin.SMCount = int(p.SMs.Value)
	twin.HBMBytes = p.MemoryBytes.Value
	twin.HBMBandwidthGBps = float64(p.MemoryGBps.Value)
	twin.NVLinkBandwidthGBps = float64(p.NVLinkGBps.Value)
	twin.MaxClusterCTAs = int(p.ClusterSizeOptin.Value)
	twin.SupportsTCGen05 = tcgen05
	if p.TMEMPerSM.Known() {
		twin.TMEMColumns = int(p.TMEMPerSM.Value / tmemColumnBytes)
	} else if tcgen05 {
		twin.TMEMColumns = tmemAllocColumns
	}
	if l2, ok := probedL2(t, product); ok {
		twin.L2CacheBytes = l2
	}
	return twin, nil
}

// probedL2 returns the L2 size the table read from product, if the table's
// probe of target's architecture is of that product.
func probedL2(target, product string) (int64, bool) {
	a, ok := devicetable.Lookup(target)
	if !ok || a.Probe == nil || !strings.EqualFold(strings.TrimPrefix(a.Probe.Device, "NVIDIA "), product) {
		return 0, false
	}
	l2, err := a.ProbedAttr("l2CacheSize")
	return l2, err == nil
}

// handTwin returns target's compute capability and the PTX features its
// target admits, from PTX ISA 9.5: cvt.rn.f16x2.e2m1x2 (§9.7.9.21) is
// supported on sm_100a, sm_110a, sm_120a and the sm_100f family, which
// includes sm_103a and sm_107a; .decompress::lut::b (§9.7.18.10) and
// .sync_restrict::shared::read::mma::a on sm_107f.
func handTwin(t string) (HardwareTwin, bool) {
	switch t {
	case "sm_90a":
		return HardwareTwin{Target: t, ComputeMajor: 9, ComputeMinor: 0}, true
	case "sm_100a":
		return HardwareTwin{Target: t, ComputeMajor: 10, ComputeMinor: 0, SupportsHardwareCvtE2M1ToF16: true}, true
	case "sm_103a":
		return HardwareTwin{Target: t, ComputeMajor: 10, ComputeMinor: 3, SupportsHardwareCvtE2M1ToF16: true}, true
	case "sm_107a", "sm_107f":
		return HardwareTwin{
			Target:                       t,
			ComputeMajor:                 10,
			ComputeMinor:                 7,
			SupportsLUTDecompressB:       true,
			SupportsSyncRestrictReadA:    true,
			SupportsHardwareCvtE2M1ToF16: true,
		}, true
	case "sm_120a":
		return HardwareTwin{Target: t, ComputeMajor: 12, ComputeMinor: 0, SupportsHardwareCvtE2M1ToF16: true}, true
	case "sm_121a":
		return HardwareTwin{Target: t, ComputeMajor: 12, ComputeMinor: 1}, true
	default:
		return HardwareTwin{}, false
	}
}

// AutoDiscoverTarget maps a runtime GPU compute capability (major, minor) and
// fabric/TMEM capability flags to the optimal [HardwareTwin].
func AutoDiscoverTarget(major, minor int, hasNVLinkFabric, hasExclusiveTMEM bool) (HardwareTwin, error) {
	var target string
	switch {
	case major == 9 && minor == 0:
		target = "sm_90a"
	case major == 10 && minor == 0:
		target = "sm_100a"
	case major == 10 && minor == 3:
		target = "sm_103a"
	case major == 10 && minor == 7:
		if hasNVLinkFabric {
			target = "sm_107f"
		} else {
			target = "sm_107a"
		}
	case major == 12 && minor == 0:
		target = "sm_120a"
	case major == 12 && minor == 1:
		target = "sm_121a"
	default:
		return HardwareTwin{}, fmt.Errorf("auto discover target: unsupported compute capability %d.%d", major, minor)
	}

	twin, err := TwinForTarget(target)
	if err != nil {
		return HardwareTwin{}, err
	}
	if !hasNVLinkFabric {
		twin.NVLinkBandwidthGBps = 0
	}
	if hasExclusiveTMEM && twin.SupportsTCGen05 && major == 10 && minor == 7 {
		twin.TMEMColumns = tmemExclusiveColumnsSM107
	}
	return twin, nil
}
