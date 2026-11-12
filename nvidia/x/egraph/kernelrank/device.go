package kernelrank

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// A Basis says how a number was obtained. The zero Basis means there is no
// number: a model that needs it declines.
type Basis string

const (
	Measured   Basis = "measured"   // a retained measurement on this product
	Probed     Basis = "probed"     // read from a device of this product
	Unverified Basis = "unverified" // a datasheet figure or a source comment
	CorpusFit  Basis = "corpus_fit" // fitted on the fit part of a corpus
)

func (b Basis) valid() bool {
	return b == Measured || b == Probed || b == Unverified || b == CorpusFit
}

// Names of the facts a [Device] may carry in its record.
const (
	FactL2Bytes     = "l2_bytes"     // L2 cache capacity
	FactMemoryBytes = "memory_bytes" // device memory capacity

	// FactCodeCleanBlockBytes is the most distinct kernel text one group
	// of SMs sharing instruction-cache capacity was measured to cycle
	// through with no penalty, and FactCodePenalizedBlockBytes the least
	// it was measured to pay for. Between the two the device has no
	// record. Both count block text: the instructions the group
	// executes, without the rest of the kernel's section around them.
	// That is the quantity [Structure.GroupCodeBytes] states. A whole
	// section is larger, so it remains an upper bound against them.
	FactCodeCleanBlockBytes     = "code_clean_block_bytes"
	FactCodePenalizedBlockBytes = "code_penalized_block_bytes"

	// FactLaunchNs, followed by one of [Follows], names the device time
	// that passes at one launch boundary of that kind, in nanoseconds:
	// from the end of the work before it to the start of the launch.
	FactLaunchNs = "launch_ns:"
)

// DeviceFacts are the device numbers a model divides by, each with its
// basis. A fact whose Basis is empty is unknown.
type DeviceFacts struct {
	Product     string
	SMs         Fact
	L2Bytes     Fact
	MemoryBytes Fact
	Limits      cudaoccupancy.DeviceProperties // per-SM residency limits
	LimitsBasis Basis

	// Rates measured on the product: nanoseconds per DRAM byte, and per
	// tensor-core FLOP at each operand precision that has a measured
	// record. Datasheet peaks never appear here, and a precision without
	// a record has no entry: one precision's rate is not another's.
	DRAM   Rate
	Tensor map[cudaroofline.Precision]Rate

	// CodeClean and CodePenalized bound the instruction-cache knee; see
	// [FactCodeCleanBlockBytes].
	CodeClean, CodePenalized Fact

	// LaunchNs holds the device's record of the time one launch boundary
	// costs, keyed by how the launch follows the work before it. A kind
	// with no entry is unknown; one kind's cost is not another's.
	LaunchNs map[string]Fact
}

// LookupDeviceFacts collects what the tree records about dev. Capacities
// come from cudadevicetable and cudaoccupancy and keep their provenance;
// rates come only from ceilings cudaroofline marks measured for the named
// product. Nothing is taken from another product or from the architecture.
func LookupDeviceFacts(dev Device) DeviceFacts {
	f := DeviceFacts{Product: dev.Product, L2Bytes: dev.Facts[FactL2Bytes], MemoryBytes: dev.Facts[FactMemoryBytes],
		CodeClean: dev.Facts[FactCodeCleanBlockBytes], CodePenalized: dev.Facts[FactCodePenalizedBlockBytes]}
	for name, fact := range dev.Facts {
		if kind, ok := strings.CutPrefix(name, FactLaunchNs); ok {
			if f.LaunchNs == nil {
				f.LaunchNs = make(map[string]Fact)
			}
			f.LaunchNs[kind] = fact
		}
	}
	if p, err := cudadevicetable.LookupProfile(dev.Product); err == nil && p.SMs.Value > 0 {
		f.SMs = Fact{Value: float64(p.SMs.Value), Basis: Unverified, Note: "cudadevicetable: " + p.SMs.Note}
		if p.SMs.Source == cudadevicetable.Probed {
			f.SMs.Basis, f.SMs.Note = Probed, "cudadevicetable: "+p.SMs.Instrument
		}
	}
	if l, err := cudaoccupancy.LookupProbedDevice(dev.Arch); err == nil {
		f.Limits, f.LimitsBasis = l, Probed
	} else if l, err := cudaoccupancy.LookupDevice(dev.Arch); err == nil {
		f.Limits, f.LimitsBasis = l, Unverified
	}
	if c, err := cudaroofline.LookupDeviceCeiling(dev.Product, cudaroofline.DeviceResident); err == nil {
		f.DRAM, f.Tensor = measuredRates(c)
	}
	return f
}

// measuredRates returns the rates c holds as measured: a zero DRAM rate and
// no tensor entry for a peak it holds on any other provenance.
func measuredRates(c cudaroofline.Ceiling) (dram Rate, tensor map[cudaroofline.Precision]Rate) {
	if c.MemoryProvenance == cudaroofline.Measured && c.PeakMemoryGBps > 0 {
		// 1 GB/s is one byte per nanosecond.
		dram = Rate{NsPerUnit: 1 / c.PeakMemoryGBps, Basis: Measured,
			Note: fmt.Sprintf("cudaroofline: %s %.1f GB/s", c.Device, c.PeakMemoryGBps)}
	}
	tensor = make(map[cudaroofline.Precision]Rate)
	for prec, p := range c.PrecisionPeaks {
		if p.Provenance != cudaroofline.Measured || p.PeakTFLOPS <= 0 {
			continue
		}
		// 1 TFLOPS is 1000 FLOPs per nanosecond.
		tensor[prec] = Rate{NsPerUnit: 1 / (p.PeakTFLOPS * 1e3), Basis: Measured,
			Note: fmt.Sprintf("cudaroofline: %s %.2f TFLOPS %s", c.Device, p.PeakTFLOPS, prec)}
	}
	return dram, tensor
}

// usable reports whether a fact with basis b may be used under the policy.
func usable(b Basis, allowUnverified bool) bool {
	return b == Measured || b == Probed || b == CorpusFit || (b == Unverified && allowUnverified)
}
