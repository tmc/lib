package kernelrank

import (
	"fmt"
	"strconv"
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

	// Reported is a number someone outside this repository measured or
	// read from a device and reported; no row of it is held here. It is
	// used like a probed one, and whatever is priced from it says so:
	// see [Features.Reported].
	Reported Basis = "reported"
)

// rank orders bases by how much a number on them is worth: a measurement
// over a reading from the device, either over a fit, a fit over an outside
// report nothing here can check, and anything over a datasheet figure. The
// zero Basis ranks below all of them.
func (b Basis) rank() int {
	switch b {
	case Measured:
		return 5
	case Probed:
		return 4
	case CorpusFit:
		return 3
	case Reported:
		return 2
	case Unverified:
		return 1
	}
	return 0
}

func (b Basis) valid() bool {
	return b == Measured || b == Probed || b == Unverified || b == CorpusFit || b == Reported
}

// Names of the facts a [Device] may carry in its record.
const (
	FactL2Bytes     = "l2_bytes"     // L2 cache capacity
	FactMemoryBytes = "memory_bytes" // device memory capacity
	FactSMCount     = "sm_count"     // streaming multiprocessors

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

	// FactDRAMPair, followed by two SM counts a+b with a <= b, names the
	// DRAM bandwidth the device sustained while two DRAM-bound launches
	// ran at once, one confined to a SMs and the other to b others:
	// bytes per nanosecond, the two launches' rates added. It is the sum
	// a probe reads for a pair of copies on disjoint green contexts
	// (package cudaprobe/bwprobe records it per second). A split with
	// no entry is unknown; one split's bandwidth is not another's. See
	// [Launch.Overlap].
	FactDRAMPair = "dram_bytes_per_ns_pair:"

	// FactDRAMAlone, followed by an SM count k, names the DRAM bandwidth
	// one DRAM-bound launch sustained alone while confined to k SMs:
	// bytes per nanosecond. It is the rate package cudaprobe/bwprobe
	// records for its alone arm of work "dram" restricted by "green" on
	// k SMs, there per second. A launch confined by [Launch.SMs] is
	// priced by it and by nothing else: bandwidth does not grow in
	// proportion to SMs, and a count with no entry is unknown.
	FactDRAMAlone = "dram_bytes_per_ns_alone:"

	// FactDRAMReadAlone, followed by an SM count k, is [FactDRAMAlone]
	// for a launch that only reads: bytes read per nanosecond by one
	// read-only stream alone on k SMs. A confined launch that writes
	// nothing is priced by it, not by the copy's rate.
	FactDRAMReadAlone = "dram_read_bytes_per_ns_alone:"

	// FactDRAMCopyOfStream, followed by an SM count k, names a copy's
	// [FactDRAMAlone] rate over a read-only stream's [FactDRAMReadAlone]
	// rate, both alone on k SMs in the processes of one run. It prices
	// a copy in a candidate whose other DRAM bytes are priced by the
	// stream, so that the candidate's rates come from one run.
	FactDRAMCopyOfStream = "dram_copy_of_stream_alone:"

	// FactDRAMBesideFMA, followed by d+f, names the share of its alone
	// rate a DRAM-bound launch on d SMs kept while a chain of dependent
	// scalar FMAs ran on f others, and FactFMABesideDRAM, followed by
	// f+d, the share the FMAs kept. Each is a ratio within one process
	// of a probe, so it carries no drift between runs. An equal split
	// adds ":dram-first" or ":fma-first", naming the side that took the
	// device's first SMs. The records are of a copy beside the chain.
	FactDRAMBesideFMA = "dram_of_alone_beside_fma:"
	FactFMABesideDRAM = "fma_of_alone_beside_dram:"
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

	// DRAMPairs holds the device's record of [FactDRAMPair], keyed by
	// the two SM counts, smaller first.
	DRAMPairs map[[2]int]Fact

	// DRAMAlone holds the device's record of [FactDRAMAlone], keyed by
	// SM count, DRAMReadAlone that of [FactDRAMReadAlone], and
	// DRAMCopyOfStream that of [FactDRAMCopyOfStream].
	DRAMAlone        map[int]Fact
	DRAMReadAlone    map[int]Fact
	DRAMCopyOfStream map[int]Fact

	// DRAMBesideFMA and FMABesideDRAM hold the device's record of
	// [FactDRAMBesideFMA] and [FactFMABesideDRAM], keyed by the name
	// after the prefix.
	DRAMBesideFMA map[string]Fact
	FMABesideDRAM map[string]Fact
}

// LookupDeviceFacts collects what the tree and the record say about dev.
// The SM count is the record's [FactSMCount] or cudadevicetable's,
// whichever stands on the better basis, the record's on a tie. Other
// capacities come from the record and cudaoccupancy and keep their
// provenance;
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
		if split, ok := pairSplit(name); ok && split[0] > 0 {
			if f.DRAMPairs == nil {
				f.DRAMPairs = make(map[[2]int]Fact)
			}
			f.DRAMPairs[split] = fact
		}
		if k, ok := aloneSMs(name, FactDRAMAlone); ok && k > 0 {
			f.DRAMAlone = add(f.DRAMAlone, k, fact)
		}
		if k, ok := aloneSMs(name, FactDRAMReadAlone); ok && k > 0 {
			f.DRAMReadAlone = add(f.DRAMReadAlone, k, fact)
		}
		if k, ok := aloneSMs(name, FactDRAMCopyOfStream); ok && k > 0 {
			f.DRAMCopyOfStream = add(f.DRAMCopyOfStream, k, fact)
		}
		if key, ok := besideSplit(name, FactDRAMBesideFMA); ok && key != "" {
			f.DRAMBesideFMA = add(f.DRAMBesideFMA, key, fact)
		}
		if key, ok := besideSplit(name, FactFMABesideDRAM); ok && key != "" {
			f.FMABesideDRAM = add(f.FMABesideDRAM, key, fact)
		}
	}
	// The record's own SM count stands unless the table holds one on a
	// better basis: a product the table does not know, or knows only
	// from a datasheet, is not declined when the device was asked.
	f.SMs = dev.Facts[FactSMCount]
	if p, err := cudadevicetable.LookupProfile(dev.Product); err == nil {
		if table, ok := tableFact(p.SMs); ok && table.Basis.rank() > f.SMs.Basis.rank() {
			f.SMs = table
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

// pairSplit returns the SM counts a [FactDRAMPair] name carries. ok is
// false for a name of another fact; a name of this fact that is not two
// positive decimal counts, smaller first, returns a zero split and true.
func pairSplit(name string) (split [2]int, ok bool) {
	s, ok := strings.CutPrefix(name, FactDRAMPair)
	if !ok {
		return split, false
	}
	a, b, found := strings.Cut(s, "+")
	if !found {
		return split, true
	}
	for i, x := range []string{a, b} {
		if split[i] = count(x); split[i] == 0 {
			return [2]int{}, true
		}
	}
	if split[0] > split[1] {
		return [2]int{}, true
	}
	return split, true
}

// add sets m[k] to f, making m if it is nil.
func add[K comparable](m map[K]Fact, k K, f Fact) map[K]Fact {
	if m == nil {
		m = make(map[K]Fact)
	}
	m[k] = f
	return m
}

// aloneSMs returns the SM count a name of the fact prefix names
// ([FactDRAMAlone], [FactDRAMReadAlone] or [FactDRAMCopyOfStream]) carries. ok is false for a
// name of another fact; a name of this fact whose count is not a
// positive decimal number returns 0 and true.
func aloneSMs(name, prefix string) (k int, ok bool) {
	s, ok := strings.CutPrefix(name, prefix)
	if !ok {
		return 0, false
	}
	return count(s), true
}

// besideSplit returns what follows prefix ([FactDRAMBesideFMA] or
// [FactFMABesideDRAM]) in name. ok is false for a name of another fact;
// a name of this fact that is not two positive counts, with an order
// suffix exactly when they are equal, returns "" and true.
func besideSplit(name, prefix string) (key string, ok bool) {
	s, ok := strings.CutPrefix(name, prefix)
	if !ok {
		return "", false
	}
	split, order, _ := strings.Cut(s, ":")
	a, b, found := strings.Cut(split, "+")
	x, y := count(a), count(b)
	switch {
	case !found || x == 0 || y == 0:
		return "", true
	case x == y && order != "dram-first" && order != "fma-first":
		return "", true
	case x != y && order != "":
		return "", true
	}
	return s, true
}

// besideKey returns the key of [DeviceFacts.DRAMBesideFMA] (or, with the
// counts the other way round, of FMABesideDRAM) for a side on own SMs
// beside one on other SMs, the DRAM side first on the device when
// dramFirst is set.
func besideKey(own, other int, dramFirst bool) string {
	key := fmt.Sprintf("%d+%d", own, other)
	switch {
	case own != other:
	case dramFirst:
		key += ":dram-first"
	default:
		key += ":fma-first"
	}
	return key
}

// count returns the positive decimal number s spells without a sign or
// leading zero, or 0.
func count(s string) int {
	n, err := strconv.Atoi(s)
	if err != nil || n < 1 || strconv.Itoa(n) != s {
		return 0
	}
	return n
}

// pairName returns the [FactDRAMPair] name of two launches on a and b
// SMs, in either order.
func pairName(a, b int) string {
	return fmt.Sprintf("%s%d+%d", FactDRAMPair, min(a, b), max(a, b))
}

// tableFact returns a cudadevicetable value as a fact on the basis its
// source gives it: probed, reported, or unverified for a datasheet figure
// and for a value derived from others. A value the table does not know,
// or holds as zero, is no fact.
func tableFact(v cudadevicetable.Value) (Fact, bool) {
	if !v.Known() || v.Value <= 0 {
		return Fact{}, false
	}
	f := Fact{Value: float64(v.Value), Basis: Unverified, Note: "cudadevicetable: " + v.Note}
	switch v.Source {
	case cudadevicetable.Probed:
		f.Basis, f.Note = Probed, "cudadevicetable: "+v.Instrument
	case cudadevicetable.Reported:
		f.Basis = Reported
	}
	return f, true
}

// TableFacts returns what cudadevicetable holds of product's SM count, L2
// size and device memory as facts for a [Device] record, each on the
// basis the table's source gives it. A decision built from them carries
// that basis: a product the table knows only from an outside report has
// facts marked [Reported], with the table's note of who reported them.
func TableFacts(product string) (map[string]Fact, error) {
	p, err := cudadevicetable.LookupProfile(product)
	if err != nil {
		return nil, fmt.Errorf("kernelrank: table facts: %w", err)
	}
	facts := make(map[string]Fact)
	for name, v := range map[string]cudadevicetable.Value{FactSMCount: p.SMs, FactL2Bytes: p.L2Bytes, FactMemoryBytes: p.MemoryBytes} {
		if f, ok := tableFact(v); ok {
			facts[name] = f
		}
	}
	return facts, nil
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
	return b == Measured || b == Probed || b == CorpusFit || b == Reported || (b == Unverified && allowUnverified)
}
