package kernelrank

import (
	"errors"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// ErrUnknown marks a feature the tree has no record for. A model that
// meets it declines; it never substitutes a default.
var ErrUnknown = errors.New("no record")

// ErrIllegal marks a candidate that cannot run on the device.
var ErrIllegal = errors.New("illegal candidate")

// LaunchFeatures are the structural features of one launch on a device.
type LaunchFeatures struct {
	Kernel         string
	Blocks         int     // grid size
	Threads        int     // threads per block
	Registers      int     // per thread
	SharedBytes    int     // static plus dynamic, per block
	FrameBytes     int     // per-thread local frame
	ResidentBlocks int     // blocks one SM holds at once
	Limit          string  // what caps ResidentBlocks
	Occupancy      float64 // resident warps over the SM's warp limit
	Waves          float64 // Blocks over the blocks the device holds at once
	Fill           float64 // share of the device's resident block slots the grid occupies: min(1, Waves)
	Coverage       float64 // share of SMs that hold at least one block
	Depth          float64 // warps resident on each SM that holds a block
}

// A Part is work that is priced together: the work of a whole candidate
// whose launches reach the same share of the device, or of one launch
// when each launch records its own.
type Part struct {
	Kernel     string  // empty for a whole candidate
	Coverage   float64 // share of SMs the part's grid reaches
	DRAMBytes  float64
	L2Bytes    float64
	LocalBytes float64
	Tensor     float64
	Precision  cudaroofline.Precision
	Scalar     float64

	// AloneDRAM is, for a part of one launch confined to some SMs, the
	// DRAM bandwidth the device recorded for one launch alone on that
	// many ([FactDRAMAlone]), in bytes per nanosecond. Its DRAM bytes
	// are priced at it, not at the device rate scaled by coverage. It
	// is 0 for a part that is not confined or moves no DRAM bytes.
	AloneDRAM float64
}

// Features are the structural features of a candidate: what the model
// reads. They come from the compiled artifact, the launch and the device
// record, never from a timing.
type Features struct {
	Launches []LaunchFeatures

	// Parts is the candidate's work as it is priced: one part, or one
	// per launch. The work fields below are their sums.
	Parts []Part

	LaunchN    int                    // launches per sample
	Coverage   float64                // share of SMs the grid reaches; 0 when launches differ
	Depth      float64                // warps resident on each SM the grid reaches; 0 when launches differ
	DRAMBytes  float64                // bytes that cross the DRAM interface
	L2Bytes    float64                // bytes served by L2
	LocalBytes float64                // frame bytes over all threads of all launches
	Tensor     float64                // tensor-core FLOPs
	Precision  cudaroofline.Precision // operand precision of Tensor; empty when parts differ
	Scalar     float64                // scalar FLOPs

	// BoundaryN counts the launches whose record says how they follow
	// the work before them, and BoundaryNs is the device time those
	// boundaries cost by the device's record. BoundaryMissing names a
	// kind the device has no usable record for; a model that prices
	// boundaries declines such a candidate. BodyTriggers counts the
	// launches released part way through the kernel before them, which
	// no record prices.
	BoundaryN       int
	BoundaryNs      float64
	BoundaryMissing string
	BodyTriggers    int

	// Policy lists how the candidate's loads treat the caches, where
	// its record says. Nothing prices it; it tells kernels apart.
	Policy []string

	// Code says where the candidate's kernel text stands against the
	// device's instruction-cache knee: one of the Code constants. It is
	// empty when the device has no record of a knee. CodeBytes is the
	// figure it was judged by, and CodeExact reports that the figure is
	// what one sharing group executes rather than the text of every
	// kernel the candidate launches, which is only an upper bound.
	Code      string
	CodeBytes int
	CodeExact bool

	// ColdLaunches counts launches whose kernel text is fetched again:
	// more than the L2 capacity of other traffic passed since the kernel
	// last ran.
	ColdLaunches int

	// Reported lists the device facts the features rest on that are
	// held only as an outside report, each as its name and its note, in
	// name order. A time or a call made from the features carries it.
	Reported []string

	// Groups are the spans of the candidate's time in which launches
	// run at once, or one after another on a pool beside others: each
	// overlap group ([Launch.Overlap]), and each step of a staging. A
	// part in no group runs alone.
	Groups []Group

	// Staged reports that the candidate's launches run under a
	// [Staging].
	Staged bool

	// MemoryChecked reports that the working set was compared with a
	// device memory capacity. Without a capacity record it is false and
	// the candidate is ranked unchecked.
	MemoryChecked bool
}

// A Group is a span of a candidate's time in which launches run at once
// on disjoint SMs, each lane on its own share: an overlap group, or one
// step of a [Staging], when each segment that has a microbatch to run
// runs it.
//
// A staging is priced step by step, as if every pool waited at each step
// for the others: step t runs segment i of microbatch t-i on every
// segment that has one. That order obeys the staging's rules. A pipeline
// that does not wait has launches that overlap for only part of their
// spans, which no record measures.
type Group struct {
	Name string // what the group is, for a reason that names it

	// Lanes holds, for each pool, the parts that run on it in the span,
	// in the order they run: indices into [Features.Parts].
	Lanes [][]int

	// Scale is the share of each part's work done in the span: 1 for an
	// overlap group, one over the microbatches for a step of a staging.
	Scale float64

	// DRAM is, for a group of two lanes, the bandwidth the device
	// recorded for a pair on the lanes' SMs ([FactDRAMPair]), in bytes
	// per nanosecond over both. It is 0 for a group of one lane.
	DRAM float64
}

func (g Group) equal(h Group) bool {
	return g.Name == h.Name && g.Scale == h.Scale && g.DRAM == h.DRAM && slices.EqualFunc(g.Lanes, h.Lanes, slices.Equal)
}

// Extract computes c's features on dev, after checking that every launch
// fits an SM and that the working set fits device memory. It returns an
// error wrapping [ErrIllegal] for a candidate that cannot run and one
// wrapping [ErrUnknown] when a needed record is missing or, with
// allowUnverified false, is not measured or probed.
func Extract(dev DeviceFacts, c Candidate, allowUnverified bool) (Features, error) {
	var f Features
	if !usable(dev.LimitsBasis, allowUnverified) {
		return f, fmt.Errorf("%w: residency limits of %s are %s", ErrUnknown, dev.Product, orNone(dev.LimitsBasis))
	}
	if !usable(dev.SMs.Basis, allowUnverified) {
		return f, fmt.Errorf("%w: SM count of %s is %s", ErrUnknown, dev.Product, orNone(dev.SMs.Basis))
	}
	// rests records that the features read fact.
	rests := func(name string, fact Fact) {
		if fact.Basis != Reported {
			return
		}
		s := name + ": " + fact.Note
		if i, ok := slices.BinarySearch(f.Reported, s); !ok {
			f.Reported = slices.Insert(f.Reported, i, s)
		}
	}
	rests(FactSMCount, dev.SMs)
	sms := int(dev.SMs.Value)
	if err := c.checkOverlap(); err != nil {
		return f, fmt.Errorf("%w: %v", ErrUnknown, err)
	}
	if err := c.checkStaging(); err != nil {
		return f, fmt.Errorf("%w: %v", ErrUnknown, err)
	}
	f.Coverage = -1
	var (
		mixed bool      // launches reach different shares of the device
		own   int       // launches that record their own work
		local []float64 // frame bytes of each launch
	)
	for _, l := range c.Launches {
		if l.blocks() == 0 {
			return f, fmt.Errorf("%w: %s: launch geometry not recorded", ErrUnknown, l.Kernel)
		}
		if l.Registers == nil || l.StaticShared == nil || l.FrameBytes == nil {
			return f, fmt.Errorf("%w: %s: compiled resources not recorded", ErrUnknown, l.Kernel)
		}
		if l.threads() > dev.Limits.MaxThreadsPerBlock {
			return f, fmt.Errorf("%w: %s: %d threads per block, limit %d", ErrIllegal, l.Kernel, l.threads(), dev.Limits.MaxThreadsPerBlock)
		}
		k := cudaoccupancy.KernelResource{Name: l.Kernel, Registers: *l.Registers, StaticSharedMem: *l.StaticShared, StackFrameBytes: *l.FrameBytes}
		r := k.CalculateDevice(dev.Limits, l.threads(), l.DynamicShared)
		if !r.Available {
			return f, fmt.Errorf("%w: %s: occupancy: %s", ErrUnknown, l.Kernel, r.UnavailableReason)
		}
		if r.ActiveBlocks < 1 {
			return f, fmt.Errorf("%w: %s: no block fits an SM, limited by %s", ErrIllegal, l.Kernel, r.LimitingFactor)
		}
		// A launch confined to some SMs reaches at most those.
		share := sms
		if l.SMs > 0 {
			if l.SMs > sms {
				return f, fmt.Errorf("%w: %s: confined to %d SMs of %d", ErrIllegal, l.Kernel, l.SMs, sms)
			}
			share = l.SMs
		}
		lf := LaunchFeatures{
			Kernel: l.Kernel, Blocks: l.blocks(), Threads: l.threads(),
			Registers: *l.Registers, SharedBytes: *l.StaticShared + l.DynamicShared, FrameBytes: *l.FrameBytes,
			ResidentBlocks: r.ActiveBlocks, Limit: r.LimitingFactor, Occupancy: r.Occupancy,
			Waves: float64(l.blocks()) / float64(share*r.ActiveBlocks),
		}
		lf.Fill = min(1, lf.Waves)
		lf.Coverage = float64(min(l.blocks(), share)) / float64(sms)
		// Blocks beyond one per SM stack on the SMs already reached,
		// up to what an SM holds at once; the rest wait their turn.
		lf.Depth = float64(min(l.blocks(), share*r.ActiveBlocks)) / float64(min(l.blocks(), share)) * float64((l.threads()+31)/32)
		if len(f.Launches) == 0 {
			f.Depth = lf.Depth
		} else if f.Depth != lf.Depth {
			f.Depth = 0
		}
		if f.Coverage >= 0 && f.Coverage != lf.Coverage {
			mixed = true
		}
		f.Coverage = lf.Coverage
		if l.Work != nil {
			own++
		}
		local = append(local, float64(*l.FrameBytes)*float64(l.threads())*float64(l.blocks())*float64(l.Count))
		f.Launches = append(f.Launches, lf)
		f.LaunchN += l.Count
		if l.Follows != "" {
			f.BoundaryN += l.Count
			if l.Trigger == TriggerBody {
				// Between the two recorded ends, at a place the
				// record does not give.
				f.BodyTriggers += l.Count
				if f.BoundaryMissing == "" {
					f.BoundaryMissing = l.Follows + " triggered in the kernel body"
				}
			} else if fact := dev.LaunchNs[l.Follows]; usable(fact.Basis, allowUnverified) {
				f.BoundaryNs += float64(l.Count) * fact.Value
				rests(FactLaunchNs+l.Follows, fact)
			} else if f.BoundaryMissing == "" {
				f.BoundaryMissing = l.Follows
			}
		}
	}
	for _, l := range c.Launches {
		if l.ReuseBytes == nil {
			continue
		}
		if !usable(dev.L2Bytes.Basis, allowUnverified) {
			return f, fmt.Errorf("%w: L2 capacity of %s is %s, and %s records a reuse distance", ErrUnknown, dev.Product, orNone(dev.L2Bytes.Basis), l.Kernel)
		}
		if float64(*l.ReuseBytes) >= dev.L2Bytes.Value {
			f.ColdLaunches += l.Count
		}
		rests(FactL2Bytes, dev.L2Bytes)
	}
	if f.Code, f.CodeBytes, f.CodeExact = codeState(dev, c, allowUnverified); f.Code != "" {
		rests(FactCodeCleanBlockBytes, dev.CodeClean)
		rests(FactCodePenalizedBlockBytes, dev.CodePenalized)
	}
	f.Policy = c.policy()
	w := c.Work
	if usable(dev.MemoryBytes.Basis, allowUnverified) {
		if float64(w.WorkingSetBytes) > dev.MemoryBytes.Value {
			return f, fmt.Errorf("%w: working set %d bytes exceeds device memory", ErrIllegal, w.WorkingSetBytes)
		}
		f.MemoryChecked = true
		rests(FactMemoryBytes, dev.MemoryBytes)
	}
	if c.Staging != nil {
		n := 0
		for _, k := range c.pools() {
			n += k
		}
		if n > sms {
			return f, fmt.Errorf("%w: a staging's pools hold %d SMs in all, and %s has %d", ErrIllegal, n, dev.Product, sms)
		}
	}
	groups := c.overlaps()
	pairs := make(map[string]float64)
	for _, g := range groups {
		if g.sms > sms {
			return f, fmt.Errorf("%w: launches overlapping in %q are confined to %d SMs in all, and %s has %d", ErrIllegal, g.name, g.sms, dev.Product, sms)
		}
		// Launches at once share the device's DRAM. What that leaves
		// them is the device's record for the pair on these SMs, not a
		// share of the bandwidth one launch reaches alone.
		if len(g.launches) != 2 {
			return f, fmt.Errorf("%w: %d launches overlap in %q, and a device records DRAM bandwidth only for pairs", ErrUnknown, len(g.launches), g.name)
		}
		a, b := c.Launches[g.launches[0]].SMs, c.Launches[g.launches[1]].SMs
		name := pairName(a, b)
		fact := dev.DRAMPairs[[2]int{min(a, b), max(a, b)}]
		if !usable(fact.Basis, allowUnverified) || fact.Value <= 0 {
			return f, fmt.Errorf("%w: launches on %d and %d SMs overlap in %q, and %s of %s is %s", ErrUnknown, a, b, g.name, name, dev.Product, orNone(fact.Basis))
		}
		rests(name, fact)
		pairs[g.name] = fact.Value
	}
	switch {
	case confined(c) && own != len(c.Launches):
		// A confined launch's DRAM bytes are priced at the device's
		// record for its share, which takes its own bytes. Launches
		// that overlap are all confined.
		return f, fmt.Errorf("%w: launches are confined to some SMs and %d of %d launches record their own work", ErrUnknown, own, len(c.Launches))
	case own != 0 && own != len(c.Launches):
		return f, fmt.Errorf("%w: %d of %d launches record their own work", ErrUnknown, own, len(c.Launches))
	case own == 0 && mixed:
		// The share of the device a launch reaches divides its own
		// time. Work stated for the candidate as a whole cannot be
		// divided among launches that reach different shares.
		return f, fmt.Errorf("%w: launches reach different shares of the device and work is recorded only for the candidate as a whole", ErrUnknown)
	case own == 0:
		p, l2, err := part(dev, w, allowUnverified)
		if err != nil {
			return f, err
		}
		if l2 {
			rests(FactL2Bytes, dev.L2Bytes)
		}
		p.Coverage = f.Coverage
		for _, b := range local {
			p.LocalBytes += b
		}
		f.Parts = []Part{p}
	default:
		for i, l := range c.Launches {
			if usable(dev.MemoryBytes.Basis, allowUnverified) && float64(l.Work.WorkingSetBytes) > dev.MemoryBytes.Value {
				return f, fmt.Errorf("%w: %s: working set %d bytes exceeds device memory", ErrIllegal, l.Kernel, l.Work.WorkingSetBytes)
			}
			p, l2, err := part(dev, *l.Work, allowUnverified)
			if err != nil {
				return f, fmt.Errorf("%s: %w", l.Kernel, err)
			}
			if l2 {
				rests(FactL2Bytes, dev.L2Bytes)
			}
			p.Kernel, p.Coverage, p.LocalBytes = l.Kernel, f.Launches[i].Coverage, local[i]
			if l.SMs > 0 && p.DRAMBytes > 0 {
				// The record is of a launch on every SM of its
				// share; one that reaches fewer is not that launch.
				if l.blocks() < l.SMs {
					return f, fmt.Errorf("%w: %s: %d blocks on %d SMs; %s is for a launch that reaches all of them", ErrUnknown, l.Kernel, l.blocks(), l.SMs, aloneName(l.SMs))
				}
				fact := dev.DRAMAlone[l.SMs]
				if !usable(fact.Basis, allowUnverified) || fact.Value <= 0 {
					return f, fmt.Errorf("%w: %s is confined to %d SMs, and %s of %s is %s", ErrUnknown, l.Kernel, l.SMs, aloneName(l.SMs), dev.Product, orNone(fact.Basis))
				}
				rests(aloneName(l.SMs), fact)
				p.AloneDRAM = fact.Value
			}
			f.Parts = append(f.Parts, p)
		}
	}
	// Each launch of an overlap group is a lane of its own. Parts are
	// one per launch here: the launches of a group are confined, and so
	// record their own work.
	for _, g := range groups {
		grp := Group{Name: fmt.Sprintf("overlap %q", g.name), Scale: 1, DRAM: pairs[g.name]}
		for _, i := range g.launches {
			grp.Lanes = append(grp.Lanes, []int{i})
		}
		// The record is of two DRAM-bound launches. Traffic meant to
		// hit in L2, and launches with no DRAM traffic, beside them
		// are other arms, of which there is no record.
		name := pairName(c.Launches[g.launches[0]].SMs, c.Launches[g.launches[1]].SMs)
		for _, i := range g.launches {
			if err := pairPart(f.Parts[i], grp.Name, name); err != nil {
				return f, err
			}
		}
		f.Groups = append(f.Groups, grp)
	}
	if c.Staging != nil {
		steps, err := stagingSteps(dev, c, f.Parts, allowUnverified, rests)
		if err != nil {
			return f, err
		}
		f.Groups, f.Staged = append(f.Groups, steps...), true
	}
	if mixed {
		f.Coverage = 0
	}
	precisions := 0
	for _, p := range f.Parts {
		f.DRAMBytes += p.DRAMBytes
		f.L2Bytes += p.L2Bytes
		f.LocalBytes += p.LocalBytes
		f.Tensor += p.Tensor
		f.Scalar += p.Scalar
		if p.Tensor > 0 && (precisions == 0 || p.Precision != f.Precision) {
			f.Precision = p.Precision
			precisions++
		}
	}
	if precisions > 1 {
		f.Precision = ""
	}
	return f, nil
}

// pairPart checks that p, a part of one launch in group g, is what the
// device's pair record (named by name) measured: a launch that moves
// DRAM bytes and none meant to hit in L2. Whether it is bound by them is
// for the model to say, which holds the compute rates.
func pairPart(p Part, g, name string) error {
	switch {
	case p.L2Bytes > 0:
		return fmt.Errorf("%w: %s moves %.0f bytes served by L2 in %s; %s records two DRAM-bound launches, and no record holds L2 traffic beside DRAM traffic", ErrUnknown, p.Kernel, p.L2Bytes, g, name)
	case p.DRAMBytes == 0:
		return fmt.Errorf("%w: %s moves no DRAM bytes in %s; %s records two DRAM-bound launches, and no record holds compute beside DRAM traffic", ErrUnknown, p.Kernel, g, name)
	}
	return nil
}

// stagingSteps returns the steps of c's staging as groups; see [Group].
// parts are c's parts, one per launch. A step that runs more than two
// pools at once, or two without the device's record for their split, is
// declined.
func stagingSteps(dev DeviceFacts, c Candidate, parts []Part, allowUnverified bool, rests func(string, Fact)) ([]Group, error) {
	s := c.Staging
	k, b := len(s.Segments), s.Microbatches
	sms := c.pools()
	var steps []Group
	for t := range b + k - 1 {
		g := Group{Name: fmt.Sprintf("staging step %d of %d", t+1, b+k-1), Scale: 1 / float64(b)}
		// Segment i runs microbatch t-i. On a pool the earlier
		// microbatch runs first.
		var pools []int
		for i := min(t, k-1); i >= max(0, t-b+1); i-- {
			seg := s.Segments[i]
			j := slices.Index(pools, seg.Pool)
			if j < 0 {
				pools, g.Lanes = append(pools, seg.Pool), append(g.Lanes, nil)
				j = len(pools) - 1
			}
			g.Lanes[j] = append(g.Lanes[j], seg.Launches...)
		}
		switch len(pools) {
		case 1:
		case 2:
			x, y := sms[pools[0]], sms[pools[1]]
			name := pairName(x, y)
			for _, lane := range g.Lanes {
				for _, i := range lane {
					if err := pairPart(parts[i], g.Name, name); err != nil {
						return nil, err
					}
				}
			}
			fact := dev.DRAMPairs[[2]int{min(x, y), max(x, y)}]
			if !usable(fact.Basis, allowUnverified) || fact.Value <= 0 {
				return nil, fmt.Errorf("%w: pools of %d and %d SMs run at once in %s, and %s of %s is %s", ErrUnknown, x, y, g.Name, name, dev.Product, orNone(fact.Basis))
			}
			rests(name, fact)
			g.DRAM = fact.Value
		default:
			return nil, fmt.Errorf("%w: %d pools run at once in %s, and a device records DRAM bandwidth only for pairs", ErrUnknown, len(pools), g.Name)
		}
		steps = append(steps, g)
	}
	return steps, nil
}

// confined reports whether any of c's launches is confined to some SMs.
func confined(c Candidate) bool {
	return slices.ContainsFunc(c.Launches, func(l Launch) bool { return l.SMs > 0 })
}

// aloneName returns the [FactDRAMAlone] name for k SMs.
func aloneName(k int) string { return fmt.Sprintf("%s%d", FactDRAMAlone, k) }

// part splits w's bytes by the memory level that serves them, and reports
// whether the split read the device's L2 capacity.
func part(dev DeviceFacts, w Work, allowUnverified bool) (p Part, l2 bool, err error) {
	p = Part{Tensor: w.TensorFLOPs, Scalar: w.ScalarFLOPs, Precision: w.TensorPrecision}
	total := float64(w.ReadBytes + w.WriteBytes)
	first := min(total, float64(w.WorkingSetBytes))
	p.DRAMBytes = first
	if again := total - first; again > 0 {
		// Bytes touched again are served by L2 only while the working
		// set is still there, which takes the cache's capacity to say.
		if !usable(dev.L2Bytes.Basis, allowUnverified) {
			return p, false, fmt.Errorf("%w: L2 capacity of %s is %s", ErrUnknown, dev.Product, orNone(dev.L2Bytes.Basis))
		}
		hit := 0.0
		switch ws := float64(w.WorkingSetBytes); {
		case ws <= dev.L2Bytes.Value:
			hit = 1
		case w.Access == Random:
			hit = dev.L2Bytes.Value / ws
		case w.Access != Sweep:
			return p, false, fmt.Errorf("%w: access pattern of a working set larger than L2", ErrUnknown)
		}
		l2 = true
		p.L2Bytes = again * hit
		p.DRAMBytes += again * (1 - hit)
	}
	return p, l2, nil
}

// Where a candidate's kernel text stands against the instruction-cache
// knee of a device.
const (
	CodeClear   = "clear"   // at or under the most text measured to run with no penalty
	CodeOver    = "over"    // at or over the least text measured to pay a penalty
	CodeUnknown = "unknown" // no code bytes, between the two bounds, or an upper bound above the clean one
)

// codeState judges c's kernel text against dev's knee. The text one
// sharing group executes decides it when the record states that. Without
// it the text of every distinct kernel c launches is an upper bound: it
// can clear a candidate, and cannot convict one.
func codeState(dev DeviceFacts, c Candidate, allowUnverified bool) (state string, bytes int, exact bool) {
	if !usable(dev.CodeClean.Basis, allowUnverified) || !usable(dev.CodePenalized.Basis, allowUnverified) {
		return "", 0, false
	}
	if c.Structure != nil && c.Structure.GroupCodeBytes != nil {
		bytes, exact = *c.Structure.GroupCodeBytes, true
	} else {
		seen := make(map[string]bool)
		for _, l := range c.Launches {
			if l.CodeBytes == nil {
				return CodeUnknown, 0, false
			}
			if !seen[l.Kernel] {
				seen[l.Kernel] = true
				bytes += *l.CodeBytes
			}
		}
	}
	switch {
	case float64(bytes) <= dev.CodeClean.Value:
		return CodeClear, bytes, exact
	case exact && float64(bytes) >= dev.CodePenalized.Value:
		return CodeOver, bytes, exact
	}
	return CodeUnknown, bytes, exact
}

func orNone(b Basis) string {
	if b == "" {
		return "not recorded"
	}
	return string(b)
}
