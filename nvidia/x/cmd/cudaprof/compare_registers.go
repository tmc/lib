package main

import (
	"cmp"
	"fmt"
	"io"
	"slices"
	"strconv"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// Register statuses of a CompareRegisters row.
const (
	registersExceeds = "EXCEEDS_SM"     // the target's block does not fit one SM
	registersDropped = "BLOCKS_DROPPED" // fewer blocks of the target fit one SM
	registersRose    = "BLOCKS_ROSE"    // more blocks of the target fit one SM
	registersChanged = "CHANGED"        // registers or threads changed, resident blocks did not or are unknown
)

// RegisterSide is what one capture's launches of an op occupy.
//
// RegisterFile is registers per thread times threads per block, the
// registers one block holds before the device rounds each warp's allocation
// up; it is nil when either factor is unknown or varies across launches.
// BlocksPerSM is the resident blocks cudaoccupancy computes, with every
// limit applied and not the register file alone, or nil with
// BlocksPerSMUnknown saying why.
type RegisterSide struct {
	RegistersPerThread    cudaprof.Resource `json:"registers_per_thread"`
	ThreadsPerBlock       cudaprof.Resource `json:"threads_per_block"`
	RegisterFile          *int64            `json:"registers_per_block"`
	BlocksPerSM           *int              `json:"blocks_per_sm"`
	BlocksPerSMLimit      string            `json:"blocks_per_sm_limit,omitempty"`
	BlocksPerSMUpperBound bool              `json:"blocks_per_sm_upper_bound,omitempty"`
	BlocksPerSMUnknown    string            `json:"blocks_per_sm_unknown,omitempty"`
	// Exceeds reports a block that holds more registers than one SM has:
	// such a launch is refused by the driver.
	Exceeds bool `json:"exceeds_sm,omitempty"`
}

// CompareRegisters is the register budget of one op in both captures.
type CompareRegisters struct {
	Op     string       `json:"op"`
	Base   RegisterSide `json:"base"`
	Target RegisterSide `json:"target"`
	// Status is EXCEEDS_SM, BLOCKS_DROPPED, BLOCKS_ROSE or CHANGED.
	Status string `json:"status"`
}

// StaticSharedChange is a difference between two known, uniform static
// shared-memory allocations for one op.
type StaticSharedChange struct {
	Op          string `json:"op"`
	BaseBytes   uint64 `json:"base_bytes"`
	TargetBytes uint64 `json:"target_bytes"`
}

// RegisterComparison is the resource section of a comparison.
type RegisterComparison struct {
	// Arch is the architecture resident blocks are computed for, and
	// RegistersPerSM its register file, or zero when no probed device
	// table names one.
	Arch           string `json:"arch,omitempty"`
	ArchBasis      string `json:"arch_basis,omitempty"`
	RegistersPerSM int    `json:"registers_per_sm,omitempty"`
	// Ops holds the ops both captures ran whose registers per thread,
	// threads per block or resident blocks differ, and any op whose block
	// exceeds an SM. Unchanged counts the other ops both captures ran.
	// Unrecorded counts those whose registers per thread a capture does
	// not record, which are neither changed nor unchanged.
	Ops        []CompareRegisters `json:"ops"`
	Unchanged  int                `json:"unchanged"`
	Unrecorded int                `json:"unrecorded"`
	// StaticSharedChanges includes changes that leave resident blocks
	// unchanged or whose resident blocks cannot be computed.
	StaticSharedChanges []StaticSharedChange `json:"static_shared_changes,omitempty"`
	// ImageStaticSharedChanges compares raw .nv.shared bytes, including
	// any system reservation, when each op has a resolved module image.
	ImageStaticSharedChanges []StaticSharedChange `json:"image_static_shared_changes,omitempty"`
}

// measureResources records what each op of the side occupies, by the op key
// measure joins by.
func (s *CompareSide) measureResources(cap *cudaprof.Capture, inside []timeline.Activity, rules opRules, opts compareOptions) error {
	arch, basis, err := resolveArch(cap, opts.arch)
	if err != nil {
		return err
	}
	s.arch, s.archBasis = arch, basis
	resolver := newResourceResolver(cap, arch, nil)
	s.resources = make(map[string]KernelResources)
	if rules.hasShapes() {
		byOp := make(map[string][]timeline.Activity)
		for _, a := range inside {
			if activityClass(a.Subtype) != classKernel {
				continue
			}
			op, _ := rules.kernelOpShape(opKey(a.Name, opts.templates), shapeOf(a))
			byOp[op] = append(byOp[op], a)
		}
		for op, launches := range byOp {
			if err := s.resolveResources(launches, func(string) string { return op }, resolver); err != nil {
				return err
			}
		}
		return nil
	}
	key := func(name string) string {
		op, _ := rules.kernelOp(opKey(name, opts.templates))
		return op
	}
	return s.resolveResources(inside, key, resolver)
}

func (s *CompareSide) resolveResources(inside []timeline.Activity, key func(string) string, resolver *resourceResolver) error {
	stats, err := cudaprof.Kernels(inside, key)
	if err != nil {
		return err
	}
	ids := identify(inside, key)
	for _, st := range stats {
		s.resources[st.Kernel] = resolver.resolve(st.Resources, ids[st.Kernel])
	}
	return nil
}

func registerSide(res KernelResources, perSM int) RegisterSide {
	side := RegisterSide{
		RegistersPerThread:    res.RegistersPerThread,
		ThreadsPerBlock:       res.ThreadsPerBlock,
		BlocksPerSM:           res.BlocksPerSM,
		BlocksPerSMLimit:      res.BlocksPerSMLimit,
		BlocksPerSMUpperBound: res.BlocksPerSMUpperBound,
		BlocksPerSMUnknown:    res.BlocksPerSMUnknown,
	}
	r, t := res.RegistersPerThread, res.ThreadsPerBlock
	if r.Known && !r.Varies && t.Known && !t.Varies {
		file := int64(r.Value) * int64(t.Value)
		side.RegisterFile = &file
		side.Exceeds = perSM > 0 && file > int64(perSM)
	}
	// The device rounds each warp's registers up, so a block under the
	// product can still not fit; cudaoccupancy applies the rounding.
	if b := res.BlocksPerSM; b != nil && *b == 0 && res.BlocksPerSMLimit == sass.LimitRegisters {
		side.Exceeds = true
	}
	return side
}

// joinRegisters compares what the ops both sides ran occupy.
func joinRegisters(b, t *CompareSide) *RegisterComparison {
	if b.resources == nil || t.resources == nil {
		return nil
	}
	c := &RegisterComparison{Ops: []CompareRegisters{}}
	bArch, tArch := b.arch, t.arch
	if n := devicetable.Normalize(bArch); n != "" {
		bArch = n
	}
	if n := devicetable.Normalize(tArch); n != "" {
		tArch = n
	}
	if bArch != "" && bArch == tArch {
		c.Arch, c.ArchBasis = bArch, b.archBasis
		if dev, err := sass.LookupProbedDevice(bArch); err == nil {
			c.RegistersPerSM = dev.MaxRegistersPerSM
		}
	}
	for op, br := range b.resources {
		tr, ok := t.resources[op]
		if !ok {
			continue
		}
		bs, ts := br.StaticSharedBytes, tr.StaticSharedBytes
		if bs.Known && ts.Known && !bs.Varies && !ts.Varies && bs.Value != ts.Value {
			c.StaticSharedChanges = append(c.StaticSharedChanges, StaticSharedChange{
				Op: op, BaseBytes: uint64(bs.Value), TargetBytes: uint64(ts.Value),
			})
		}
		bImage, tImage := br.imageStaticShared, tr.imageStaticShared
		if bImage != nil && tImage != nil && *bImage != *tImage {
			c.ImageStaticSharedChanges = append(c.ImageStaticSharedChanges, StaticSharedChange{
				Op: op, BaseBytes: uint64(*bImage), TargetBytes: uint64(*tImage),
			})
		}
		row := CompareRegisters{Op: op, Base: registerSide(br, c.RegistersPerSM), Target: registerSide(tr, c.RegistersPerSM)}
		bb, tb := row.Base.BlocksPerSM, row.Target.BlocksPerSM
		switch {
		case row.Target.Exceeds || row.Base.Exceeds:
			row.Status = registersExceeds
		case bb != nil && tb != nil && *tb < *bb:
			row.Status = registersDropped
		case bb != nil && tb != nil && *tb > *bb:
			row.Status = registersRose
		case row.Base.RegistersPerThread != row.Target.RegistersPerThread || row.Base.ThreadsPerBlock != row.Target.ThreadsPerBlock:
			row.Status = registersChanged
		case !row.Base.RegistersPerThread.Known || !row.Target.RegistersPerThread.Known:
			c.Unrecorded++
			continue
		default:
			c.Unchanged++
			continue
		}
		c.Ops = append(c.Ops, row)
	}
	rank := map[string]int{registersExceeds: 0, registersDropped: 1, registersRose: 2, registersChanged: 3}
	slices.SortFunc(c.Ops, func(x, y CompareRegisters) int {
		if rank[x.Status] != rank[y.Status] {
			return rank[x.Status] - rank[y.Status]
		}
		switch {
		case x.Op < y.Op:
			return -1
		case x.Op > y.Op:
			return 1
		}
		return 0
	})
	orderChanges := func(a, b StaticSharedChange) int { return cmp.Compare(a.Op, b.Op) }
	slices.SortFunc(c.StaticSharedChanges, orderChanges)
	slices.SortFunc(c.ImageStaticSharedChanges, orderChanges)
	return c
}

func (c *RegisterComparison) write(w io.Writer) error {
	if c == nil {
		return nil
	}
	var limit string
	switch {
	case c.RegistersPerSM > 0:
		limit = fmt.Sprintf("%s (from %s) has %d registers per SM", c.Arch, c.ArchBasis, c.RegistersPerSM)
	case c.Arch == "":
		limit = "the captures do not record one device architecture (name it with -arch), so blk/SM is unknown and no op is checked against an SM"
	default:
		limit = fmt.Sprintf("no probed device table holds %s, so blk/SM is unknown and no op is checked against an SM", c.Arch)
	}
	fmt.Fprintf(w, "\nregisters, base -> target: %d ops changed, %d unchanged, %d with registers not recorded. %s.\n", len(c.Ops), c.Unchanged, c.Unrecorded, limit)
	writeChanges := func(title string, changes []StaticSharedChange) {
		if len(changes) == 0 {
			return
		}
		fmt.Fprintln(w, title)
		for _, change := range changes {
			fmt.Fprintf(w, "  %s: %d -> %d\n", change.Op, change.BaseBytes, change.TargetBytes)
		}
	}
	writeChanges("static shared memory bytes, base -> target:", c.StaticSharedChanges)
	writeChanges("module image shared memory bytes, base -> target:", c.ImageStaticSharedChanges)
	if len(c.Ops) == 0 {
		return nil
	}
	fmt.Fprintln(w, "regs: registers per thread; threads: per block; regs/block: their product; blk/SM: resident blocks per SM, every limit applied.")
	fmt.Fprintln(w, "EXCEEDS_SM: one block holds more registers than an SM has, so the launch is refused. BLOCKS_DROPPED: fewer blocks fit one SM.")
	cell := func(r cudaprof.Resource) string { return r.String() }
	file := func(n *int64) string {
		if n == nil {
			return "unknown"
		}
		return strconv.FormatInt(*n, 10)
	}
	blocks := func(s RegisterSide) string {
		if s.BlocksPerSM == nil {
			return "unknown"
		}
		if s.BlocksPerSMUpperBound {
			return fmt.Sprintf("<=%d", *s.BlocksPerSM)
		}
		return strconv.Itoa(*s.BlocksPerSM)
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "regs\t\tthreads\t\tregs/block\t\tblk/SM\t\t\t")
	fmt.Fprintln(tw, "base\ttarget\tbase\ttarget\tbase\ttarget\tbase\ttarget\tstatus\t  op")
	for _, o := range c.Ops {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t  %s\n",
			cell(o.Base.RegistersPerThread), cell(o.Target.RegistersPerThread), cell(o.Base.ThreadsPerBlock), cell(o.Target.ThreadsPerBlock),
			file(o.Base.RegisterFile), file(o.Target.RegisterFile), blocks(o.Base), blocks(o.Target), o.Status, o.Op)
	}
	return tw.Flush()
}
