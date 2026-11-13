package cudaautotune

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

// ErrResource reports a candidate refused by [ResourceGate].
var ErrResource = errors.New("cudaautotune: resource gate refused candidate")

// A ResourceChange is one compiled resource of one kernel that differs
// between the incumbent and a candidate.
type ResourceChange struct {
	Kernel string `json:"kernel"`
	Field  string `json:"field"` // threads, registers, shared, stack, spill_stores, spill_loads, local, resident_blocks
	Old    int    `json:"old"`
	New    int    `json:"new"`
}

func (c ResourceChange) String() string {
	return fmt.Sprintf("%s %s %d->%d", c.Kernel, c.Field, c.Old, c.New)
}

// Compiled is what [ResourceGate] compares: a ptxas -v report and the
// block size each kernel is launched with, by the name ptxas reports.
type Compiled struct {
	Report  *ptxasinfo.Report
	Threads map[string]int
}

// ResourceGate compares the entry functions of two builds for arch and
// returns every resource that changed.
//
// It refuses the candidate, with an error wrapping [ErrResource], when a
// kernel spills more (stores or loads), uses more stack or local memory,
// or can no longer keep a block resident on an SM by the limits of
// [cudaoccupancy.CalculateOccupancy]: too many registers for the register
// file, or too much shared memory. Fewer resident blocks than the
// incumbent is reported, not refused; the timing decides it.
//
// Shared memory is ptxas's static figure, which omits the per-block
// reservation the driver adds (see [cudaoccupancy.KernelResource]), so
// resident blocks near the shared-memory limit may be overstated by one.
//
// It returns a plain error if the two reports hold different entry
// functions for arch or a kernel has no thread count.
func ResourceGate(arch string, inc, cand Compiled) ([]ResourceChange, error) {
	if inc.Report == nil || cand.Report == nil {
		return nil, errors.New("resource gate: missing ptxas report")
	}
	ik, ck := entries(inc.Report, arch), entries(cand.Report, arch)
	if len(ik) == 0 {
		return nil, fmt.Errorf("resource gate: no %s entry functions in the incumbent report", arch)
	}
	if !slices.Equal(names(ik), names(ck)) {
		return nil, fmt.Errorf("resource gate: entry functions changed: %v -> %v", names(ik), names(ck))
	}
	var changes []ResourceChange
	var refusals []string
	for i, o := range ik {
		n := ck[i]
		ot, nt := inc.Threads[o.Name], cand.Threads[n.Name]
		if ot <= 0 || nt <= 0 {
			return nil, fmt.Errorf("resource gate: no thread count for %s", o.Name)
		}
		ob, err := residentBlocks(arch, o, ot)
		if err != nil {
			return nil, fmt.Errorf("resource gate: incumbent %s: %w", o.Name, err)
		}
		nb, err := residentBlocks(arch, n, nt)
		if err != nil {
			return nil, fmt.Errorf("resource gate: candidate %s: %w", n.Name, err)
		}
		fields := []struct {
			name     string
			old, new int
			refuse   bool // an increase refuses
		}{
			{"threads", ot, nt, false},
			{"registers", o.Registers, n.Registers, false},
			{"shared", o.SharedMem, n.SharedMem, false},
			{"stack", o.StackFrame, n.StackFrame, true},
			{"spill_stores", o.SpillStores, n.SpillStores, true},
			{"spill_loads", o.SpillLoads, n.SpillLoads, true},
			{"local", o.LocalMem, n.LocalMem, true},
			{"resident_blocks", ob, nb, false},
		}
		for _, f := range fields {
			if f.old == f.new {
				continue
			}
			c := ResourceChange{Kernel: o.Name, Field: f.name, Old: f.old, New: f.new}
			changes = append(changes, c)
			if f.refuse && f.new > f.old {
				refusals = append(refusals, c.String())
			}
		}
		if nb == 0 {
			refusals = append(refusals, fmt.Sprintf("%s cannot keep a block of %d threads resident", n.Name, nt))
		}
	}
	if len(refusals) > 0 {
		return changes, fmt.Errorf("%w: %v", ErrResource, refusals)
	}
	return changes, nil
}

func entries(r *ptxasinfo.Report, arch string) []*ptxasinfo.Function {
	var out []*ptxasinfo.Function
	for _, f := range r.Functions() {
		if f.Entry && f.Arch == arch {
			out = append(out, f)
		}
	}
	slices.SortFunc(out, func(a, b *ptxasinfo.Function) int { return strings.Compare(a.Name, b.Name) })
	return out
}

func names(fs []*ptxasinfo.Function) []string {
	out := make([]string, len(fs))
	for i, f := range fs {
		out[i] = f.Name
	}
	return out
}

func residentBlocks(arch string, f *ptxasinfo.Function, threads int) (int, error) {
	occ, err := cudaoccupancy.CalculateOccupancy(arch, f.Registers, f.SharedMem, threads)
	if err != nil {
		return 0, err
	}
	return occ.ActiveBlocks, nil
}
