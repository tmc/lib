package cudahotswap

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudasass"
)

// SASSContract returns the contract that c, read from a kernel's SASS by
// [cudasass.CubinImage.Contract], gives its launch arguments: an alignment
// clause for each parameter whose accesses need more than one byte (only
// what the narrowest access needs, when the kernel checks the alignment
// at run time; see [cudasass.ParamAccess.Required]) and an
// access clause for each parameter read or written, all derived. Unlike
// [DeriveContract] it reads the instructions that run, not the PTX they
// were compiled from.
//
// It fails if c's alignment or access clause is not derived: a contract
// that misses one access would admit an alias it cannot see.
func SASSContract(c *cudasass.Contract) (Contract, error) {
	for _, cl := range []cudasass.Clause{cudasass.ClauseAlignment, cudasass.ClauseAccess} {
		if ok, why := c.Derived(cl); !ok {
			return Contract{}, fmt.Errorf("sass contract %s: %s clause not derived: %s", c.Kernel, cl, why)
		}
	}
	out := Contract{Kernel: c.Kernel}
	for _, p := range c.Effects.Params {
		param, ok := c.Layout.Param(p.Offset)
		if !ok {
			return Contract{}, fmt.Errorf("sass contract %s: access through parameter block offset %d, which no parameter holds", c.Kernel, p.Offset)
		}
		if need := p.Required(); need > 1 {
			out.Alignment = append(out.Alignment, AlignmentClause{Param: param.Ordinal, Bytes: need, Derived: true})
		}
		if p.Read || p.Write {
			extent := p.Extent
			if extent < 0 {
				extent = 0
			}
			out.Access = append(out.Access, AccessClause{Param: param.Ordinal, Read: p.Read, Write: p.Write, Extent: extent, Derived: true})
		}
	}
	return out, nil
}

// CheckTarget refuses to run c's kernel on a device of compute capability
// major.minor unless the cubin's code runs there; see
// [cudasass.Target.RunsOn].
func CheckTarget(c *cudasass.Contract, major, minor int) error {
	if ok, why := c.Derived(cudasass.ClauseTarget); !ok {
		return fmt.Errorf("cudahotswap: %s: target clause not derived: %s", c.Kernel, why)
	}
	if !c.Target.RunsOn(major, minor) {
		return &cudaadmit.Refusal{Kernel: c.Kernel, Kind: "target", Param: -1,
			Reason: fmt.Sprintf("cubin built for %s does not run on compute capability %d.%d", c.Target, major, minor)}
	}
	return nil
}

// CheckWaits refuses to load c's kernel if one of its device-side waits
// may never end: a wait loop with neither a %globaltimer deadline nor a
// spin count, or one the analysis could not classify. Such a wait keeps
// the GPU when the peer it waits on dies. See [cudasass.CFG.Waits].
func CheckWaits(c *cudasass.Contract) error {
	if ok, why := c.Derived(cudasass.ClauseWaits); !ok {
		return &cudaadmit.Refusal{Kernel: c.Kernel, Kind: "waits", Param: -1, Reason: why}
	}
	return nil
}
