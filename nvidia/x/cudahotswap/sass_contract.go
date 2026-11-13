package cudahotswap

import (
	"fmt"
	"strconv"
	"strings"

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

// CheckTarget refuses to run c's kernel on a device of architecture
// device, such as "sm_121": the cubin's code runs only on its own major
// architecture at its own minor version or later.
func CheckTarget(c *cudasass.Contract, device string) error {
	have, ok1 := smVersion(c.Target)
	want, ok2 := smVersion(device)
	if !ok1 || !ok2 {
		return fmt.Errorf("cudahotswap: %s: cannot compare target %q with device %q", c.Kernel, c.Target, device)
	}
	if have/10 != want/10 || have > want {
		return &cudaadmit.Refusal{Kernel: c.Kernel, Kind: "target", Param: -1,
			Reason: fmt.Sprintf("cubin built for %s does not run on %s", c.Target, device)}
	}
	return nil
}

// smVersion returns 121 for "sm_121" or "sm_121a".
func smVersion(s string) (int, bool) {
	s, ok := strings.CutPrefix(s, "sm_")
	if !ok {
		return 0, false
	}
	s = strings.TrimRight(s, "af")
	n, err := strconv.Atoi(s)
	return n, err == nil && n > 0
}
