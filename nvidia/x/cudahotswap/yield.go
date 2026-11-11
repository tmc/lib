package cudahotswap

import (
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudaptx"
)

// A YieldClause states how a kernel gives way to a flag: a word in device
// memory, bound to parameter Param, that another agent sets to ask the
// kernel to stop. A co-running scheduler needs it to know how soon a
// background kernel stops once asked.
//
// StopPoints counts the instructions that read the flag, and MaxRun bounds
// the PTX instructions one thread runs between two of them, or between
// the entry and the first, or the last and the end. Derived reports that
// both were read from the kernel's instructions by [DeriveYield]. A
// declared clause, in Source.Contract, is a requirement instead: the
// derived MaxRun may be no larger and the derived StopPoints no fewer.
type YieldClause struct {
	Param      int
	StopPoints int
	MaxRun     int64
	Derived    bool
}

// DeriveYield reads from ptx where entry reads the flag bound to parameter
// flag, and the longest run between those reads.
//
// A flag read is a global or generic load, or an atomic, whose address
// [cudaptx.AddressOrigins] traces to the flag parameter, and that sees
// other agents' stores: ld.volatile, ld.acquire or ld.relaxed, as the
// stepwait scanner counts a poll. A weak ld may be hoisted out of a loop
// and is not a stop point.
//
// The bound is [cudaptx.StopRuns]: every loop must read the flag on each
// cycle or be a counted loop with a proven trip count. A kernel in which
// some path can run unbounded between flag reads is an error wrapping
// [cudaptx.ErrUnboundedRun]; so is one whose wait is bounded only by a
// clock, which bounds its time but not its instructions.
func DeriveYield(ptx, entry string, flag int) (YieldClause, error) {
	m, err := cudaptx.ParseString(ptx)
	if err != nil {
		return YieldClause{}, fmt.Errorf("derive yield: %w", err)
	}
	k := m.Kernel(entry)
	if k == nil || !k.Entry {
		return YieldClause{}, fmt.Errorf("derive yield: entry %q not found", entry)
	}
	if flag < 0 || flag >= len(k.Params) {
		return YieldClause{}, fmt.Errorf("derive yield: %s: flag parameter %d outside %d parameters", entry, flag, len(k.Params))
	}
	accesses, err := cudaptx.AddressOrigins(k)
	if err != nil {
		return YieldClause{}, fmt.Errorf("derive yield: %w", err)
	}
	reads := map[int]bool{}
	for _, a := range accesses {
		if a.Param == flag && a.Read && polls(k.Instructions[a.Inst]) {
			reads[a.Inst] = true
		}
	}
	rb, err := cudaptx.StopRuns(k, func(i int) bool { return reads[i] })
	if err != nil {
		return YieldClause{}, fmt.Errorf("derive yield: %w", err)
	}
	return YieldClause{Param: flag, StopPoints: len(rb.Stops), MaxRun: rb.MaxRun, Derived: true}, nil
}

// polls reports whether inst is a load that sees other agents' stores.
func polls(inst cudaptx.Instruction) bool {
	if inst.Mnemonic == "atom" {
		return true
	}
	if inst.Mnemonic != "ld" {
		return false
	}
	for _, q := range strings.Split(inst.Opcode, ".")[1:] {
		switch q {
		case "volatile", "acquire", "relaxed":
			return true
		}
	}
	return false
}

// requireYield returns c with its Yield clause derived from ptx, if want
// declares one. A kernel that does not meet want is refused with a
// [*cudaadmit.Refusal] of Kind "yield": a run between flag reads that is
// unbounded or longer than want.MaxRun, or fewer stop points than
// want.StopPoints.
func (c Contract) requireYield(ptx string, want *YieldClause) (Contract, error) {
	if want == nil {
		return c, nil
	}
	refuse := func(format string, args ...any) error {
		return &cudaadmit.Refusal{Kernel: c.Kernel, Kind: "yield", Param: want.Param, Reason: fmt.Sprintf(format, args...)}
	}
	got, err := DeriveYield(ptx, c.Kernel, want.Param)
	if errors.Is(err, cudaptx.ErrUnboundedRun) {
		return Contract{}, refuse("flag parameter %d: %v", want.Param, err)
	}
	if err != nil {
		return Contract{}, err
	}
	if want.MaxRun > 0 && got.MaxRun > want.MaxRun {
		return Contract{}, refuse("runs %d instructions between reads of flag parameter %d, declared at most %d", got.MaxRun, want.Param, want.MaxRun)
	}
	if got.StopPoints < want.StopPoints {
		return Contract{}, refuse("reads flag parameter %d at %d stop points, declared at least %d", want.Param, got.StopPoints, want.StopPoints)
	}
	c.Yield = &got
	return c, nil
}
