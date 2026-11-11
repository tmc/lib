package cudahotswap

import (
	"fmt"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudaptx"
)

// A Contract lists the effects a kernel assumes of its launch arguments.
// CheckABI compares parameter types; a contract states what the instructions
// require of the values bound to them, which the types cannot show: a u64
// parameter read with ld.global.v4.f32 needs a 16-byte aligned address, and
// an aligned allocation does not imply an aligned sub-slice of it.
//
// Alignment and Access clauses are derived from the PTX instructions.
// Overlap clauses and Identity are only ever declared, through
// Source.Contract: nothing in the instructions says an in-place update is
// intended or which model configuration a kernel was generated for.
type Contract struct {
	Kernel    string
	Alignment []AlignmentClause
	Access    []AccessClause
	Overlap   []OverlapClause
	Identity  ConfigIdentity

	// Yield, if not nil, is how the kernel stops for a flag. Declared in
	// Source.Contract it is a requirement; the candidate's contract holds
	// the clause [DeriveYield] derived to meet it.
	Yield *YieldClause
}

// An AlignmentClause requires the device address bound to parameter Param to
// be a multiple of Bytes. Derived reports that the clause was read from the
// kernel's instructions rather than declared by the generator.
type AlignmentClause struct {
	Param   int
	Bytes   int
	Derived bool
}

// An AccessClause states that the kernel reads or writes global memory
// through an address derived from parameter Param. Extent is the number of
// bytes it may touch, or 0 if unknown.
type AccessClause struct {
	Param       int
	Read, Write bool
	Extent      int64
	Derived     bool
}

// An OverlapClause permits the arguments bound to parameters A and B to
// overlap, as an in-place update needs.
type OverlapClause struct {
	A, B int
}

// ConfigIdentity names the model configuration, data type and batch bucket
// a kernel was generated for. The zero value names none.
type ConfigIdentity struct {
	Model, DType, Bucket string
}

// DeriveContract reads from ptx the alignment each pointer parameter of
// entry needs and whether the kernel reads or writes through it, from the
// accesses [cudaptx.AddressOrigins] traces to each parameter. It requires
// the widest access reached, reduced by the offsets the address may carry:
// a constant offset c reduces a w-byte requirement to gcd(w, c), which
// every valid base satisfies. Register offsets are assumed to preserve the
// access width; addresses loaded from memory are not followed and yield no
// clause.
func DeriveContract(ptx, entry string) (Contract, error) {
	m, err := cudaptx.ParseString(ptx)
	if err != nil {
		return Contract{}, fmt.Errorf("derive contract: %w", err)
	}
	k := m.Kernel(entry)
	if k == nil || !k.Entry {
		return Contract{}, fmt.Errorf("derive contract: entry %q not found", entry)
	}
	accesses, err := cudaptx.AddressOrigins(k)
	if err != nil {
		return Contract{}, fmt.Errorf("derive contract: %w", err)
	}
	need := make(map[int]int)
	read := make(map[int]bool)
	write := make(map[int]bool)
	for _, a := range accesses {
		if a.Param < 0 {
			continue
		}
		read[a.Param] = read[a.Param] || a.Read
		write[a.Param] = write[a.Param] || a.Write
		if b := a.Align(); b > need[a.Param] {
			need[a.Param] = b
		}
	}
	c := Contract{Kernel: entry}
	for i := range k.Params {
		if b := need[i]; b > 1 {
			c.Alignment = append(c.Alignment, AlignmentClause{Param: i, Bytes: b, Derived: true})
		}
		if read[i] || write[i] {
			c.Access = append(c.Access, AccessClause{Param: i, Read: read[i], Write: write[i], Derived: true})
		}
	}
	return c, nil
}

// declare returns c with the clauses of d added as declared clauses and d's
// Identity. d may not claim Derived clauses: a declaration is not evidence.
func (c Contract) declare(d Contract) (Contract, error) {
	if d.Kernel != "" && d.Kernel != c.Kernel {
		return Contract{}, fmt.Errorf("declare contract: clauses for %q, kernel %q", d.Kernel, c.Kernel)
	}
	c.Alignment = append([]AlignmentClause(nil), c.Alignment...)
	for _, cl := range d.Alignment {
		cl.Derived = false
		c.Alignment = append(c.Alignment, cl)
	}
	c.Access = append([]AccessClause(nil), c.Access...)
	for _, cl := range d.Access {
		cl.Derived = false
		c.Access = append(c.Access, cl)
	}
	c.Overlap = append(append([]OverlapClause(nil), c.Overlap...), d.Overlap...)
	c.Identity = d.Identity
	return c, nil
}

// Clauses returns c's clauses as admission clauses for [cudaadmit.Admit]:
// a binding captured for want must match c's Identity, then each alignment
// clause, then one alias clause over c's access and overlap clauses. A
// refusal's Kind is "identity", "alignment" or "alias".
func (c Contract) Clauses(want ConfigIdentity) []cudaadmit.Clause {
	cs := []cudaadmit.Clause{identityClause{have: c.Identity, want: want}}
	for _, cl := range c.Alignment {
		cs = append(cs, cl)
	}
	return append(cs, aliasClause{access: c.Access, overlap: c.Overlap})
}

// CheckContract refuses args that violate c's alignment and alias clauses.
// An alignment clause on a parameter bound to a value that is not a device
// address is an error but not a refusal: the check cannot establish it. An
// empty device slice packs as a null pointer and passes.
//
// Every written parameter's argument must not overlap the argument of any
// other accessed parameter unless an OverlapClause permits the pair.
// Arguments are placed with [cudalaunch.ArgRange]: an argument's extent is
// its SizeBytes and its allocation its Allocation, when it has them, and a
// raw address inside the allocation of another argument is placed in that
// allocation, running to its end. Arguments in different allocations never
// overlap. For a raw address in no known allocation the extent is unknown,
// and only an identical base address is caught.
//
// A violation is a [*cudaadmit.Refusal].
func CheckContract(c Contract, args []any) error {
	var r cudaadmit.Registry
	return r.Admit(cudaadmit.Subject{Point: cudaadmit.Bind, Kernel: c.Kernel, Args: args}, c.Clauses(ConfigIdentity{})...)
}

// Kind returns "alignment".
func (AlignmentClause) Kind() string { return "alignment" }

// Check refuses s if the argument bound to cl.Param is not a device
// address that is a multiple of cl.Bytes.
func (cl AlignmentClause) Check(s cudaadmit.Subject) error {
	if cl.Param < 0 || cl.Param >= len(s.Args) || cl.Bytes <= 0 {
		return fmt.Errorf("cudahotswap: %s: alignment clause for parameter %d outside %d arguments", s.Kernel, cl.Param, len(s.Args))
	}
	p, _, ok := deviceRange(s.Args[cl.Param])
	if !ok {
		return fmt.Errorf("cudahotswap: %s: parameter %d bound to %T, not a device address", s.Kernel, cl.Param, s.Args[cl.Param])
	}
	if uint64(p)%uint64(cl.Bytes) != 0 {
		src := "declared"
		if cl.Derived {
			src = "derived"
		}
		return &cudaadmit.Refusal{Kernel: s.Kernel, Kind: "alignment", Param: cl.Param,
			Reason: fmt.Sprintf("parameter %d address 0x%x is not %d-byte aligned (%s alignment clause)", cl.Param, uint64(p), cl.Bytes, src)}
	}
	return nil
}

// An aliasClause refuses a written argument that overlaps another accessed
// argument, unless an overlap clause permits the pair.
type aliasClause struct {
	access  []AccessClause
	overlap []OverlapClause
}

func (aliasClause) Kind() string { return "alias" }

func (c aliasClause) Check(s cudaadmit.Subject) error {
	args := s.Args
	for _, o := range c.overlap {
		if o.A < 0 || o.A >= len(args) || o.B < 0 || o.B >= len(args) {
			return fmt.Errorf("cudahotswap: %s: overlap clause %d,%d outside %d arguments", s.Kernel, o.A, o.B, len(args))
		}
	}
	var allocs cudalaunch.Allocations
	for _, arg := range args {
		if a, ok := arg.(interface {
			Allocation() (driver.DevicePtr, uint64)
		}); ok {
			if base, bytes := a.Allocation(); base != 0 {
				allocs.Add(base, bytes)
			}
		}
	}
	for _, w := range c.access {
		if !w.Write {
			continue
		}
		for _, a := range c.access {
			if a.Param == w.Param || c.overlapAllowed(w.Param, a.Param) {
				continue
			}
			if w.Param < 0 || w.Param >= len(args) || a.Param < 0 || a.Param >= len(args) {
				return fmt.Errorf("cudahotswap: %s: access clause outside %d arguments", s.Kernel, len(args))
			}
			wr, wok := contractRange(&allocs, args[w.Param])
			ar, aok := contractRange(&allocs, args[a.Param])
			if !wok || !aok || !mayAlias(wr, ar) {
				continue
			}
			return &cudaadmit.Refusal{Kernel: s.Kernel, Kind: "alias", Param: w.Param,
				Reason: fmt.Sprintf("written parameter %d [0x%x,+%d) overlaps parameter %d [0x%x,+%d) with no overlap clause", w.Param, uint64(wr.Ptr), wr.Bytes, a.Param, uint64(ar.Ptr), ar.Bytes)}
		}
	}
	return nil
}

// contractRange returns the device memory arg refers to, placed in allocs,
// taking a uint64 or uintptr argument as a raw address.
func contractRange(allocs *cudalaunch.Allocations, arg any) (cudalaunch.Range, bool) {
	switch a := arg.(type) {
	case uint64:
		arg = driver.DevicePtr(a)
	case uintptr:
		arg = driver.DevicePtr(a)
	}
	return allocs.ArgRange(arg)
}

// mayAlias reports whether a and b may share a byte: by Range.Overlaps
// when both extents are known, and otherwise only when they start at the
// same address. An argument placed in a known allocation has a known
// extent.
func mayAlias(a, b cudalaunch.Range) bool {
	if a.Bytes != 0 && b.Bytes != 0 {
		return a.Overlaps(b)
	}
	return a.Ptr == b.Ptr
}

func (c aliasClause) overlapAllowed(a, b int) bool {
	for _, o := range c.overlap {
		if o.A == a && o.B == b || o.A == b && o.B == a {
			return true
		}
	}
	return false
}

// CheckIdentity refuses c if want names a configuration and c's Identity is
// not exactly it. A binding that names no configuration accepts any kernel.
// A violation is a [*cudaadmit.Refusal].
func CheckIdentity(c Contract, want ConfigIdentity) error {
	return identityClause{have: c.Identity, want: want}.Check(cudaadmit.Subject{Kernel: c.Kernel})
}

// An identityClause refuses a kernel generated for a configuration other
// than the one its binding was captured for.
type identityClause struct {
	have, want ConfigIdentity
}

func (identityClause) Kind() string { return "identity" }

func (c identityClause) Check(s cudaadmit.Subject) error {
	if c.want == (ConfigIdentity{}) || c.have == c.want {
		return nil
	}
	return &cudaadmit.Refusal{Kernel: s.Kernel, Kind: "identity", Param: -1,
		Reason: fmt.Sprintf("generated for %+v, binding captured for %+v", c.have, c.want)}
}

// deviceRange returns the device address an argument packs as and its size
// in bytes, 0 if unknown. ok is false for a value that is not an address.
func deviceRange(arg any) (p driver.DevicePtr, n uintptr, ok bool) {
	switch a := arg.(type) {
	case cudalaunch.DevicePtrProvider:
		if s, ok := a.(cudalaunch.DeviceSlice); ok && s.Len() == 0 {
			return 0, 0, true
		}
		if s, ok := a.(interface{ SizeBytes() uintptr }); ok {
			n = s.SizeBytes()
		}
		return a.Ptr(), n, true
	case driver.DevicePtr:
		return a, 0, true
	case uint64:
		return driver.DevicePtr(a), 0, true
	case uintptr:
		return driver.DevicePtr(a), 0, true
	}
	return 0, 0, false
}
