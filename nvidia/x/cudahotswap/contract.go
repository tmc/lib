package cudahotswap

import (
	"fmt"
	"strconv"
	"strings"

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
// entry needs and whether the kernel reads or writes through it. It follows
// a parameter's value through mov, cvta.to.global, add, sub and mad into the
// address operands of ld, st, atom, red and cp.async, and requires the
// widest access reached. A constant offset c reduces a w-byte requirement to
// gcd(w, c), which every valid base satisfies. Register offsets are assumed
// to preserve the access width; addresses loaded from memory are not
// followed and yield no clause.
func DeriveContract(ptx, entry string) (Contract, error) {
	m, err := cudaptx.ParseString(ptx)
	if err != nil {
		return Contract{}, fmt.Errorf("derive contract: %w", err)
	}
	k := m.Kernel(entry)
	if k == nil || !k.Entry {
		return Contract{}, fmt.Errorf("derive contract: entry %q not found", entry)
	}
	param := make(map[string]int, len(k.Params))
	for i, p := range k.Params {
		param[p.Name] = i
	}
	regs := make(map[string]paramOrigin)
	need := make(map[int]int)
	read := make(map[int]bool)
	write := make(map[int]bool)
	access := func(addr string, width int, w bool) {
		base, off, ok := parseAddress(addr)
		if !ok {
			return
		}
		o, ok := regs[base]
		if !ok {
			return
		}
		if w {
			write[o.param] = true
		} else {
			read[o.param] = true
		}
		if width > 1 {
			if b := alignmentOf(width, o.off+off); b > need[o.param] {
				need[o.param] = b
			}
		}
	}
	for _, inst := range k.Instructions {
		ops := cudaptx.SplitOperands(inst.Operands)
		tok := strings.Split(inst.Opcode, ".")
		var def string
		if len(ops) > 0 && strings.HasPrefix(ops[0], "%") && inst.Mnemonic != "st" && inst.Mnemonic != "cp" {
			def = ops[0]
		}
		switch {
		case inst.Mnemonic == "ld" && hasToken(tok, "param") && len(ops) == 2:
			if name := strings.Trim(ops[1], "[] "); name != "" {
				if i, ok := param[name]; ok {
					regs[def] = paramOrigin{param: i}
					continue
				}
			}
		case (inst.Mnemonic == "mov" || inst.Mnemonic == "cvta" && hasToken(tok, "global")) && len(ops) == 2:
			if o, ok := regs[ops[1]]; ok {
				regs[def] = o
				continue
			}
		case (inst.Mnemonic == "add" || inst.Mnemonic == "sub") && len(ops) == 3:
			if o, ok := traceSum(regs, ops[1], ops[2], inst.Mnemonic == "sub"); ok {
				regs[def] = o
				continue
			}
		case inst.Mnemonic == "mad" && len(ops) == 4:
			if o, ok := regs[ops[3]]; ok {
				if _, a := regs[ops[1]]; !a {
					if _, b := regs[ops[2]]; !b {
						regs[def] = o
						continue
					}
				}
			}
		case (inst.Mnemonic == "ld" || inst.Mnemonic == "st") && isGlobalOrGeneric(tok) && len(ops) == 2:
			if inst.Mnemonic == "st" {
				access(ops[0], accessWidth(tok), true)
			} else {
				access(ops[1], accessWidth(tok), false)
			}
		case inst.Mnemonic == "atom" && isGlobalOrGeneric(tok) && len(ops) >= 3:
			access(ops[1], accessWidth(tok), false)
			access(ops[1], accessWidth(tok), true)
		case inst.Mnemonic == "red" && isGlobalOrGeneric(tok) && len(ops) >= 2:
			access(ops[0], accessWidth(tok), true)
		case inst.Mnemonic == "cp" && len(tok) > 1 && tok[1] == "async" && len(ops) >= 3:
			if i := globalOperand(tok); i >= 0 && i < 2 {
				width := 16
				if !hasToken(tok, "bulk") {
					n, err := strconv.Atoi(ops[2])
					if err != nil {
						continue
					}
					width = n
				}
				access(ops[i], width, i == 0)
			}
		}
		if def != "" {
			delete(regs, def)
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

// paramOrigin records that a register holds parameter param plus off bytes.
type paramOrigin struct {
	param int
	off   int64
}

// traceSum traces a+b or a-b when exactly one term is a traced address.
// A constant term moves the offset; a register term is assumed aligned.
func traceSum(regs map[string]paramOrigin, a, b string, sub bool) (paramOrigin, bool) {
	oa, aok := regs[a]
	_, bok := regs[b]
	if !aok && !sub {
		oa, aok = regs[b]
		a, b = b, a
		bok = false
	}
	if !aok || bok {
		return oa, false
	}
	if n, err := strconv.ParseInt(b, 0, 64); err == nil {
		if sub {
			n = -n
		}
		oa.off += n
	}
	return oa, true
}

// parseAddress splits "[%rd4]", "[%rd4+16]" or "[%rd4+-8]".
func parseAddress(s string) (reg string, off int64, ok bool) {
	s = strings.TrimSpace(s)
	if !strings.HasPrefix(s, "[") || !strings.HasSuffix(s, "]") {
		return "", 0, false
	}
	s = strings.TrimSpace(s[1 : len(s)-1])
	if i := strings.IndexByte(s, '+'); i >= 0 {
		n, err := strconv.ParseInt(strings.TrimSpace(s[i+1:]), 0, 64)
		if err != nil {
			return "", 0, false
		}
		reg, off = strings.TrimSpace(s[:i]), n
	} else {
		reg = s
	}
	return reg, off, strings.HasPrefix(reg, "%")
}

// alignmentOf returns the largest power of two dividing both width and off.
func alignmentOf(width int, off int64) int {
	if off < 0 {
		off = -off
	}
	b := width & -width
	for off != 0 && off%int64(b) != 0 {
		b /= 2
	}
	return b
}

func hasToken(tok []string, s string) bool {
	for _, t := range tok {
		if t == s {
			return true
		}
	}
	return false
}

// isGlobalOrGeneric reports whether an ld or st opcode addresses global or
// generic memory; generic addresses may name global memory.
func isGlobalOrGeneric(tok []string) bool {
	for _, t := range tok[1:] {
		switch t {
		case "global":
			return true
		case "shared", "local", "const", "param", "tex":
			return false
		}
		if strings.HasPrefix(t, "shared::") || strings.HasPrefix(t, "param::") {
			return false
		}
	}
	return true
}

// accessWidth returns the bytes one thread moves for an ld or st opcode.
func accessWidth(tok []string) int {
	n, size := 1, 0
	for _, t := range tok[1:] {
		switch t {
		case "v2":
			n = 2
		case "v4":
			n = 4
		case "v8":
			n = 8
		default:
			if s := ptxScalarBytes(t); s > 0 {
				size = s
			}
		}
	}
	return n * size
}

func ptxScalarBytes(t string) int {
	switch t {
	case "b8", "u8", "s8":
		return 1
	case "b16", "u16", "s16", "f16", "bf16":
		return 2
	case "b32", "u32", "s32", "f32", "f16x2", "bf16x2", "tf32":
		return 4
	case "b64", "u64", "s64", "f64":
		return 8
	case "b128":
		return 16
	}
	return 0
}

// globalOperand returns the operand index of the global address in a
// cp.async opcode. State spaces appear in the opcode in operand order:
// cp.async.ca.shared.global copies [shared], [global].
func globalOperand(tok []string) int {
	i := 0
	for _, t := range tok[2:] {
		switch {
		case t == "global":
			return i
		case t == "shared" || strings.HasPrefix(t, "shared::"):
			i++
		}
	}
	return -1
}
