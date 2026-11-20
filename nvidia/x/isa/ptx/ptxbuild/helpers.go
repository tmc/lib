package ptxbuild

import "github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"

// A Ptr is a 64-bit register holding a global-space address.
type Ptr struct {
	Reg *ptxast.Reg
}

// Addr returns the memory operand [p+offset].
func (p *Ptr) Addr(offset int64) *ptxast.Addr { return Addr(p.Reg, offset) }

// GlobalPtr loads the .u64 pointer parameter param and converts it to a
// global-space address, as nvcc does with cvta.to.global.
func (f *Func) GlobalPtr(param *ptxast.Sym) *Ptr {
	r := f.Reg(U64)
	f.Inst("ld.param.u64", r, Addr(param, 0))
	g := f.Reg(U64)
	f.Inst("cvta.to.global.u64", g, r)
	return &Ptr{g}
}

// Index returns p plus the byte offset in the 64-bit register off.
func (f *Func) Index(p *Ptr, off *ptxast.Reg) *Ptr {
	r := f.Reg(U64)
	f.Inst("add.s64", r, p.Reg, off)
	return &Ptr{r}
}

// GlobalThreadIndex returns a .u32 register holding
// %ctaid.x * %ntid.x + %tid.x.
func (f *Func) GlobalThreadIndex() *ptxast.Reg {
	ctaid, ntid, tid, i := f.Reg(U32), f.Reg(U32), f.Reg(U32), f.Reg(U32)
	f.Inst("mov.u32", ctaid, Special("%ctaid.x"))
	f.Inst("mov.u32", ntid, Special("%ntid.x"))
	f.Inst("mov.u32", tid, Special("%tid.x"))
	f.Inst("mad.lo.s32", i, ctaid, ntid, tid)
	return i
}
