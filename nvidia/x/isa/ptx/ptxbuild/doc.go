// Package ptxbuild builds PTX modules in Go.
//
// A Module holds kernels (Entry) and device functions (Func). A Func
// allocates typed registers (Reg), declares parameters (Param), appends
// instructions (Inst), guards them by a predicate (If, IfNot), places
// labels (Label, Mark) and calls device functions (Call). Module.Module
// returns the ptxast syntax tree, ready to print and hand to ptxas:
//
//	m := ptxbuild.NewModule("8.8", "sm_121a")
//	f := m.Entry("k")
//	r := f.Reg(ptxbuild.U32)
//	f.Inst("mov.u32", r, ptxbuild.Special("%tid.x"))
//	f.Inst("ret")
//	mod, err := m.Module()
//
// Module validates every instruction against package ptx's ISA tables:
// the mnemonic and each qualifier must be documented, the instruction must
// exist on the target and in the PTX version, and registers, labels,
// parameters and called functions must be declared. For arithmetic,
// logic, mov, setp, selp and cvt it also checks operand counts and
// register widths. Errors name the function, instruction and operand.
// It does not check qualifier combinations or the operands of other
// instructions; ptxas remains the judge of what is valid PTX.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package ptxbuild
