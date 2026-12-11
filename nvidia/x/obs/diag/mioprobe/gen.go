package mioprobe

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// Kernel is the name of every generated kernel's entry point.
const Kernel = "mio"

// Words is the number of 64-bit words each warp's lane 0 writes:
// %clock64 and %globaltimer before and after the timed loop and after the
// tail loop, the loops' accumulator and the last value they produced.
const Words = 8

// Indices of a warp's words in the output.
const (
	WordT0 = iota
	WordT1
	WordT2
	WordG0
	WordG1
	WordAcc
	WordLast
	WordG2
)

// Special-register selectors of sm_121a S2R, as nvdisasm 13.x names them.
// The cuda-autodiscovery lane 173 ledger records both as decoding and
// executing on the GB10.
const (
	SelClockLo       = 0x50 // SR_CLOCKLO
	SelGlobalTimerLo = 0x52 // SR_GLOBALTIMERLO
)

// Body kinds.
const (
	bodyRead      = "read"      // K special-register reads and their consumers
	bodyFADD      = "fadd"      // K independent FADDs
	bodyFADDChain = "faddchain" // K dependent FADDs
	bodyIADD      = "iadd"      // K IADDs with the read arms' consumers
	bodyAtom      = "atom"      // K shared-memory atomics on one word
)

// An Arm is one instruction under test.
type Arm struct {
	Name string

	// Instr is the SASS mnemonic the loop body must hold K of, such as
	// "CS2R.32". For arms that read no special register it is matched
	// against the mnemonic's first dot-separated part.
	Instr string

	// Reg is the special register the loop reads, as nvdisasm names it,
	// or "" for arms that read none.
	Reg string

	// Uniform reports whether the loop's values flow through uniform
	// registers, which steers ptxas to the UR forms.
	Uniform bool

	// Source is the PTX special register the generated loop reads.
	Source string

	// Patch, when non-zero, is the selector PatchSelector writes over each
	// loop read of Source, whose instruction must already be Instr.
	Patch uint8

	body string
}

// Patched reports whether a's kernel is ptxas output with its loop reads'
// selectors rewritten.
func (a Arm) Patched() bool { return a.Patch != 0 }

// Arms lists every arm, in a fixed order.
func Arms() []Arm {
	return []Arm{
		{Name: "cs2r.clock", Instr: "CS2R.32", Reg: "SR_CLOCKLO", Source: "clock", body: bodyRead},
		{Name: "cs2ur.clock", Instr: "CS2UR.32", Reg: "SR_CLOCKLO", Source: "clock", Uniform: true, body: bodyRead},
		{Name: "cs2r.gt", Instr: "CS2R.32", Reg: "SR_GLOBALTIMERLO", Source: "globaltimer_lo", body: bodyRead},
		{Name: "cs2ur.gt", Instr: "CS2UR.32", Reg: "SR_GLOBALTIMERLO", Source: "globaltimer_lo", Uniform: true, body: bodyRead},
		{Name: "s2r.smid", Instr: "S2R", Reg: "SR_VIRTUALSMID", Source: "smid", body: bodyRead},
		{Name: "s2ur.smid", Instr: "S2UR", Reg: "SR_VIRTUALSMID", Source: "smid", Uniform: true, body: bodyRead},
		{Name: "s2r.clock", Instr: "S2R", Reg: "SR_CLOCKLO", Source: "smid", Patch: SelClockLo, body: bodyRead},
		{Name: "s2ur.clock", Instr: "S2UR", Reg: "SR_CLOCKLO", Source: "smid", Uniform: true, Patch: SelClockLo, body: bodyRead},
		{Name: "s2r.gt", Instr: "S2R", Reg: "SR_GLOBALTIMERLO", Source: "smid", Patch: SelGlobalTimerLo, body: bodyRead},
		{Name: "s2ur.gt", Instr: "S2UR", Reg: "SR_GLOBALTIMERLO", Source: "smid", Uniform: true, Patch: SelGlobalTimerLo, body: bodyRead},
		{Name: "fadd", Instr: "FADD", body: bodyFADD},
		{Name: "faddchain", Instr: "FADD", body: bodyFADDChain},
		{Name: "iadd", Instr: "IMAD", body: bodyIADD},
		{Name: "atoms", Instr: "ATOMS", body: bodyAtom},
	}
}

// LookupArm returns the arm with the given name.
func LookupArm(name string) (Arm, bool) {
	for _, a := range Arms() {
		if a.Name == name {
			return a, true
		}
	}
	return Arm{}, false
}

// SourceReg returns the register ptxas emits for a's PTX source, before
// any patch: Reg for an unpatched arm, SR_VIRTUALSMID for a patched one.
func (a Arm) SourceReg() string {
	if a.Patched() {
		return "SR_VIRTUALSMID"
	}
	return a.Reg
}

// PTX returns the PTX source of a's kernel with k instructions under test
// per loop iteration using a portable baseline target (sm_80).
// Use [Arm.PTXFor] to target a specific SM architecture.
func (a Arm) PTX(k int) (string, error) {
	return a.PTXFor(cuda.SM{Major: 8, Minor: 0}, k)
}

// PTXFor returns the PTX source of a's kernel with k instructions under test
// per loop iteration for the given CUDA SM target.
//
// The kernel takes the output buffer, the timed loop's iteration count and
// the tail loop's. Every warp runs the timed loop and then the tail loop,
// whose body is the same, so that the other warps still compete while warp
// 0 finishes its timed loop. Both counts must be at least 1 and are the
// same for every warp, which lets ptxas keep the loops uniform.
func (a Arm) PTXFor(sm cuda.SM, k int) (string, error) {
	if k < 1 {
		return "", fmt.Errorf("k = %d, want at least 1", k)
	}
	target := sm.Target()
	ptxVer := cuda.MinPTXVersion(sm)
	if target == "" || ptxVer == "" {
		return "", fmt.Errorf("invalid SM target %+v", sm)
	}
	var b strings.Builder
	p := func(format string, args ...any) { fmt.Fprintf(&b, format+"\n", args...) }
	p(".version %s", ptxVer)
	p(".target %s", target)
	p(".address_size 64")
	if a.body == bodyAtom {
		p(".shared .align 4 .b32 cell[32];")
	}
	p(".visible .entry %s(.param .u64 out, .param .u32 n0, .param .u32 n1)", Kernel)
	p("{")
	p("  .reg .b32 tid, warp, lane, n, acc, last, b, sa, a<%d>;", k+1)
	p("  .reg .f32 f<%d>;", k+1)
	p("  .reg .b64 p, q, w, t0, t1, t2, g0, g1, g2, v;")
	p("  .reg .pred pr;")
	p("  mov.u32 tid, %%tid.x;")
	p("  shr.u32 warp, tid, 5;")
	p("  and.b32 lane, tid, 31;")
	if a.Uniform {
		p("  mov.u32 acc, 0;")
	} else {
		p("  mov.u32 acc, tid;")
	}
	p("  mov.u32 last, 0;")
	p("  mov.u32 b, tid;")
	for i := 1; i <= k; i++ {
		p("  cvt.rn.f32.u32 f%d, tid;", i)
	}
	if a.body == bodyAtom {
		// One word per lane, so that ptxas cannot aggregate a warp's
		// atomics into one; warps contend with each other.
		p("  mov.u32 sa, cell;")
		p("  mad.lo.u32 sa, lane, 4, sa;")
		p("  setp.lt.u32 pr, tid, 32;")
		p("  @pr st.shared.u32 [sa], 0;")
	}
	p("  bar.sync 0;")
	p("  mov.u64 g0, %%globaltimer;")
	p("  mov.u64 t0, %%clock64;")
	if err := a.loop(p, "TIMED", "n0", k); err != nil {
		return "", err
	}
	p("  mov.u64 t1, %%clock64;")
	p("  mov.u64 g1, %%globaltimer;")
	if err := a.loop(p, "TAIL", "n1", k); err != nil {
		return "", err
	}
	p("  mov.u64 t2, %%clock64;")
	p("  mov.u64 g2, %%globaltimer;")
	switch a.body {
	case bodyFADD:
		for i := 2; i <= k; i++ {
			p("  add.f32 f1, f1, f%d;", i)
		}
		p("  mov.b32 acc, f1;")
	case bodyFADDChain:
		p("  mov.b32 acc, f1;")
	}
	p("  setp.ne.u32 pr, lane, 0;")
	p("  @pr bra DONE;")
	p("  ld.param.u64 p, [out];")
	p("  mul.wide.u32 w, warp, %d;", Words*8)
	p("  add.u64 q, p, w;")
	p("  st.global.u64 [q+%d], t0;", WordT0*8)
	p("  st.global.u64 [q+%d], t1;", WordT1*8)
	p("  st.global.u64 [q+%d], t2;", WordT2*8)
	p("  st.global.u64 [q+%d], g0;", WordG0*8)
	p("  st.global.u64 [q+%d], g1;", WordG1*8)
	p("  cvt.u64.u32 v, acc;")
	p("  st.global.u64 [q+%d], v;", WordAcc*8)
	p("  cvt.u64.u32 v, last;")
	p("  st.global.u64 [q+%d], v;", WordLast*8)
	p("  st.global.u64 [q+%d], g2;", WordG2*8)
	p("DONE:")
	p("  ret;")
	p("}")
	return b.String(), nil
}

// loop emits one loop of count iterations of a's body.
func (a Arm) loop(p func(string, ...any), label, count string, k int) error {
	p("  ld.param.u32 n, [%s];", count)
	p("%s:", label)
	p("  .pragma \"nounroll\";")
	switch a.body {
	case bodyRead:
		for i := 1; i <= k; i++ {
			p("  mov.u32 a%d, %%%s;", i, a.Source)
		}
		for i := 1; i <= k; i++ {
			if a.Uniform {
				p("  add.u32 acc, acc, a%d;", i)
			} else {
				p("  mad.lo.u32 acc, a%d, a%d, acc;", i, i)
			}
		}
		p("  mov.u32 last, a%d;", k)
	case bodyIADD:
		for i := 1; i <= k; i++ {
			p("  add.u32 a%d, b, %d;", i, i)
		}
		for i := 1; i <= k; i++ {
			p("  mad.lo.u32 acc, a%d, a%d, acc;", i, i)
		}
		p("  add.u32 b, b, %d;", k+1)
	case bodyFADD:
		for i := 1; i <= k; i++ {
			p("  add.f32 f%d, f%d, 0f3F800000;", i, i)
		}
	case bodyFADDChain:
		for range k {
			p("  add.f32 f1, f1, 0f3F800000;")
		}
	case bodyAtom:
		for i := 1; i <= k; i++ {
			p("  atom.shared.add.u32 a%d, [sa], tid;", i)
		}
		for i := 1; i <= k; i++ {
			p("  mad.lo.u32 acc, a%d, a%d, acc;", i, i)
		}
	default:
		return fmt.Errorf("arm %s: unknown body %q", a.Name, a.body)
	}
	p("  sub.u32 n, n, 1;")
	p("  setp.ne.u32 pr, n, 0;")
	p("  @pr bra %s;", label)
	return nil
}
