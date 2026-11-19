package advise

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// The sm_121a code-generation patterns below are static compiler patterns
// read from SASS and the cubin's .nv.info, witnessed on an NVFP4 GEMM ladder
// built for GB10. None of them is a measured stall: each finding names what
// to change and what to time, never a cost.

// laneFromTID reports the single-lane tests computed from threadIdx.x: a
// predicate LOP3 that masks an SR_TID.X value with 0x1f, guarding a branch
// or exit. Reading %laneid instead lets ptxas keep warp-uniform state in
// uniform registers.
func laneFromTID(fn *sass.Function) []sass.Instruction {
	tid := make(map[string]bool)
	var tests []sass.Instruction
	guards := make(map[string]int) // predicate -> index of its test
	for i, inst := range fn.Instructions {
		ops := operands(inst.Operands)
		switch {
		case inst.Opcode == "S2R" && len(ops) == 2 && ops[1] == "SR_TID.X":
			tid[ops[0]] = true
			continue
		case inst.Opcode == "LOP3.LUT" && len(ops) == 7 && strings.HasPrefix(ops[0], "P") && ops[1] == "RZ" &&
			tid[ops[2]] && ops[3] == "0x1f" && ops[5] == "0xc0":
			guards[ops[0]] = i
			continue
		}
		if p := strings.TrimLeft(strings.TrimPrefix(inst.Predicate, "@"), "!"); p != "" {
			if j, ok := guards[p]; ok && (inst.Opcode == "EXIT" || strings.HasPrefix(inst.Opcode, "BRA")) {
				tests = append(tests, fn.Instructions[j])
				delete(guards, p)
			}
		}
		if len(ops) > 0 {
			delete(tid, ops[0])
			if _, ok := guards[ops[0]]; ok && inst.Opcode != "LOP3.LUT" {
				delete(guards, ops[0])
			}
		}
	}
	return tests
}

// warpCollective reports whether an opcode needs every lane of the warp.
func warpCollective(opcode string) bool {
	switch sass.BaseOpcode(opcode) {
	case "LDSM", "STSM", "OMMA", "HMMA", "QMMA", "IMMA", "SHFL", "VOTE", "MATCH", "REDUX", "BAR":
		return true
	}
	return false
}

// convergenceGuards reports the warp-convergence guards ptxas inserted
// around warp collectives: every WARPSYNC.ALL, and every BSSY whose region
// holds a collective.
func convergenceGuards(fn *sass.Function) []sass.Instruction {
	var guards []sass.Instruction
	for i, inst := range fn.Instructions {
		switch sass.BaseOpcode(inst.Opcode) {
		case "WARPSYNC":
			if inst.Opcode == "WARPSYNC.ALL" {
				guards = append(guards, inst)
			}
		case "BSSY":
			ops := operands(inst.Operands)
			if len(ops) != 2 {
				continue
			}
			end, err := strconv.ParseUint(ops[1], 0, 64)
			if err != nil {
				continue
			}
			for _, in := range fn.Instructions[i+1:] {
				if in.Address >= end {
					break
				}
				if warpCollective(in.Opcode) {
					guards = append(guards, inst)
					break
				}
			}
		}
	}
	return guards
}

// storeBits returns the access width of a global store opcode.
func storeBits(opcode string) int {
	for _, f := range strings.Split(opcode, ".")[1:] {
		switch f {
		case "64", "128", "256":
			n, _ := strconv.Atoi(f)
			return n
		case "U8", "S8":
			return 8
		case "U16", "S16":
			return 16
		}
	}
	return 32
}

// storePolicy reports whether a store opcode carries an L1 no-allocate or
// an L2 eviction-priority modifier other than the default.
func storePolicy(opcode string) bool {
	for _, f := range strings.Split(opcode, ".")[1:] {
		switch f {
		case "NA", "EF", "EFL2", "EL", "ELL2", "LU":
			return true
		}
	}
	return false
}

// globalStores returns the STG instructions of fn.
func globalStores(fn *sass.Function) []sass.Instruction {
	var st []sass.Instruction
	for _, inst := range fn.Instructions {
		if sass.BaseOpcode(inst.Opcode) == "STG" {
			st = append(st, inst)
		}
	}
	return st
}

// sm121aStoreBits is the widest global store sm_121a accepts: ptxas
// lowers st.global.v8.b32 to a 256-bit STG there.
const sm121aStoreBits = 256

func mmaOpcode(opcode string) bool {
	switch sass.BaseOpcode(opcode) {
	case "OMMA", "HMMA", "QMMA", "IMMA":
		return true
	}
	return false
}

// untailedMMALoop reports a K loop whose MMAs all sit in one basic block:
// every trip issues the whole tile, so a K that is not a multiple of the
// tile multiplies the zero-filled tail. It returns the block, or ok false.
func untailedMMALoop(fn *sass.Function) (block sass.BasicBlock, mmas int, ok bool) {
	var blocks []sass.BasicBlock
	var counts []int
	for _, b := range sass.BasicBlocks(fn) {
		n := 0
		for _, inst := range b.Instructions {
			if mmaOpcode(inst.Opcode) {
				n++
			}
		}
		if n > 0 {
			blocks = append(blocks, b)
			counts = append(counts, n)
		}
	}
	if len(blocks) != 1 || counts[0] < 2 {
		return sass.BasicBlock{}, 0, false
	}
	// A backedge at or after the block's last MMA, to the block or before it.
	b := blocks[0]
	last := b.Instructions[len(b.Instructions)-1].Address
	for _, inst := range b.Instructions {
		if mmaOpcode(inst.Opcode) {
			last = inst.Address
		}
	}
	for _, inst := range fn.Instructions {
		if !strings.HasPrefix(inst.Opcode, "BRA") || inst.Address < last {
			continue
		}
		target, err := strconv.ParseUint(strings.TrimSpace(inst.Operands), 0, 64)
		if err == nil && target <= b.Start {
			return b, counts[0], true
		}
	}
	return sass.BasicBlock{}, 0, false
}

// ring describes an mbarrier-fed shared-memory pipeline read from SASS.
type ring struct {
	barriers   int // SYNCS.EXCH.64 (mbarrier.init) instructions
	stageBytes int // expect-tx byte count of every stage
	first      sass.Instruction
}

// mbarrierRing reports the ring of fn when it has one expect-tx byte count
// and an even number of barrier inits, read as one full and one empty
// barrier per stage.
func mbarrierRing(fn *sass.Function) (ring, bool) {
	var r ring
	imm := make(map[string]int)
	sizes := make(map[int]bool)
	for _, inst := range fn.Instructions {
		ops := operands(inst.Operands)
		switch {
		case inst.Opcode == "SYNCS.EXCH.64":
			r.barriers++
		case inst.Opcode == "MOV" && len(ops) == 2:
			if v, err := strconv.ParseInt(ops[1], 0, 64); err == nil {
				imm[ops[0]] = int(v)
				continue
			}
		case inst.Opcode == "SYNCS.ARRIVE.TRANS64" && len(ops) == 3 && ops[0] == "RZ":
			n, ok := imm[ops[2]]
			if !ok {
				v, err := strconv.ParseInt(ops[2], 0, 64)
				if err != nil {
					return ring{}, false // byte count not statically known
				}
				n = int(v)
			}
			if n > 0 {
				sizes[n] = true
				if r.first.Opcode == "" {
					r.first = inst
				}
			}
		}
		if len(ops) > 0 {
			delete(imm, ops[0])
		}
	}
	if len(sizes) != 1 || r.barriers < 4 || r.barriers%2 != 0 {
		return ring{}, false
	}
	for n := range sizes {
		r.stageBytes = n
	}
	return r, true
}

// ringReserveBytes is the shared memory a ring kernel keeps outside its
// stages: barriers and 1024-byte swizzle alignment.
const ringReserveBytes = 1024

func operands(s string) []string {
	if strings.TrimSpace(s) == "" {
		return nil
	}
	f := strings.Split(s, ",")
	for i := range f {
		f[i] = strings.TrimSpace(f[i])
	}
	return f
}

// auditSM121Codegen reads REQNTID only from the cubin images: a ptxas
// report row carries no REQNTID, and its zero would read as "not declared".
func auditSM121Codegen(report *Report, disasm *sass.Disassembly, modules map[*sass.Function]string, images []kernelImage) {
	resources, _ := kernelResources(images)
	sm121Codegen(report, disasm, modules, resources)
}

func sm121Codegen(report *Report, disasm *sass.Disassembly, modules map[*sass.Function]string, resources []kernelResource) {
	// Witnessed on sm_121a only; other targets need their own controls.
	if report == nil || disasm == nil || disasm.Target != "sm_121a" {
		return
	}
	reqntid := make(map[string][3]int)
	for _, k := range resources {
		reqntid[k.Name] = k.ReqNTID
	}
	add := func(rule string, fn *sass.Function, at sass.Instruction, finding, rec, next string) {
		report.Items = append(report.Items, Item{
			Rule:                     rule,
			NoRuntimeAttribution:     true,
			Severity:                 SeverityContext,
			Category:                 CategoryArchitecture,
			EvidenceLevel:            EvidenceSuspected,
			Location:                 Location{Kernel: fn.Name, Module: modules[fn], PC: at.Address, File: at.SourceFile, Line: at.SourceLine},
			Finding:                  finding,
			ActionableRecommendation: rec,
			NextMeasurement:          next,
		})
	}
	const timing = "Correctness-gated paired timing of the kernel before and after the change on the same inputs; static code establishes no cost."
	for _, fn := range disasm.Functions {
		r2ur := 0
		for _, inst := range fn.Instructions {
			if sass.BaseOpcode(inst.Opcode) == "R2UR" {
				r2ur++
			}
		}
		if tests := laneFromTID(fn); len(tests) > 0 && r2ur > 0 {
			add("lane-from-tid", fn, tests[0],
				fmt.Sprintf("Static sm_121a pattern in kernel %q: %d single-lane tests computed from threadIdx.x (first at 0x%x, LOP3 mask 0x1f on SR_TID.X guarding a branch or exit); the kernel has %d R2UR instructions. ptxas proves warp uniformity less often from threadIdx than from %%laneid.", fn.Name, len(tests), tests[0].Address, r2ur),
				"Read %laneid (mov.u32 %0, %%laneid) at single-lane sites instead of threadIdx.x % 32, then compare the R2UR count and SASS length.",
				timing)
		}
		if ntid, ok := reqntid[fn.Name]; ok && ntid == [3]int{} {
			if g := convergenceGuards(fn); len(g) > 0 {
				add("reqntid-convergence", fn, g[0],
					fmt.Sprintf("Static sm_121a pattern in kernel %q: %d warp-convergence guards (WARPSYNC.ALL, or BSSY regions holding warp collectives; first %s at 0x%x) and no REQNTID in .nv.info. Without an exact block size ptxas cannot prove whole warps reach each collective.", fn.Name, len(g), g[0].Opcode, g[0].Address),
					"If the kernel only ever launches with one block shape, declare it with __block_size__ (PTX .reqntid) and compare guards and registers.",
					timing)
			}
		}
		if st := globalStores(fn); len(st) > 0 {
			widest, policy := 0, false
			for _, s := range st {
				widest = max(widest, storeBits(s.Opcode))
				policy = policy || storePolicy(s.Opcode)
			}
			if widest < sm121aStoreBits {
				add("store-width", fn, st[0],
					fmt.Sprintf("Static sm_121a pattern in kernel %q: %d global stores, the widest %d bits (first %s at 0x%x); sm_121a stores up to %d bits per lane (st.global.v8.b32). Which stores write the kernel's output is not read from code.", fn.Name, len(st), widest, st[0].Opcode, st[0].Address, sm121aStoreBits),
					"Where a lane writes 32 contiguous aligned bytes of output, stage the tile (shared memory or shuffles) and issue one st.global.v8.b32 per lane.",
					timing)
			}
			if !policy {
				add("store-policy", fn, st[0],
					fmt.Sprintf("Static sm_121a pattern in kernel %q: none of its %d global stores carries an L1 no-allocate or L2 eviction-priority modifier (first %s at 0x%x). Whether the output is reread is not read from code.", fn.Name, len(st), st[0].Opcode, st[0].Address),
					"For write-once output, try st.global.L1::no_allocate.L2::evict_first (ptxas accepts evict_first on sm_121a only for v8.b32 or v4.b64).",
					timing)
			}
		}
		if b, n, ok := untailedMMALoop(fn); ok {
			add("mma-k-tail", fn, b.Instructions[0],
				fmt.Sprintf("Static sm_121a pattern in kernel %q: the K loop issues all %d MMAs of its tile in one basic block (0x%x-0x%x), with no shorter path for a last partial tile. When K is not a multiple of the tile, the last trip multiplies the zero-filled tail; K is a launch argument and is not read from code.", fn.Name, n, b.Start, b.End),
				"Issue only ceil(remaining K / MMA K) MMAs on the last tile, keeping the barrier and ring bookkeeping identical for the skipped entries.",
				"Paired timing at a K that is not a multiple of the K tile; a multiple of it shows no change by construction.")
		}
		if dev, err := sass.LookupDevice(disasm.Target); err == nil && dev.MaxSharedMemoryOptin > 0 {
			if r, ok := mbarrierRing(fn); ok {
				stages := r.barriers / 2
				if (stages+1)*r.stageBytes <= dev.MaxSharedMemoryOptin-ringReserveBytes {
					add("ring-depth", fn, r.first,
						fmt.Sprintf("Static sm_121a pattern in kernel %q: an mbarrier ring read as %d stages of %d bytes (%d barrier inits as full/empty pairs, one expect-tx count) uses %d of the %d-byte per-block opt-in; another stage fits. The dynamic shared memory requested at launch is not read from code.", fn.Name, stages, r.stageBytes, r.barriers, stages*r.stageBytes, dev.MaxSharedMemoryOptin),
						"Deepen the ring, or enlarge the K tile, until the next stage would exceed the opt-in, then compare mbarrier-wait stalls.",
						timing)
				}
			}
		}
	}
}
