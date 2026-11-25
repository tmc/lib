package advise

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

const (
	// minLDGForNoTMA is the minimum number of global LDG instructions before
	// flagging a Hopper/Blackwell kernel for issuing 0 TMA bulk loads (UTMALDG).
	minLDGForNoTMA = 8

	// minNarrowLDG is the minimum number of 8-bit or 16-bit global LDG
	// instructions before flagging narrow scalar global loads.
	minNarrowLDG = 4

	// minTMASmemBytes is the per-CTA shared memory footprint (16 KiB) above
	// which a kernel with raw LDG loads qualifies for TMA relevance gating
	// even if its name does not carry a GEMM or attention token.
	minTMASmemBytes = 16384
)

type ldgCensus struct {
	total        int
	u8           int
	s8           int
	u16          int
	s16          int
	vec128       int
	tmaLoads     int
	hasMMA       bool
	narrowInLoop int
	firstLDG     sass.Instruction
	firstNarrow  sass.Instruction
	hasLDG       bool
	hasNarrow    bool
}

func (c ldgCensus) narrow() int {
	return c.u8 + c.s8 + c.u16 + c.s16
}

func (c ldgCensus) narrowBreakdown() string {
	var parts []string
	if c.u8 > 0 {
		parts = append(parts, fmt.Sprintf("LDG.E.U8 ×%d", c.u8))
	}
	if c.s8 > 0 {
		parts = append(parts, fmt.Sprintf("LDG.E.S8 ×%d", c.s8))
	}
	if c.u16 > 0 {
		parts = append(parts, fmt.Sprintf("LDG.E.U16 ×%d", c.u16))
	}
	if c.s16 > 0 {
		parts = append(parts, fmt.Sprintf("LDG.E.S16 ×%d", c.s16))
	}
	return strings.Join(parts, ", ")
}

type addrRange struct {
	lo, hi uint64
}

// sassBackedges extracts [target, pc] ranges for backward branch instructions
// (BRA with a hex target <= inst.Address), identifying inner loops in SASS.
func sassBackedges(fn *sass.Function) []addrRange {
	if fn == nil {
		return nil
	}
	var loops []addrRange
	for _, inst := range fn.Instructions {
		base := sass.BaseOpcode(strings.ToUpper(inst.Opcode))
		if base != "BRA" {
			continue
		}
		target, ok := parseHexTarget(inst.Operands)
		if ok && target <= inst.Address {
			loops = append(loops, addrRange{lo: target, hi: inst.Address})
		}
	}
	return loops
}

func parseHexTarget(operands string) (uint64, bool) {
	for _, tok := range strings.FieldsFunc(operands, func(r rune) bool {
		return r == ' ' || r == '\t' || r == ',' || r == ';' || r == '(' || r == ')' || r == '`'
	}) {
		if strings.HasPrefix(tok, "0x") || strings.HasPrefix(tok, "0X") {
			if v, err := strconv.ParseUint(tok[2:], 16, 64); err == nil {
				return v, true
			}
		}
	}
	return 0, false
}

func inAnyRange(addr uint64, ranges []addrRange) bool {
	for _, r := range ranges {
		if addr >= r.lo && addr <= r.hi {
			return true
		}
	}
	return false
}

// isGEMMOrAttentionKernel reports whether name identifies a GEMM, matmul,
// attention, or tiled tensor-core kernel via FamilyMap or kernel name tokens.
func isGEMMOrAttentionKernel(name string, fm *FamilyMap) bool {
	if fm != nil {
		if fam, ok := fm.Lookup(name, demangleText(name)); ok {
			switch fam {
			case "gemm", "matmul", "attention", "mla", "mma":
				return true
			default:
				return false
			}
		}
	}
	n := strings.ToLower(stripTemplateArgs(name))
	for _, kw := range []string{
		"gemm", "matmul", "attention", "attn", "flash", "fa2", "fa3", "fa4",
		"fmha", "sdpa", "mla", "cutlass", "nvjet", "cublas", "tcgen05", "wgmma",
		"mma", "tile_", "_tile",
	} {
		if strings.Contains(n, kw) {
			return true
		}
	}
	return false
}

func censusLDGAndTMA(fn *sass.Function) ldgCensus {
	var c ldgCensus
	loops := sassBackedges(fn)
	for _, inst := range fn.Instructions {
		op := strings.ToUpper(inst.Opcode)
		base := sass.BaseOpcode(op)
		if base == "UTMALDG" || base == "UBLKCP" {
			c.tmaLoads++
			continue
		}
		if _, ok := tensorFamilies[base]; ok {
			c.hasMMA = true
		}
		if base != "LDG" {
			continue
		}
		c.total++
		if !c.hasLDG {
			c.firstLDG, c.hasLDG = inst, true
		}
		var isNarrow bool
		for _, tok := range strings.Split(op, ".")[1:] {
			switch tok {
			case "U8":
				c.u8++
				isNarrow = true
			case "S8":
				c.s8++
				isNarrow = true
			case "U16":
				c.u16++
				isNarrow = true
			case "S16":
				c.s16++
				isNarrow = true
			case "128":
				c.vec128++
			}
		}
		if isNarrow {
			if !c.hasNarrow {
				c.firstNarrow, c.hasNarrow = inst, true
			}
			if inAnyRange(inst.Address, loops) {
				c.narrowInLoop++
			}
		}
	}
	return c
}

// auditLDGAndTMA checks each disassembled kernel for two concrete SASS memory
// path bottlenecks:
//   - narrow 8/16-bit scalar global loads (LDG.E.U8/S8/U16/S16) instead of
//     128-bit vectorized LDG.E.128 or TMA UTMALDG;
//   - raw LDG global loads with zero TMA (UTMALDG/UBLKCP) on Hopper/Blackwell
//     (sm_90+) in GEMM/attention or large shared-memory tile kernels.
//
// When executed is non-empty, only kernels present in executed are audited so
// unexecuted fatbin functions do not produce false alarms. When executed is
// empty (cubin/SASS-only captures with no runtime records), all functions are
// audited.
func auditLDGAndTMA(arch string, disasm *sass.Disassembly, modules map[*sass.Function]string, smemByKernel map[string]int, executed map[string]bool, fm *FamilyMap, report *Report) {
	if disasm == nil || report == nil {
		return
	}
	sm := parseSM(arch)
	for _, fn := range disasm.Functions {
		if len(executed) > 0 && !executed[fn.Name] {
			continue
		}
		c := censusLDGAndTMA(fn)
		isGEMM := isGEMMOrAttentionKernel(fn.Name, fm)
		isTileKernel := isGEMM || smemByKernel[fn.Name] >= minTMASmemBytes || c.hasMMA || c.tmaLoads > 0
		narrow := c.narrow()
		if isTileKernel && narrow >= minNarrowLDG && narrow*4 >= c.total {
			pct := float64(narrow) / float64(c.total) * 100.0
			loopNote := ""
			if c.narrowInLoop > 0 {
				if isGEMM {
					loopNote = fmt.Sprintf(" (%d inside GEMM/attention inner loop backedge)", c.narrowInLoop)
				} else {
					loopNote = fmt.Sprintf(" (%d inside inner loop backedge)", c.narrowInLoop)
				}
			}
			report.Items = append(report.Items, Item{
				Rule:          "narrow-ldg-loads",
				Severity:      SeverityCost,
				Category:      CategoryMemory,
				EvidenceLevel: EvidenceObserved,
				Location: Location{
					Kernel: fn.Name,
					Module: modules[fn],
					PC:     c.firstNarrow.Address,
					File:   c.firstNarrow.SourceFile,
					Line:   c.firstNarrow.SourceLine,
				},
				Finding: fmt.Sprintf("Kernel %q issues %d/%d (%.1f%%) narrow 8/16-bit global loads (%s)%s instead of 128-bit vectorized LDG.E.128 (%d) or TMA UTMALDG (%d)",
					fn.Name, narrow, c.total, pct, c.narrowBreakdown(), loopNote, c.vec128, c.tmaLoads),
				ActionableRecommendation: "Vectorize contiguous global loads to 128-bit LDG.E.128 (e.g. uint4/float4) or stage multidimensional tensor tiles through TMA (UTMALDG / cp.async.bulk.tensor) instead of issuing byte/half-word scalar LDG instructions.",
				NextMeasurement:          "measure l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum per request and A/B against 128-bit vectorized loads or TMA",
			})
		}
		if sm >= 90 && c.total >= minLDGForNoTMA && c.tmaLoads == 0 && isTileKernel {
			report.Items = append(report.Items, Item{
				Rule:          "no-tma-utmaldg",
				Severity:      SeverityCost,
				Category:      CategoryMemory,
				EvidenceLevel: EvidenceObserved,
				Location: Location{
					Kernel: fn.Name,
					Module: modules[fn],
					PC:     c.firstLDG.Address,
					File:   c.firstLDG.SourceFile,
					Line:   c.firstLDG.SourceLine,
				},
				Finding: fmt.Sprintf("Kernel %q on %s issues %d raw LDG global loads with 0 TMA bulk tensor loads (UTMALDG/UBLKCP)",
					fn.Name, arch, c.total),
				ActionableRecommendation: "Replace raw LDG tile loads with Hopper/Blackwell TMA async bulk tensor loads (cp.async.bulk.tensor -> UTMALDG) using 16-byte aligned descriptors and shared-memory staging.",
				NextMeasurement:          "inspect compiler TMA remarks for alignment/stride rejections and verify UTMALDG appears in SASS",
			})
		}
	}
}
