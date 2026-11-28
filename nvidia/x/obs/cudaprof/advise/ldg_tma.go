package advise

import (
	"fmt"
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
)

type ldgCensus struct {
	total       int
	u8          int
	s8          int
	u16         int
	s16         int
	vec128      int
	tmaLoads    int
	firstLDG    sass.Instruction
	firstNarrow sass.Instruction
	hasLDG      bool
	hasNarrow   bool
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

func censusLDGAndTMA(fn *sass.Function) ldgCensus {
	var c ldgCensus
	for _, inst := range fn.Instructions {
		op := strings.ToUpper(inst.Opcode)
		base := sass.BaseOpcode(op)
		if base == "UTMALDG" {
			c.tmaLoads++
			continue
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
		if isNarrow && !c.hasNarrow {
			c.firstNarrow, c.hasNarrow = inst, true
		}
	}
	return c
}

// auditLDGAndTMA checks each disassembled kernel for two concrete SASS memory
// path bottlenecks:
//   - narrow 8/16-bit scalar global loads (LDG.E.U8/S8/U16/S16) instead of
//     128-bit vectorized LDG.E.128 or TMA UTMALDG;
//   - raw LDG global loads with zero TMA (UTMALDG) on Hopper/Blackwell (sm_90+).
func auditLDGAndTMA(arch string, disasm *sass.Disassembly, modules map[*sass.Function]string, report *Report) {
	if disasm == nil || report == nil {
		return
	}
	sm := parseSM(arch)
	for _, fn := range disasm.Functions {
		c := censusLDGAndTMA(fn)
		narrow := c.narrow()
		if narrow >= minNarrowLDG && narrow*4 >= c.total {
			pct := float64(narrow) / float64(c.total) * 100.0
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
				Finding: fmt.Sprintf("Kernel %q issues %d/%d (%.1f%%) narrow 8/16-bit global loads (%s) instead of 128-bit vectorized LDG.E.128 (%d) or TMA UTMALDG (%d)",
					fn.Name, narrow, c.total, pct, c.narrowBreakdown(), c.vec128, c.tmaLoads),
				ActionableRecommendation: "Vectorize contiguous global loads to 128-bit LDG.E.128 (e.g. uint4/float4) or stage multidimensional tensor tiles through TMA (UTMALDG / cp.async.bulk.tensor) instead of issuing byte/half-word scalar LDG instructions.",
				NextMeasurement:          "measure l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum per request and A/B against 128-bit vectorized loads or TMA",
			})
		}
		if sm >= 90 && c.total >= minLDGForNoTMA && c.tmaLoads == 0 {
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
				Finding: fmt.Sprintf("Kernel %q on %s issues %d raw LDG global loads with 0 TMA bulk tensor loads (UTMALDG)",
					fn.Name, arch, c.total),
				ActionableRecommendation: "Replace raw LDG tile loads with Hopper/Blackwell TMA async bulk tensor loads (cp.async.bulk.tensor -> UTMALDG) using 16-byte aligned descriptors and shared-memory staging.",
				NextMeasurement:          "inspect compiler TMA remarks for alignment/stride rejections and verify UTMALDG appears in SASS",
			})
		}
	}
}
