package sass

import (
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// MathFingerprint records static precision-related instructions in one kernel.
// ContractionPct is the share of multiply and fused multiply-add instructions
// that are fused. It does not establish which expressions the compiler fused.
type MathFingerprint struct {
	SHFLTotal      int            `json:"shfl_total"`
	SHFLModes      map[string]int `json:"shfl_modes,omitempty"`
	DivRNCount     int            `json:"div_rn_count"`
	RecipFMACount  int            `json:"recip_fma_count"`
	RsqrtApprox    int            `json:"rsqrt_approx"`
	FMULCount      int            `json:"fmul_count"`
	FFMACount      int            `json:"ffma_count"`
	ContractionPct float64        `json:"contraction_pct"`
	Source         string         `json:"source"`
}

// FingerprintMath counts math instructions in f, falling back to p when SASS
// is unavailable. Where p is available, it also identifies explicit div.rn.
// SASS reciprocal/FMA sequences alone do not identify a rounding mode.
func FingerprintMath(f *Function, p *ptx.Kernel) MathFingerprint {
	var m MathFingerprint
	if f != nil {
		m.Source = "sass"
		var reciprocal Register
		reciprocalPending := false
		for _, inst := range f.Instructions {
			parts := strings.Split(inst.Opcode, ".")
			switch parts[0] {
			case "SHFL":
				m.countShuffle(parts[1:])
			case "MUFU":
				if slices.Contains(parts, "RSQ") {
					m.RsqrtApprox++
				}
			case "FMUL":
				m.FMULCount++
			case "FFMA":
				m.FFMACount++
			}
			defs, uses, ok := DefsUses(inst)
			if reciprocalPending && ok && parts[0] == "FFMA" && slices.Contains(uses, reciprocal) {
				m.RecipFMACount++
				reciprocalPending = false
			}
			if !ok || slices.Contains(defs, reciprocal) || parts[0] == "BRA" || parts[0] == "CALL" {
				reciprocalPending = false
			}
			if inst.Opcode == "MUFU.RCP" && len(defs) == 1 {
				reciprocal = defs[0]
				reciprocalPending = true
			}
		}
	}
	if p != nil {
		if f == nil {
			m.Source = "ptx"
		} else {
			m.Source = "sass+ptx"
		}
		for _, inst := range p.Instructions {
			parts := strings.Split(inst.Opcode, ".")
			if parts[0] == "div" && slices.Contains(parts, "rn") {
				m.DivRNCount++
			}
			if f != nil {
				continue
			}
			switch parts[0] {
			case "shfl":
				m.countShuffle(parts[1:])
			case "div":
				if slices.Contains(parts, "approx") {
					m.RecipFMACount++
				}
			case "rsqrt":
				if slices.Contains(parts, "approx") {
					m.RsqrtApprox++
				}
			case "mul":
				if slices.Contains(parts, "f32") {
					m.FMULCount++
				}
			case "fma":
				if slices.Contains(parts, "f32") {
					m.FFMACount++
				}
			}
		}
	}
	if n := m.FMULCount + m.FFMACount; n != 0 {
		m.ContractionPct = 100 * float64(m.FFMACount) / float64(n)
	}
	return m
}

func (m *MathFingerprint) countShuffle(mods []string) {
	m.SHFLTotal++
	for _, mod := range mods {
		switch mod = strings.ToUpper(mod); mod {
		case "BFLY", "DOWN", "UP", "IDX", "SYNC":
			if m.SHFLModes == nil {
				m.SHFLModes = make(map[string]int)
			}
			m.SHFLModes[mod]++
		}
	}
}
