package diff

import (
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
)

var pipeRanks = map[string]int{
	"tcgen05": 6, "wgmma": 5, "mma": 4, "hmma": 4, "imma": 4, "qmma": 4, "omma": 4,
	"dp4a": 3, "fp16_fma": 2, "hfma2": 2, "fp32_fma": 1, "ffma": 1,
}

// ProfileSASS extracts all-SM math pipeline, fastmath, and atomic counts from
// parsed SASS statistics across all SM architectures (including sm_121a).
func ProfileSASS(st sasslint.SASSStats) SASSProfile {
	if st.Instructions == 0 && len(st.OpcodeCounts) == 0 && st.TotalMMA() == 0 {
		return SASSProfile{Status: StatusUnmeasured, Arch: st.Arch}
	}
	p := SASSProfile{Status: StatusMeasured, Arch: st.Arch, Instructions: st.Instructions}
	var hasTCGen05, hasWGMMA bool
	if len(st.OpcodeCounts) > 0 {
		for rawOp, n := range st.OpcodeCounts {
			if n <= 0 {
				continue
			}
			op := strings.ToUpper(rawOp)
			switch {
			case strings.HasPrefix(op, "UTCMMA") || strings.HasPrefix(op, "TCGEN05"):
				hasTCGen05, p.MMA = true, p.MMA+n
			case strings.HasPrefix(op, "WGMMA"):
				hasWGMMA, p.MMA = true, p.MMA+n
			case strings.HasPrefix(op, "HMMA") || strings.HasPrefix(op, "QMMA") || strings.HasPrefix(op, "OMMA") ||
				strings.HasPrefix(op, "IMMA") || strings.HasPrefix(op, "DMMA") || strings.HasPrefix(op, "BMMA"):
				p.MMA += n
			case strings.HasPrefix(op, "IDP"):
				p.DP4A += n
			case strings.HasPrefix(op, "HFMA2"):
				p.HFMA2 += n
			case strings.HasPrefix(op, "FFMA"):
				p.FFMA += n
			}
			if op == "MUFU" || strings.HasPrefix(op, "MUFU.") || strings.Contains(op, ".FTZ") || strings.Contains(op, "APPROX") {
				p.FastMath += n
			}
			if strings.HasPrefix(op, "ATOM") || strings.HasPrefix(op, "RED") {
				p.Atomics += n
			}
		}
	} else {
		p.MMA, p.Atomics = st.TotalMMA(), st.REDG
	}
	switch {
	case hasTCGen05:
		p.MathPipe = "tcgen05"
	case hasWGMMA:
		p.MathPipe = "wgmma"
	case p.MMA > 0:
		p.MathPipe = "mma"
	case p.DP4A > 0:
		p.MathPipe = "dp4a"
	case p.HFMA2 > 0:
		p.MathPipe = "fp16_fma"
	case p.FFMA > 0:
		p.MathPipe = "fp32_fma"
	default:
		p.MathPipe = "unknown"
	}
	return p
}

func pipeRank(pipe string) int { return pipeRanks[strings.ToLower(pipe)] }

func diffSASS(base, cand SASSProfile) *SASSDelta {
	bs, cs := normalizeStatus(base.Status), normalizeStatus(cand.Status)
	if bs != StatusMeasured && cs != StatusMeasured {
		if bs == StatusUnsupported || cs == StatusUnsupported {
			return &SASSDelta{Status: StatusUnsupported}
		}
		return nil
	}
	d := &SASSDelta{Status: StatusMeasured, BaseArch: base.Arch, CandArch: cand.Arch, BaseMathPipe: base.MathPipe, CandMathPipe: cand.MathPipe}
	if bs != StatusMeasured || cs != StatusMeasured {
		d.Status = StatusUnmeasured
		return d
	}
	d.DeltaMMA, d.DeltaDP4A, d.DeltaFFMA = cand.MMA-base.MMA, cand.DP4A-base.DP4A, cand.FFMA-base.FFMA
	d.DeltaFastMath, d.DeltaAtomics = cand.FastMath-base.FastMath, cand.Atomics-base.Atomics
	br, cr := pipeRank(base.MathPipe), pipeRank(cand.MathPipe)
	d.MathDowngrade = br > 0 && cr > 0 && cr < br
	return d
}

func normalizeStatus(s Status) Status {
	if s == StatusMeasured || s == StatusUnmeasured || s == StatusUnsupported {
		return s
	}
	return StatusUnmeasured
}
