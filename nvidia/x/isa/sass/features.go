package sass

import (
	"fmt"
	"strconv"
	"strings"
)

// FeatureStatus classifies how a kernel uses an architecture hardware feature.
type FeatureStatus string

const (
	// FeatureUsed means the kernel's SASS issues instructions for the feature.
	FeatureUsed FeatureStatus = "used"
	// FeatureAvailable means the target architecture provides the feature, the
	// kernel does not use it, and relevance gating does not indicate a gap.
	FeatureAvailable FeatureStatus = "available"
	// FeatureUnused means the target architecture provides the feature, the
	// kernel does not use it, and relevance gating indicates a likely gap.
	FeatureUnused FeatureStatus = "unused"
)

// ArchFeature describes one SM-level hardware feature and its SASS evidence.
type ArchFeature struct {
	ID          string   `json:"id"`
	Name        string   `json:"name"`
	MinSM       int      `json:"min_sm"`
	Description string   `json:"description"`
	Opcodes     []string `json:"opcodes"`
}

// FeatureEntry records the audit verdict for one architecture feature in a kernel.
type FeatureEntry struct {
	Feature  ArchFeature   `json:"feature"`
	Status   FeatureStatus `json:"status"`
	Count    int           `json:"count"`
	Evidence string        `json:"evidence,omitempty"`
}

// FeatureAuditOptions supplies optional context for relevance gating in
// [AuditFeatures].
type FeatureAuditOptions struct {
	// SharedMemBytes is the kernel's per-CTA shared memory footprint (static
	// plus dynamic, when known). Values >= 16 KiB qualify a kernel with global
	// or shared transfers for TMA relevance gating.
	SharedMemBytes int

	// PMActivePct and PMTensorPct are optional CUPTI PM sampling means
	// (SM active % and tensor pipe active %). When SM active >= 50% and
	// tensor pipe <= 5%, missing tensor-core MMA is flagged even below the
	// static FMA instruction-count floor.
	PMActivePct *float64
	PMTensorPct *float64
}

// FeatureAuditReport summarizes hardware-feature usage for one kernel on one SM.
type FeatureAuditReport struct {
	SM                string         `json:"sm"`
	Kernel            string         `json:"kernel,omitempty"`
	Features          []FeatureEntry `json:"features"`
	Used              []FeatureEntry `json:"used,omitempty"`
	Available         []FeatureEntry `json:"available,omitempty"`
	Unused            []FeatureEntry `json:"unused,omitempty"`
	WideLoads         int            `json:"wide_loads"`
	NarrowLoads       int            `json:"narrow_loads"`
	TotalLoads        int            `json:"total_loads"`
	InstructionCounts map[string]int `json:"instruction_counts"`
}

// Relevance-gating thresholds for [AuditFeatures].
const (
	featureMinMathInsts   = 16
	featureMinMathShare   = 0.20
	featureMinWarpMMA     = 16
	featureMinTMASmem     = 16 << 10 // 16 KiB
	featureMinTMALDG      = 8
	featureMinTMASTS      = 8
	featureMinNarrowLDG   = 4
	featureMinNarrowDenom = 4 // narrow/total >= 1/4 (25%)
	featureMinPMSMActive  = 50.0
	featureMaxPMTensorPct = 5.0
)

var (
	featTMA = ArchFeature{
		ID:          "tma",
		Name:        "TMA",
		MinSM:       90,
		Description: "Tensor Memory Accelerator async bulk tensor copy",
		Opcodes:     []string{"UTMALDG", "UBLKCP", "UTMASTG", "UTMACCTL"},
	}
	featTCGen05 = ArchFeature{
		ID:          "tcgen05",
		Name:        "tcgen05 MMA",
		MinSM:       100,
		Description: "5th-generation Tensor Core MMA with Tensor Memory (sm_100/sm_103/sm_107/sm_110)",
		Opcodes:     []string{"UTCMMA", "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCIMMA"},
	}
	featWGMMA = ArchFeature{
		ID:          "wgmma",
		Name:        "WGMMA",
		MinSM:       90,
		Description: "Hopper warpgroup asynchronous Tensor Core MMA",
		Opcodes:     []string{"WGMMA", "HGMMA", "QGMMA", "IGMMA", "BGMMA"},
	}
	featTensorMMA = ArchFeature{
		ID:          "tensor_mma",
		Name:        "Tensor MMA",
		MinSM:       70,
		Description: "Warp-level Tensor Core MMA (HMMA/IMMA/BMMA/QMMA/OMMA)",
		Opcodes:     []string{"HMMA", "IMMA", "BMMA", "QMMA", "OMMA", "DMMA"},
	}
	featFP8FP4MMA = ArchFeature{
		ID:          "fp8_fp4_mma",
		Name:        "FP8/FP4 MMA",
		MinSM:       89,
		Description: "Low-precision FP8/FP4 Tensor Core MMA",
		Opcodes:     []string{"OMMA", "QMMA", "QGMMA", "UTCOMMA", "UTCQMMA"},
	}
	featClusters = ArchFeature{
		ID:          "clusters_dsmem",
		Name:        "Clusters/DSMEM",
		MinSM:       90,
		Description: "Thread block clusters and distributed shared memory",
		Opcodes:     []string{"MEMBAR.CLUSTER", "LD.E.CLUSTER", "ST.E.CLUSTER", "SYNCS.ARRIVE"},
	}
	featMBarrier = ArchFeature{
		ID:          "mbarrier",
		Name:        "mbarrier",
		MinSM:       90,
		Description: "Hardware asynchronous pipeline mbarrier synchronization",
		Opcodes:     []string{"MBAR", "ARRIVES", "SYNCS", "TRYWAIT"},
	}
	featCPAsync = ArchFeature{
		ID:          "cp_async",
		Name:        "cp.async",
		MinSM:       80,
		Description: "Asynchronous global-to-shared memory copy (LDGSTS)",
		Opcodes:     []string{"LDGSTS"},
	}
	featWideLoads = ArchFeature{
		ID:          "wide_loads",
		Name:        "Wide LDG",
		MinSM:       70,
		Description: "Vectorized 64/128-bit global loads vs narrow 8/16-bit scalar loads",
		Opcodes:     []string{"LDG.E.128", "LDG.E.64"},
	}
)

// parseFeatureSM normalizes arch (e.g. "sm_103a", "gb300", "gb10", "GB20B")
// to its canonical base SM string ("sm_103") and numeric SM (103).
func parseFeatureSM(arch string) (string, int) {
	norm := strings.ToLower(strings.TrimSpace(arch))
	if norm == "" {
		return "", 0
	}
	if norm == "gb20b" {
		return "sm_121", 121
	}
	if base, ok := canonicalArch(norm); ok {
		n, _ := strconv.Atoi(strings.TrimPrefix(base, "sm_"))
		return base, n
	}
	s := strings.TrimPrefix(strings.TrimPrefix(norm, "sm_"), "sm")
	var num int
	var digits int
	for i := 0; i < len(s); i++ {
		if s[i] >= '0' && s[i] <= '9' {
			num = num*10 + int(s[i]-'0')
			digits++
		} else {
			break
		}
	}
	if digits < 2 {
		return "", 0
	}
	return fmt.Sprintf("sm_%d", num), num
}

// smHasTCGen05 reports whether sm supports 5th-generation tcgen05/UTCMMA.
// CRITICAL: sm_120 and sm_121 (GB10) do NOT have tcgen05; keep them strictly
// separate from sm_100, sm_103, sm_107, and sm_110.
func smHasTCGen05(sm int) bool {
	switch sm {
	case 100, 103, 107, 110:
		return true
	default:
		return false
	}
}

// ArchFeatures returns the hardware features available on the given compute
// capability. It returns nil for unrecognized architectures.
func ArchFeatures(arch string) []ArchFeature {
	_, sm := parseFeatureSM(arch)
	if sm < 70 {
		return nil
	}
	var out []ArchFeature
	if sm >= 90 {
		out = append(out, featTMA)
	}
	switch {
	case smHasTCGen05(sm):
		out = append(out, featTCGen05)
	case sm == 90:
		out = append(out, featWGMMA)
	default:
		// sm_70..sm_89 and sm_120/sm_121 (GB10): warp-level Tensor Core MMA.
		out = append(out, featTensorMMA)
	}
	if sm >= 89 {
		out = append(out, featFP8FP4MMA)
	}
	if sm >= 90 {
		out = append(out, featClusters, featMBarrier)
	}
	if sm >= 80 {
		out = append(out, featCPAsync)
	}
	out = append(out, featWideLoads)
	return out
}

// AuditFeatures audits a disassembled SASS function against the hardware
// features of arch, applying relevance gating so small utility kernels are not
// flagged as missing TMA or Tensor Core MMA.
func AuditFeatures(arch string, fn *Function, opts FeatureAuditOptions) FeatureAuditReport {
	base, sm := parseFeatureSM(arch)
	rep := FeatureAuditReport{
		SM:                base,
		InstructionCounts: make(map[string]int),
	}
	if fn != nil {
		rep.Kernel = fn.Name
	}
	if sm < 70 || fn == nil {
		return rep
	}

	counts := rep.InstructionCounts
	var (
		totalInsts int
		ldgTotal   int
		ldgWide    int
		ldgNarrow  int
		ldgU8      int
		ldgS8      int
		ldgU16     int
		ldgS16     int
		stsTotal   int

		utmaldg  int
		ublkcp   int
		utmastg  int
		utmacctl int

		ffma  int
		hfma2 int
		dfma  int

		hmma   int
		imma   int
		bmma   int
		qmma   int
		omma   int
		dmma   int
		wgmma  int
		utcmma int
		fp8fp4 int

		cluster int
		mbar    int
		ldgsts  int
	)

	for _, inst := range fn.Instructions {
		totalInsts++
		op := strings.ToUpper(strings.TrimSpace(inst.Opcode))
		if op == "" {
			continue
		}
		baseOp := BaseOpcode(op)

		switch baseOp {
		case "UTMALDG":
			utmaldg++
		case "UBLKCP":
			ublkcp++
		case "UTMASTG":
			utmastg++
		case "UTMACCTL":
			utmacctl++
		case "UTCMMA", "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCIMMA":
			utcmma++
			if baseOp == "UTCOMMA" || baseOp == "UTCQMMA" || strings.Contains(op, "FP8") || strings.Contains(op, "FP4") || strings.Contains(op, "E4M3") || strings.Contains(op, "E5M2") || strings.Contains(op, "E2M1") {
				fp8fp4++
			}
		case "WGMMA", "HGMMA", "QGMMA", "IGMMA", "BGMMA":
			wgmma++
			if baseOp == "QGMMA" {
				fp8fp4++
			}
		case "HMMA":
			hmma++
		case "IMMA":
			imma++
		case "BMMA":
			bmma++
		case "QMMA":
			qmma++
			fp8fp4++
		case "OMMA":
			omma++
			fp8fp4++
		case "DMMA":
			dmma++
		case "FFMA":
			ffma++
		case "HFMA2":
			hfma2++
		case "DFMA":
			dfma++
		case "LDGSTS":
			ldgsts++
		case "STS":
			stsTotal++
		case "LDG":
			ldgTotal++
			isWide, isNarrow := false, false
			for _, tok := range strings.Split(op, ".")[1:] {
				switch tok {
				case "128", "64":
					isWide = true
				case "U8":
					ldgU8++
					isNarrow = true
				case "S8":
					ldgS8++
					isNarrow = true
				case "U16":
					ldgU16++
					isNarrow = true
				case "S16":
					ldgS16++
					isNarrow = true
				}
			}
			if isWide {
				ldgWide++
			}
			if isNarrow {
				ldgNarrow++
			}
		case "MBAR", "ARRIVES", "TRYWAIT":
			mbar++
		case "SYNCS":
			mbar++
			if strings.Contains(op, "ARRIVE") {
				cluster++
			}
		case "MEMBAR", "LD", "ST", "BAR":
			if strings.Contains(op, ".CLUSTER") {
				cluster++
			}
		case "S2R":
			if strings.Contains(strings.ToUpper(inst.Operands), "CLUSTER_CTAID") {
				cluster++
			}
		}
		if strings.Contains(op, "TRYWAIT") && baseOp != "TRYWAIT" && baseOp != "SYNCS" {
			mbar++
		}
	}

	tmaTotal := utmaldg + ublkcp + utmastg + utmacctl
	warpMMATotal := hmma + imma + bmma + qmma + omma + dmma
	fmaTotal := ffma + hfma2 + dfma

	counts["total"] = totalInsts
	counts["ldg"] = ldgTotal
	counts["ldg_wide"] = ldgWide
	counts["ldg_narrow"] = ldgNarrow
	counts["sts"] = stsTotal
	counts["utmaldg"] = utmaldg
	counts["ublkcp"] = ublkcp
	counts["utmastg"] = utmastg
	counts["utmacctl"] = utmacctl
	counts["ffma"] = ffma
	counts["hfma2"] = hfma2
	counts["dfma"] = dfma
	counts["hmma"] = hmma
	counts["imma"] = imma
	counts["bmma"] = bmma
	counts["qmma"] = qmma
	counts["omma"] = omma
	counts["dmma"] = dmma
	counts["wgmma"] = wgmma
	counts["utcmma"] = utcmma
	counts["fp8_fp4_mma"] = fp8fp4
	counts["cluster"] = cluster
	counts["mbar"] = mbar
	counts["ldgsts"] = ldgsts

	rep.WideLoads = ldgWide
	rep.NarrowLoads = ldgNarrow
	rep.TotalLoads = ldgTotal

	pmStarved := opts.PMActivePct != nil && opts.PMTensorPct != nil &&
		*opts.PMActivePct >= featureMinPMSMActive && *opts.PMTensorPct <= featureMaxPMTensorPct
	mathHeavy := totalInsts > 0 && fmaTotal >= featureMinMathInsts &&
		float64(fmaTotal)/float64(totalInsts) >= featureMinMathShare
	largeTile := (opts.SharedMemBytes >= featureMinTMASmem && (ldgTotal > 0 || stsTotal > 0)) ||
		(ldgTotal >= featureMinTMALDG && stsTotal >= featureMinTMASTS)

	pmEvidence := ""
	if pmStarved {
		pmEvidence = fmt.Sprintf(", pm_sm=%.1f%%, pm_tensor=%.1f%%", *opts.PMActivePct, *opts.PMTensorPct)
	}

	for _, feat := range ArchFeatures(base) {
		entry := FeatureEntry{
			Feature: feat,
			Status:  FeatureAvailable,
		}
		switch feat.ID {
		case "tma":
			entry.Count = tmaTotal
			ev := fmt.Sprintf("ldg=%d, sts=%d, utmaldg=%d", ldgTotal, stsTotal, utmaldg)
			if ublkcp > 0 || utmastg > 0 || utmacctl > 0 {
				ev += fmt.Sprintf(", ublkcp=%d, utmastg=%d, utmacctl=%d", ublkcp, utmastg, utmacctl)
			}
			if opts.SharedMemBytes > 0 {
				ev += fmt.Sprintf(", smem=%d", opts.SharedMemBytes)
			}
			entry.Evidence = ev
			switch {
			case tmaTotal > 0:
				entry.Status = FeatureUsed
			case largeTile:
				entry.Status = FeatureUnused
			}

		case "tcgen05":
			entry.Count = utcmma
			entry.Evidence = fmt.Sprintf("ffma=%d, hfma2=%d, dfma=%d, hmma=%d, utcmma=%d%s",
				ffma, hfma2, dfma, warpMMATotal, utcmma, pmEvidence)
			switch {
			case utcmma > 0:
				entry.Status = FeatureUsed
			case mathHeavy || warpMMATotal >= featureMinWarpMMA || (pmStarved && (fmaTotal > 0 || warpMMATotal > 0)):
				entry.Status = FeatureUnused
			}

		case "wgmma":
			entry.Count = wgmma
			entry.Evidence = fmt.Sprintf("ffma=%d, hfma2=%d, dfma=%d, hmma=%d, wgmma=%d%s",
				ffma, hfma2, dfma, warpMMATotal, wgmma, pmEvidence)
			switch {
			case wgmma > 0:
				entry.Status = FeatureUsed
			case mathHeavy || warpMMATotal >= featureMinWarpMMA || (pmStarved && (fmaTotal > 0 || warpMMATotal > 0)):
				entry.Status = FeatureUnused
			}

		case "tensor_mma":
			entry.Count = warpMMATotal
			entry.Evidence = fmt.Sprintf("ffma=%d, hfma2=%d, dfma=%d, hmma=%d%s",
				ffma, hfma2, dfma, warpMMATotal, pmEvidence)
			switch {
			case warpMMATotal > 0:
				entry.Status = FeatureUsed
			case mathHeavy || (pmStarved && fmaTotal > 0):
				entry.Status = FeatureUnused
			}

		case "fp8_fp4_mma":
			entry.Count = fp8fp4
			entry.Evidence = fmt.Sprintf("fp8_fp4_mma=%d", fp8fp4)
			if fp8fp4 > 0 {
				entry.Status = FeatureUsed
			}

		case "clusters_dsmem":
			entry.Count = cluster
			entry.Evidence = fmt.Sprintf("cluster=%d", cluster)
			if cluster > 0 {
				entry.Status = FeatureUsed
			}

		case "mbarrier":
			entry.Count = mbar
			entry.Evidence = fmt.Sprintf("mbar=%d", mbar)
			if mbar > 0 {
				entry.Status = FeatureUsed
			}

		case "cp_async":
			entry.Count = ldgsts
			entry.Evidence = fmt.Sprintf("ldgsts=%d", ldgsts)
			if ldgsts > 0 {
				entry.Status = FeatureUsed
			}

		case "wide_loads":
			entry.Count = ldgWide
			ev := fmt.Sprintf("ldg=%d, ldg_wide=%d, ldg_narrow=%d", ldgTotal, ldgWide, ldgNarrow)
			if ldgNarrow > 0 {
				var narrowParts []string
				if ldgU8 > 0 {
					narrowParts = append(narrowParts, fmt.Sprintf("u8=%d", ldgU8))
				}
				if ldgS8 > 0 {
					narrowParts = append(narrowParts, fmt.Sprintf("s8=%d", ldgS8))
				}
				if ldgU16 > 0 {
					narrowParts = append(narrowParts, fmt.Sprintf("u16=%d", ldgU16))
				}
				if ldgS16 > 0 {
					narrowParts = append(narrowParts, fmt.Sprintf("s16=%d", ldgS16))
				}
				if len(narrowParts) > 0 {
					ev += " (" + strings.Join(narrowParts, ", ") + ")"
				}
			}
			entry.Evidence = ev
			switch {
			case ldgNarrow >= featureMinNarrowLDG && ldgTotal > 0 && ldgNarrow*featureMinNarrowDenom >= ldgTotal:
				entry.Status = FeatureUnused
			case ldgWide > 0:
				entry.Status = FeatureUsed
			}
		}

		rep.Features = append(rep.Features, entry)
		switch entry.Status {
		case FeatureUsed:
			rep.Used = append(rep.Used, entry)
		case FeatureAvailable:
			rep.Available = append(rep.Available, entry)
		case FeatureUnused:
			rep.Unused = append(rep.Unused, entry)
		}
	}

	return rep
}
