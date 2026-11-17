package sass

import (
	"errors"
	"fmt"
	"strings"

	"reflect"
)

// RegionSASSAttribution correlates an [iket.RegionSummary] with
// static SASS instruction counts and local-memory register spill indicators.
type RegionSASSAttribution struct {
	Region          string
	Invocations     int
	TotalDurNs      uint64
	TotalInsts      int
	TensorCoreInsts int // HMMA, IMMA, OMMA, UTMMA, QSPC
	GlobalMemInsts  int // LDG, STG, LDGSTS, UTMALDG
	SharedMemInsts  int // LDS, STS, LDSM
	LocalSpillInsts int // LDL, STL
	BarrierInsts    int // BAR, BSYNC, WARPSYNC, DEPBAR, MEMBAR
	DynamicSpillOps uint64
	BoundClass      string // "spill_bound", "barrier_heavy", "tensor_core", "memory_io", "alu"
}

// GlobalTimerHoistViolation describes a SASS %globaltimer read
// (CS2R/CS2UR/S2R/S2UR SR_GLOBALTIMER*) that ptxas scheduled across or without
// a required ordering barrier (BAR.SYNC, MEMBAR, DEPBAR, WARPSYNC).
type GlobalTimerHoistViolation struct {
	Line        int
	PC          string
	Instruction string
	PrevLine    int
	PrevPC      string
	PrevInst    string
	BarrierLine int
	BarrierPC   string
	BarrierInst string
	Reason      string
}

// GlobalTimerScheduleReport summarizes the %globaltimer (CS2R/CS2UR/S2R/S2UR
// SR_GLOBALTIMER*) and barrier (BAR, MEMBAR, DEPBAR, WARPSYNC) schedule
// observed in a SASS listing.
type GlobalTimerScheduleReport struct {
	TimerReads   int
	BarrierInsts int
	SyncBarriers int // BAR*, WARPSYNC*
	MemBarriers  int // MEMBAR*
	DepBarriers  int // DEPBAR*
	RingCommits  int // ATOMG*, ATOM*, REDG*
	Violations   []GlobalTimerHoistViolation
}

// VerifyGlobalTimerSchedule checks a ptxas/nvdisasm SASS listing of an
// IKET-instrumented kernel or region for CS2R/CS2UR SR_GLOBALTIMER schedule
// hoisting or sinking across BAR.SYNC, MEMBAR, DEPBAR, or WARPSYNC barriers.
//
// Specifically, it verifies that:
//  1. The listing contains at least one SR_GLOBALTIMER read.
//  2. No BAR/DEPBAR/WARPSYNC synchronization barrier precedes the first
//     SR_GLOBALTIMER read in a timed region (start timer sunk below barrier).
//  3. Consecutive SR_GLOBALTIMER sample reads are separated by at least one
//     ordering barrier (BAR, MEMBAR, DEPBAR, or WARPSYNC), preventing ptxas
//     from hoisting a range-end CS2R/CS2UR SR_GLOBALTIMER above the work or
//     barrier it bounds.
//  4. Every BAR/DEPBAR/WARPSYNC barrier is followed by a post-barrier
//     SR_GLOBALTIMER read before the subsequent ring-buffer atomic reservation
//     (ATOMG/ATOM), system fence (MEMBAR.*.SYS), or end of listing (end timer
//     hoisted above barrier).
//  5. No SR_GLOBALTIMER read is sunk between a ring-buffer seal fence
//     (MEMBAR.*.SYS) and its following global seal store (STG).
func VerifyGlobalTimerSchedule(sass string) (GlobalTimerScheduleReport, error) {
	var (
		report             GlobalTimerScheduleReport
		seenFirstTimer     bool
		prevSample         sassInst
		havePrevSample     bool
		barriersSinceTimer int
		pendingSyncBarrier sassInst
		havePendingSync    bool
		lastSysMembar      sassInst
		pendingSealStore   bool
		sealedSinceTimer   bool
	)

	for i, rawLine := range strings.Split(sass, "\n") {
		inst, ok := parseSASSInst(i+1, rawLine)
		if !ok {
			continue
		}

		isSample, isCompanionHi := isGlobalTimerRead(inst)
		if isSample || isCompanionHi {
			if pendingSealStore {
				report.Violations = append(report.Violations, GlobalTimerHoistViolation{
					Line:        inst.line,
					PC:          inst.pc,
					Instruction: inst.text,
					BarrierLine: lastSysMembar.line,
					BarrierPC:   lastSysMembar.pc,
					BarrierInst: lastSysMembar.text,
					Reason:      "timer_sunk_after_seal_membar",
				})
			}
			if isCompanionHi {
				continue
			}

			report.TimerReads++
			if !seenFirstTimer {
				seenFirstTimer = true
			} else if havePrevSample && barriersSinceTimer == 0 {
				report.Violations = append(report.Violations, GlobalTimerHoistViolation{
					Line:        inst.line,
					PC:          inst.pc,
					Instruction: inst.text,
					PrevLine:    prevSample.line,
					PrevPC:      prevSample.pc,
					PrevInst:    prevSample.text,
					Reason:      "unseparated_timer_pair",
				})
			}
			prevSample = inst
			havePrevSample = true
			barriersSinceTimer = 0
			havePendingSync = false
			sealedSinceTimer = false
			continue
		}

		if isOrderingBarrier(inst) {
			report.BarrierInsts++
			if isSyncBarrier(inst) {
				report.SyncBarriers++
			}
			if isMemBarrier(inst) {
				report.MemBarriers++
			}
			if isDepBarrier(inst) {
				report.DepBarriers++
			}

			if isSyncBarrier(inst) || isDepBarrier(inst) {
				if !seenFirstTimer {
					report.Violations = append(report.Violations, GlobalTimerHoistViolation{
						Line:        inst.line,
						PC:          inst.pc,
						Instruction: inst.text,
						BarrierLine: inst.line,
						BarrierPC:   inst.pc,
						BarrierInst: inst.text,
						Reason:      "start_timer_sunk_below_barrier",
					})
				} else if !(sealedSinceTimer && isRegisterMaskWarpSync(inst)) {
					pendingSyncBarrier = inst
					havePendingSync = true
					sealedSinceTimer = false
				}
			}

			if isSysMemBarrier(inst) {
				if havePendingSync {
					report.Violations = append(report.Violations, GlobalTimerHoistViolation{
						Line:        inst.line,
						PC:          inst.pc,
						Instruction: inst.text,
						PrevLine:    prevSample.line,
						PrevPC:      prevSample.pc,
						PrevInst:    prevSample.text,
						BarrierLine: pendingSyncBarrier.line,
						BarrierPC:   pendingSyncBarrier.pc,
						BarrierInst: pendingSyncBarrier.text,
						Reason:      "end_timer_hoisted_above_barrier",
					})
					havePendingSync = false
				}
				lastSysMembar = inst
				pendingSealStore = true
			}

			if seenFirstTimer {
				barriersSinceTimer++
			}
			continue
		}

		if isRingCommitAtomic(inst) {
			report.RingCommits++
			if havePendingSync {
				report.Violations = append(report.Violations, GlobalTimerHoistViolation{
					Line:        inst.line,
					PC:          inst.pc,
					Instruction: inst.text,
					PrevLine:    prevSample.line,
					PrevPC:      prevSample.pc,
					PrevInst:    prevSample.text,
					BarrierLine: pendingSyncBarrier.line,
					BarrierPC:   pendingSyncBarrier.pc,
					BarrierInst: pendingSyncBarrier.text,
					Reason:      "end_timer_hoisted_above_barrier",
				})
				havePendingSync = false
			}
			continue
		}

		if pendingSealStore && isGlobalStore(inst) {
			pendingSealStore = false
			sealedSinceTimer = true
		}
	}

	if report.TimerReads == 0 {
		return report, errors.New("cudalowering: SASS contains no CS2R/S2R SR_GLOBALTIMER instructions")
	}
	if havePendingSync {
		report.Violations = append(report.Violations, GlobalTimerHoistViolation{
			Line:        pendingSyncBarrier.line,
			PC:          pendingSyncBarrier.pc,
			Instruction: pendingSyncBarrier.text,
			PrevLine:    prevSample.line,
			PrevPC:      prevSample.pc,
			PrevInst:    prevSample.text,
			BarrierLine: pendingSyncBarrier.line,
			BarrierPC:   pendingSyncBarrier.pc,
			BarrierInst: pendingSyncBarrier.text,
			Reason:      "end_timer_hoisted_above_barrier",
		})
	}
	if len(report.Violations) > 0 {
		v := report.Violations[0]
		return report, fmt.Errorf("cudalowering: SR_GLOBALTIMER schedule violation (%s) at %s (%s)", v.Reason, v.PC, v.Instruction)
	}
	return report, nil
}

// AttributeRegionSASS correlates the summarized regions of trace with static
// SASS snippets in regionSASS, counting instruction categories and dynamic
// local-memory register spill operations and classifying each region's bound.
// Returned attributions are ordered lexicographically by Region.
func AttributeRegionSASS[T interface {
	Validate() error
	SummarizeRegions() ([]S, error)
}, S any](trace T, regionSASS map[string]string) ([]RegionSASSAttribution, error) {
	rv := reflect.ValueOf(trace)
	if !rv.IsValid() || (rv.Kind() == reflect.Pointer && rv.IsNil()) {
		return nil, errors.New("cudalowering: nil IKET trace")
	}
	if err := trace.Validate(); err != nil {
		return nil, fmt.Errorf("cudalowering: %w", err)
	}
	if len(regionSASS) == 0 {
		return nil, errors.New("cudalowering: empty regionSASS map")
	}

	summaries, err := trace.SummarizeRegions()
	if err != nil {
		return nil, fmt.Errorf("cudalowering: %w", err)
	}

	out := make([]RegionSASSAttribution, 0, len(summaries))
	for _, s := range summaries {
		sv := reflect.ValueOf(s)
		if sv.Kind() == reflect.Pointer {
			sv = sv.Elem()
		}
		name := sv.FieldByName("Name").String()
		sassStr, ok := regionSASS[name]
		if !ok {
			continue
		}
		invocations := int(sv.FieldByName("Ranges").Int())
		if invocations == 0 {
			invocations = int(sv.FieldByName("Markers").Int())
		}
		totalDurNs := sv.FieldByName("TotalDurNs").Uint()
		attr, err := scanRegionSASS(name, invocations, totalDurNs, sassStr)
		if err != nil {
			return nil, err
		}
		out = append(out, attr)
	}
	if len(out) == 0 {
		return nil, errors.New("cudalowering: no trace regions matched regionSASS")
	}
	return out, nil
}

func scanRegionSASS(region string, invocations int, totalDurNs uint64, sass string) (RegionSASSAttribution, error) {
	attr := RegionSASSAttribution{
		Region:      region,
		Invocations: invocations,
		TotalDurNs:  totalDurNs,
	}

	for _, rawLine := range strings.Split(sass, "\n") {
		op, ok := extractSASSMnemonic(rawLine)
		if !ok {
			continue
		}
		attr.TotalInsts++
		switch {
		case isSASSTensorCore(op):
			attr.TensorCoreInsts++
		case isSASSGlobalMem(op):
			attr.GlobalMemInsts++
		case isSASSSharedMem(op):
			attr.SharedMemInsts++
		case isSASSLocalSpill(op):
			attr.LocalSpillInsts++
		case isSASSBarrier(op):
			attr.BarrierInsts++
		}
	}
	if attr.TotalInsts == 0 {
		return RegionSASSAttribution{}, fmt.Errorf("cudalowering: region %q has no SASS instructions", region)
	}
	if rep, err := VerifyGlobalTimerSchedule(sass); rep.TimerReads > 0 && err != nil {
		return RegionSASSAttribution{}, fmt.Errorf("cudalowering: region %q: %w", region, err)
	}

	attr.DynamicSpillOps = uint64(attr.LocalSpillInsts) * uint64(attr.Invocations)
	attr.BoundClass = classifyRegionBound(attr)
	return attr, nil
}

func extractSASSMnemonic(rawLine string) (string, bool) {
	line := strings.TrimSpace(rawLine)
	if i := strings.Index(line, "//"); i >= 0 {
		line = strings.TrimSpace(line[:i])
	}
	for strings.HasPrefix(line, "/*") {
		end := strings.Index(line[2:], "*/")
		if end < 0 {
			return "", false
		}
		line = strings.TrimSpace(line[2+end+2:])
	}
	if i := strings.Index(line, "/*"); i >= 0 {
		line = strings.TrimSpace(line[:i])
	}
	line = strings.TrimSpace(strings.TrimSuffix(line, ";"))
	if line == "" || strings.HasPrefix(line, ".") || strings.HasSuffix(line, ":") ||
		strings.HasPrefix(line, "-") || strings.HasPrefix(line, "=") || strings.HasPrefix(line, "Function") {
		return "", false
	}
	fields := strings.Fields(line)
	if len(fields) > 0 && strings.HasPrefix(fields[0], "@") {
		fields = fields[1:]
	}
	if len(fields) == 0 {
		return "", false
	}
	op := strings.ToUpper(fields[0])
	if strings.HasPrefix(op, ".") || strings.HasSuffix(op, ":") {
		return "", false
	}
	mnemonic, _, _ := strings.Cut(op, ".")
	return mnemonic, mnemonic != ""
}

func isSASSTensorCore(mnemonic string) bool {
	switch mnemonic {
	case "HMMA", "IMMA", "OMMA", "UTMMA", "QSPC", "QMMA", "DMMA", "BMMA":
		return true
	default:
		return strings.HasPrefix(mnemonic, "UTMMA")
	}
}

func isSASSGlobalMem(mnemonic string) bool {
	switch mnemonic {
	case "LDG", "STG", "LDGSTS", "UTMALDG", "UTMASTG":
		return true
	default:
		return false
	}
}

func isSASSSharedMem(mnemonic string) bool {
	switch mnemonic {
	case "LDS", "STS", "LDSM", "STSM":
		return true
	default:
		return false
	}
}

func isSASSLocalSpill(mnemonic string) bool {
	return mnemonic == "LDL" || mnemonic == "STL"
}

func isSASSBarrier(mnemonic string) bool {
	switch mnemonic {
	case "BAR", "BSYNC", "WARPSYNC", "DEPBAR", "MEMBAR":
		return true
	default:
		return false
	}
}

type sassInst struct {
	line      int
	pc        string
	predicate string
	opcode    string
	mnemonic  string
	operands  string
	text      string
}

func parseSASSInst(lineNum int, rawLine string) (sassInst, bool) {
	line := strings.TrimSpace(rawLine)
	if i := strings.Index(line, "//"); i >= 0 {
		line = strings.TrimSpace(line[:i])
	}
	var pc string
	for strings.HasPrefix(line, "/*") {
		end := strings.Index(line[2:], "*/")
		if end < 0 {
			return sassInst{}, false
		}
		comment := strings.TrimSpace(line[2 : 2+end])
		if pc == "" && isHexToken(comment) {
			pc = "0x" + strings.TrimPrefix(strings.ToLower(comment), "0x")
		}
		line = strings.TrimSpace(line[2+end+2:])
	}
	if i := strings.Index(line, "/*"); i >= 0 {
		line = strings.TrimSpace(line[:i])
	}
	line = strings.TrimSpace(strings.TrimSuffix(line, ";"))
	if line == "" || strings.HasPrefix(line, ".") || strings.HasSuffix(line, ":") ||
		strings.HasPrefix(line, "-") || strings.HasPrefix(line, "=") || strings.HasPrefix(line, "Function") {
		return sassInst{}, false
	}
	fields := strings.Fields(line)
	var pred string
	if len(fields) > 0 && strings.HasPrefix(fields[0], "@") {
		pred = fields[0]
		fields = fields[1:]
	}
	if len(fields) == 0 {
		return sassInst{}, false
	}
	op := strings.ToUpper(fields[0])
	if strings.HasPrefix(op, ".") || strings.HasSuffix(op, ":") {
		return sassInst{}, false
	}
	mnemonic, _, _ := strings.Cut(op, ".")
	if mnemonic == "" {
		return sassInst{}, false
	}
	operands := strings.TrimSpace(strings.Join(fields[1:], " "))
	if pc == "" {
		pc = fmt.Sprintf("line:%d", lineNum)
	}
	text := op
	if operands != "" {
		text += " " + operands
	}
	if pred != "" {
		text = pred + " " + text
	}
	return sassInst{
		line:      lineNum,
		pc:        pc,
		predicate: pred,
		opcode:    op,
		mnemonic:  mnemonic,
		operands:  operands,
		text:      text,
	}, true
}

func isHexToken(s string) bool {
	s = strings.TrimPrefix(strings.ToLower(s), "0x")
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

func isGlobalTimerRead(inst sassInst) (isSample, isCompanionHi bool) {
	switch inst.mnemonic {
	case "CS2R", "CS2UR", "S2R", "S2UR":
	default:
		return false, false
	}
	up := strings.ToUpper(inst.operands)
	if !strings.Contains(up, "SR_GLOBALTIMER") {
		return false, false
	}
	if strings.Contains(up, "SR_GLOBALTIMERHI") || strings.Contains(up, "SR_GLOBALTIMER_HI") {
		return false, true
	}
	return true, false
}

func isSyncBarrier(inst sassInst) bool {
	return inst.mnemonic == "BAR" || inst.mnemonic == "WARPSYNC"
}

// isRegisterMaskWarpSync reports whether inst is a dynamic register-mask
// WARPSYNC instruction (such as WARPSYNC R20 on sm_89 or WARPSYNC.COLLECTIVE
// R25, (.L_x_198) on sm_121a) emitted by ptxas for __syncwarp(mask) active-lane
// reconvergence after a single-leader ring-buffer write, as opposed to an
// all-lanes stage barrier (WARPSYNC.ALL or WARPSYNC 0xffffffff).
func isRegisterMaskWarpSync(inst sassInst) bool {
	if inst.mnemonic != "WARPSYNC" || strings.Contains(inst.opcode, ".ALL") {
		return false
	}
	firstOp := strings.TrimSpace(inst.operands)
	if comma := strings.IndexByte(firstOp, ','); comma >= 0 {
		firstOp = strings.TrimSpace(firstOp[:comma])
	}
	up := strings.ToUpper(firstOp)
	if up == "RZ" || up == "URZ" {
		return false
	}
	if strings.HasPrefix(up, "UR") {
		return len(up) > 2 && up[2] >= '0' && up[2] <= '9'
	}
	if strings.HasPrefix(up, "R") {
		return len(up) > 1 && up[1] >= '0' && up[1] <= '9'
	}
	return false
}

// isDepBarrier reports whether inst is a SASS DEPBAR instruction. Note that
// DEPBAR is a per-warp scoreboard wait (waiting for asynchronous memory or math
// pipe completion) rather than a cross-thread CTA barrier; counting it as a
// barrier here makes the hoist check conservatively stricter.
func isDepBarrier(inst sassInst) bool {
	return inst.mnemonic == "DEPBAR"
}

func isMemBarrier(inst sassInst) bool {
	return inst.mnemonic == "MEMBAR"
}

func isSysMemBarrier(inst sassInst) bool {
	return inst.mnemonic == "MEMBAR" && (strings.Contains(inst.opcode, ".SYS") || strings.Contains(inst.opcode, ".ALL"))
}

func isOrderingBarrier(inst sassInst) bool {
	return isSyncBarrier(inst) || isDepBarrier(inst) || isMemBarrier(inst)
}

func isRingCommitAtomic(inst sassInst) bool {
	switch inst.mnemonic {
	case "ATOMG", "ATOM", "REDG":
		return true
	default:
		return false
	}
}

func isGlobalStore(inst sassInst) bool {
	return inst.mnemonic == "STG" || inst.mnemonic == "UTMASTG"
}

func classifyRegionBound(attr RegionSASSAttribution) string {
	memInsts := attr.GlobalMemInsts + attr.SharedMemInsts
	aluInsts := attr.TotalInsts - attr.TensorCoreInsts - memInsts - attr.LocalSpillInsts - attr.BarrierInsts
	switch {
	case attr.LocalSpillInsts > 0:
		return "spill_bound"
	case attr.BarrierInsts > 0 && attr.BarrierInsts >= attr.TensorCoreInsts && attr.BarrierInsts >= memInsts &&
		(attr.BarrierInsts >= aluInsts || attr.BarrierInsts*3 >= attr.TotalInsts):
		return "barrier_heavy"
	case attr.TensorCoreInsts > 0 && attr.TensorCoreInsts >= memInsts:
		return "tensor_core"
	case memInsts > 0 && memInsts >= aluInsts:
		return "memory_io"
	default:
		return "alu"
	}
}
