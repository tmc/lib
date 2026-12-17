package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudaview"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

// DiffWebOptions configures the differential web viewer server or HTML exporter.
type DiffWebOptions struct {
	BaseFile      string
	TargetFile    string
	KernelFilter  string
	HTTPAddr      string
	HTMLOut       string
	NoBrowser     bool
	Limits        cudaprof.Limits
	Writer        io.Writer
	BaseProfile   viewProfilePaths
	TargetProfile viewProfilePaths
}

func runDiffWeb(opts DiffWebOptions) error {
	if opts.Writer == nil {
		opts.Writer = os.Stdout
	}
	data, err := buildProfiledDiffViewData(opts.BaseFile, opts.TargetFile, opts.KernelFilter, opts.Limits, opts.BaseProfile, opts.TargetProfile)
	if err != nil {
		return fmt.Errorf("diff view: %w", err)
	}

	// Static HTML export mode
	if opts.HTMLOut != "" {
		var buf bytes.Buffer
		if err := cudaview.RenderDiff(&buf, data); err != nil {
			return fmt.Errorf("diff view: render HTML: %w", err)
		}
		if opts.HTMLOut == "-" || opts.HTMLOut == "stdout" {
			_, err := opts.Writer.Write(buf.Bytes())
			return err
		}
		if err := os.WriteFile(opts.HTMLOut, buf.Bytes(), 0644); err != nil {
			return fmt.Errorf("diff view: write HTML output: %w", err)
		}
		fmt.Fprintf(opts.Writer, "Wrote differential report to %s (%d bytes)\n", opts.HTMLOut, buf.Len())
		return nil
	}

	// Interactive HTTP Server mode
	if opts.HTTPAddr == "" {
		opts.HTTPAddr = "127.0.0.1:8088"
	}
	handler := newDiffServerHandler(data)
	listener, err := net.Listen("tcp", opts.HTTPAddr)
	if err != nil {
		return fmt.Errorf("diff view: listen on %s: %w", opts.HTTPAddr, err)
	}
	defer listener.Close()

	_, port, _ := net.SplitHostPort(listener.Addr().String())
	if port == "" {
		port = listener.Addr().String()
	}
	url := fmt.Sprintf("http://127.0.0.1:%s", port)
	fmt.Fprintf(opts.Writer, "Serving differential web view at %s\n", url)
	fmt.Fprintf(opts.Writer, "Comparing: %s vs %s\n", opts.BaseFile, opts.TargetFile)
	fmt.Fprintf(opts.Writer, "Press Ctrl+C to stop.\n")

	if !opts.NoBrowser {
		openBrowser(url)
	}

	server := &http.Server{
		Handler:      handler,
		ReadTimeout:  15 * time.Second,
		WriteTimeout: 15 * time.Second,
	}
	return server.Serve(listener)
}

func buildDiffViewData(baseFile, targetFile, kernelFilter string, limits cudaprof.Limits) (*cudaview.DiffViewData, error) {
	return buildProfiledDiffViewData(baseFile, targetFile, kernelFilter, limits, viewProfilePaths{}, viewProfilePaths{})
}

func buildProfiledDiffViewData(baseFile, targetFile, kernelFilter string, limits cudaprof.Limits, basePaths, targetPaths viewProfilePaths) (*cudaview.DiffViewData, error) {
	baseAbs, err := filepath.Abs(baseFile)
	if err != nil {
		return nil, fmt.Errorf("resolve base path: %w", err)
	}
	targetAbs, err := filepath.Abs(targetFile)
	if err != nil {
		return nil, fmt.Errorf("resolve target path: %w", err)
	}

	baseCap, baseCapErr := readCapturePathLimits(baseAbs, limits)
	targetCap, targetCapErr := readCapturePathLimits(targetAbs, limits)
	if strings.HasSuffix(baseAbs, ".pprof") && baseCapErr != nil {
		return nil, fmt.Errorf("read base capture %s: %w", baseFile, baseCapErr)
	}
	if strings.HasSuffix(targetAbs, ".pprof") && targetCapErr != nil {
		return nil, fmt.Errorf("read target capture %s: %w", targetFile, targetCapErr)
	}

	var baseDisasm *sass.Disassembly
	if baseCap != nil {
		baseDisasm, _ = capturefiles.Pressure(baseCap)
	}
	if baseDisasm == nil {
		baseDisasm, err = loadRetainedDisassembly(baseCap, baseAbs, limits)
		if err != nil {
			return nil, fmt.Errorf("load base disassembly %s: %w", baseFile, err)
		}
	}

	var targetDisasm *sass.Disassembly
	if targetCap != nil {
		targetDisasm, _ = capturefiles.Pressure(targetCap)
	}
	if targetDisasm == nil {
		targetDisasm, err = loadRetainedDisassembly(targetCap, targetAbs, limits)
		if err != nil {
			return nil, fmt.Errorf("load target disassembly %s: %w", targetFile, err)
		}
	}

	diff, err := sass.Diff(baseDisasm, targetDisasm)
	if err != nil {
		return nil, fmt.Errorf("cudasass diff: %w", err)
	}

	// Code with a refused source binding can still be compared by instruction.
	baseStalls, baseFusion := extractSASSStallMap(baseCap, nil)
	targetStalls, targetFusion := extractSASSStallMap(targetCap, nil)

	baseMap, baseVerdict, err := readViewProfile(basePaths)
	if err != nil {
		return nil, fmt.Errorf("base: %w", err)
	}
	targetMap, targetVerdict, err := readViewProfile(targetPaths)
	if err != nil {
		return nil, fmt.Errorf("candidate: %w", err)
	}
	for _, side := range []struct {
		name    string
		disasm  *sass.Disassembly
		cap     *cudaprof.Capture
		profile *stallmap.Map
		verdict *limiter.Verdict
		stalls  **sassStallMap
	}{
		{"base", baseDisasm, baseCap, baseMap, baseVerdict, &baseStalls},
		{"candidate", targetDisasm, targetCap, targetMap, targetVerdict, &targetStalls},
	} {
		if side.verdict != nil {
			if _, err := exactDiffFunction(side.disasm, side.verdict.Kernel); err != nil {
				return nil, fmt.Errorf("%s limiter: %w", side.name, err)
			}
		}
		if side.profile != nil {
			overlay, err := externalDiffStalls(side.cap, side.disasm, side.profile)
			if err != nil {
				return nil, fmt.Errorf("%s stallmap: %w", side.name, err)
			}
			if current := *side.stalls; current != nil {
				kernel := side.profile.Kernel
				current.byKernelPC[kernel] = overlay.byKernelPC[kernel]
				current.kernelTotals[kernel] = overlay.kernelTotals[kernel]
				current.hasStalls = current.hasStalls || overlay.hasStalls
			} else {
				*side.stalls = overlay
			}
		}
	}

	basePressure := extractPressureMap(baseDisasm)
	targetPressure := extractPressureMap(targetDisasm)

	data := &cudaview.DiffViewData{
		Title:           fmt.Sprintf("Differential SASS Profile Viewer: %s vs %s", filepath.Base(baseFile), filepath.Base(targetFile)),
		BaseCapture:     filepath.Base(baseFile),
		TargetCapture:   filepath.Base(targetFile),
		KernelRows:      make(map[string][]cudaview.DiffRow),
		KernelSummaries: make(map[string]cudaview.DiffSummary),
	}

	data.BaseLimiter, data.TargetLimiter = baseVerdict, targetVerdict
	if baseVerdict != nil && targetVerdict != nil {
		data.LimiterComparison, err = limiter.Compare([]*limiter.Verdict{baseVerdict}, []*limiter.Verdict{targetVerdict})
		if err != nil {
			return nil, fmt.Errorf("compare limiter verdicts: %w", err)
		}
	}

	baseSpills, _ := captureSpills(baseCap, baseFusion != nil)
	targetSpills, tiers := captureSpills(targetCap, targetFusion != nil)
	if targetMap != nil && !slices.ContainsFunc(tiers, func(t cudaview.PipelineTier) bool { return t.Language == "sass" }) {
		// Standalone SASS paths already have a verified instruction binding.
		// No source listing was retained with them.
		tiers = nil
	}
	if targetMap != nil && len(tiers) > 0 {
		if err := cudaview.BindStallmap(tiers, targetMap); err != nil {
			return nil, fmt.Errorf("candidate source stallmap: %w", err)
		}
	}

	data.AddedSpills = make([]cudaview.SpillDelta, 0)
	if targetMap != nil || slices.ContainsFunc(tiers, func(t cudaview.PipelineTier) bool { return t.Language == "mlir-raw" }) {
		for _, tier := range tiers {
			if tier.Language != "sass" {
				data.SpillContext = append(data.SpillContext, tier)
			}
		}
	}

	for _, fd := range diff.Functions {
		data.Kernels = append(data.Kernels, fd.Name)
		rows := alignInstructions(fd, baseStalls, targetStalls, basePressure, targetPressure)
		baseMeasured := baseMap != nil && fd.Name == baseMap.Kernel
		targetMeasured := targetMap != nil && fd.Name == targetMap.Kernel
		if baseMeasured || targetMeasured {
			comparable := baseMeasured && targetMeasured && baseMap.TotalSamples > 0 && targetMap.TotalSamples > 0
			for i := range rows {
				row := &rows[i]
				row.StallDeltaKnown = comparable
				if !comparable {
					row.StallDelta, row.StallReason, row.StallSummary = 0, "", ""
				} else if row.StallSummary == "" {
					row.StallSummary = "0.0 pp"
				} else {
					row.StallSummary = strings.TrimSuffix(row.StallSummary, "%") + " pp"
				}
			}
			if comparable {
				bindDiffSourceStalls(tiers, targetSpills, fd.Name, rows)
			}
		}
		newSpills := bindDiffSpills(rows, fd.Name, baseSpills, targetSpills)
		data.AddedSpills = append(data.AddedSpills, summarizeAddedSpills(fd.Name, rows)...)
		data.KernelRows[fd.Name] = rows

		kSum := buildKernelSummary(fd, baseCap, targetCap)
		kSum.NewSpillSites = newSpills
		data.KernelSummaries[fd.Name] = kSum
	}

	if len(data.Kernels) == 0 {
		return nil, errors.New("no GPU kernels found in disassembly diff")
	}

	if kernelFilter == "" {
		switch {
		case targetMap != nil:
			kernelFilter = targetMap.Kernel
		case targetVerdict != nil:
			kernelFilter = targetVerdict.Kernel
		case baseMap != nil:
			kernelFilter = baseMap.Kernel
		case baseVerdict != nil:
			kernelFilter = baseVerdict.Kernel
		}
	}
	if kernelFilter != "" {
		found := false
		for _, k := range data.Kernels {
			if k == kernelFilter {
				found = true
				break
			}
		}
		if !found {
			return nil, fmt.Errorf("kernel %q not found in disassembly", kernelFilter)
		}
		data.ActiveKernel = kernelFilter
	} else {
		data.ActiveKernel = data.Kernels[0]
	}

	data.ActiveRows = data.KernelRows[data.ActiveKernel]
	data.Summary = buildOverallSummary(diff, baseCap, targetCap, data.ActiveKernel)
	data.Summary.NewSpillSites = data.KernelSummaries[data.ActiveKernel].NewSpillSites

	data.SampleEvidence.Add("Base", baseCap)
	data.SampleEvidence.Add("Candidate", targetCap)
	return data, nil
}

func externalDiffStalls(cap *cudaprof.Capture, disasm *sass.Disassembly, m *stallmap.Map) (*sassStallMap, error) {
	fn, err := exactDiffFunction(disasm, m.Kernel)
	if err != nil {
		return nil, err
	}
	if cap != nil && len(cap.Modules) > 0 {
		// Diff's disassembly is the capture's selected Code, not every
		// retained module. A digest from another module does not identify it.
		local := *cap
		local.Modules = nil
		cap = &local
	}
	if _, err := verifyStallmapCubin(cap, m); err != nil {
		return nil, err
	}
	if m.TotalSamples > math.MaxInt64 {
		return nil, fmt.Errorf("sample count for %q exceeds the report limit", m.Kernel)
	}
	byPC := make(map[uint64]*pcStallInfo)
	opcode := make(map[uint64]string, len(fn.Instructions))
	for _, inst := range fn.Instructions {
		opcode[inst.Address] = inst.Opcode
	}
	for _, pc := range m.PCs {
		// Missing opcodes describe offsets absent from the disassembly.
		if pc.Opcode == "" {
			continue
		}
		address := fn.BaseAddress + pc.Offset
		if address < fn.BaseAddress || !strings.EqualFold(opcode[address], pc.Opcode) {
			return nil, fmt.Errorf("kernel %q PC %#x opcode %q differs from retained SASS", m.Kernel, pc.Offset, pc.Opcode)
		}
		info := &pcStallInfo{breakdown: make(map[string]int64)}
		for reason, count := range pc.Stalls {
			if reason != "selected" {
				info.breakdown[reason] = int64(count)
				info.totalStalls += int64(count)
			}
		}
		byPC[address] = info
	}
	return &sassStallMap{
		hasStalls:    m.TotalSamples != 0,
		byKernelPC:   map[string]map[uint64]*pcStallInfo{m.Kernel: byPC},
		kernelTotals: map[string]int64{m.Kernel: int64(m.TotalSamples)},
	}, nil
}

// bindDiffSourceStalls maps aligned instruction deltas to retained candidate
// sources. A deleted instruction has no candidate source. An ambiguous MLIR
// trace is left untouched rather than multiplying the same samples.
func bindDiffSourceStalls(tiers []cudaview.PipelineTier, index *cudaview.SpillIndex, kernel string, rows []cudaview.DiffRow) {
	ptx := make(map[int]float64)
	raw := make(map[int]float64)
	for _, row := range rows {
		inst := row.Candidate
		if !row.StallDeltaKnown || inst == nil {
			continue
		}
		if inst.StallPct == 0 && (row.Base == nil || row.Base.StallPct == 0) {
			continue
		}
		trace := index.Trace(kernel, sass.Instruction{Address: inst.Address, PTXLine: inst.PTXLine, SourceFile: inst.SourceFile, SourceLine: inst.SourceLine})
		for _, line := range trace.PTXLines {
			ptx[line] += row.StallDelta
		}
		if len(trace.Origins) == 1 {
			raw[trace.Origins[0].RawLine] += row.StallDelta
		}
	}
	for _, tier := range tiers {
		for i := range tier.Lines {
			line := &tier.Lines[i]
			switch tier.Language {
			case "ptx":
				if delta, ok := ptx[line.Num]; ok && line.Kernel == kernel {
					line.StallDelta = &delta
				}
			case "mlir-raw", "mlir-clean":
				if delta, ok := raw[line.RawLine]; ok {
					line.StallDelta = &delta
				}
			}
		}
	}
}

func alignInstructions(fd sass.FunctionDiff, baseStalls, targetStalls *sassStallMap, basePressure, targetPressure map[string]map[uint64]sass.RegisterPressure) []cudaview.DiffRow {
	var rows []cudaview.DiffRow
	rowNum := 1

	var hunkDeletes []*sass.Instruction
	var hunkAdds []*sass.Instruction

	flush := func() {
		if len(hunkDeletes) == 0 && len(hunkAdds) == 0 {
			return
		}
		dLen := len(hunkDeletes)
		aLen := len(hunkAdds)
		common := min(dLen, aLen)

		// Pair 1:1 as modifications
		for i := 0; i < common; i++ {
			bInst := convertInstruction(hunkDeletes[i], fd.Name, baseStalls, basePressure)
			cInst := convertInstruction(hunkAdds[i], fd.Name, targetStalls, targetPressure)
			sDelta, sReason, sSummary := computeStallDelta(bInst, cInst)
			hasSpill := (bInst != nil && bInst.IsLocalMemory) || (cInst != nil && cInst.IsLocalMemory)

			rows = append(rows, cudaview.DiffRow{
				Num:            rowNum,
				Type:           cudaview.DiffRowModify,
				Base:           bInst,
				Candidate:      cInst,
				StallDelta:     sDelta,
				StallReason:    sReason,
				StallSummary:   sSummary,
				HasLocalMemory: hasSpill,
			})
			rowNum++
		}

		// Remaining deletions
		for i := common; i < dLen; i++ {
			bInst := convertInstruction(hunkDeletes[i], fd.Name, baseStalls, basePressure)
			sDelta, sReason, sSummary := computeStallDelta(bInst, nil)
			hasSpill := bInst != nil && bInst.IsLocalMemory

			rows = append(rows, cudaview.DiffRow{
				Num:            rowNum,
				Type:           cudaview.DiffRowDelete,
				Base:           bInst,
				StallDelta:     sDelta,
				StallReason:    sReason,
				StallSummary:   sSummary,
				HasLocalMemory: hasSpill,
			})
			rowNum++
		}

		// Remaining additions
		for i := common; i < aLen; i++ {
			cInst := convertInstruction(hunkAdds[i], fd.Name, targetStalls, targetPressure)
			sDelta, sReason, sSummary := computeStallDelta(nil, cInst)
			hasSpill := cInst != nil && cInst.IsLocalMemory

			rows = append(rows, cudaview.DiffRow{
				Num:            rowNum,
				Type:           cudaview.DiffRowAdd,
				Candidate:      cInst,
				StallDelta:     sDelta,
				StallReason:    sReason,
				StallSummary:   sSummary,
				HasLocalMemory: hasSpill,
			})
			rowNum++
		}

		hunkDeletes = hunkDeletes[:0]
		hunkAdds = hunkAdds[:0]
	}

	for _, c := range fd.Changes {
		switch c.Op {
		case sass.DiffMatch:
			flush()
			bInst := convertInstruction(c.Base, fd.Name, baseStalls, basePressure)
			cInst := convertInstruction(c.Target, fd.Name, targetStalls, targetPressure)
			sDelta, sReason, sSummary := computeStallDelta(bInst, cInst)
			hasSpill := (bInst != nil && bInst.IsLocalMemory) || (cInst != nil && cInst.IsLocalMemory)

			rows = append(rows, cudaview.DiffRow{
				Num:            rowNum,
				Type:           cudaview.DiffRowMatch,
				Base:           bInst,
				Candidate:      cInst,
				StallDelta:     sDelta,
				StallReason:    sReason,
				StallSummary:   sSummary,
				HasLocalMemory: hasSpill,
			})
			rowNum++
		case sass.DiffDelete:
			hunkDeletes = append(hunkDeletes, c.Base)
		case sass.DiffAdd:
			hunkAdds = append(hunkAdds, c.Target)
		}
	}
	flush()

	return rows
}

func convertInstruction(inst *sass.Instruction, kernelName string, stalls *sassStallMap, pressureMap map[string]map[uint64]sass.RegisterPressure) *cudaview.DiffInstruction {
	if inst == nil {
		return nil
	}

	d := &cudaview.DiffInstruction{
		Address:    inst.Address,
		Offset:     fmt.Sprintf("%04x", inst.Address),
		Predicate:  inst.Predicate,
		Opcode:     inst.Opcode,
		Operands:   inst.Operands,
		Raw:        inst.Raw,
		SourceLine: inst.SourceLine,
		SourceFile: inst.SourceFile,
		PTXLine:    inst.PTXLine,
		LiveGPR:    inst.LiveGPR,
		LivePred:   inst.LivePred,
		LiveUGPR:   inst.LiveUGPR,
		LiveUPred:  inst.LiveUPred,
	}

	// Format text
	if inst.Raw != "" {
		d.Text = strings.TrimSpace(inst.Raw)
	} else {
		var sb strings.Builder
		if inst.Predicate != "" {
			sb.WriteString(inst.Predicate)
			sb.WriteString(" ")
		}
		sb.WriteString(inst.Opcode)
		if inst.Operands != "" {
			sb.WriteString(" ")
			sb.WriteString(inst.Operands)
		}
		d.Text = sb.String()
	}

	// Identify register spill
	isSpill, spillType := isLocalMemoryOpcode(inst.Opcode)
	if !isSpill && inst.Raw != "" {
		isSpill, spillType = isLocalMemoryOpcode(inst.Raw)
	}
	d.IsLocalMemory = isSpill
	d.LocalMemoryType = spillType

	// Live register pressure
	liveGPR := inst.LiveGPR
	livePred := inst.LivePred
	liveUGPR := inst.LiveUGPR
	liveUPred := inst.LiveUPred
	if liveGPR == 0 && pressureMap != nil {
		if pKernel, ok := pressureMap[kernelName]; ok {
			if p, ok := pKernel[inst.Address]; ok {
				liveGPR = p.GPR
				livePred = p.Pred
				liveUGPR = p.UGPR
				liveUPred = p.UPred
			}
		}
	}

	if liveGPR > 0 {
		d.LiveGPR = liveGPR
		d.LivePred = livePred
		d.LiveUGPR = liveUGPR
		d.LiveUPred = liveUPred
		d.Pressure = fmt.Sprintf("R:%d", liveGPR)
		if liveUGPR > 0 {
			d.Pressure += fmt.Sprintf(" UR:%d", liveUGPR)
		}
		d.PressureTooltip = fmt.Sprintf("Live Registers: %d GPR, %d PRED, %d UGPR, %d UPRED",
			liveGPR, livePred, liveUGPR, liveUPred)
	}

	// PC stall percentage and breakdown
	if stalls != nil && stalls.hasStalls {
		if info, total := stalls.lookup(kernelName, inst.Address); info != nil && info.totalStalls > 0 && total > 0 {
			pct := float64(info.totalStalls) / float64(total) * 100.0
			d.StallPct = pct
			d.StallBreakdown = make(map[string]float64, len(info.breakdown))
			for r, c := range info.breakdown {
				d.StallBreakdown[r] = float64(c) / float64(total) * 100.0
			}
			d.StallTooltip = formatStallTooltip(pct, d.StallBreakdown, info.totalStalls)
		}
	}

	// Semantic classification
	opBase := strings.ToUpper(strings.Split(inst.Opcode, ".")[0])
	switch opBase {
	case "UTMA", "TMA":
		d.SemanticTag = "tma"
	case "HMMA", "HGMMA", "MMA":
		d.SemanticTag = "mma"
	case "BAR", "DEPBAR":
		d.SemanticTag = "barrier"
	case "IDP4A", "HFMA2":
		d.SemanticTag = "simd"
	case "EXIT", "RET":
		d.SemanticTag = "return"
	case "LDG", "STG", "LDS", "STS", "STL", "LDL", "LDC":
		d.SemanticTag = "memory"
	}

	return d
}

func isLocalMemoryOpcode(op string) (bool, string) {
	kind := cudaview.SpillKind(op)
	return kind != "", kind
}

func captureSpills(cap *cudaprof.Capture, sourceRefused bool) (*cudaview.SpillIndex, []cudaview.PipelineTier) {
	if cap == nil {
		return cudaview.IndexSpills(nil), nil
	}
	var tiers []cudaview.PipelineTier
	if raw, clean := cudaview.MLIRFiles(cap.Files, cap.Code.TileIR); raw != "" && !sourceRefused {
		r, c := cudaview.MLIRListings(raw, string(cap.Files[raw]), clean, string(cap.Files[clean]))
		tiers = append(tiers, r, c)
	}
	if ptx, name, err := capturefiles.PTX(cap); err == nil && !sourceRefused {
		tiers = append(tiers, buildTier("PTX", name, "ptx", string(ptx), nil, "", nil, nil, nil))
	}
	if code, ok := capturefiles.SASS(cap); ok {
		tiers = append(tiers, buildTier("SASS", cap.Code.SASS, "sass", string(code), nil, "", nil, nil, nil))
	}
	cudaview.BindTraceLinks(tiers)
	return cudaview.IndexSpills(tiers), tiers
}

func bindDiffSpills(rows []cudaview.DiffRow, kernel string, baseline, candidate *cudaview.SpillIndex) int {
	remaining := make(map[string]int)
	bind := func(inst *cudaview.DiffInstruction, idx *cudaview.SpillIndex) {
		if inst == nil || !inst.IsLocalMemory {
			return
		}
		trace := idx.Trace(kernel, sass.Instruction{Address: inst.Address, SourceFile: inst.SourceFile, SourceLine: inst.SourceLine, PTXLine: inst.PTXLine})
		inst.SpillTrace = &trace
	}
	for i := range rows {
		row := &rows[i]
		bind(row.Base, baseline)
		bind(row.Candidate, candidate)
		if key := spillSiteKey(row.Base); key != "" {
			remaining[key]++
		}
	}
	// Reserve existing sites for aligned matches before marking insertions.
	for i := range rows {
		row := &rows[i]
		if row.Type == cudaview.DiffRowMatch {
			if key := spillSiteKey(row.Candidate); remaining[key] > 0 {
				remaining[key]--
			}
		}
	}
	added := 0
	for i := range rows {
		row := &rows[i]
		inst := row.Candidate
		if row.Type == cudaview.DiffRowMatch || inst == nil || !inst.IsLocalMemory {
			continue
		}
		key := spillSiteKey(inst)
		if remaining[key] > 0 {
			remaining[key]--
			continue
		}
		if key == "" && row.Base != nil && row.Base.LocalMemoryType == inst.LocalMemoryType {
			continue
		}
		row.NewSpill = true
		added++
	}
	return added
}

// summarizeAddedSpills includes before/after populations at each added
// site. Ambiguous origins stay unresolved and are never multiplied.
func summarizeAddedSpills(kernel string, rows []cudaview.DiffRow) []cudaview.SpillDelta {
	type site struct {
		file      string
		line, raw int
		op        string
	}
	identity := func(i *cudaview.DiffInstruction) (site, int) {
		trace := i.SpillTrace
		if trace != nil && len(trace.Origins) == 1 {
			o := trace.Origins[0]
			if len(o.Source) > 0 {
				return site{o.Source[0].File, o.Source[0].Line, o.RawLine, o.Operation}, o.CleanLine
			}
		}
		if i.SourceFile == "" && trace != nil && len(trace.Frames) > 0 {
			return site{file: trace.Frames[0].File, line: trace.Frames[0].Line}, 0
		}
		return site{file: i.SourceFile, line: i.SourceLine}, 0
	}
	add := func(c *cudaview.SpillCounts, i *cudaview.DiffInstruction) {
		switch i.LocalMemoryType {
		case "STL":
			c.STL++
		case "LDL":
			c.LDL++
		}
		if i.Offset != "" {
			c.SASSOffsets = append(c.SASSOffsets, i.Offset)
		}
		if t := i.SpillTrace; t != nil {
			c.PTXLines = append(c.PTXLines, t.PTXLines...)
			if t.SASSLine > 0 {
				c.SASSLines = append(c.SASSLines, t.SASSLine)
			}
		}
	}
	keys := make(map[site]int)
	beforeKeys := make(map[site]int)
	var out []cudaview.SpillDelta
	for _, row := range rows {
		if !row.NewSpill {
			continue
		}
		k, clean := identity(row.Candidate)
		n, ok := keys[k]
		if !ok {
			n = len(out)
			keys[k] = n
			if k.raw > 0 {
				identity := k
				identity.raw = 0
				if _, ok := beforeKeys[identity]; ok {
					beforeKeys[identity] = -1
				} else {
					beforeKeys[identity] = n
				}
			}
			out = append(out, cudaview.SpillDelta{
				Kernel: kernel, SourceFile: k.file, SourceLine: k.line, RawMLIRLine: k.raw, CleanMLIRLine: clean, MLIROp: k.op,
			})
		}
		add(&out[n].Added, row.Candidate)
	}
	for _, row := range rows {
		if i := row.Base; i != nil && i.IsLocalMemory {
			k, _ := identity(i)
			n, ok := keys[k]
			if !ok && k.raw > 0 {
				k.raw = 0
				n, ok = beforeKeys[k]
			}
			if ok && n >= 0 {
				add(&out[n].Before, i)
			}
		}
		if i := row.Candidate; i != nil && i.IsLocalMemory {
			k, _ := identity(i)
			if n, ok := keys[k]; ok {
				add(&out[n].After, i)
			}
		}
	}

	for i := range out {
		for _, counts := range []*cudaview.SpillCounts{&out[i].Before, &out[i].After, &out[i].Added} {
			slices.Sort(counts.PTXLines)
			counts.PTXLines = slices.Compact(counts.PTXLines)
			slices.Sort(counts.SASSLines)
			counts.SASSLines = slices.Compact(counts.SASSLines)
		}
	}
	return out
}

func spillSiteKey(inst *cudaview.DiffInstruction) string {
	if inst == nil || !inst.IsLocalMemory {
		return ""
	}
	if inst.SpillTrace != nil && len(inst.SpillTrace.Origins) == 1 {
		origin := inst.SpillTrace.Origins[0]
		if len(origin.Source) > 0 {
			point := origin.Source[0]
			return fmt.Sprintf("%s:%s:%d:%s", inst.LocalMemoryType, point.File, point.Line, origin.Operation)
		}
	}
	if inst.SourceFile != "" && inst.SourceLine > 0 {
		return fmt.Sprintf("%s:%s:%d", inst.LocalMemoryType, inst.SourceFile, inst.SourceLine)
	}
	return ""
}

func shortStallReason(reason string) string {
	r := strings.ToLower(reason)
	r = strings.TrimPrefix(r, "stall_")
	switch {
	case strings.Contains(r, "scoreboard"):
		return "scoreboard"
	case strings.Contains(r, "mem") || strings.Contains(r, "memory"):
		return "mem"
	case strings.Contains(r, "barrier") || strings.Contains(r, "sync"):
		return "barrier"
	case strings.Contains(r, "drain"):
		return "drain"
	case strings.Contains(r, "math") || strings.Contains(r, "pipe"):
		return "math"
	case strings.Contains(r, "not_selected"):
		return "not_selected"
	case strings.Contains(r, "tex"):
		return "tex"
	default:
		if len(r) > 12 {
			r = r[:12]
		}
		return r
	}
}

func computeStallDelta(base, cand *cudaview.DiffInstruction) (float64, string, string) {
	var basePct, candPct float64
	if base != nil {
		basePct = base.StallPct
	}
	if cand != nil {
		candPct = cand.StallPct
	}

	if basePct == 0 && candPct == 0 {
		return 0, "", ""
	}

	delta := candPct - basePct

	// Determine dominant shifted reason
	allReasons := make(map[string]bool)
	if base != nil {
		for r := range base.StallBreakdown {
			allReasons[r] = true
		}
	}
	if cand != nil {
		for r := range cand.StallBreakdown {
			allReasons[r] = true
		}
	}

	bestReason := ""
	maxShift := -1.0
	for r := range allReasons {
		var bVal, cVal float64
		if base != nil {
			bVal = base.StallBreakdown[r]
		}
		if cand != nil {
			cVal = cand.StallBreakdown[r]
		}
		diff := math.Abs(cVal - bVal)
		if diff > maxShift || (diff == maxShift && (bestReason == "" || r < bestReason)) {
			maxShift = diff
			bestReason = r
		}
	}

	shortReason := "stall"
	if bestReason != "" {
		shortReason = shortStallReason(bestReason)
	}

	summary := fmt.Sprintf("%s %+.1f%%", shortReason, delta)
	return delta, shortReason, summary
}

func buildKernelSummary(fd sass.FunctionDiff, baseCap, targetCap *cudaprof.Capture) cudaview.DiffSummary {
	sum := cudaview.DiffSummary{
		BaseInstructions:   fd.Architecture.BaseInstructions,
		TargetInstructions: fd.Architecture.TargetInstructions,
		InstructionDelta:   fd.Architecture.InstructionDelta,
		BaseSizeBytes:      fd.Architecture.BaseSizeBytes,
		TargetSizeBytes:    fd.Architecture.TargetSizeBytes,
		TotalSizeDelta:     fd.Architecture.TotalSizeDelta,
		BaseBranches:       fd.Architecture.BaseBranches,
		TargetBranches:     fd.Architecture.TargetBranches,
		BranchDelta:        fd.Architecture.BranchDelta,
		LocalMemoryAdded:   fd.Spills.TotalAdded,
		LocalMemoryRemoved: fd.Spills.TotalRemoved,
		LocalMemoryDelta:   fd.Spills.Delta(),
		Substitutions:      fd.Architecture.Substitutions,
	}

	baseProf := profileOrNil(baseCap)
	targetProf := profileOrNil(targetCap)

	if baseProf != nil && targetProf != nil {
		bTimeIdx := findTimeIndex(baseProf)
		tTimeIdx := findTimeIndex(targetProf)
		if bTimeIdx >= 0 && tTimeIdx >= 0 {
			var bNs, tNs int64
			for _, s := range baseProf.Sample {
				if sampleKernelName(s) == fd.Name {
					bNs += s.Value[bTimeIdx]
				}
			}
			for _, s := range targetProf.Sample {
				if sampleKernelName(s) == fd.Name {
					tNs += s.Value[tTimeIdx]
				}
			}
			if bNs > 0 || tNs > 0 {
				sum.HasDurationMetric = true
				sum.BaseRuntimeUs = float64(bNs) / 1000.0
				sum.TargetRuntimeUs = float64(tNs) / 1000.0
				sum.DurationDeltaUs = sum.TargetRuntimeUs - sum.BaseRuntimeUs
				if tNs > 0 {
					sum.Speedup = float64(bNs) / float64(tNs)
				}
			}
		}

		bSampleIdx := findSampleIndex(baseProf)
		tSampleIdx := findSampleIndex(targetProf)
		if bSampleIdx >= 0 && tSampleIdx >= 0 {
			var bSamples, tSamples, bTotal, tTotal int64
			for _, s := range baseProf.Sample {
				bTotal += s.Value[bSampleIdx]
				if sampleKernelName(s) == fd.Name {
					bSamples += s.Value[bSampleIdx]
				}
			}
			for _, s := range targetProf.Sample {
				tTotal += s.Value[tSampleIdx]
				if sampleKernelName(s) == fd.Name {
					tSamples += s.Value[tSampleIdx]
				}
			}
			sum.HasSampleMetric = true
			sum.BaseSamples = bSamples
			sum.TargetSamples = tSamples
			sum.SampleDelta = tSamples - bSamples
			if bTotal > 0 {
				sum.BaseSampleShare = float64(bSamples) / float64(bTotal) * 100.0
			}
			if tTotal > 0 {
				sum.TargetSampleShare = float64(tSamples) / float64(tTotal) * 100.0
			}
			sum.ShareShift = sum.TargetSampleShare - sum.BaseSampleShare
			if sum.SampleDelta > 0 {
				sum.SampleShiftSummary = fmt.Sprintf("+%d (%d more PC samples)", sum.SampleDelta, sum.SampleDelta)
			} else if sum.SampleDelta < 0 {
				sum.SampleShiftSummary = fmt.Sprintf("%d (%d fewer PC samples)", sum.SampleDelta, -sum.SampleDelta)
			} else {
				sum.SampleShiftSummary = "0 (no shift)"
			}
		}
	}

	// Top stall shifts for this kernel
	if baseCap != nil || targetCap != nil {
		bStalls := collectStallCounts(baseProf, fd.Name)
		tStalls := collectStallCounts(targetProf, fd.Name)
		sum.TopStallShifts = computeTopStallShifts(bStalls, tStalls)
	}

	return sum
}

func buildOverallSummary(diff *sass.DisassemblyDiff, baseCap, targetCap *cudaprof.Capture, activeKernel string) cudaview.DiffSummary {
	sum := cudaview.DiffSummary{
		BaseInstructions:   diff.Architecture.BaseInstructions,
		TargetInstructions: diff.Architecture.TargetInstructions,
		InstructionDelta:   diff.Architecture.InstructionDelta,
		BaseSizeBytes:      diff.Architecture.BaseSizeBytes,
		TargetSizeBytes:    diff.Architecture.TargetSizeBytes,
		TotalSizeDelta:     diff.Architecture.TotalSizeDelta,
		BaseBranches:       diff.Architecture.BaseBranches,
		TargetBranches:     diff.Architecture.TargetBranches,
		BranchDelta:        diff.Architecture.BranchDelta,
		LocalMemoryAdded:   diff.Spills.TotalAdded,
		LocalMemoryRemoved: diff.Spills.TotalRemoved,
		LocalMemoryDelta:   diff.Spills.Delta(),
		Substitutions:      diff.Architecture.Substitutions,
	}

	baseProf := profileOrNil(baseCap)
	targetProf := profileOrNil(targetCap)

	if baseProf != nil && targetProf != nil {
		bTimeIdx := findTimeIndex(baseProf)
		tTimeIdx := findTimeIndex(targetProf)
		if bTimeIdx >= 0 && tTimeIdx >= 0 {
			var bNs, tNs int64
			for _, s := range baseProf.Sample {
				bNs += s.Value[bTimeIdx]
			}
			for _, s := range targetProf.Sample {
				tNs += s.Value[tTimeIdx]
			}
			if bNs > 0 || tNs > 0 {
				sum.HasDurationMetric = true
				sum.BaseRuntimeUs = float64(bNs) / 1000.0
				sum.TargetRuntimeUs = float64(tNs) / 1000.0
				sum.DurationDeltaUs = sum.TargetRuntimeUs - sum.BaseRuntimeUs
				if tNs > 0 {
					sum.Speedup = float64(bNs) / float64(tNs)
				}
			}
		}

		bSampleIdx := findSampleIndex(baseProf)
		tSampleIdx := findSampleIndex(targetProf)
		if bSampleIdx >= 0 && tSampleIdx >= 0 {
			var bSamples, tSamples int64
			for _, s := range baseProf.Sample {
				bSamples += s.Value[bSampleIdx]
			}
			for _, s := range targetProf.Sample {
				tSamples += s.Value[tSampleIdx]
			}
			sum.HasSampleMetric = true
			sum.BaseSamples = bSamples
			sum.TargetSamples = tSamples
			sum.SampleDelta = tSamples - bSamples
			if sum.SampleDelta > 0 {
				sum.SampleShiftSummary = fmt.Sprintf("+%d (%d more PC samples)", sum.SampleDelta, sum.SampleDelta)
			} else if sum.SampleDelta < 0 {
				sum.SampleShiftSummary = fmt.Sprintf("%d (%d fewer PC samples)", sum.SampleDelta, -sum.SampleDelta)
			} else {
				sum.SampleShiftSummary = "0 (no shift)"
			}
		}
	}

	bStalls := collectStallCounts(profileOrNil(baseCap), "")
	tStalls := collectStallCounts(profileOrNil(targetCap), "")
	sum.TopStallShifts = computeTopStallShifts(bStalls, tStalls)

	return sum
}

func profileOrNil(cap *cudaprof.Capture) *profile.Profile {
	if cap != nil {
		return cap.Profile
	}
	return nil
}

func computeTopStallShifts(bStalls, tStalls map[string]int64) []cudaview.StallShiftSummary {
	allReasons := make(map[string]bool)
	for r := range bStalls {
		allReasons[r] = true
	}
	for r := range tStalls {
		allReasons[r] = true
	}

	var shifts []cudaview.StallShiftSummary
	for r := range allReasons {
		b := bStalls[r]
		t := tStalls[r]
		d := t - b
		shiftPct := 0.0
		shiftStr := "N/A"
		if b > 0 {
			shiftPct = float64(d) / float64(b) * 100.0
			shiftStr = fmt.Sprintf("%+.1f%%", shiftPct)
		} else if t > 0 {
			shiftStr = "+inf"
		}
		shifts = append(shifts, cudaview.StallShiftSummary{
			Reason:      r,
			BaseCount:   b,
			TargetCount: t,
			Delta:       d,
			ShiftPct:    shiftPct,
			ShiftStr:    shiftStr,
		})
	}

	// shifts came out of a map, so equal deltas must be broken by name or
	// the top five are a different five on every run and two diffs of the
	// same pair of profiles disagree.
	sort.Slice(shifts, func(i, j int) bool {
		di, dj := math.Abs(float64(shifts[i].Delta)), math.Abs(float64(shifts[j].Delta))
		if di != dj {
			return di > dj
		}
		return shifts[i].Reason < shifts[j].Reason
	})

	if len(shifts) > 5 {
		shifts = shifts[:5]
	}
	return shifts
}

func newDiffServerHandler(data *cudaview.DiffViewData) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		if err := cudaview.RenderDiff(w, data); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
		}
	})

	mux.HandleFunc("/api/diff", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(data)
	})

	mux.HandleFunc("/api/kernel", func(w http.ResponseWriter, r *http.Request) {
		kName := r.URL.Query().Get("name")
		w.Header().Set("Content-Type", "application/json")
		if rows, ok := data.KernelRows[kName]; ok {
			json.NewEncoder(w).Encode(rows)
		} else {
			json.NewEncoder(w).Encode(data.ActiveRows)
		}
	})

	return mux
}

// loadRetainedDisassembly does not invoke nvdisasm while serving a read.
func loadRetainedDisassembly(cap *cudaprof.Capture, path string, limits cudaprof.Limits) (*sass.Disassembly, error) {
	if cap == nil {
		return loadDisassembly(path, limits)
	}
	name := cap.Code.SASS
	if name == "" && len(cap.Modules) == 0 {
		name = "kernels.sass"
	}
	if data := cap.Files[name]; len(data) > 0 {
		return sass.Parse(bytes.NewReader(data))
	}
	return nil, fmt.Errorf("capture has no retained SASS for the selected module")
}
