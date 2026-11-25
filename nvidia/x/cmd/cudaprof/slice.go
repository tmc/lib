package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const sliceUsage = "usage: cudaprof slice -window W [-name-windows a,b] [-window-file FILE] [-process P] [-max-records N] [-journal-bytes N] [--capture-file-bytes=N] [--capture-total-bytes=N] -o small.pprof capture.pprof"

// sliceOptions configures "cudaprof slice".
type sliceOptions struct {
	window       windowFlags
	process      string
	output       string
	maxRecords   int64
	journalBytes int64
	limits       obs_cudaprof.Limits
}

// sliceStats summarizes what sliceCapture kept.
type sliceStats struct {
	Window          string
	Output          string
	Bytes           int64
	KeptRecords     int
	TotalRecords    int
	KeptActivities  int
	KeptJournals    int
	TotalJournals   int
	SelectedPIDs    []uint64
}

// runSliceCommand implements "cudaprof slice".
func runSliceCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("slice: %w", err)
	}
	var opts sliceOptions
	opts.limits = limits
	fs := flag.NewFlagSet("slice", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	opts.window.register(fs)
	fs.StringVar(&opts.process, "process", "", "keep only records from this `pid` (or comma-separated PIDs)")
	fs.StringVar(&opts.output, "o", "", "write the sliced capture to `path` (required)")
	fs.Int64Var(&opts.maxRecords, "max-records", 0, fmt.Sprintf("maximum journal records to decode (default: the larger of %d and what the capture records)", controllerMaxJournalRecords))
	fs.Int64Var(&opts.journalBytes, "journal-bytes", 0, fmt.Sprintf("maximum decompressed bytes per journal (default: the larger of %d and what the capture records)", obs_cudaprof.MaxCaptureInputBytes))
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, sliceUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("slice: %w\n%s", err, sliceUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(sliceUsage)
	}
	if opts.window.spec == "" {
		return errors.New("slice: -window is required")
	}
	if opts.output == "" {
		return errors.New("slice: -o is required")
	}
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	if set["max-records"] && opts.maxRecords <= 0 {
		return fmt.Errorf("slice: invalid -max-records %d", opts.maxRecords)
	}
	if set["journal-bytes"] && opts.journalBytes <= 0 {
		return fmt.Errorf("slice: invalid -journal-bytes %d", opts.journalBytes)
	}
	pids, err := parseSliceProcesses(opts.process)
	if err != nil {
		return fmt.Errorf("slice: %w", err)
	}

	inPath, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return err
	}
	cap, err := readCapturePathLimits(inPath, opts.limits)
	if err != nil {
		return fmt.Errorf("slice: read capture %s: %w", inPath, err)
	}
	stats, err := sliceCapture(cap, opts, pids)
	if err != nil {
		return fmt.Errorf("slice: %w", err)
	}
	fmt.Fprintf(stdout, "wrote %s (%s, %d/%d activity records across %d/%d journals in window %s)\n",
		stats.Output, formatByteSize(stats.Bytes), stats.KeptActivities, stats.TotalRecords, stats.KeptJournals, stats.TotalJournals, stats.Window)
	return nil
}

// parseSliceProcesses parses a -process flag value: empty (all), a PID,
// "pid:N", or a comma-separated list of PIDs.
func parseSliceProcesses(spec string) (map[uint64]bool, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return nil, nil
	}
	out := make(map[uint64]bool)
	for _, part := range strings.Split(spec, ",") {
		part = strings.TrimSpace(part)
		part = strings.TrimPrefix(part, "pid:")
		part = strings.TrimPrefix(part, "pid")
		if part == "" {
			return nil, fmt.Errorf("invalid -process %q", spec)
		}
		pid, err := strconv.ParseUint(part, 10, 64)
		if err != nil || pid == 0 {
			return nil, fmt.Errorf("invalid -process %q: want a positive PID", spec)
		}
		out[pid] = true
	}
	return out, nil
}

// parseExplicitWindow parses a numeric or duration window specification:
// "START..END" or "START:END" where both sides are either nanosecond uint64
// timestamps or Go durations (relative to baseStart).
func parseExplicitWindow(spec string, baseStart int64) (obs_cudaprof.WindowSelection, bool, error) {
	var left, right string
	var ok bool
	if left, right, ok = strings.Cut(spec, ".."); !ok {
		left, right, ok = strings.Cut(spec, ":")
		if !ok {
			return obs_cudaprof.WindowSelection{}, false, nil
		}
		// Do not intercept named window source prefixes such as
		// "profiler:phase0", "nvtx:decode", or "supplied:steady".
		switch left {
		case obs_cudaprof.Profiler, obs_cudaprof.NVTX, obs_cudaprof.Supplied:
			return obs_cudaprof.WindowSelection{}, false, nil
		}
	}
	start, startIsDur, err1 := parseWindowEndpoint(left)
	end, endIsDur, err2 := parseWindowEndpoint(right)
	if err1 != nil || err2 != nil {
		if strings.Contains(spec, "..") {
			return obs_cudaprof.WindowSelection{}, true, fmt.Errorf("invalid -window %q: want START..END in ns or Go durations", spec)
		}
		return obs_cudaprof.WindowSelection{}, false, nil
	}
	if startIsDur != endIsDur {
		return obs_cudaprof.WindowSelection{}, true, fmt.Errorf("invalid -window %q: mix of raw nanoseconds and durations", spec)
	}
	if startIsDur {
		start += baseStart
		end += baseStart
	}
	if end <= start {
		return obs_cudaprof.WindowSelection{}, true, fmt.Errorf("invalid -window %q: end %d must be after start %d", spec, end, start)
	}
	return obs_cudaprof.Of(spec, obs_cudaprof.LaunchWindow{
		Name:   spec,
		Source: obs_cudaprof.Supplied,
		Start:  start,
		End:    end,
	}), true, nil
}

func parseWindowEndpoint(s string) (val int64, isDuration bool, err error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, false, errors.New("empty endpoint")
	}
	if v, err := strconv.ParseInt(s, 10, 64); err == nil && v >= 0 {
		return v, false, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil || d < 0 {
		return 0, false, fmt.Errorf("invalid endpoint %q", s)
	}
	return int64(d), true, nil
}

// resolveSliceWindow resolves opts.window against cap's decoded status and records.
func resolveSliceWindow(status captureResult, records timeline.Records, wf windowFlags) (obs_cudaprof.WindowSelection, error) {
	baseStart := earliestActivityStart(records)
	if sel, explicit, err := parseExplicitWindow(wf.spec, baseStart); explicit {
		return sel, err
	}
	req, err := wf.request(true)
	if err != nil {
		return obs_cudaprof.WindowSelection{}, err
	}
	set, err := captureWindows(status, records, *req)
	if err != nil {
		return obs_cudaprof.WindowSelection{}, err
	}
	sel, err := set.Select(req.spec)
	if err != nil {
		if records.UnpairedMarkers > 0 {
			err = fmt.Errorf("%w; %d NVTX marker(s) found no partner, so a range left open when the capture ended is not a window", err, records.UnpairedMarkers)
		}
		return obs_cudaprof.WindowSelection{}, err
	}
	return sel, nil
}

func earliestActivityStart(records timeline.Records) int64 {
	var first int64
	have := false
	for _, a := range records.Activities {
		if a.End > a.Start && (!have || a.Start < first) {
			first, have = a.Start, true
		}
	}
	for _, g := range records.Graphs {
		if g.End > g.Start && (!have || g.Start < first) {
			first, have = g.Start, true
		}
	}
	return first
}

// overlapsSelection reports whether [start, end) overlaps any window in sel.
func overlapsSelection(sel obs_cudaprof.WindowSelection, start, end int64) bool {
	if end < start {
		return false
	}
	for _, w := range sel.Windows {
		if end == start {
			if start >= w.Start && start <= w.End {
				return true
			}
			continue
		}
		if end > w.Start && start < w.End {
			return true
		}
	}
	return false
}

// sliceCapture filters cap to the requested window and optional process set,
// writing a compact, self-contained .pprof to opts.output.
func sliceCapture(cap *obs_cudaprof.Capture, opts sliceOptions, pids map[uint64]bool) (sliceStats, error) {
	var stats sliceStats
	stats.Window = opts.window.spec
	stats.Output = opts.output

	status, records, err := decodeSliceInput(cap, opts.maxRecords, opts.journalBytes)
	if err != nil {
		return stats, err
	}
	sel, err := resolveSliceWindow(status, records, opts.window)
	if err != nil {
		return stats, err
	}
	maxRecords, journalBytes := decodeLimits(cap, opts.maxRecords, opts.journalBytes)

	rawJournals := collectSliceJournals(cap)
	if len(rawJournals) == 0 {
		return stats, errors.New("capture contains no journal members to slice")
	}
	stats.TotalJournals = len(rawJournals)

	names := make([]string, 0, len(rawJournals))
	for name := range rawJournals {
		names = append(names, name)
	}
	sort.Strings(names)

	newFiles := make(map[string][]byte)
	var keptActivities []captureActivity
	var keptAPIs []captureAPI
	var keptDuration, keptCopyBytes, keptExternal, keptHostSamples uint64
	keptPIDs := make(map[uint64]bool)
	keptGenerations := make(map[[2]uint64]struct {
		records  uint64
		activity uint64
	})
	referencedModules := make(map[uint32]bool)
	hasKernelWithModule := false
	var keptCapability []byte

	budget := captureArtifactBudget{FileBytes: opts.limits.FileBytes, TotalBytes: opts.limits.TotalBytes}.effective()

	for _, name := range names {
		raw := rawJournals[name]
		jPID, jGen, hasDirID := parseJournalMemberIdentity(name)
		if !hasDirID && status.TargetPID > 0 {
			jPID = uint64(status.TargetPID)
		}
		if len(pids) > 0 && jPID != 0 && !pids[jPID] {
			continue
		}

		res, err := filterJournalRecords(raw, journalBytes, maxRecords, sel, pids, uint64(status.TargetPID))
		if err != nil {
			return stats, fmt.Errorf("filter journal %s: %w", name, err)
		}
		stats.TotalRecords += res.totalActivities
		if res.skippedByPID {
			continue
		}
		if jPID == 0 {
			jPID = res.process
		}
		if jGen == 0 {
			jGen = res.generation
		}
		if len(pids) > 0 && !pids[jPID] {
			continue
		}
		stats.KeptJournals++
		stats.KeptRecords += res.keptFrames
		stats.KeptActivities += res.keptActivities
		keptPIDs[jPID] = true
		keptGenerations[[2]uint64{jPID, jGen}] = struct {
			records  uint64
			activity uint64
		}{records: uint64(res.keptFrames), activity: uint64(res.keptActivities)}

		keptActivities = append(keptActivities, res.activities...)
		keptAPIs = append(keptAPIs, res.apis...)
		keptDuration += res.duration
		keptCopyBytes += res.copyBytes
		keptExternal += res.external
		keptHostSamples += res.hostSamples
		for mid := range res.moduleIDs {
			referencedModules[mid] = true
			hasKernelWithModule = true
		}
		if len(keptCapability) == 0 && len(res.capability) > 0 {
			keptCapability = res.capability
		}

		compressed, err := obs_cudaprof.CompressJournal(bytes.NewReader(res.encoded), budget.FileBytes)
		if err != nil {
			return stats, fmt.Errorf("compress sliced journal %s: %w", name, err)
		}
		outName := strings.TrimSuffix(name, obs_cudaprof.JournalGzipSuffix) + obs_cudaprof.JournalGzipSuffix
		newFiles[outName] = compressed
	}

	if len(pids) > 0 && stats.KeptJournals == 0 {
		return stats, fmt.Errorf("no journal matched -process %s", opts.process)
	}
	if stats.KeptActivities == 0 {
		return stats, fmt.Errorf("window %q matched no device activity records", opts.window.spec)
	}

	// Prune unreferenced cubin/module attachment files so only modules
	// referenced by kernels/launches inside the sliced window are kept.
	var keptModules []obs_cudaprof.Module
	keptCubins := make(map[string]bool)
	keptModuleFiles := make(map[string]bool)
	for _, mod := range cap.Modules {
		if mod.Code.CUBIN != "" {
			if pid, _, ok := parseWorkerPrefix(mod.Code.CUBIN); ok && len(pids) > 0 && !pids[pid] {
				continue
			}
			if hasKernelWithModule && (mod.DriverID == 0 || !referencedModules[mod.DriverID]) {
				continue
			}
			keptCubins[mod.Code.CUBIN] = true
			keptModuleFiles[filepath.Base(mod.Code.CUBIN)] = true
		} else if hasKernelWithModule && (mod.DriverID == 0 || !referencedModules[mod.DriverID]) {
			continue
		}
		keptModules = append(keptModules, mod)
	}
	for _, m := range status.Modules {
		if m.File != "" {
			if pid, _, ok := parseWorkerPrefix(m.File); ok && len(pids) > 0 && !pids[pid] {
				continue
			}
		}
		if m.File != "" && (!hasKernelWithModule || m.ID != 0 && referencedModules[m.ID]) {
			keptCubins[m.File] = true
			keptModuleFiles[filepath.Base(m.File)] = true
		}
	}

	for name, data := range cap.Files {
		if name == "capture-status.json" || obs_cudaprof.IsJournalName(name) {
			continue
		}
		if name == "capture-provenance.json" {
			newFiles[name] = data
			continue
		}
		if strings.HasSuffix(name, ".cubin") || strings.HasPrefix(name, "modules/") {
			if pid, _, ok := parseWorkerPrefix(name); ok && len(pids) > 0 && !pids[pid] {
				continue
			}
			if !keptCubinMember(name, keptCubins, keptModuleFiles) {
				continue
			}
			newFiles[name] = data
			continue
		}
		if pid, _, ok := parseWorkerPrefix(name); ok && len(pids) > 0 && !pids[pid] {
			continue
		}
		if name == "handshake.json" && len(pids) > 0 && status.TargetPID > 0 && !pids[uint64(status.TargetPID)] {
			continue
		}
		newFiles[name] = data
	}
	if _, ok := newFiles["capture-provenance.json"]; !ok {
		switch {
		case len(status.Capability) > 0:
			newFiles["capture-provenance.json"] = status.Capability
		case len(keptCapability) > 0:
			newFiles["capture-provenance.json"] = keptCapability
		}
	}

	// Update capture-status.json to reflect the sliced capture accurately.
	slicedStatus := status
	slicedStatus.Activities = keptActivities
	slicedStatus.APIRecords = keptAPIs
	slicedStatus.ActivityRecords = uint64(stats.KeptActivities)
	slicedStatus.ActivityNanos = keptDuration
	slicedStatus.CopyBytes = keptCopyBytes
	slicedStatus.ExternalRecords = keptExternal
	slicedStatus.HostSampleRecords = keptHostSamples
	slicedStatus.DroppedRecords = 0
	slicedStatus.RecordLoss = nil
	slicedStatus.OmittedFiles = nil
	slicedStatus.ScratchDir = ""

	if len(slicedStatus.Modules) > 0 || slicedStatus.ModuleCode != nil {
		var keptStatusMods []captureModule
		var totalBytes, storedBytes int64
		var storedCount int
		for _, m := range slicedStatus.Modules {
			if m.File != "" {
				if pid, _, ok := parseWorkerPrefix(m.File); ok && len(pids) > 0 && !pids[pid] {
					continue
				}
			}
			if hasKernelWithModule && (m.ID == 0 || !referencedModules[m.ID]) {
				continue
			}
			if m.Stored && m.File != "" && !keptCubins[m.File] && !keptModuleFiles[filepath.Base(m.File)] {
				m.Stored = false
			}
			totalBytes += int64(m.Size)
			if m.Stored {
				storedCount++
				storedBytes += int64(m.Size)
			}
			keptStatusMods = append(keptStatusMods, m)
		}
		slicedStatus.Modules = keptStatusMods
		if slicedStatus.ModuleCode != nil {
			mc := *slicedStatus.ModuleCode
			mc.TotalModules = len(keptStatusMods)
			mc.TotalBytes = totalBytes
			mc.StoredModules = storedCount
			mc.StoredBytes = storedBytes
			slicedStatus.ModuleCode = &mc
		}
	}

	if len(slicedStatus.WorkerGenerations) > 0 {
		var workers []captureWorker
		for _, w := range slicedStatus.WorkerGenerations {
			if len(pids) > 0 && !pids[w.Process] {
				continue
			}
			if counts, ok := keptGenerations[[2]uint64{w.Process, w.Generation}]; ok {
				w.Records = counts.records
				w.ActivityRecords = counts.activity
			}
			workers = append(workers, w)
		}
		slicedStatus.WorkerGenerations = workers
	}
	if slicedStatus.ProcessCompleteness != nil {
		pc := *slicedStatus.ProcessCompleteness
		var gens []processGeneration
		pc.Finalized, pc.KilledAfterFinalize, pc.KilledWithRecords, pc.Empty, pc.Failed, pc.Unselected = 0, 0, 0, 0, 0, 0
		for _, g := range pc.Generations {
			if len(pids) > 0 && !pids[g.Process] {
				continue
			}
			if counts, ok := keptGenerations[[2]uint64{g.Process, g.Generation}]; ok {
				g.Records = counts.records
				g.ActivityRecords = counts.activity
			}
			gens = append(gens, g)
			if !g.Selected {
				pc.Unselected++
				continue
			}
			switch g.State {
			case processFinalized:
				pc.Finalized++
			case processKilledAfterFinalize:
				pc.KilledAfterFinalize++
			case processEmpty:
				pc.Empty++
			case processKilledWithRecords:
				pc.KilledWithRecords++
			default:
				pc.Failed++
			}
		}
		pc.Generations = gens
		if pc.KilledWithRecords == 0 && pc.Failed == 0 {
			pc.Complete = true
			pc.Reason = ""
		}
		slicedStatus.ProcessCompleteness = &pc
	}
	if slicedStatus.PhaseReceipt != nil && len(slicedStatus.PhaseReceipt.Phases) > 0 {
		pr := *slicedStatus.PhaseReceipt
		phases := pr.Phases[:0:0]
		for _, ph := range pr.Phases {
			if overlapsSelection(sel, int64(ph.StartTimestamp), int64(ph.StopTimestamp)) {
				phases = append(phases, ph)
			}
		}
		if len(phases) > 0 {
			pr.Phases = phases
			pr.StartTimestamp = phases[0].StartTimestamp
			pr.StopTimestamp = phases[len(phases)-1].StopTimestamp
			slicedStatus.PhaseReceipt = &pr
		}
	}

	compact := compactCaptureStatus(slicedStatus)
	statusBytes, err := json.Marshal(struct {
		Status captureStatus `json:"status"`
	}{Status: compact})
	if err != nil {
		return stats, fmt.Errorf("marshal sliced capture status: %w", err)
	}
	newFiles["capture-status.json"] = statusBytes

	// Rebuild pprof profile from kept activities.
	p, _ := obs_cudaprof.BuildActivityProfileIndex(slicedStatus.Session, uint64(slicedStatus.TargetPID), keptActivities, keptAPIs)
	if cap.Profile != nil {
		for _, comment := range cap.Profile.Comments {
			if strings.HasPrefix(comment, "#cudaprof:capture:") ||
				strings.HasPrefix(comment, "No source, PTX, CUBIN, or SASS code artifacts were captured;") ||
				strings.HasPrefix(comment, "Embedded code artifacts:") {
				continue
			}
			p.Comments = append(p.Comments, comment)
		}
	}
	sysInfo := cap.SystemInfo
	if sysInfo == nil {
		sysInfo = status.SystemInfo
	}
	outCap := &obs_cudaprof.Capture{
		Profile:         p,
		SystemInfo:      sysInfo,
		Identity:        cap.Identity,
		Metadata:        cap.Metadata,
		Descriptors:     cap.Descriptors,
		Observations:    cap.Observations,
		Modules:         keptModules,
		Code:            cap.Code,
		CodeUnavailable: cap.CodeUnavailable,
		Files:           newFiles,
	}

	var totalSize int64
	var maxFile int64
	for _, b := range newFiles {
		n := int64(len(b))
		totalSize += n
		if n > maxFile {
			maxFile = n
		}
	}
	writeLimits := obs_cudaprof.Limits{
		FileBytes:  max(budget.FileBytes, maxFile),
		TotalBytes: max(budget.TotalBytes, totalSize),
	}

	if err := os.MkdirAll(filepath.Dir(opts.output), 0755); err != nil {
		return stats, err
	}
	tmp, err := os.CreateTemp(filepath.Dir(opts.output), ".cudaprof-slice-")
	if err != nil {
		return stats, err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if err := obs_cudaprof.WriteLimits(tmp, outCap, writeLimits); err != nil {
		_ = tmp.Close()
		return stats, err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return stats, err
	}
	if err := tmp.Close(); err != nil {
		return stats, err
	}
	if err := os.Rename(tmpName, opts.output); err != nil {
		return stats, fmt.Errorf("write sliced capture: %w", err)
	}
	if fi, err := os.Stat(opts.output); err == nil {
		stats.Bytes = fi.Size()
	}
	for pid := range keptPIDs {
		stats.SelectedPIDs = append(stats.SelectedPIDs, pid)
	}
	sort.Slice(stats.SelectedPIDs, func(i, j int) bool { return stats.SelectedPIDs[i] < stats.SelectedPIDs[j] })
	return stats, nil
}

// decodeSliceInput decodes cap's status and timeline records for window resolution.
// Unlike decodeCompleteCapture, it allows slicing captures with partial/unfinalized
// workers when journals are present, because slicing is often used to salvage a
// clean window out of a large capture.
func decodeSliceInput(cap *obs_cudaprof.Capture, maxRecords, journalBytes int64) (captureResult, timeline.Records, error) {
	var status captureResult
	if data, ok := cap.Files["capture-status.json"]; ok {
		var envelope struct {
			Status captureResult `json:"status"`
		}
		if err := json.Unmarshal(data, &envelope); err != nil {
			return captureResult{}, timeline.Records{}, fmt.Errorf("read capture-status.json: %w", err)
		}
		status = envelope.Status
	}
	journals := collectSliceJournals(cap)
	if len(journals) == 0 {
		return status, timeline.Records{}, errors.New("capture contains no journal members")
	}
	maxRecords, journalBytes = decodeLimits(cap, maxRecords, journalBytes)
	records, err := timeline.Decode(journals, maxRecords, journalBytes)
	if err != nil {
		return status, timeline.Records{}, decodeRemedy(cap, err, maxRecords, journalBytes)
	}
	return status, records, nil
}

func collectSliceJournals(cap *obs_cudaprof.Capture) map[string][]byte {
	out := make(map[string][]byte)
	for name, data := range cap.Files {
		if obs_cudaprof.IsJournalName(name) {
			out[name] = data
		}
	}
	return out
}

func parseJournalMemberIdentity(name string) (pid, generation uint64, ok bool) {
	return parseWorkerPrefix(name)
}

func parseWorkerPrefix(name string) (pid, generation uint64, ok bool) {
	rest, found := strings.CutPrefix(name, "worker-process-")
	if !found {
		return 0, 0, false
	}
	pStr, rest, found := strings.Cut(rest, "-")
	if !found {
		return 0, 0, false
	}
	gStr, _, found := strings.Cut(rest, "-")
	if !found {
		return 0, 0, false
	}
	p, err1 := strconv.ParseUint(pStr, 10, 64)
	g, err2 := strconv.ParseUint(gStr, 10, 64)
	return p, g, err1 == nil && err2 == nil && p != 0
}

// keptCubinMember reports whether a capture Files member name (either
// "modules/module-XXXX.cubin" or "worker-process-PID-GEN-module-XXXX.cubin")
// corresponds to a module kept in the sliced window.
func keptCubinMember(name string, keptCubins, keptBaseNames map[string]bool) bool {
	if keptCubins[name] || keptBaseNames[filepath.Base(name)] {
		return true
	}
	if rest, ok := strings.CutPrefix(name, "worker-process-"); ok {
		if _, rest, ok = strings.Cut(rest, "-"); ok {
			if _, tail, ok := strings.Cut(rest, "-"); ok && keptBaseNames[tail] {
				return true
			}
		}
	}
	return false
}

type filteredJournal struct {
	encoded         []byte
	process         uint64
	generation      uint64
	skippedByPID    bool
	keptFrames      int
	keptActivities  int
	totalActivities int
	activities      []captureActivity
	apis            []captureAPI
	duration        uint64
	copyBytes       uint64
	external        uint64
	hostSamples     uint64
	moduleIDs       map[uint32]bool
	capability      []byte
}

func filterJournalRecords(raw []byte, journalBytes, maxRecords int64, sel obs_cudaprof.WindowSelection, pids map[uint64]bool, fallbackPID uint64) (filteredJournal, error) {
	var out filteredJournal
	out.moduleIDs = make(map[uint32]bool)

	rc, err := timeline.OpenJournal(raw, journalBytes)
	if err != nil {
		return out, err
	}
	defer rc.Close()

	limits := wire.Limits{MaxRecords: uint32(maxRecords)}
	if maxRecords <= 0 {
		limits.MaxRecords = uint32(controllerMaxJournalRecords)
	}
	dec := wire.NewDecoder(rc, limits)

	var all []wire.Record
	for {
		rec, err := dec.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return out, err
		}
		if out.process == 0 && rec.Process != 0 {
			out.process = rec.Process
			out.generation = rec.Generation
		}
		all = append(all, rec)
	}
	if out.process == 0 {
		out.process = fallbackPID
	}
	if len(pids) > 0 && !pids[out.process] {
		out.skippedByPID = true
		return out, nil
	}

	// Pass 1: determine which activity records fall inside the window and
	// record their correlation IDs.
	keepIdx := make([]bool, len(all))
	keptCorr := make(map[uint32]bool)
	winMin, winMax := sel.Bounds()

	for i, rec := range all {
		switch rec.Kind {
		case wire.KindCapability:
			keepIdx[i] = true
			if len(out.capability) == 0 && len(rec.Payload) > 0 {
				out.capability = rec.Payload
			}
		case wire.KindBootstrap, wire.KindModule, wire.KindWindow, wire.KindFinalized, wire.KindFailure:
			keepIdx[i] = true
		case wire.KindActivity:
			var p captureRecordPayload
			if json.Unmarshal(rec.Payload, &p) != nil {
				continue
			}
			switch p.Subtype {
			case "device_active":
				keepIdx[i] = true
			case "capture_range":
				ts := int64(rec.Timestamp)
				if ts >= winMin && ts <= winMax {
					keepIdx[i] = true
				}
			case "marker":
				ts := int64(p.Start)
				if ts == 0 {
					ts = int64(rec.Timestamp)
				}
				if ts >= winMin && ts <= winMax {
					keepIdx[i] = true
				}
			case "external_correlation":
				// Evaluated in pass 2 using keptCorr.
			case "overhead", "sync", "unified_memory":
				out.totalActivities++
				if overlapsSelection(sel, int64(p.Start), int64(p.End)) {
					keepIdx[i] = true
					out.keptActivities++
					if p.Correlation != 0 {
						keptCorr[p.Correlation] = true
					}
					out.activities = append(out.activities, payloadToActivity(p, out.process))
				}
			case "graph_trace":
				out.totalActivities++
				if !overlapsSelection(sel, int64(p.Start), int64(p.End)) {
					continue
				}
				keepIdx[i] = true
				if p.Correlation != 0 {
					keptCorr[p.Correlation] = true
				}
				act := payloadToActivity(p, out.process)
				out.keptActivities++
				out.activities = append(out.activities, act)
				if act.Valid && act.End >= act.Start {
					out.duration += act.End - act.Start
				}
			default:
				out.totalActivities++
				if !overlapsSelection(sel, int64(p.Start), int64(p.End)) {
					continue
				}
				keepIdx[i] = true
				if p.Correlation != 0 {
					keptCorr[p.Correlation] = true
				}
				if p.RuntimeCorrelation != 0 {
					keptCorr[p.RuntimeCorrelation] = true
				}
				if p.ModuleID != 0 {
					out.moduleIDs[p.ModuleID] = true
				}
				act := payloadToActivity(p, out.process)
				out.keptActivities++
				out.activities = append(out.activities, act)
				if act.Valid && act.End >= act.Start {
					out.duration += act.End - act.Start
				}
				if act.Subtype == "memcpy" {
					out.copyBytes += act.Bytes
				}
			}
		case wire.KindHost:
			var p captureRecordPayload
			if json.Unmarshal(rec.Payload, &p) == nil {
				if overlapsSelection(sel, int64(p.Start), int64(p.End)) || (p.Start == 0 && int64(rec.Timestamp) >= winMin && int64(rec.Timestamp) <= winMax) {
					keepIdx[i] = true
					out.hostSamples++
				}
			}
		}
	}

	// Pass 2: keep correlated API, external_correlation, args, callback, and GEMM records.
	for i, rec := range all {
		if keepIdx[i] {
			continue
		}
		switch rec.Kind {
		case wire.KindActivity:
			var p captureRecordPayload
			if json.Unmarshal(rec.Payload, &p) == nil && p.Subtype == "external_correlation" && keptCorr[p.Correlation] {
				keepIdx[i] = true
				out.external++
				out.activities = append(out.activities, payloadToActivity(p, out.process))
			}
		case wire.KindAPI:
			var p captureRecordPayload
			if json.Unmarshal(rec.Payload, &p) == nil && (keptCorr[p.Correlation] || (p.Start != 0 && overlapsSelection(sel, int64(p.Start), int64(p.End)))) {
				keepIdx[i] = true
				out.apis = append(out.apis, captureAPI{
					Domain:      p.Domain,
					CallbackID:  p.CallbackID,
					Correlation: p.Correlation,
					ProcessID:   p.ProcessID,
					ThreadID:    p.ThreadID,
					Start:       p.Start,
					End:         p.End,
					ReturnValue: p.ReturnValue,
				})
			}
		case wire.KindExternal, wire.KindArgs, wire.KindAPICallback, wire.KindGEMM:
			var p captureRecordPayload
			if json.Unmarshal(rec.Payload, &p) == nil && keptCorr[p.Correlation] {
				keepIdx[i] = true
			}
		}
	}

	var buf bytes.Buffer
	var seq uint64
	for i, rec := range all {
		if !keepIdx[i] {
			continue
		}
		seq++
		rec.Sequence = seq
		rec.Dropped = 0
		if rec.Kind == wire.KindFinalized {
			rec.Payload = rewriteFinalizedPayload(rec.Payload, uint64(out.keptActivities))
		}
		b, err := rec.MarshalBinary(limits)
		if err != nil {
			return out, err
		}
		buf.Write(b)
		out.keptFrames++
	}
	out.encoded = buf.Bytes()
	return out, nil
}

func payloadToActivity(p captureRecordPayload, pid uint64) captureActivity {
	act := captureActivity{
		Subtype:              p.Subtype,
		Name:                 p.Name,
		Start:                p.Start,
		End:                  p.End,
		Bytes:                p.Bytes,
		Device:               p.Device,
		Context:              p.Context,
		Stream:               p.Stream,
		Correlation:          p.Correlation,
		RuntimeCorrelation:   p.RuntimeCorrelation,
		ExternalKind:         p.ExternalKind,
		ExternalID:           p.ExternalID,
		Process:              pid,
		ProcessID:            p.ProcessID,
		ThreadID:             p.ThreadID,
		GraphID:              p.GraphID,
		GraphNodeID:          p.GraphNodeID,
		RegistersPerThread:   p.RegistersPerThread,
		DynamicSharedMemory:  p.DynamicSharedMemory,
		StaticSharedMemory:   p.StaticSharedMemory,
		LocalMemoryPerThread: p.LocalMemoryPerThread,
		LocalMemoryTotal:     p.LocalMemoryTotal,
		Valid:                p.Valid,
		ModuleID:             p.ModuleID,
	}
	if p.GridDimRaw != nil {
		act.GridDim = *p.GridDimRaw
	} else if p.GridDim != [3]uint32{} {
		act.GridDim = p.GridDim
	} else if p.GridX != 0 || p.GridY != 0 || p.GridZ != 0 {
		act.GridDim = [3]uint32{p.GridX, p.GridY, p.GridZ}
	}
	if p.BlockDimRaw != nil {
		act.BlockDim = *p.BlockDimRaw
	} else if p.BlockDim != [3]uint32{} {
		act.BlockDim = p.BlockDim
	} else if p.BlockX != 0 || p.BlockY != 0 || p.BlockZ != 0 {
		act.BlockDim = [3]uint32{p.BlockX, p.BlockY, p.BlockZ}
	}
	if act.RegistersPerThread == 0 {
		act.RegistersPerThread = p.Registers
	}
	if act.DynamicSharedMemory == 0 {
		act.DynamicSharedMemory = p.Smem
	}
	return act
}

func rewriteFinalizedPayload(raw []byte, activityCount uint64) []byte {
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		return raw
	}
	if _, ok := m["activity"]; ok {
		m["activity"] = activityCount
	}
	delete(m, "dropped")
	delete(m, "native_dropped")
	delete(m, "queue_dropped")
	delete(m, "queue_oversize_dropped")
	delete(m, "queue_contention_dropped")
	delete(m, "queue_capacity_dropped")
	out, err := json.Marshal(m)
	if err != nil {
		return raw
	}
	return out
}
