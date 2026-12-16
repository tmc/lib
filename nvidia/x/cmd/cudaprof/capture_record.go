package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/capturefiles"

	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// runCaptureCommand is the command-level adapter for the launcher foundation.
// It always emits a self-contained status recording when -o is supplied,
// including no-CUDA and partial target outcomes.
func runCaptureCommand(args []string) error {
	if len(args) == 0 {
		printCaptureHelp()
		return nil
	}
	if isCollectorConfigInvocation(args) {
		return runCollectorConfigCLI(args, os.Stdin, os.Stdout)
	}
	args, iketSpec, iketFromFlag, err := extractCaptureIKETArgs(args)
	if err != nil {
		return err
	}
	opts, err := parseCaptureArgs(args)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			printCaptureHelp()
			return nil
		}
		return err
	}
	configureCaptureIKET(&opts, iketSpec, iketFromFlag)
	return runSummarizedCapture(opts, iketSpec, iketFromFlag)
}

// captureCommand runs one parsed capture. The controller's own output goes
// to stdout and stderr, which are the process's unless --summary redirected
// them; the target's output is never routed through either. The status is
// returned once the target has run, whatever the capture then exits with.
//
// The process's stdout is the target's. The controller writes its status
// there only when asked to with --json, and its headline only when stdout
// is a terminal, where a person is reading both. A pipe or a file gets the
// target's bytes and nothing else: the status is in the summary file.
func captureCommand(opts captureOptions, iketSpec string, iketFromFlag bool, stdout, stderr io.Writer) (published *captureStatus, err error) {
	if opts.Log == nil {
		opts.Log = stderr
	}
	var systemInfo *diag.SystemInfo
	if opts.StampDevice {
		systemInfo, err = singleCaptureDevice()
		if err != nil {
			return nil, fmt.Errorf("stamp capture device: %w", err)
		}
	}
	// An output that holds no activity records does not block its own retry.
	// The removal happens before the target runs, not at publication time:
	// writeCaptureStatus publishes with os.Link precisely so a concurrent
	// capture cannot clobber a selected recording, and that link fails on an
	// existing destination -- so a run allowed to start and refused at publish
	// would cost a whole workload under GPU lock to learn what a stat call
	// says now.
	if opts.ReplaceEmptyOutput {
		fmt.Fprintf(stderr, "cudaprof: replacing %s, which holds no activity records\n", opts.Output)
		if err := os.Remove(opts.Output); err != nil {
			return published, fmt.Errorf("replace empty capture output: %w", err)
		}
	}
	if opts.Inject == "" && !opts.NoInject {
		fmt.Fprintf(stderr, "cudaprof: error: %s; target will not run\n", missingAgent(opts.agentSearched))
	}
	digestPath := outputDigestPath(opts)
	digestBefore := statOutputDigest(digestPath)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if opts.termCh == nil {
		sigterm := make(chan os.Signal, 1)
		signal.Notify(sigterm, syscall.SIGTERM)
		defer signal.Stop(sigterm)
		termCh := make(chan struct{})
		done := make(chan struct{})
		defer close(done)
		go func() {
			select {
			case <-sigterm:
				close(termCh)
			case <-done:
			}
		}()
		opts.termCh = termCh
	}
	opts.scratch = new(captureScratch)
	opts.deviceStamp = systemInfo
	result, runErr := runCaptureWithPlan(ctx, opts, runCapture)
	stampOutputDigest(&result, digestPath, digestBefore)
	stampCaptureIKETRequest(&result, iketSpec, iketFromFlag)
	attachCaptureIsolation(&result, opts.IsolationReceipt)
	if opts.LaunchManifest {
		result.LaunchManifest = buildLaunchManifest(result)
	}
	budget := captureArtifactBudget{
		FileBytes:            opts.CaptureFileBytes,
		TotalBytes:           opts.CaptureTotalBytes,
		ModuleCodeBudget:     opts.ModuleCodeBudget,
		ModuleCodeMaxEntry:   opts.ModuleCodeMaxEntry,
		ModuleFilter:         opts.ModuleFilter,
		CaptureActiveModules: opts.CaptureActiveModules,
	}
	maxJournalRecords := opts.MaxJournalRecords
	if result.planBudget != nil {
		budget = budget.effective()
		budget.FileBytes = min(budget.FileBytes, int64(result.planBudget.MaxBytes))
		budget.TotalBytes = min(budget.TotalBytes, int64(result.planBudget.MaxBytes))
		if maxJournalRecords <= 0 || uint64(maxJournalRecords) > result.planBudget.MaxRecords {
			maxJournalRecords = int64(result.planBudget.MaxRecords)
		}
	}
	result.recordLimits(maxJournalRecords, budget)
	result.keepScratch = opts.KeepScratch
	if opts.Output != "" {
		omitted, err := writeCaptureWithProgress(opts.Output, &result, budget, stderr)
		if err != nil {
			// The session directories now hold the only copy of what the
			// target recorded.
			opts.scratch.release(stderr, "the capture output was not written")
			if result.planBudget != nil {
				result.CapturePlanError = err.Error()
				result.CaptureSuccess = false
				result.CaptureError = "capture plan output failed: " + err.Error()
				if statusJSONWanted(opts, stdout) {
					if statusErr := json.NewEncoder(stdout).Encode(compactCaptureStatus(result)); statusErr != nil {
						return published, fmt.Errorf("write capture diagnostic: %w", statusErr)
					}
				}
			}
			return published, fmt.Errorf("write capture: %w", err)
		}
		result.OmittedFiles = omitted
	}
	keep := ""
	if opts.KeepScratch {
		keep = "--keep-scratch"
	}
	if opts.scratch.release(stderr, keep) {
		// The status must not name a directory that is gone.
		result.ScratchDir = ""
	}
	status := compactCaptureStatus(result)
	published = &status
	if statusJSONWanted(opts, stdout) {
		if err := json.NewEncoder(stdout).Encode(status); err != nil {
			return published, fmt.Errorf("write capture status: %w", err)
		}
	} else if isTerminal(os.Stdout) {
		printIsolation(stdout, *result.Isolation)
		if result.CaptureSuccess {
			fmt.Fprint(stdout, captureHeadline(result))
			if opts.Output != "" {
				if fi, err := os.Stat(opts.Output); err == nil {
					fmt.Fprintf(stdout, "wrote %s (%s)\n", opts.Output, formatByteSize(fi.Size()))
				} else {
					fmt.Fprintf(stdout, "wrote %s\n", opts.Output)
				}
			}
		} else {
			fmt.Fprintf(stdout, "capture incomplete: %s (outcome: %s)\n", result.CaptureError, result.Outcome)
		}
	}
	if opts.RequireIsolation {
		if err := obs_cudaprof.Require(*result.Isolation, true); err != nil {
			return published, &exitCodeError{Code: 2, Err: err}
		}
	}
	if runErr != nil {
		return published, runErr
	}
	if err := checkCaptureCompletion(stderr, result, opts); err != nil {
		return published, err
	}
	if opts.Iterations != nil {
		cap, err := readCapturePathLimits(opts.Output, obs_cudaprof.Limits{FileBytes: opts.CaptureFileBytes, TotalBytes: opts.CaptureTotalBytes})
		if err != nil {
			return published, fmt.Errorf("iteration gate: read capture: %w", err)
		}
		return published, captureIterationGate(stderr, cap, *opts.Iterations)
	}
	return published, nil
}

// statusJSONWanted reports whether the status belongs on stdout as JSON:
// --json asked for it, or stdout is a writer the caller supplied rather
// than the stream the target writes to.
func statusJSONWanted(opts captureOptions, stdout io.Writer) bool {
	return opts.JSON || stdout != io.Writer(os.Stdout)
}

func checkCaptureCompletion(stderr io.Writer, result captureResult, opts captureOptions) error {
	partial := partialCapture(result)
	if partial != nil && (opts.AllowPartial || opts.AllowIncomplete) {
		fmt.Fprintf(stderr, "cudaprof: %v\n", partial)
		partial = nil
	}
	if !targetEndAccepted(result) {
		// For a process killed with records, say now what compare would
		// say of this capture later.
		reason := errors.New(targetFailureMessage(result))
		if p := result.ProcessCompleteness; p != nil && p.KilledWithRecords > 0 {
			reason = errors.New(targetFailureMessage(result) + ": " + p.Reason + killRemedy(result))
		}
		if result.TargetSignal != "" {
			return &exitCodeError{Code: 128, Err: reason}
		}
		if result.TargetExitCode != 0 {
			return &exitCodeError{Code: result.TargetExitCode, Err: reason}
		}
	}
	if partial != nil {
		return &exitCodeError{Code: 2, Err: partial}
	}
	if !result.CaptureSuccess {
		if opts.NoInject && (result.TargetExitCode == 0 || result.ControllerSIGTERM) {
			return nil
		}
		if (opts.AllowIncomplete || opts.AllowPartial) && result.Outcome == CompletionReasonPartialHWTrace && result.TargetExitCode == 0 && result.TargetSignal == "" {
			if result.CaptureError != "" {
				fmt.Fprintf(stderr, "cudaprof: %s\n", result.CaptureError)
			}
			return nil
		}
		msg := "capture incomplete"
		if result.CaptureError != "" {
			msg = fmt.Sprintf("capture incomplete: %s", result.CaptureError)
		}
		// Say at capture time what compare would say later.
		if p := result.ProcessCompleteness; p != nil && p.KilledWithRecords > 0 {
			msg += killRemedy(result)
		}
		return &exitCodeError{Code: 2, Err: errors.New(msg)}
	}
	return nil
}

// captureIterationGate runs the iterations gate on a written capture and
// writes a one-line summary of it to w. The capture fails with status 2
// when the gate does.
func captureIterationGate(w io.Writer, cap *obs_cudaprof.Capture, opts iterationsOptions) error {
	res, err := measureIterations(cap, regexp.MustCompile(opts.marker), nil, opts, nil)
	if err != nil {
		return &exitCodeError{Code: 2, Err: fmt.Errorf("iteration gate: %w", err)}
	}
	r := res.Report
	if !r.Gate.Pass {
		fmt.Fprintf(w, "cudaprof: iteration gate FAIL: %s\n", strings.Join(slices.Concat(r.Gate.Failures, r.Gate.Indeterminate), "; "))
		return &exitCodeError{Code: 2, Err: errors.New("iteration gate failed")}
	}
	s := r.Steady
	n := float64(s.Iterations) * 1e6
	fmt.Fprintf(w, "cudaprof: iteration gate pass: %d markers, %d steady iterations; per iteration window %.3f ms, busy %.3f ms, idle %.3f ms, %.0f launches\n",
		r.Markers, s.Iterations, float64(s.WindowNanos)/n, float64(s.BusyNanos)/n, float64(s.IdleNanos)/n, float64(s.Launches)/float64(s.Iterations))
	return nil
}

// captureHeadline is the one line a caller reads after a capture. It must not
// call a run complete that is not: CaptureSuccess qualifies the target
// generation alone, and a run that finalized cleanly while losing 28.5 million
// records to producer backpressure satisfies it. Printing "capture complete"
// there is what let a 0.2%-retained capture read as a good one, and two such
// captures of the same workload retained wildly different fractions while both
// announcing success. The word follows RunCompleteness, which is the field
// that answers the question the word asks.
func captureHeadline(result captureResult) string {
	return captureHeadlineTotals(result) + wrapperNote(result) + projectionNotes(result)
}

// wrapperNote says whose records the totals are when they are not the
// target's. A shell or launcher runs no CUDA of its own, so every record in
// the capture came from a process it started, and a reader who assumes
// otherwise will look for the target's own name in a timeline that cannot
// hold it.
func wrapperNote(result captureResult) string {
	for _, w := range result.WorkerGenerations {
		if w.Process != uint64(result.TargetPID) || w.Disposition != captureWorkerNoCUDA {
			continue
		}
		return fmt.Sprintf("  the target process ran no CUDA; these totals are from the %d generation(s) it started\n", len(result.WorkerGenerations)-1)
	}
	return ""
}

// metricsDuration prints a cost to the millisecond: the parts are measured
// on different clocks and their sum is an estimate.
func metricsDuration(ns uint64) time.Duration {
	return time.Duration(ns).Round(time.Millisecond)
}

// projectionNotes says how the projection differs from the journal totals the
// headline just printed. Both differences are the caller's own policy, and
// both are silent in every count above them: an excluded kernel and an
// unfollowed child generation each leave a capture whose pprof holds fewer
// records than its own activity_records, with nothing on the terminal to say
// why.
func projectionNotes(result captureResult) string {
	var b strings.Builder
	if result.ExcludedRecords > 0 {
		fmt.Fprintf(&b, "  excluded %d kernel record(s) (%s) matching %s from the projection; the totals above and the attached journals still hold them, so cudaprof gaps still sees them\n",
			result.ExcludedRecords, time.Duration(result.ExcludedNanos), strings.Join(result.ExcludedPatterns, ", "))
	}
	if m := result.Metrics; m != nil && m.SetAside != nil && m.SetAside.Records > 0 {
		fmt.Fprintf(&b, "  set aside %d kernel record(s) (%s) from the projection: %d launch(es) sampled for hardware counters and the launch either side of each; the attached journals still hold them, and metrics.set_aside.windows in the status names the intervals\n",
			m.SetAside.Records, time.Duration(m.SetAside.Nanos), m.SetAside.Sampled)
	}
	if m := result.Metrics; m != nil && m.PrepareNanos+m.SpentNanos > 0 {
		fmt.Fprintf(&b, "  hardware counters added about %s to this capture: %s configuring them before the target started",
			metricsDuration(m.PrepareNanos+m.SpentNanos), metricsDuration(m.PrepareNanos))
		if m.Sampled > 0 {
			fmt.Fprintf(&b, ", %s holding the target while the profiler was set up and the first of %d launch(es) sampled, %s for the later ones, which alone count against the sampling budget",
				metricsDuration(m.FirstNanos), m.Sampled, metricsDuration(m.SpentNanos-min(m.SpentNanos, m.FirstNanos)))
		}
		b.WriteString("; --metrics=off captures without them\n")
	}
	if n := uncheckedModules(result.Modules); n > 0 {
		fmt.Fprintf(&b, "  %d module load(s) arrived after the agent's table of seen modules was full and were kept without a duplicate check, so the module census may count one image more than once\n", n)
	}
	if mc := result.ModuleCode; mc != nil && (mc.SkippedByBudgetModules > 0 || mc.SkippedByFilterModules > 0) {
		fmt.Fprintf(&b, "  module code coverage: %s\n", capturefiles.DescribeModuleCodeAccounting(mc))
	}
	if j := result.ModuleJoin; j != nil && j.WithDigest < j.Kernels {
		fmt.Fprintf(&b, "  %d of %d kernel record(s) carry the digest of the module image they ran from (%d name a module; %s)\n",
			j.WithDigest, j.Kernels, j.WithModule, moduleJoinGaps(j))
	}
	if j := result.Args; j != nil {
		fmt.Fprintf(&b, "  %s\n", argsNote(j))
	}
	if j := result.APICallbacks; j != nil {
		fmt.Fprintf(&b, "  %s\n", apiCallbacksNote(j))
	}
	if a := result.APICalls; a != nil && a.Runtime+a.Driver > 0 {
		split := "api_calls in the status holds the count for each cbid"
		if a.Incomplete {
			split = "the per-cbid counts in api_calls are incomplete; the totals stand"
		}
		fmt.Fprintf(&b, "  %d runtime and %d driver API call(s) that no activity record names were counted rather than recorded (api_record_mode %s); %s, and CUDAPROF_API_RECORDS=all keeps the records\n",
			a.Runtime, a.Driver, a.Mode, split)
	}
	if !result.ChildrenFollowed {
		if generations, records := unfollowedChildren(result.WorkerGenerations); generations > 0 {
			fmt.Fprintf(&b, "  %d child generation(s) holding %d activity record(s) are not in these totals (--follow-children=false); their journals are attached and their dispositions are in worker_generations\n",
				generations, records)
		}
	}
	return b.String()
}

// moduleJoinGaps names why kernel records in j lack a digest.
func moduleJoinGaps(j *captureModuleJoin) string {
	var parts []string
	if n := j.Kernels - j.WithModule; n > 0 {
		parts = append(parts, fmt.Sprintf("%d with no module", n))
	}
	if j.Unstored > 0 {
		parts = append(parts, fmt.Sprintf("%d whose image was not stored", j.Unstored))
	}
	if j.Ambiguous > 0 {
		parts = append(parts, fmt.Sprintf("%d whose module id names two images", j.Ambiguous))
	}
	if j.Unreadable > 0 {
		parts = append(parts, fmt.Sprintf("%d whose image could not be read", j.Unreadable))
	}
	if r := j.Resolution; r != nil && r.Attempts > r.Resolved {
		parts = append(parts, fmt.Sprintf("the agent failed to resolve %d of %d code handle(s); see module_join.resolution", r.Attempts-r.Resolved, r.Attempts))
	}
	return strings.Join(parts, ", ")
}

// uncheckedModules counts the module records the agent wrote without a
// duplicate check.
func uncheckedModules(modules []captureModule) int {
	n := 0
	for _, m := range modules {
		if m.Unchecked {
			n++
		}
	}
	return n
}

// unfollowedChildren counts the generations left out of the totals and the
// records they hold. The counts come from the generations themselves, which
// were decoded either way: not following a child never means not observing it.
func unfollowedChildren(workers []captureWorker) (generations, records uint64) {
	for _, w := range workers {
		if w.ActivityRecords == 0 {
			continue
		}
		generations++
		records += w.ActivityRecords
	}
	return generations, records
}

func captureHeadlineTotals(result captureResult) string {
	if result.RunCompleteness == runComplete {
		head := fmt.Sprintf("capture complete: %d records, 0 dropped, run_completeness: %s\n",
			result.ActivityRecords, result.RunCompleteness)
		// Complete answers "was anything dropped", and at zero records it
		// answers it correctly: nothing was dropped, because nothing was
		// produced. The word is right and the reading it invites is not, so
		// the count has to be spoken rather than left for the reader to
		// interpret -- a capture with no records reads exactly like a
		// workload that ran no such kernels, and the two are opposite
		// findings. This cost a published census that covered 12.6% of a
		// workload while reading as complete.
		if result.ActivityRecords == 0 {
			head += "  but this capture holds NO activity records: complete means nothing was dropped, and nothing was dropped because nothing was produced. No ranking, census or duty cycle taken from this file covers any part of the run\n"
		}
		// A run that dropped nothing can still produce an artifact with no raw
		// records in it, because the journal did not fit the budget. Every
		// count above reports that capture as healthy, and it is unusable for
		// any question about the device timeline.
		if missing := missingJournals(result.OmittedFiles); len(missing) != 0 {
			head += fmt.Sprintf("  but the journal was NOT attached: %s exceeded the artifact budget, so this capture carries no raw records and cudaprof gaps will refuse it%s\n",
				strings.Join(missing, ", "), budgetRemedy(result.OmittedFiles))
		}
		return head
	}
	var b strings.Builder
	fmt.Fprintf(&b, "capture TRUNCATED: %d records retained, %d dropped, run_completeness: %s\n",
		result.ActivityRecords, result.DroppedRecords, result.RunCompleteness)
	if result.RecordLoss != nil {
		if pct, ok := result.RecordLoss.retainedFraction(); ok {
			fmt.Fprintf(&b, "  retained %.2f%% of the %d records the producer offered\n", pct, result.RecordLoss.Offered)
		}
		if why := result.RecordLoss.dominant(result.Capability); why != "" {
			fmt.Fprintf(&b, "  %s\n", why)
		}
	}
	b.WriteString("  totals from this capture are a floor, not a run total, and two captures of one workload can retain different fractions\n")
	b.WriteString("  these records were never written, so --max-records does not apply: it bounds how many already-written frames the reader decodes, and a journal that exceeds it fails outright rather than dropping silently\n")
	b.WriteString("  analyses needing the whole device timeline (cudaprof gaps) refuse this capture; pass --require-complete to make truncation fail the capture itself\n")
	if missing := missingJournals(result.OmittedFiles); len(missing) != 0 {
		fmt.Fprintf(&b, "  the journal was also NOT attached: %s exceeded the artifact budget%s\n",
			strings.Join(missing, ", "), budgetRemedy(result.OmittedFiles))
	}
	return b.String()
}

// captureStatus is the compact projection published as capture-status.json.
// It keeps everything a consumer needs to judge the capture -- outcome,
// identity, counts and totals, worker dispositions, capability, losses and
// omissions, and the cudaprof build that wrote it -- and deliberately
// excludes the per-record Activities and APIRecords arrays.
//
// Those arrays are O(journal bytes): embedding them made the written artifact
// grow to roughly 1.66x the journal bytes it already contained, and a serving
// run then failed the total-size bound at the write, after the whole workload
// had been served. The per-record detail is not lost; it is projected into
// gpu.pprof and retained verbatim in the attached raw journals, and
// DetailedRecords says exactly where it is for this capture.
type captureStatus struct {
	captureResult
	// ActivitySamples and APIRecordCount replace the omitted arrays with their
	// lengths, so a reader can still tell how much detail exists.
	ActivitySamples int `json:"activity_samples"`
	APIRecordCount  int `json:"api_record_count"`
	// Devices and ActivityKinds are the bounded aggregates that coverage
	// reporting previously recomputed from the per-record array.
	Devices         []uint32          `json:"devices,omitempty"`
	ActivityKinds   map[string]uint64 `json:"activity_kinds,omitempty"`
	DetailedRecords string            `json:"detailed_records"`
	// Cudaprof is the build that wrote the status.
	Cudaprof buildStamp `json:"cudaprof"`
}

func compactCaptureStatus(result captureResult) captureStatus {
	status := captureStatus{ActivitySamples: len(result.Activities), APIRecordCount: len(result.APIRecords), Cudaprof: currentBuild()}
	seen := make(map[uint32]bool)
	kinds := make(map[string]uint64)
	for _, activity := range result.Activities {
		// A marker is a host annotation whose Device field names no device it
		// ran on. An external-correlation record is a link carrying no
		// device at all. A CUPTI overhead names an object that is usually a
		// host thread, and a synchronization record carries no device field
		// either: on both, Device is zero because nothing filled it. Listing
		// any of them would report device 0 as a device the capture saw work
		// on, on every capture, including one that used no device 0. A graph
		// trace is not in this set -- it carries a real device id. Their
		// subtypes are still counted below.
		if activity.Subtype == "unified_memory" || activity.Subtype == "marker" || activity.Subtype == "external_correlation" || activity.Subtype == "overhead" || activity.Subtype == "sync" {
			kinds[activity.Subtype]++
			continue
		}
		if !seen[activity.Device] {
			seen[activity.Device] = true
			status.Devices = append(status.Devices, activity.Device)
		}
		kinds[activity.Subtype]++
	}
	sort.Slice(status.Devices, func(i, j int) bool { return status.Devices[i] < status.Devices[j] })
	if len(kinds) != 0 {
		status.ActivityKinds = kinds
	}
	status.DetailedRecords = detailedRecordsDisposition(result)
	// Both fields carry omitempty, so clearing them removes the arrays from
	// the published JSON rather than writing an empty list.
	result.Activities, result.APIRecords = nil, nil
	status.captureResult = result
	return status
}

// budgetRemedy names the flag that would have kept an omitted artifact, and
// bounds the value it needs. The budget is the one refusal in this tool with a
// remedy the caller can actually reach -- unlike a producer-side drop, nothing
// was lost here, the journal simply did not fit -- so saying nothing wastes the
// one case where advice is possible.
//
// The number is stated as a bound rather than a target on purpose. A journal is
// measured against the budget compressed, but CompressJournal abandons the
// encode the moment it passes the limit, so the compressed size is never
// learned and the size reported in omitted_files is the raw file. Naming that
// figure as the value to set would overshoot by the compression ratio; naming
// it as a ceiling is true.
func budgetRemedy(omitted []captureOmittedFile) string {
	file, total := false, false
	var largest int64
	for _, f := range omitted {
		if !obs_cudaprof.IsJournalName(f.Name) {
			continue
		}
		switch {
		case strings.Contains(f.Reason, "total budget"):
			total = true
		case strings.Contains(f.Reason, "file budget"):
			file = true
		}
		if f.Bytes > largest {
			largest = f.Bytes
		}
	}
	switch {
	case file && total:
		return fmt.Sprintf("; raise both --capture-file-bytes (default %d) and --capture-total-bytes (default %d) on the capture that writes it", captureFileBytes, captureTotalBytes)
	case total:
		return fmt.Sprintf("; raise --capture-total-bytes (default %d) on the capture that writes it, to at most %d for this journal", captureTotalBytes, largest)
	case file:
		return fmt.Sprintf("; raise --capture-file-bytes (default %d) on the capture that writes it -- the journal is compared against the budget compressed, so it needs more than the budget and at most %d, the uncompressed size reported above", captureFileBytes, largest)
	}
	return ""
}

// detailedRecordsDisposition states where this capture's per-record detail
// lives, including when a journal holding it was omitted.
func detailedRecordsDisposition(result captureResult) string {
	const projected = "per-record activity and API arrays are not embedded in this status; activity samples are projected into gpu.pprof"
	journals := 0
	for _, f := range result.OmittedFiles {
		if obs_cudaprof.IsJournalName(f.Name) {
			journals++
		}
	}
	if journals == 0 {
		return projected + " and the raw records remain in the attached capture journals, embedded gzip-compressed under a " + obs_cudaprof.JournalGzipSuffix + " member name"
	}
	// The remedy deliberately does not go here. This string is embedded in
	// capture-status.json, which is generated, always written, and governed by
	// the same per-file budget -- padding it with advice makes the status more
	// likely to exceed the budget in exactly the case the advice is about.
	// omitted_files already carries name, size, sha256 and reason for a
	// consumer; the remedy belongs on the surfaces a person reads.
	return fmt.Sprintf("%s; %d capture journal(s) exceeded the artifact budget and were not attached, so their raw records are not in this artifact (see omitted_files for exact size and sha256)", projected, journals)
}

func sortedOmissions(omitted []captureOmittedFile) []captureOmittedFile {
	if len(omitted) == 0 {
		return nil
	}
	out := append([]captureOmittedFile(nil), omitted...)
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// captureAttachment is one raw artifact considered for embedding, identified
// before it is read so an oversized file is never held in memory.
type captureAttachment struct {
	// name is the member name inside the capture; path is the file on disk.
	name, path string
	// size is the embedded size: the encoded length of data when the member is
	// encoded, otherwise the file's own size.
	size int64
	// data holds the member when it is not a byte copy of path, as for a
	// gzip-compressed journal. rawName and rawSize then describe the file on
	// disk, which is what an omission reports.
	data    []byte
	rawName string
	rawSize int64
}

// raw describes the artifact as it exists on disk, which stays the identity
// reported for an omission even when the member would have been encoded.
func (a captureAttachment) raw() (string, int64) {
	if a.data != nil {
		return a.rawName, a.rawSize
	}
	return a.name, a.size
}

// compressJournal encodes the journal at a for embedding. Journals are CDW1
// JSON payloads and compress by better than an order of magnitude, which is
// what keeps a long run's raw records inside the per-file budget instead of
// being dropped from the capture entirely.
func compressJournal(a captureAttachment, limit int64) (captureAttachment, error) {
	f, err := os.Open(a.path)
	if err != nil {
		return a, err
	}
	defer f.Close()
	data, err := obs_cudaprof.CompressJournal(f, limit)
	if err != nil {
		return a, err
	}
	return captureAttachment{
		name:    a.name + obs_cudaprof.JournalGzipSuffix,
		path:    a.path,
		size:    int64(len(data)),
		data:    data,
		rawName: a.name,
		rawSize: a.size,
	}, nil
}

// scratchAttachments lists the raw artifacts of a finished capture in a
// deterministic order.
func scratchAttachments(dir string) []captureAttachment {
	var found []captureAttachment
	add := func(name, path string) {
		info, err := os.Lstat(path)
		if err != nil || !info.Mode().IsRegular() {
			return
		}
		found = append(found, captureAttachment{name: name, path: path, size: info.Size()})
	}
	for _, name := range []string{"capture.journal", "handshake.json", "python-profile.json", "python-result.json"} {
		add(name, filepath.Join(dir, name))
	}
	if entries, err := os.ReadDir(filepath.Join(dir, "stacks")); err == nil {
		for _, entry := range entries {
			name := entry.Name()
			if strings.HasSuffix(name, ".jsonl") || strings.HasSuffix(name, ".json") || strings.HasSuffix(name, ".trace") || strings.HasSuffix(name, ".pprof") {
				add("stacks-"+name, filepath.Join(dir, "stacks", name))
			}
		}
	}
	// Units the target published for itself. They are not per generation:
	// a unit is what the program's code generator produced, and every
	// process of the capture that loaded it loaded the same one.
	if units, err := os.ReadDir(filepath.Join(dir, "units")); err == nil {
		for _, unit := range units {
			if name := unit.Name(); strings.HasSuffix(name, ".json") {
				add("unit-"+name, filepath.Join(dir, "units", name))
			}
		}
	}
	// Executed-instruction counts the target measured for itself, which
	// CUPTI only lets the process owning the context collect.
	if counts, err := os.ReadDir(filepath.Join(dir, "counts")); err == nil {
		for _, count := range counts {
			if name := count.Name(); strings.HasSuffix(name, ".json") {
				add("count-"+name, filepath.Join(dir, "counts", name))
			}
		}
	}
	if receipts, err := os.ReadDir(filepath.Join(dir, "parity")); err == nil {
		for _, receipt := range receipts {
			name := receipt.Name()
			if strings.HasSuffix(name, ".json") {
				add("parity-"+name, filepath.Join(dir, "parity", name))
			}
		}
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return found
	}
	for _, entry := range entries {
		if !entry.IsDir() || !strings.HasPrefix(entry.Name(), "process-") {
			continue
		}
		for _, name := range []string{"capture.journal", "handshake.json", "overhead-counters.json"} {
			// Capture files use flat names. Keep the process/generation
			// namespace in the basename so archives remain self-contained.
			add("worker-"+entry.Name()+"-"+name, filepath.Join(dir, entry.Name(), name))
		}
		// Module images the agent wrote out of band. They are named under the
		// same worker namespace, which is what keeps two processes that each
		// loaded a first module from colliding on module-0000.
		images, err := os.ReadDir(filepath.Join(dir, entry.Name(), "modules"))
		if err != nil {
			continue
		}
		for _, image := range images {
			name := image.Name()
			if !strings.HasSuffix(name, ".cubin") {
				continue
			}
			add("worker-"+entry.Name()+"-"+name, filepath.Join(dir, entry.Name(), "modules", name))
		}
	}
	sort.Slice(found, func(i, j int) bool { return found[i].name < found[j].name })
	return found
}

// omitAttachment records a file that was not embedded. The digest is of the
// complete file on disk, or of the member itself when it has no file, so a
// separately retained copy stays identifiable.
func omitAttachment(a captureAttachment, reason string) captureOmittedFile {
	var sum string
	if a.path == "" {
		h := sha256.Sum256(a.data)
		sum = hex.EncodeToString(h[:])
	} else if s, err := fileSHA256(a.path); err == nil {
		sum = s
	}
	name, size := a.raw()
	return captureOmittedFile{Name: name, Bytes: size, SHA256: sum, Reason: reason}
}

// fileSHA256 digests a file without holding it in memory.
func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// externalKindCounts counts external-correlation records by namespace. It is a
// fixed array rather than a map so it stays comparable and sums element-wise
// across journals.
type externalKindCounts [cupti.ExternalCorrelationKindSize]uint64

func (c *externalKindCounts) observe(kind cupti.ExternalCorrelationKind) {
	if kind > cupti.ExternalCorrelationKindInvalid && kind < cupti.ExternalCorrelationKindSize {
		c[kind]++
	}
}

func (c externalKindCounts) add(o externalKindCounts) externalKindCounts {
	for i := range c {
		c[i] += o[i]
	}
	return c
}

// chosen is the namespace that gets joined: the lowest-numbered one present,
// or Invalid when the target pushed nothing.
//
// The minimum is not an arbitrary tiebreak. MatchExternal joins one namespace
// per call and the profile holds one cupti.external.kind per sample, so one
// has to be picked; picking the lowest makes the choice a property of which
// namespaces the target used, not of which record the producer happened to
// write first. Two captures of the same workload must not attribute to
// different namespaces because a buffer flushed in a different order.
func (c externalKindCounts) chosen() cupti.ExternalCorrelationKind {
	for i, n := range c {
		if n > 0 {
			return cupti.ExternalCorrelationKind(i)
		}
	}
	return cupti.ExternalCorrelationKindInvalid
}

// note states what was left unjoined when a target pushed into more than one
// namespace, and is empty otherwise.
//
// It exists because the alternative is the fail-open shape: a reader who sees
// "66% of device time carries a framework scope" and no note concludes the
// remaining third had no scope, when part of it had a scope this tool chose
// not to join. The note separates "nothing was pushed there" from "we did not
// join it". It is conditional for the same reason: a caveat printed on every
// capture is read as boilerplate, and then it is not a warning.
func (c externalKindCounts) note(override ...cupti.ExternalCorrelationKind) string {
	var present []cupti.ExternalCorrelationKind
	for i, n := range c {
		if n > 0 {
			present = append(present, cupti.ExternalCorrelationKind(i))
		}
	}
	if len(present) <= 1 {
		return ""
	}
	names := make([]string, len(present))
	for i, k := range present {
		names[i] = externalKindName(k)
	}
	chosen := c.chosen()
	if len(override) != 0 {
		chosen = override[0]
	}
	var unjoined uint64
	var dropped []string
	for _, k := range present {
		if k != chosen {
			unjoined += c[k]
			dropped = append(dropped, externalKindName(k))
		}
	}
	return fmt.Sprintf("%d external namespaces present (%s); only %s was joined, %d record(s) in %s left unattributed",
		len(present), strings.Join(names, ", "), externalKindName(chosen), unjoined, strings.Join(dropped, ", "))
}

// externalKindName is the namespace without the enum's type prefix: Custom0
// rather than ExternalCorrelationKindCustom0, which is what the framework
// documentation calls it.
func externalKindName(k cupti.ExternalCorrelationKind) string {
	return strings.TrimPrefix(k.String(), "ExternalCorrelationKind")
}

// labelExternalCorrelation labels the samples of p with the native
// external-correlation link of the record each was projected from, so a kernel
// carries the ID of the framework scope -- a PyTorch operator, an NCCL
// collective -- that was on the stack when it was launched. The join itself is
// cuptiactivity.MatchExternal, reached through cudaprof.LabelExternal; this
// function only supplies it the two things the capture path has and it does
// not: the records, and which record each sample came from.
//
// A capture whose target pushed no external IDs is returned unlabelled rather
// than labelled not_observed everywhere: nothing was joined, and paying five
// labels per sample to say so on every capture ever taken is not worth it.
//
// One namespace is labelled, because the profile holds one
// cupti.external.kind per sample. A target that pushes into more than one --
// PyTorch uses two -- gets the lowest-numbered one unless a retained stack
// sidecar contains another observed namespace, in which case that namespace
// is preferred. The namespaces left unjoined are stated in profile comments.
//
// scoped identity: the capture session is both session and run, because one
// capture is one run and the artifact retains no separate run ID. Process is
// the process generation's PID. Two generations of one PID inside one capture
// would share a scope and could collide on a correlation ID; MatchExternal
// reports such a collision as ambiguous rather than picking one, so the
// weakness costs attribution, never a wrong attribution.
func labelExternalCorrelation(p *profile.Profile, session string, targetPID uint64, activities []captureActivity, sampleRecords []int, stackKinds map[uint32]bool) (*profile.Profile, error) {
	var counts externalKindCounts
	for _, a := range activities {
		if a.Subtype == "external_correlation" {
			counts.observe(cupti.ExternalCorrelationKind(a.ExternalKind))
		}
	}
	kind := counts.chosen()
	stackKind := cupti.ExternalCorrelationKindInvalid
	for candidate := range counts {
		if counts[candidate] != 0 && stackKinds[uint32(candidate)] && (stackKind == cupti.ExternalCorrelationKindInvalid || candidate < int(stackKind)) {
			stackKind = cupti.ExternalCorrelationKind(candidate)
		}
	}
	if stackKind != cupti.ExternalCorrelationKindInvalid {
		kind = stackKind
	}
	if kind == cupti.ExternalCorrelationKindInvalid {
		return p, nil
	}
	scoped := func(a captureActivity, r cuptix.ActivityRecord) cuptix.ScopedRecord {
		pid := a.Process
		if pid == 0 {
			pid = targetPID
		}
		r.CorrelationID = a.Correlation
		r.DeviceID = a.Device
		return cuptix.ScopedRecord{Session: session, Run: session, Process: strconv.FormatUint(pid, 10), Record: r}
	}
	records := make([]cuptix.ScopedRecord, 0, len(sampleRecords))
	indices := make([]int, len(sampleRecords))
	for i, index := range sampleRecords {
		a := activities[index]
		var r cuptix.ActivityRecord
		switch a.Subtype {
		case "kernel":
			r.Kind = cupti.ActivityKindConcurrentKernel
		case "memcpy":
			r.Kind = cupti.ActivityKindMemcpy
			r.RuntimeCorrelationID = a.RuntimeCorrelation
		case "memset":
			r.Kind = cupti.ActivityKindMemset
		default:
			// Every subtype that becomes a sample must have a native kind, or
			// the join sees a sample it cannot account for. Refusing here
			// names the subtype; letting it through makes LabelExternal report
			// a sample index instead.
			return nil, fmt.Errorf("activity subtype %q has a sample but no native activity kind", a.Subtype)
		}
		r.Start, r.End, r.Bytes = a.Start, a.End, a.Bytes
		indices[i] = len(records)
		records = append(records, scoped(a, r))
	}
	for _, a := range activities {
		if a.Subtype != "external_correlation" {
			continue
		}
		records = append(records, scoped(a, cuptix.ActivityRecord{
			Kind:         cupti.ActivityKindExternalCorrelation,
			ExternalKind: cupti.ExternalCorrelationKind(a.ExternalKind),
			ExternalID:   a.ExternalID,
		}))
	}
	out, err := obs_cudaprof.LabelExternal(p, records, indices, kind)
	if err != nil {
		return nil, err
	}
	// A namespace this capture held and did not join is stated in the
	// profile, where the labels it is missing from are. pprof shows comments
	// alongside the profile, so the reader who asks why a kernel has no
	// cupti.external.id has the answer in the same artifact.
	if note := counts.note(kind); note != "" {
		out.Comments = append(out.Comments, "cupti: "+note)
	}
	return out, nil
}

// writeCapture publishes the capture recording under budget and returns the
// attachments it omitted. The budget is a policy applied to raw attachments
// before anything is written, so a capture whose workload has already run is
// never lost to a size rejection at the end: an artifact that does not fit is
// omitted with its exact size and digest instead.
// writeCaptureLimits encodes a capture for writeCapture. Tests replace it to
// fail a write after its temporary file exists.
var writeCaptureLimits = obs_cudaprof.WriteLimits

func writeCapture(path string, result captureResult, budget captureArtifactBudget) ([]captureOmittedFile, error) {
	return writeCaptureWithProgress(path, &result, budget, nil)
}

func writeCaptureWithProgress(path string, result *captureResult, budget captureArtifactBudget, progress io.Writer) ([]captureOmittedFile, error) {
	hb := startFinalizeHeartbeat(progress, "preparing attachments")
	defer hb.stop()
	// pprof sample values are signed int64. Keep the native uint64 in the
	// status/journal, but refuse to publish a misleading zero when the ordinary
	// projection cannot represent it.
	const maxInt64 = uint64(^uint64(0) >> 1)
	for i, activity := range result.Activities {
		if activity.Valid && activity.Subtype == "memcpy" && activity.Bytes > maxInt64 {
			return nil, fmt.Errorf("activity %d copy bytes %d exceed pprof int64 range", i, activity.Bytes)
		}
	}
	explicitModulePolicy := budget.ModuleCodeBudget > 0 || budget.ModuleCodeMaxEntry > 0 || budget.ModuleFilter != "" || budget.CaptureActiveModules
	budget = budget.effective()
	var maxRecords int64
	if result.Limits != nil {
		maxRecords = result.Limits.MaxRecords
	}
	result.recordLimits(maxRecords, budget)

	// Decide what is embedded before anything is read. Generated content --
	// the compact status and the provenance record -- is the capture itself
	// and is always written; the budget governs the raw attachments, which are
	// dropped one at a time, largest first, until the whole artifact fits.
	var kept []captureAttachment
	var omitted []captureOmittedFile
	var stackSidecar stackSidecarRead
	var activeCubins map[string]bool
	var moduleAccounting *capturefiles.ModuleCodeAccounting
	if result.ScratchDir != "" {
		rawAttachments := scratchAttachments(result.ScratchDir)
		nonCubins, selectedCubins, activeMap, acc, err := selectModuleAttachments(rawAttachments, result, budget, explicitModulePolicy)
		if err != nil {
			return nil, err
		}
		activeCubins = activeMap
		moduleAccounting = acc
		rawAttachments = append(nonCubins, selectedCubins...)
		sort.Slice(rawAttachments, func(i, j int) bool { return rawAttachments[i].name < rawAttachments[j].name })
		type attachmentOutcome struct {
			kept    captureAttachment
			omitted captureOmittedFile
			isOmit  bool
		}
		outcomes := make([]attachmentOutcome, len(rawAttachments))
		var journalIndices []int
		for i, a := range rawAttachments {
			if obs_cudaprof.IsJournalName(a.name) {
				journalIndices = append(journalIndices, i)
				continue
			}
			if a.size > budget.FileBytes {
				outcomes[i] = attachmentOutcome{
					omitted: omitAttachment(a, fmt.Sprintf("exceeds capture file budget of %d bytes", budget.FileBytes)),
					isOmit:  true,
				}
				continue
			}
			outcomes[i] = attachmentOutcome{kept: a}
		}
		// Compress journals concurrently across workers while preserving the
		// deterministic scratchAttachments order in kept/omitted.
		if len(journalIndices) > 0 {
			workers := min(len(journalIndices), max(1, runtime.GOMAXPROCS(0)))
			jobs := make(chan int, len(journalIndices))
			for _, idx := range journalIndices {
				jobs <- idx
			}
			close(jobs)
			var wg sync.WaitGroup
			for range workers {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for idx := range jobs {
						a := rawAttachments[idx]
						encoded, err := compressJournal(a, budget.FileBytes)
						if err != nil {
							reason := fmt.Sprintf("compress capture journal: %v", err)
							if errors.Is(err, obs_cudaprof.ErrJournalTooLarge) {
								reason = fmt.Sprintf("compressed journal exceeds capture file budget of %d bytes", budget.FileBytes)
							}
							outcomes[idx] = attachmentOutcome{
								omitted: omitAttachment(a, reason),
								isOmit:  true,
							}
							continue
						}
						outcomes[idx] = attachmentOutcome{kept: encoded}
					}
				}()
			}
			wg.Wait()
		}
		for _, o := range outcomes {
			if o.isOmit {
				omitted = append(omitted, o.omitted)
			} else {
				kept = append(kept, o.kept)
			}
		}
		var sidecarErr error
		stackPath := filepath.Join(result.ScratchDir, obs_cudaprof.ExternalStacksName)
		stackSidecar, sidecarErr = readExternalStackSidecar(stackPath, uint64(result.TargetPID), result.Session)
		if stackSidecar.exists {
			attachment := captureAttachment{name: obs_cudaprof.ExternalStacksName, path: stackPath, size: int64(len(stackSidecar.data)), data: stackSidecar.data, rawName: obs_cudaprof.ExternalStacksName, rawSize: stackSidecar.rawSize}
			switch {
			case sidecarErr != nil:
				omitted = append(omitted, omitAttachment(attachment, "external stack sidecar damaged: "+sidecarErr.Error()))
			case int64(len(stackSidecar.data)) > budget.FileBytes:
				omitted = append(omitted, omitAttachment(attachment, fmt.Sprintf("external stack sidecar exceeds capture file budget of %d bytes", budget.FileBytes)))
			default:
				kept = append(kept, attachment)
			}
		}
	}
	// IKET sidecars are raw attachments too, so the budget governs them.
	taken := map[string]bool{"capture-status.json": true, "capture-provenance.json": true, obs_cudaprof.Attachment: true}
	for _, a := range kept {
		taken[a.name] = true
	}
	iket, iketRequested := iketSidecars(*result, taken)
	for _, a := range iket {
		if a.size > budget.FileBytes {
			omitted = append(omitted, omitAttachment(a, fmt.Sprintf("IKET sidecar exceeds capture file budget of %d bytes", budget.FileBytes)))
			continue
		}
		kept = append(kept, a)
	}
	// So is the isolation receipt. A reader evaluates isolation from the
	// embedded receipt, so an omitted one reads back as unchecked.
	if raw := result.isolationRaw; len(raw) != 0 {
		a := captureAttachment{name: obs_cudaprof.Attachment, size: int64(len(raw)), data: raw, rawName: obs_cudaprof.Attachment, rawSize: int64(len(raw))}
		if a.size > budget.FileBytes {
			omitted = append(omitted, omitAttachment(a, fmt.Sprintf("isolation receipt exceeds capture file budget of %d bytes", budget.FileBytes)))
		} else {
			kept = append(kept, a)
		}
	}
	if moduleAccounting == nil && (len(result.Modules) > 0 || explicitModulePolicy) {
		_, _, _, acc, err := selectModuleAttachments(nil, result, budget, explicitModulePolicy)
		if err != nil {
			return nil, err
		}
		moduleAccounting = acc
	}
	result.ModuleCode = moduleAccounting
	// Retained producer capability is the only provenance available here.
	// Artifact publication must not initialize a CUDA context or substitute
	// properties of this host for the device that produced these records.
	provData := result.Capability
	baseStatus := compactCaptureStatus(*result)
	if !result.keepScratch {
		// The session directory is removed once this is written; a
		// published capture must not name it.
		baseStatus.ScratchDir = ""
	}
	var metadata []byte
	for {
		result.OmittedFiles = sortedOmissions(omitted)
		status := baseStatus
		status.OmittedFiles = result.OmittedFiles
		status.ModuleCode = moduleAccounting
		status.DetailedRecords = detailedRecordsDisposition(*result)
		var err error
		metadata, err = json.Marshal(struct {
			Status captureStatus `json:"status"`
		}{Status: status})
		if err != nil {
			return nil, err
		}
		total := int64(len(metadata)) + int64(len(provData))
		for _, a := range kept {
			total += a.size
		}
		if total <= budget.TotalBytes || len(kept) == 0 {
			break
		}
		// A journal holds the records every analysis reads, so the module
		// images and other attachments go first — and cold/unlaunched module
		// images go before active/launched ones.
		largest := -1
		for i, a := range kept {
			if strings.HasSuffix(a.name, ".cubin") && !activeCubins[a.name] && (largest < 0 || a.size > kept[largest].size) {
				largest = i
			}
		}
		if largest < 0 {
			for i, a := range kept {
				if !obs_cudaprof.IsJournalName(a.name) && (largest < 0 || a.size > kept[largest].size) {
					largest = i
				}
			}
		}
		if largest < 0 {
			largest = 0
			for i, a := range kept {
				if a.size > kept[largest].size {
					largest = i
				}
			}
		}
		noteTotalBudgetOmittedCubin(moduleAccounting, kept[largest])
		omitted = append(omitted, omitAttachment(kept[largest], fmt.Sprintf("exceeds capture total budget of %d bytes", budget.TotalBytes)))
		kept = append(kept[:largest], kept[largest+1:]...)
	}
	hb.setStage("reading attachments")
	attachments := make(map[string][]byte, len(kept))
	var payloadBytes int64
	for _, a := range kept {
		if a.data != nil {
			attachments[a.name] = a.data
			payloadBytes += int64(len(a.data))
			continue
		}
		if data, err := os.ReadFile(a.path); err == nil {
			attachments[a.name] = data
			payloadBytes += int64(len(data))
		}
	}
	payloadBytes += int64(len(metadata)) + int64(len(provData))
	if result.ParityChecksums {
		for _, a := range result.Activities {
			if a.GraphID != 0 || a.GraphNodeID != 0 || a.Subtype == "graph_trace" {
				return nil, errors.New("parity capture recorded graph execution; disable graphs in the target")
			}
		}
		hasReceipt := false
		for name := range attachments {
			hasReceipt = hasReceipt || strings.HasPrefix(name, "parity-") && strings.HasSuffix(name, ".json")
		}
		if !hasReceipt {
			return nil, errors.New("parity capture has no retained workload boundary receipts; target must write them to CUDAPROF_PARITY_DIR")
		}
	}

	// The budget governs attachments. The status and provenance are written
	// whatever their size, as the selection above already assumes, so the
	// writer's limits are raised to admit them; otherwise a budget smaller
	// than the status refuses the capture that selection decided to write.
	limits := obs_cudaprof.Limits{
		FileBytes:  max(budget.FileBytes, int64(len(metadata)), int64(len(provData))),
		TotalBytes: max(budget.TotalBytes, int64(len(metadata))+int64(len(provData))),
	}
	hb.setStage("building pprof")
	p, sampleRecords := obs_cudaprof.BuildActivityProfileIndex(result.Session, uint64(result.TargetPID), result.Activities, result.APIRecords)
	var err error
	c := &obs_cudaprof.Capture{
		Profile:      p,
		SystemInfo:   result.SystemInfo,
		Descriptors:  result.descriptors,
		Observations: result.observations,
		Files:        map[string][]byte{"capture-status.json": metadata},
		CodeUnavailable: map[string]string{
			"source": "source was not available in this capture",
			"ptx":    "PTX was not available in this capture",
			"cubin":  "CUBIN was not available in this capture",
			"sass":   "SASS was not available in this capture",
		},
	}
	stackData := attachments[obs_cudaprof.ExternalStacksName]
	if len(stackData) != 0 {
		c.Profile, err = labelExternalCorrelation(c.Profile, result.Session, uint64(result.TargetPID), result.Activities, sampleRecords, externalStackKinds(stackData))
		if err != nil {
			return nil, err
		}
		c.Profile, err = labelExternalStacks(c.Profile, result.Activities, result.APIRecords, sampleRecords, stackData, uint64(result.TargetPID))
		if err != nil {
			return nil, err
		}
		if stackSidecar.damaged {
			detail := stackSidecar.damageNote
			if len(stackSidecar.damageFiles) != 0 {
				detail += "; files: " + strings.Join(stackSidecar.damageFiles, ", ")
			}
			c.Profile.Comments = append(c.Profile.Comments, "cudaprof: external stack sidecar damaged; "+detail)
		}
	} else {
		c.Profile, err = labelExternalCorrelation(c.Profile, result.Session, uint64(result.TargetPID), result.Activities, sampleRecords, nil)
		if err != nil {
			return nil, err
		}
		c.Profile, err = labelExternalStacks(c.Profile, result.Activities, result.APIRecords, sampleRecords, nil, uint64(result.TargetPID))
		if err != nil {
			return nil, err
		}
		if stackSidecar.exists {
			why := "sidecar omitted by capture file budget or unreadable"
			for _, item := range omitted {
				if item.Name == obs_cudaprof.ExternalStacksName {
					why = item.Reason
					break
				}
			}
			c.Profile.Comments = append(c.Profile.Comments, "cudaprof: external stack sidecar omitted: "+why)
		}
	}
	// Modules are declared from what was actually embedded, not from what the
	// agent reported writing. The journal census in capture-status.json says
	// what the target loaded; this says what the reader can disassemble, and
	// the two differ exactly by the budget.
	// The driver's number for each stored image, so a sample labelled with
	// it can be matched to the module it came from. The census names the
	// file the agent wrote; the attachment carries that name under its
	// worker namespace, so the census name is a suffix of it.
	//
	// The census is matched by file name, and two workers can each write a
	// module-0000-id22.cubin, so a name alone can be ambiguous. Where the
	// agent recorded digests, the one the stored bytes hash to decides; a
	// stored image that hashes to none of them is not an image the target
	// loaded, and reading samples against it would name the wrong code.
	census := func(attachment string) (captureModule, error) {
		var named []captureModule
		for _, m := range result.Modules {
			if m.File != "" && (attachment == m.File || strings.HasSuffix(attachment, "-"+m.File)) {
				named = append(named, m)
			}
		}
		var got string
		for _, m := range named {
			if m.SHA256 == "" {
				continue
			}
			if got == "" {
				got = fmt.Sprintf("%x", sha256.Sum256(attachments[attachment]))
			}
			if m.SHA256 == got {
				return m, nil
			}
		}
		if got != "" {
			return captureModule{}, fmt.Errorf("module %s: stored image sha256 %s is not one the target loaded", attachment, got)
		}
		if len(named) == 0 {
			return captureModule{}, nil
		}
		return named[0], nil
	}
	for _, a := range kept {
		if !strings.HasSuffix(a.name, ".cubin") {
			continue
		}
		m, err := census(a.name)
		if err != nil {
			return nil, err
		}
		c.Modules = append(c.Modules, obs_cudaprof.Module{
			ID:             strings.TrimSuffix(a.name, ".cubin"),
			DriverID:       m.ID,
			ImageSHA256:    m.SHA256,
			LoadingLibrary: m.LoadingLibrary,
			PTXSHA256:      m.PTXSHA256,
			LibraryVersion: librarySONAMEVersion(m.LoadingLibrary),
			Code:           obs_cudaprof.CodeFiles{CUBIN: a.name},
		})
	}
	attachUnits(c, result.Activities, attachments)
	// PC samples are projected after the modules are declared: a sample names
	// its module by the driver's number, and this is where that number is
	// attached to a stored image.
	if err := projectPCSamples(c, result.PCSamples, attachments); err != nil {
		return nil, err
	}
	projectExecuted(c, attachments)
	// The top-level code roles describe the capture as a whole and stay
	// unavailable: there is no single cubin for a process that loaded several.
	// Saying so, rather than dropping the role, is what keeps a reader from
	// reading the absence as "no device code was captured".
	if len(c.Modules) > 0 {
		c.CodeUnavailable["cubin"] = fmt.Sprintf("no whole-capture CUBIN; %d module images are attached individually", len(c.Modules))
	}
	for name, data := range attachments {
		c.Files[name] = data
	}
	if len(provData) > 0 {
		c.Files["capture-provenance.json"] = provData
	}
	if iketRequested {
		if why := iketUnavailable(len(iket), attachments, iket); why != "" {
			c.CodeUnavailable["iket"] = why
		}
	}
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return nil, err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".cudaprof-status-")
	if err != nil {
		return nil, err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	var output io.Writer = tmp
	if result.planBudget != nil {
		output = &capturePlanOutputWriter{writer: tmp, remaining: int64(result.planBudget.MaxBytes)}
	}
	hb.setStage(fmt.Sprintf("writing pprof (%s)", formatByteSize(payloadBytes)))
	if err := writeCaptureLimits(output, c, limits); err != nil {
		_ = tmp.Close()
		return nil, err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return nil, err
	}
	if err := tmp.Close(); err != nil {
		return nil, err
	}
	// Link publishes the completed file without replacing an existing output.
	// Unlike rename-on-Unix, this keeps a concurrent capture from clobbering a
	// previously selected recording. The temporary file and destination stay
	// in one directory, so publication is atomic with respect to readers.
	if err := os.Link(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return nil, fmt.Errorf("publish capture: %w", err)
	}
	if err := os.Remove(tmpName); err != nil {
		return nil, fmt.Errorf("remove temporary capture: %w", err)
	}
	return result.OmittedFiles, nil
}

// writeCaptureStatus is writeCapture, discarding the omissions.
func writeCaptureStatus(path string, result captureResult, budget captureArtifactBudget) error {
	_, err := writeCapture(path, result, budget)
	return err
}

func formatByteSize(b int64) string {
	const unit = 1024
	if b < unit {
		return fmt.Sprintf("%d B", b)
	}
	div, exp := int64(unit), 0
	for n := b / unit; n >= unit; n /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %cB", float64(b)/float64(div), "KMGTPE"[exp])
}

// printCaptureHelp documents the capture flags. The budget defaults, the
// collection-policy vocabulary and the partial outcome are interpolated from
// the constants that enforce them rather than transcribed, so help that
// disagrees with behaviour cannot be written.
func printCaptureHelp() {
	fmt.Print(captureHelp())
}

// captureHelp is the help text itself, separated from printing it so a test can
// read it without swapping os.Stdout for a pipe.
func captureHelp() string {
	return fmt.Sprintf(`Usage: cudaprof capture [options] -- command [args...]

Options:
  --capture-plan <path>         run a validated bounded provider plan in separate passes
  --capture-plan-cooperative    accept target-owned provider publications and code receipts;
                                requires --capture-plan, preserves replay isolation
  --inject <path>               path to CUPTI agent shared library (or set CUDAPROF_INJECT);
                                the default is cupti_agent.so beside this command or in
                                GOBIN, built by go generate ./x/cmd/cudaprof or, with
                                no Go toolchain, by cudaprof agent -build
  --inject-mode <mode>          how the agent is loaded: preload (default) sets LD_PRELOAD,
                                so every process the target starts loads it; cuda-injection
                                sets CUDA_INJECTION64_PATH, so the driver loads it during
                                cuInit and only processes that use CUDA write a journal
  --no-inject                   run target uninstrumented without injection library
                                CUDAPROF_CORRELATE defaults to 1; an inherited value
                                such as 0 is preserved
  --json                        write JSON status summary to stdout
  --launch-manifest             attach an opt-in metadata-only launch manifest;
                                unknown callback layouts remain UNREAD
  --iteration-marker <regex>    after writing -o, run the cudaprof iterations gate with
                                iterations beginning at kernels matching regex, and fail
                                the capture with status 2 when it fails
  --skip-iterations <N>         warm-up iterations the gate excludes (default 1)
  --expect-markers <N>          the number of times the marker must fire
  --witness-device-completion   with --stamp-device, --observe-isolation and
                                --api-records=all, give the target a
                                CUDAPROF_COMPLETION_MARKER value. After its
                                final successful CUDA context or device sync, emit
                                that exact value with nvtxMarkA on the same thread.
                                The controller also verifies the CUPTI sync and
                                all device work before qualifying completion.
  --stamp-device                record the identity of the sole CUDA-visible GPU
                                and the CUDA and NVIDIA driver versions
  --stamp-env <names>           record the values of these environment variables in the
                                capture, comma separated, exact names or a NAME* prefix.
                                The capture always records a digest of the target's whole
                                environment, which says whether two captures are the same
                                arm; this names the variables whose values are disclosed
  -o <path>                     write capture output to file or directory. An existing
                                output is kept and the capture refused, unless it holds no
                                activity records: a capture that observed nothing must not
                                block the retry under its own name. The decision is the
                                file's record count, never a flag or the name
  --max-records <N>             maximum records decoded from one journal (default %d);
                                bounds decoding only -- it cannot recover a record the
                                producer never wrote, and a journal that exceeds it fails
                                the capture rather than being silently truncated
  --capture-file-bytes <N>      maximum bytes for one embedded artifact (default %d);
                                a journal is measured against this compressed, and one that
                                does not fit is omitted, which makes the capture unusable
                                for cudaprof gaps
  --capture-total-bytes <N>     maximum bytes for the whole capture artifact (default %[3]d)
  --module-code-budget <N>      maximum total bytes of embedded module CUBIN images
                                (default 128MiB; accepts K/M/G suffixes; sets
                                CUDAPROF_MODULE_TOTAL_BYTES). Hot/launched modules are
                                retained ahead of cold modules when over budget
  --module-code-max-entry <N>   maximum bytes for a single module CUBIN image (default:
                                --capture-file-bytes; accepts K/M/G suffixes; sets
                                CUDAPROF_MODULE_FILE_BYTES)
  --module-filter <regex>       retain only module images whose launched kernels, ELF
                                .text.<kernel> symbols, or module names match regex
                                (alias: --code-kernel-filter)
  --capture-active-modules-only retain only module images actually referenced by kernels
                                launched in the capture window (deferred on finalize)
  --observe-isolation         sample GPU residency under an existing live gpu-lock; never acquire one
  --isolation-receipt FILE      retain a bounded parent observer v1 receipt; unbound stays unchecked
  --require-isolation          require sampled clear after retaining the capture
  --keep-scratch                keep the session directory the target's processes wrote into,
                                and name it on stderr. Without it the directory is removed
                                once the output is written, or kept and named when writing
                                the output failed. Sessions are created in the directory
                                CUDAPROF_CAPTURE_SCRATCH names, by default
                                ~/tmp/cudaprof-capture
  --allow-partial               exit zero for a capture that omitted an attachment over the
                                budget or holds a journal over --max-records. Without it
                                the capture is still written, and the command exits 2
                                naming the flags to rerun with, sized from this run. The
                                bounds used are recorded as "limits" in capture-status.json
                                and in the capture manifest, so cudaprof's readers admit
                                the capture without restating them
  --allow-incomplete            admit a partial capture when an explicitly requested mode
                                such as --hw-trace fell back (outcome partial-hw-trace)
  --output-digest-file FILE     after the target exits, record the first line of FILE
                                (a digest of the target's output, such as a logits hash)
                                as output_digest in capture-status.json; also
                                CUDAPROF_OUTPUT_DIGEST_FILE. cudaprof delta labels two
                                captures with different digests "different computation"
  --hw-trace[=false]            request hardware event system (HES) kernel timestamps via
                                CUPTI_ACTIVITY_ATTR_ENABLE_HES / cuptiActivityEnableHWTrace
                                inside CUPTI_CBID_RESOURCE_CU_INIT_FINISHED (sets
                                CUDAPROF_HW_TRACE). Off by default; if HES is unsupported
                                or CUPTI falls back to semaphore tracing, the capture is
                                marked run_completeness: "partial" (outcome partial-hw-trace)
                                and fails unless --allow-incomplete is set
  --pm-sampling[=false]         enable periodic CUPTI PM sampling (cuptiPmSamplingEnable;
                                sets CUDAPROF_PM_SAMPLING=1). Off by default for zero
                                overhead. Collects timeline-aligned SM active, tensor pipe,
                                and NVLink throughput metrics plus collector overhead stats
  --pm-sampling-interval-us <N> PM sampling period in microseconds (1 to 1000000, default
                                1000; sets CUDAPROF_PM_SAMPLING_INTERVAL_US, implies
                                --pm-sampling)
  --pm-metrics <list>           comma-separated CUPTI PM sampling metric names (sets
                                CUDAPROF_PM_METRICS, implies --pm-sampling)
  --capture-range <mode>        %[4]s (default) or %[5]s, which collects only between
                                the target's own cuProfilerStart and cuProfilerStop
                                (driver.ProfilerStart/ProfilerStop in Go); sets
                                CUDAPROF_CAPTURE_RANGE in the target. Each range edge in
                                phase_receipt records the GPUs' SM and memory clocks,
                                temperature and power, read through NVML by cudaprof as
                                it sees the edge, and lag_nanos after it; wall_clock
                                places the edges in wall time
  --finalize <trigger>          when the agent flushes and finalizes: %[6]s (default),
                                %[7]s, on the target's cuProfilerStop, or %[11]s, on
                                the target's exit_group syscall. A Go target exits through
                                exit_group and runs neither the agent's atexit handler nor
                                its ELF destructor, so %[6]s finalization never fires for it;
                                a ProfilerStop before exit, or %[11]s, is what publishes
                                the capture. capture warns before running a Go binary
                                with neither, and fails the run with outcome
                                go-exit-not-finalized when its journal then holds no
                                activity. %[11]s holds the syscall with a seccomp
                                filter until the capture is finalized; the filter sets
                                no_new_privs (an exec cannot gain privileges) and is
                                inherited by children, whose exit_group fails with ENOSYS
                                if they outlive the target. Independent of --capture-range,
                                which decides what is collected rather than when it is
                                published; sets CUDAPROF_FINALIZE
  --finalize-request <path>     let the controller finalize the capture while the target
                                runs: when <path> appears, or the controller receives
                                SIGUSR1, every process of the capture flushes CUPTI and
                                closes its journal (finalize trigger "controller") and
                                keeps running. The controller waits, up to
                                --drain-timeout, for each running process to
                                acknowledge and writes its receipt to <path>.done.
                                For a framework that ends its workers with SIGKILL:
                                run cudaprof finalize <path>, which waits for the
                                receipt, before the framework shuts down. A kill after
                                the receipt loses nothing; a kill before it leaves
                                that process killed-with-records and the run partial.
                                Collection ends at the request. Needs an agent whose
                                capability reports finalize_request; sets
                                CUDAPROF_FINALIZE_REQUEST
  --finalize-after <duration>   raise the same finalize <duration> after the target
                                starts, with no caller: a capture of a server that is
                                never told to stop, or of one whose shutdown the caller
                                does not control, covers its first <duration> and is
                                whole when the server is later killed. The receipt is
                                in the capture status (finalize_request, source
                                "timer"), and in <path>.done when --finalize-request
                                is also given; SIGUSR1 still finalizes sooner
  --graphs=off                  request eager execution in the target
  --parity-checksums            enable eager launch blocking and retain workload boundary receipts
                                (target writes per-rank JSON to CUDAPROF_PARITY_DIR)
  --graph-trace <mode>          how CUDA graph replays are traced: %[9]s (default), one
                                envelope per replay and no records for the kernels inside it
                                (CUPTI's GRAPH_TRACE kind, low overhead), or %[10]s, one
                                kernel record per graph node carrying its graph and node ids
                                (opt-in per-node attribution). The capture states the mode in
                                effect as the agent capability's graph_trace_mode; sets
                                CUDAPROF_GRAPH_TRACE. Use node-sampled for approximate
                                node windows (default one in 32 windows of four launches).
  --graph-node-sample-every N   Capture one node window out of N. Zero or one disables sampling.
  --graph-node-sample-window W  Set launches per sampled node window (default four).
  --flush-interval <duration>   have the agent flush CUPTI's activity buffers this often, so a
                                target that never finalizes still publishes records (sets
                                CUDAPROF_FLUSH_INTERVAL_MS, whole milliseconds). Such a run
                                leaves no finalized record and needs --recover-unfinalized
  --recover-unfinalized         admit records from a generation that decoded completely and
                                passed every identity and ordering check but wrote no finalized
                                record. Its own outcome is unknown, so the capture is reported
                                as %[8]s and is never successful
  --trace                       enable CUDA activity tracing (default true)
  --api-activity[=false]        collect runtime and driver API attribution (default true);
                                false collects none: sets CUDAPROF_API_ACTIVITY in the target
  --api-records <mode>          which API records to keep: referenced (the agent's default)
                                keeps the launch, copy, memset and synchronization records
                                that activity records name and counts every other call per
                                cbid in api_calls; all keeps every record, ~87-92%% of a
                                journal; off keeps none. Sets CUDAPROF_API_RECORDS in the
                                target, which takes precedence over --api-activity
  --host-sample-hz <n>          sample native host thread states and CPU ticks at n Hz (1-1000);
                                0 disables inherited host sampling. This records no stacks;
                                correlate host stacks separately with perf
  --unified-memory             opt in to supported UM migration/fault tracing; native refusals retained
  --memory-policy              retain managed-range query/advice/prefetch request callbacks
  --memory-timeline            opt in to GPU memory-over-time hooks (VMM, stream-ordered pools, sync allocs)
  --stacks                     enable instrumented Go/Python stack journals; requires target adapters
  --annotate-graphs[=mode]     capture-only Python module NVTX annotation during CUDA graph capture:
                               off by default. A bare flag or =on enables annotations.
                               Hooks are installed only between CUDAGraph.capture_begin and
                               capture_end so steady-state replays and eager paths pay zero overhead;
                               sets CUDAPROF_ANNOTATE_GRAPHS and records annotate_graphs in
                               capture-status.json
  --run-id <id>                run identifier for joining captures, summaries, fleet, and OTLP
                               (fallback: CUDAPROF_RUN_ID)
  --harness-commit <sha>       load-test harness commit SHA (fallback: CUDAPROF_HARNESS_COMMIT)
  --pod-uid <uid>              Kubernetes Pod UID (fallback: CUDAPROF_POD_UID, POD_UID)
  --generation-id <id>         in-Pod restart generation index (fallback: CUDAPROF_GENERATION_ID)
  --memsets                     collect memset activity. Off by default: with it on,
                                cuGraphLaunch has faulted inside libcuda for a CUDA-graph
                                MLX workload on GB10. Without it a target's memsets are
                                counted as idle. The capture states the choice as the agent
                                capability's memsets_requested; sets CUDAPROF_MEMSETS to 0
                                or 1 in the target, overriding an inherited value
  --metrics <sets>              hardware counters per kernel: named sets (icache, icache-l2) and
                                counter names, comma-separated, or on, or off. The agent profiles a
                                few launches of each kernel and no kernel runs twice; a
                                profiled launch costs about 9 ms on a GB10 and is listed in
                                the status, so its timing can be set aside. Without the flag
                                a capture collects icache within 1%% of the run after a
                                one-time 0.4 s, and so nothing in the first second; with
                                it, three sets of every kernel, from the first launch on,
                                and --metrics=on is that for the default set. A
                                counter the chip lacks is reported by name, and a request
                                that cannot be met is recorded with its reason and never
                                fails the capture. Read the result with cudaprof icache
  --metrics-exclude <re>        never profile a kernel whose symbol name matches this POSIX
                                extended regular expression
  --pcsampling                  sample program counters inside the target, so the capture
                                carries per-line device work and not only per-kernel time
                                (sets CUDAPROF_PCSAMPLING). Off by default: measured on GB10
                                it costs 25-27 microseconds of host drain per launch
  --pcsampling-period <n>       sampling period exponent, 5 to 31, smaller is more frequent
                                (implies --pcsampling, sets CUDAPROF_PCSAMPLING_PERIOD)
  --crash-trace <n>             if the target dies of a fault (SIGSEGV, SIGBUS, SIGILL, SIGFPE
                                or SIGABRT), have the agent write its last n CUDA API calls,
                                1 to 4096, to the target's standard error before the process
                                dies (sets CUDAPROF_CRASH_TRACE). Every API call then passes
                                through an agent callback, and a Go target that crashes in C
                                code loses its own traceback
  --gemms                       record each cuBLASLt matmul (shape, types, beta, algorithm)
                                and the kernels it launched, for cudaprof gemms (sets
                                CUDAPROF_GEMMS). Off by default: the library formats a line
                                per call
  --dependencies                record driver callback receipts for stream, event and graph
                                dependencies (sets CUDAPROF_DEPENDENCIES). Off by default
  --graph-lifecycle             record graph and executable handle lifecycle callbacks (sets
                                CUDAPROF_GRAPH_LIFECYCLE). Off by default
  --args                        copy each kernel launch's argument bytes at its API entry, by
                                kernelParams or extra, and join them to kernel records by
                                correlation id (sets CUDAPROF_ARGS). Pointers are copied as
                                values, never followed; sizes come from cuFuncGetParamInfo
                                (CUDA 12.4+). Off by default; the status reports coverage in
                                args and gpu.pprof labels each kernel sample args_hex
  --args-queue <n>              the agent's argument queue, 1 to 65536 records of 4 KiB (sets
                                CUDAPROF_ARGS_QUEUE; default 2048)
  --args-launch-bytes <n>       argument bytes copied per launch, 1 to 32764 (sets
                                CUDAPROF_ARGS_LAUNCH_BYTES; default 4096)
  --args-total-bytes <n>        argument bytes copied per capture (sets
                                CUDAPROF_ARGS_TOTAL_BYTES; default 64 MiB)
  --buffer-pool <n>             CUPTI activity buffers the agent may hold at once, 1 to 256
                                (sets CUDAPROF_BUFFER_POOL; default 64). Every agent budget is
                                exported, at its flag's value or its default, never at a
                                value inherited from the environment; the status lists every
                                CUDAPROF_ knob the agent reads in native_knobs, and any
                                budget or switch its capability record reports otherwise
                                in native_knob_mismatch. An inherited agent switch that no
                                flag here sets is refused unless it holds the agent's
                                default (see native_knobs.go)
  --api-callbacks <mode>        all records every runtime and driver API call through CUPTI's
                                callback API, with its correlation id, cbid, name, thread,
                                enter and exit times, and joins each to its API activity
                                record (sets CUDAPROF_API_CALLBACKS); the status reports the
                                calls in api_callbacks, cbids the activity API missed in
                                callback_only. A diagnostic: every call takes a ring
                                admission, the capture is labelled diagnostic, and a campaign
                                arm using it is UNQUALIFIED at best. off (the default) enables
                                no extra callback
  --markers                     enable NVTX marker activity in graph mode
  --driver-activity             enable CUPTI driver API activity in graph mode
  --overhead-counters           retain opt-in agent callback, flush CPU, and mutex attribution
  --diag-timing                 record the agent's own journal writes, CUPTI flushes, buffer
                                completions, admission waits and argument copies with their
                                CLOCK_MONOTONIC times (sets CUDAPROF_DIAG_TIMING); read them
                                with cudaprof diag. Off by default
  --follow-children[=false]     count the generations of processes the target spawned in this
                                capture's totals and projection (default true). Injection is
                                inherited across exec, so a child runs the agent and writes its
                                own generation either way; =false leaves those records out of
                                the totals while their journals stay attached, their counts and
                                dispositions stay in worker_generations, and a child that never
                                finalized still costs the run its completeness. The capture
                                publishes the choice as children_followed
  --processes <selection>       which child process generations are part of the capture:
                                all (default), target (the target's own generation
                                only), or cmd:REGEXP (the target, and each child whose
                                command line matches). An unselected generation is still
                                read and listed, in worker_generations and
                                process_completeness, and its journal stays attached;
                                its records are in no total, cudaprof compare, gaps and
                                iterations skip its journal, and how it ended costs the
                                run nothing. The command line is read by the controller
                                while the process runs, so a child gone within a poll
                                (20ms) of starting matches no pattern. Every status
                                classifies each generation as finalized,
                                killed-after-finalize, killed-with-records, empty or
                                failed; cudaprof processes prints them. A process that
                                ran no CUDA is empty and never makes a run partial.
                                --inject-mode=cuda-injection is the other narrowing: the
                                agent then loads only in a process that initializes CUDA
  --summary <path>              write the controller's own output -- status, warnings,
                                the reason for a nonzero exit -- to <path> as one JSON
                                document (schema cudaprof.capture-summary, version 1)
                                when the capture ends, and write none of it to stdout
                                or stderr, which then carry only the target's output
                                and the one line a failing capture exits on. Without
                                the flag the same document is written beside the
                                output, at <-o path>.status.json, and the controller's
                                messages stay on stderr. Either way stdout is the
                                target's: the controller adds its status to it only
                                under --json, and its headline only on a terminal
  --summary-dir <dir>           on finalize, write compact JSON summaries
                                (processes.json, kernels.json, advise.json,
                                launches.json, fleet-sample.json) into <dir>
                                so small text summaries can leave a Pod without
                                pulling the full .pprof capture
  --exclude <kernel>            drop kernels whose name contains this substring from the
                                projection (repeatable). The agent has already run, so this
                                removes nothing from the capture: the totals above stay journal
                                totals, excluded_records and excluded_nanos report what the
                                projection left out (activity_samples == activity_records -
                                excluded_records), the attached journals still hold every
                                record, and cudaprof gaps, which reads them, still sees the
                                excluded kernels. API records are not matched
  --process-group <policy>      new (default) or inherited; inherited delegates group cleanup
  --timeout <duration>          execution timeout
  --drain-timeout <duration>    drain timeout after target completion
  --require-complete            require complete capture without dropped records

Without a capture plan, capture records the existing CUPTI activity timeline.
The opt-in cooperative plan composes target-owned range, PM and SASS collection
with separate replay identities. Missing or incomplete providers remain so.
github.com/tmc/lib/nvidia/x/cuptirange owns range profiling with user replay;
cuptimetrics lists the metrics a given chip offers.
`, captureMaxRecords, captureFileBytes, captureTotalBytes,
		captureRangeNone, captureRangeProfilerAPI, finalizeExit, finalizeProfilerStop, captureOutcomePartialRecovered,
		graphTraceGraph, graphTraceNode, finalizeExitGroup)
}

type deviceProvenance struct {
	Device            string `json:"device,omitempty"`
	Arch              string `json:"arch,omitempty"`
	ComputeCapability string `json:"compute_capability,omitempty"`
	SMCount           int    `json:"sm_count,omitempty"`
	MaxWarpsPerSM     int    `json:"max_warps_per_sm,omitempty"`
	MaxBlocksPerSM    int    `json:"max_blocks_per_sm,omitempty"`
}

// maxOutputDigestBytes bounds the digest line read from --output-digest-file.
const maxOutputDigestBytes = 1024

// outputDigestPath returns opts.OutputDigestFile, resolved against the
// target's working directory, which is where a relative name the target
// writes lands.
func outputDigestPath(opts captureOptions) string {
	p := opts.OutputDigestFile
	if p == "" || filepath.IsAbs(p) || opts.Dir == "" {
		return p
	}
	return filepath.Join(opts.Dir, p)
}

// statOutputDigest returns the modification time of the digest file before
// the target runs, or the zero time when there is none.
func statOutputDigest(path string) time.Time {
	if path == "" {
		return time.Time{}
	}
	fi, err := os.Stat(path)
	if err != nil {
		return time.Time{}
	}
	return fi.ModTime()
}

// stampOutputDigest records the first line of the file the target wrote its
// output digest to. A missing, unreadable or unrewritten file is recorded as
// an error, not a digest: an absent digest must not read as a matching one,
// and a file the run did not write holds an earlier run's digest.
func stampOutputDigest(result *captureResult, path string, before time.Time) {
	if path == "" {
		return
	}
	if !before.IsZero() && !statOutputDigest(path).After(before) {
		result.OutputDigestError = fmt.Sprintf("read output digest: %s: not rewritten by this run (modified %s)", path, before.Format(time.RFC3339Nano))
		return
	}
	digest, err := readOutputDigest(path)
	if err != nil {
		result.OutputDigestError = err.Error()
		return
	}
	result.OutputDigest = digest
}

func readOutputDigest(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("read output digest: %w", err)
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxOutputDigestBytes+1))
	if err != nil {
		return "", fmt.Errorf("read output digest: %w", err)
	}
	line, _, _ := strings.Cut(string(data), "\n")
	line = strings.TrimSpace(line)
	switch {
	case len(line) > maxOutputDigestBytes:
		return "", fmt.Errorf("read output digest: %s: first line longer than %d bytes", path, maxOutputDigestBytes)
	case line == "":
		return "", fmt.Errorf("read output digest: %s: empty", path)
	}
	return line, nil
}
