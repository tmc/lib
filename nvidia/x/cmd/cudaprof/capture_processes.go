package main

import (
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

// Process completeness.
//
// A capture of a serving framework is a capture of many processes: a
// launcher, the workers it starts, the helpers those start. Injection is
// inherited across exec, so each of them loads the agent and writes a
// journal of its own, called a generation, and each ends in its own way.
// run_completeness is one word for all of them. This block is the reasons:
// one entry per generation, with the state the journal proves, and the
// counts the verdict was taken from.
//
// A generation is in exactly one state:
//
//   - finalized: the journal ends in a finalized record and holds device
//     work. Everything CUPTI held was flushed first, so the journal is the
//     generation's whole capture, whatever the process did afterwards.
//   - killed-after-finalize: finalized, and the process was then seen to die
//     by SIGKILL. The signal cannot be caught, so the finalized record was
//     written before it and nothing was lost to it. The controller holds a
//     wait status for the target only, so only the target is ever reported
//     this way; a child that was killed after finalizing reads finalized.
//   - killed-with-records: the journal has no finalized record and the
//     generation had device work: records it flushed, CUPTI's request for a
//     buffer, or a final frame cut off mid-write. What CUPTI still held died
//     with the process, so the journal is a prefix of unknown length. A
//     SIGKILL is the usual cause; a runtime that exits without running
//     libc's exit path (Go) is the other.
//   - empty: the generation had no device work. Either it finalized with
//     no kernel, copy or set record -- a process that initialized CUDA and
//     launched nothing -- or it has no finalized record and the producer's
//     own notes show CUPTI never asked it for a buffer. It contributes
//     nothing and lost nothing, however it ended; the disposition says
//     which of the two it was.
//   - failed: the agent could not load, reported a failure of its own, or
//     left a journal that does not decode.
//
// finalized, killed-after-finalize and empty qualify. killed-with-records
// and failed do not, and one of either among the selected generations makes
// the run partial. An unselected generation is listed and counts for
// nothing; see processSelection.
const processCompletenessSchema = 1

const (
	processFinalized           = "finalized"
	processKilledAfterFinalize = "killed-after-finalize"
	processKilledWithRecords   = "killed-with-records"
	processEmpty               = "empty"
	processFailed              = "failed"
)

// processCompleteness is the process_completeness block of a capture status.
// Its counts are of selected generations and sum to their number.
type processCompleteness struct {
	Schema int `json:"schema"`
	// Selection is the --processes value the capture ran under.
	Selection           string `json:"selection"`
	Finalized           uint64 `json:"finalized"`
	KilledAfterFinalize uint64 `json:"killed_after_finalize"`
	KilledWithRecords   uint64 `json:"killed_with_records"`
	Empty               uint64 `json:"empty"`
	Failed              uint64 `json:"failed"`
	Unselected          uint64 `json:"unselected"`
	// Complete reports that every selected generation qualifies. It says
	// nothing about dropped records, which run_completeness also counts.
	Complete bool `json:"complete"`
	// Reason names the generations that cost the run its completeness.
	Reason string `json:"reason,omitempty"`
	// TargetEndNanos is when the controller saw the target end, on the
	// timeline of each generation's finalize_monotonic_nanos.
	TargetEndNanos uint64              `json:"target_end_monotonic_nanos,omitempty"`
	Generations    []processGeneration `json:"generations"`
}

// processGeneration is one process generation of a capture.
type processGeneration struct {
	Process    uint64 `json:"process"`
	Generation uint64 `json:"generation"`
	// Role is "target" for the command the controller started and "child"
	// for every process below it.
	Role    string `json:"role"`
	Command string `json:"command,omitempty"`
	State   string `json:"state"`
	// Selected is false for a generation --processes left out.
	Selected bool `json:"selected"`
	// Disposition is the generation's worker_generations disposition.
	Disposition     string `json:"disposition"`
	FinalizeTrigger string `json:"finalize_trigger,omitempty"`
	// FinalizeNanos is when the generation finalized, on the timeline of
	// the block's target_end_monotonic_nanos; zero when it never did.
	FinalizeNanos   uint64 `json:"finalize_monotonic_nanos,omitempty"`
	Records         uint64 `json:"records"`
	ActivityRecords uint64 `json:"activity_records"`
	DeviceActive    bool   `json:"device_active,omitempty"`
	// End is how the process was seen to end: "exit N" or "signal NAME" for
	// the target, and empty for a child, which is not the controller's to
	// wait for.
	End       string            `json:"end,omitempty"`
	Failure   string            `json:"failure,omitempty"`
	Schedstat *processSchedstat `json:"schedstat,omitempty"`
}

// noteJournal records what one journal read says about its generation.
func (w *captureWorker) noteJournal(state journalState, records wire.Stats, err error) {
	w.FinalizeTrigger, w.FinalizeNanos = state.finalizeTrigger, state.finalizedNanos
	w.NoDeviceWork = state.finalized && (state.initializedNoActivity || state.noCUDA)
	w.DeviceActive = state.deviceActive || records.Records > 0
	// An unfinalized journal decoded to its end, so what it holds is known
	// even though none of it is admitted.
	if errors.Is(err, errJournalNotFinalized) && w.Records == 0 {
		w.Records, w.ActivityRecords = state.records, records.Records
	}
}

// targetWorker completes the entry of a target generation.
func targetWorker(opts observeOptions, state journalState, records wire.Stats, err error, w captureWorker) captureWorker {
	w.noteJournal(state, records, err)
	w.Command = opts.selection.command(w.Process, w.Generation)
	w.Schedstat = opts.selection.schedstat(w.Process, w.Generation)
	return w
}

// state classifies a generation. killed says the process was seen to die
// by SIGKILL.
func (w captureWorker) state(killed bool) string {
	switch {
	case w.Disposition == captureWorkerNoCUDA && w.Failure == "":
		return processEmpty
	case w.Disposition == "finalized" && w.Failure == "" && w.NoDeviceWork:
		// Finalized with no device work: the disposition and the trigger
		// say how it ended, and the state says it had nothing.
		return processEmpty
	case w.Disposition == "finalized" && w.Failure == "":
		if killed {
			return processKilledAfterFinalize
		}
		return processFinalized
	case w.Disposition == captureWorkerUnfinalizedPartial, w.Failure == errJournalNotFinalized.Error(), w.Failure == errJournalTruncated.Error():
		// The failure text is the evidence, because it is what a status
		// read back from a capture still holds.
		return processKilledWithRecords
	}
	return processFailed
}

// buildProcessCompleteness classifies every generation of result. It reads
// only what result already holds, so it is called once when the journals
// have been observed and again when the target's wait status is known.
func buildProcessCompleteness(result captureResult) *processCompleteness {
	p := &processCompleteness{Schema: processCompletenessSchema, Selection: result.processSelection, Complete: true, TargetEndNanos: result.TargetEndNanos}
	if p.Selection == "" {
		p.Selection = processesAll
	}
	end := ""
	switch {
	case result.TargetSignal != "":
		end = "signal " + signalName(result.TargetSignal)
	case result.State == captureStateFinalized:
		end = fmt.Sprintf("exit %d", result.TargetExitCode)
	}
	killed := signalName(result.TargetSignal) == "SIGKILL"
	workers := result.WorkerGenerations
	if result.targetGeneration.Process != 0 {
		workers = append([]captureWorker{result.targetGeneration}, workers...)
	}
	var costly []string
	for _, w := range workers {
		g := processGeneration{
			Process: w.Process, Generation: w.Generation, Role: "child", Command: w.Command,
			Selected: !w.Unselected, Disposition: w.Disposition, FinalizeTrigger: w.FinalizeTrigger, FinalizeNanos: w.FinalizeNanos,
			Records: w.Records, ActivityRecords: w.ActivityRecords, DeviceActive: w.DeviceActive, Failure: w.Failure,
			Schedstat: w.Schedstat,
		}
		target := result.TargetPID > 0 && w.Process == uint64(result.TargetPID)
		if target {
			g.Role, g.End = "target", end
		}
		g.State = w.state(target && killed)
		p.Generations = append(p.Generations, g)
		if !g.Selected {
			p.Unselected++
			continue
		}
		switch g.State {
		case processFinalized:
			p.Finalized++
		case processKilledAfterFinalize:
			p.KilledAfterFinalize++
		case processEmpty:
			p.Empty++
		case processKilledWithRecords:
			p.KilledWithRecords++
			costly = append(costly, fmt.Sprintf("pid %d %s (%d record(s) flushed, no finalized record)", g.Process, g.State, g.ActivityRecords))
		default:
			p.Failed++
			costly = append(costly, fmt.Sprintf("pid %d %s (%s)", g.Process, g.State, firstNonEmpty(g.Failure, g.Disposition)))
		}
	}
	sort.SliceStable(p.Generations, func(i, j int) bool {
		a, b := p.Generations[i], p.Generations[j]
		if (a.Role == "target") != (b.Role == "target") {
			return a.Role == "target"
		}
		if a.Process != b.Process {
			return a.Process < b.Process
		}
		return a.Generation < b.Generation
	})
	if len(costly) > 0 {
		p.Complete = false
		p.Reason = strings.Join(costly, "; ")
	}
	return p
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

// formatProcessRankName returns a readable fallback rank/process name for
// (pid, generation). When a PID has only one generation (the common case,
// including GB300 runs with large monotonic generation numbers), it returns
// "pidP" alone; when a PID has multiple generations, it appends ".G" to
// disambiguate them.
func formatProcessRankName(pid, generation uint64, multiGen bool) string {
	if multiGen {
		return fmt.Sprintf("pid%d.%d", pid, generation)
	}
	return fmt.Sprintf("pid%d", pid)
}

// fallbackRankNames maps each (process, generation) pair in gens to its
// readable fallback rank name: "pidP" when the PID appears once, or "pidP.G"
// when the same PID has more than one generation.
func fallbackRankNames(gens []processGeneration) map[[2]uint64]string {
	counts := make(map[uint64]int, len(gens))
	for _, g := range gens {
		counts[g.Process]++
	}
	out := make(map[[2]uint64]string, len(gens))
	for _, g := range gens {
		out[[2]uint64{g.Process, g.Generation}] = formatProcessRankName(g.Process, g.Generation, counts[g.Process] > 1)
	}
	return out
}

// Process selection.
//
// Every process the target starts loads the agent, and by default every one
// of them is part of the capture: its records are in the totals, and its
// failure to finalize makes the run partial. --processes narrows that to
// the processes the measurement is about. A generation left out is still
// read and still listed, with its state and its counts; its records are not
// admitted, and how it ended costs the run nothing.
//
//   - all: every generation. The default.
//   - target: the target's own generation only.
//   - cmd:REGEXP: the target, and each child whose command line matches
//     REGEXP. The command line is read by the controller while the process
//     runs, so a child that exits before it is read matches nothing.
//
// The target's generation is always selected: its wait status is the run's,
// and a capture cannot stand aside from the command it was asked to run.
const (
	processesAll    = "all"
	processesTarget = "target"
)

// processSelection is a parsed --processes value and the command lines the
// controller read. The zero value selects everything.
type processSelection struct {
	spec string
	re   *regexp.Regexp
	// commands holds the last command line read for each generation, and
	// first the first, which differs when a process renamed itself.
	commands   map[[2]uint64]string
	first      map[[2]uint64]string
	schedstats map[[2]uint64]*processSchedstat
}

// parseProcessSelection parses a --processes value.
func parseProcessSelection(spec string) (processSelection, error) {
	switch {
	case spec == "" || spec == processesAll:
		return processSelection{spec: processesAll}, nil
	case spec == processesTarget:
		return processSelection{spec: spec}, nil
	case strings.HasPrefix(spec, "cmd:"):
		re, err := regexp.Compile(strings.TrimPrefix(spec, "cmd:"))
		if err != nil {
			return processSelection{}, fmt.Errorf("invalid --processes %q: %w", spec, err)
		}
		if re.String() == "" {
			return processSelection{}, fmt.Errorf("invalid --processes %q: empty pattern", spec)
		}
		return processSelection{spec: spec, re: re}, nil
	}
	return processSelection{}, fmt.Errorf("invalid --processes %q (all, target, or cmd:REGEXP)", spec)
}

// needsCommands reports whether the selection reads command lines.
func (s processSelection) needsCommands() bool { return s.re != nil }

// command returns the command line read for a generation, or "".
func (s processSelection) command(process, generation uint64) string {
	return s.commands[[2]uint64{process, generation}]
}

// schedstat returns the Linux /proc/<pid>/schedstat delta sampled for a
// generation, or nil when unavailable.
func (s processSelection) schedstat(process, generation uint64) *processSchedstat {
	return s.schedstats[[2]uint64{process, generation}]
}

// selectsWorker reports whether a generation other than the target's is
// part of the capture: whether either command line read for it matches, so
// a pattern written for a worker's argv still selects it once it has
// renamed itself, and one written for its new name does too.
func (s processSelection) selectsWorker(process, generation uint64) bool {
	k := [2]uint64{process, generation}
	return s.selects(false, s.commands[k]) || s.selects(false, s.first[k])
}

// selects reports whether a generation is part of the capture.
func (s processSelection) selects(target bool, command string) bool {
	switch {
	case target || s.spec == "" || s.spec == processesAll:
		return true
	case s.re != nil:
		return command != "" && s.re.MatchString(command)
	}
	return false
}
