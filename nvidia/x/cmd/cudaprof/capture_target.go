package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"time"
)

// captureOutcomeTargetFailed reports a capture whose collection succeeded
// from a target that did not: it died by a signal or exited nonzero. The
// journal is finalized and its records are real, but they cover the run only
// until the target stopped, so capture_success is false. A crash under
// --finalize=exit-group used to read as outcome collected with
// capture_success true, and nothing downstream looked at the exit status.
const captureOutcomeTargetFailed = "target-failed"

// markTargetFailed turns a successful capture of a failed target into
// captureOutcomeTargetFailed. A capture that already failed keeps its own
// outcome, which names what went wrong first, and a cancelled one is left
// alone: the controller killed that target itself.
func isCleanSIGTERMFinalize(status captureResult) bool {
	if !status.CollectorFinalized || status.UnqualifiedGenerations > 0 || len(status.UnfinalizedChildPIDs) > 0 || status.DroppedRecords > 0 || status.ActivityRecords == 0 {
		return false
	}
	if status.FinalizeTrigger == "signal" {
		return status.TargetSignal == "" || signalName(status.TargetSignal) == "SIGTERM"
	}
	return signalName(status.TargetSignal) == "SIGTERM"
}

// finalizedBeforeEnd reports a target whose end is outside its capture: every
// generation the capture rests on was finalized, nothing was dropped, and the
// finalized records were on disk before the target ended.
//
// Two ends are known to come after the finalize rather than cause it. SIGKILL
// cannot be caught, so no route in the agent runs on it and a finalized record
// beside it was written first. And a finalize the controller issued itself and
// saw every running generation acknowledge (see finalizeReceipt) closed the
// capture at a point the controller chose, so the target's exit status after
// that point describes its shutdown, not the run that was measured.
//
// Any other signal or nonzero exit may be what reached the finalizer -- a
// crash under --finalize=exit-group finalizes on its way out -- and such a
// capture covers the run only until the target stopped.
func isSIGKILL(status captureResult) bool {
	return signalName(status.TargetSignal) == "SIGKILL" || status.TargetExitCode == 137 || status.TargetExitCode == -9
}

func finalizedBeforeEnd(status captureResult) bool {
	if !status.CollectorFinalized || status.UnqualifiedGenerations > 0 || len(status.UnfinalizedChildPIDs) > 0 || status.DroppedRecords > 0 || status.ActivityRecords == 0 {
		return false
	}
	if isSIGKILL(status) {
		return true
	}
	return status.FinalizeRequest != nil && status.FinalizeRequest.Complete
}

// targetEndAccepted reports whether the way the target ended leaves the
// capture whole and is not a failure of the target's own: capture exits 0
// on it.
func targetEndAccepted(status captureResult) bool {
	if status.TargetSignal == "" && status.TargetExitCode == 0 {
		return true
	}
	if status.ControllerSIGTERM && (status.Outcome == captureOutcomeNoCUDA || status.Outcome == captureOutcomeObserved) {
		return true
	}
	return isCleanSIGTERMFinalize(status) || finalizedBeforeEnd(status)
}

// targetOutsideCapture reports a target that held none of the capture: the
// capture classified its generations, every selected one qualifies, nothing
// was dropped, and the target's own generation is absent or empty.
//
// A launcher that starts the processes doing the device work is such a
// target. However it ended -- a crash, a nonzero exit, a kill -- no record
// was in it to lose, so its end is recorded and disqualifies nothing. A
// status without a process_completeness block does not say whether the
// target had a generation, and gets no benefit of the doubt.
func targetOutsideCapture(status captureResult) bool {
	p := status.ProcessCompleteness
	if p == nil || !p.Complete || !status.CollectorFinalized || status.DroppedRecords > 0 || status.ActivityRecords == 0 {
		return false
	}
	for _, g := range p.Generations {
		if g.Role == "target" && g.State != processEmpty {
			return false
		}
	}
	return true
}

// captureWhole reports whether the way the target ended leaves the capture
// whole. It is wider than targetEndAccepted by targetOutsideCapture: a
// launcher that crashed leaves a whole capture and is still a failed
// command, so capture keeps its exit status and a reader takes its records.
func captureWhole(status captureResult) bool {
	return targetEndAccepted(status) || targetOutsideCapture(status)
}

// targetEndNote says why a capture is whole although its target did not
// exit 0, in the words a comparison prints beside it. It is "" for a target
// that exited 0 and for a capture that is not whole.
func targetEndNote(status captureResult) string {
	if status.TargetSignal == "" && status.TargetExitCode == 0 || !captureWhole(status) {
		return ""
	}
	end := targetFailureMessage(status)
	all := "all generations"
	if p := status.ProcessCompleteness; p != nil && p.Unselected > 0 {
		all = "all selected generations"
	}
	var note string
	switch {
	case isSIGKILL(status) && finalizedBeforeEnd(status):
		note = end + " after " + all + " finalized"
	case status.FinalizeRequest != nil && status.FinalizeRequest.Complete && finalizedBeforeEnd(status):
		note = end + " after every running generation acknowledged the controller's finalize"
	case isCleanSIGTERMFinalize(status):
		note = end + ", which finalized its capture"
	default:
		note = end + "; it recorded no device work, and every generation that did finalized"
	}
	return note + finalizeLead(status)
}

// finalizeLead says how long before the target's end the last selected
// generation finalized, when the capture recorded both times. The end is
// when the controller's wait returned, so the lead is an upper bound.
func finalizeLead(status captureResult) string {
	p := status.ProcessCompleteness
	if p == nil || status.TargetEndNanos == 0 {
		return ""
	}
	var last uint64
	for _, g := range p.Generations {
		if g.Selected && g.FinalizeNanos > last {
			last = g.FinalizeNanos
		}
	}
	switch {
	case last == 0:
		return ""
	case last > status.TargetEndNanos:
		return fmt.Sprintf(" (the last finalized %s after the target's end was observed)", time.Duration(last-status.TargetEndNanos))
	}
	return fmt.Sprintf(" (the last finalized %s before the target's end was observed)", time.Duration(status.TargetEndNanos-last))
}

func markTargetFailed(result captureResult) captureResult {
	if !result.CaptureSuccess || result.Cancelled {
		return result
	}
	if captureWhole(result) {
		return result
	}
	result.Outcome, result.CaptureSuccess = captureOutcomeTargetFailed, false
	result.CaptureError = targetFailureMessage(result)
	return result
}

// memsetsWarning is printed before a --memsets capture starts, because the
// fault it describes kills the target. The target's use of CUDA graphs is not
// known until it runs.
//
// On GB10 (driver 580.173.02, CUPTI 13.0 through 13.4) an MLX workload faulted
// inside libcuda whenever memset activity was on at the relaunch of a cached
// graph exec after cuGraphExecUpdate, and never with the kind off.
const memsetsWarning = "--memsets: memset collection has crashed CUDA-graph workloads inside libcuda " +
	"(GB10, driver 580, CUPTI 13.0-13.4); if the target launches CUDA graphs, capture without --memsets"

// targetFailureMessage says how the target ended. When the agent collected
// memsets, which it does only for --memsets, it adds the one lever known to
// matter: with memset activity on, cuGraphLaunch has faulted inside libcuda
// for a CUDA-graph workload. A Go
// program reports such a fault as exit status 2, not as a signal, so that
// status gets the hint too.
func targetFailureMessage(result captureResult) string {
	const hint = "; if it uses CUDA graphs, try --memsets=false"
	var c struct {
		Memsets bool `json:"memsets"`
	}
	_ = json.Unmarshal(result.Capability, &c)
	if result.TargetSignal != "" {
		name := signalName(result.TargetSignal)
		msg := "target died by " + name
		if c.Memsets && name == "SIGSEGV" {
			msg += hint
		}
		return msg
	}
	msg := fmt.Sprintf("target exited with status %d", result.TargetExitCode)
	isGo := result.Target != nil && result.Target.Executable != nil && result.Target.Executable.Go != nil
	if c.Memsets && isGo && result.TargetExitCode == 2 {
		msg += ", which is also how a Go program reports a fatal signal such as SIGSEGV" + hint
	}
	return msg
}

// targetFailure reports a capture that its target's end left short. It reads
// the target's own status rather than the outcome, so it also refuses
// captures written before captureOutcomeTargetFailed existed.
//
// The rule is per process. A capture is refused when a generation that had
// device work ended without finalizing, and when the target's own generation
// held records and the target ended in a way that may be what finalized it.
// The end of a process with no generation, and of any process after every
// generation finalized, is recorded and refuses nothing.
func targetFailure(status *captureResult) error {
	if captureWhole(*status) {
		return nil
	}
	msg := targetFailureMessage(*status)
	reason := unqualifiedReason(*status)
	switch {
	case reason != "":
		msg += ": " + reason + killRemedy(*status)
	case !status.CollectorFinalized:
		msg += " before its capture was finalized" + killRemedy(*status)
	default:
		msg += ": its records cover the run only until it stopped"
	}
	return errors.New(msg)
}

// unqualifiedReason names the generations that cost a run its completeness,
// or returns "" when the capture names none.
func unqualifiedReason(status captureResult) string {
	switch p := status.ProcessCompleteness; {
	case p != nil && p.Reason != "":
		return p.Reason
	case len(status.UnfinalizedChildPIDs) > 0:
		return fmt.Sprintf("child process(es) %s never finalized", formatUint64List(status.UnfinalizedChildPIDs))
	case status.UnqualifiedGenerations > 0:
		return fmt.Sprintf("%d process generation(s) did not qualify (see worker_generations)", status.UnqualifiedGenerations)
	}
	return ""
}

// killRemedy says what a process killed before it finalized cost and the two
// ways not to pay it. It is "" for a capture that classified its generations
// and found none killed with records.
func killRemedy(status captureResult) string {
	if p := status.ProcessCompleteness; p != nil && p.KilledWithRecords == 0 {
		return ""
	}
	return "; a process killed before it finalizes loses what CUPTI still held -- capture with --finalize-request and finalize before the kill, or leave the process out with --processes (see cudaprof processes and cudaprof help capture)"
}

// incompleteRun is the refusal of a capture whose run is not complete. It
// names what cost the run its completeness, where the capture says, and for
// a process killed before it finalized, the two things that would have
// avoided it.
func incompleteRun(status captureResult, completeness string) error {
	msg := fmt.Sprintf("run_completeness is %q, not %q: records the window would hold may be missing", completeness, runComplete)
	if reason := unqualifiedReason(status); reason != "" {
		msg += ": " + reason + killRemedy(status)
	}
	return errors.New(msg)
}
