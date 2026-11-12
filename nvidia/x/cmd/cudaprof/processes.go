package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"strconv"
	"text/tabwriter"
)

const processesUsage = `usage: cudaprof processes [-json] capture.pprof

Report the process generations of a capture: each process that loaded the
agent, how its journal ended, and whether the capture's completeness rests
on it.

States:
  finalized              the journal ends in a finalized record and holds
                         device work
  killed-after-finalize  finalized, then the target died by SIGKILL
  killed-with-records    no finalized record, and the process had device
                         work; what CUPTI still held is lost
  empty                  no device work: finalized without any, or never
                         finalized and CUPTI never asked for a buffer
  failed                 the agent failed to load or reported a failure

finalized, killed-after-finalize and empty qualify. One selected generation
in any other state makes run_completeness partial, and compare, gaps and
iterations refuse the capture. capture --processes chooses which generations
are selected; capture --finalize-request finalizes them before a kill.
`

// runProcessesCommand prints a capture's process completeness.
func runProcessesCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("processes", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	asJSON := fs.Bool("json", false, "print the process_completeness block as JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprint(stdout, processesUsage)
			return err
		}
		return fmt.Errorf("processes: %w", err)
	}
	if fs.NArg() != 1 {
		return errors.New(processesUsage)
	}
	cap, err := readCapturePath(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("processes: %w", err)
	}
	if _, ok := cap.Files["capture-status.json"]; !ok {
		return errors.New("processes: capture has no capture-status.json, so its process generations are unknown")
	}
	status := captureExportStatus(cap)
	p, derived := status.ProcessCompleteness, false
	if p == nil {
		p, derived = deriveProcessCompleteness(status), true
	}
	if *asJSON {
		return json.NewEncoder(stdout).Encode(p)
	}
	return printProcessCompleteness(stdout, status, p, derived)
}

// deriveProcessCompleteness classifies the generations of a capture written
// before the block existed, from its worker_generations. Such a status does
// not list the target's own qualified generation, so one is restated from
// the collector fields.
func deriveProcessCompleteness(status captureResult) *processCompleteness {
	own := false
	for _, w := range status.WorkerGenerations {
		own = own || w.Process == uint64(status.TargetPID)
	}
	if !own && status.TargetPID > 0 && status.BootstrapSeen && status.CollectorFinalized {
		status.targetGeneration = captureWorker{Process: uint64(status.TargetPID), Finalized: true, Disposition: "finalized", FinalizeTrigger: status.FinalizeTrigger}
	}
	return buildProcessCompleteness(status)
}

func printProcessCompleteness(w io.Writer, status captureResult, p *processCompleteness, derived bool) error {
	verdict := "every selected generation qualifies"
	if !p.Complete {
		verdict = "NOT complete: " + p.Reason
	}
	fmt.Fprintf(w, "process completeness: %s\n", verdict)
	fmt.Fprintf(w, "run_completeness %s, outcome %s, selection %s\n", status.RunCompleteness, status.Outcome, p.Selection)
	fmt.Fprintf(w, "finalized %d, killed-after-finalize %d, killed-with-records %d, empty %d, failed %d, unselected %d\n",
		p.Finalized, p.KilledAfterFinalize, p.KilledWithRecords, p.Empty, p.Failed, p.Unselected)
	if r := status.FinalizeRequest; r != nil {
		fmt.Fprintf(w, "finalize request (%s): %d finalized, %d pending, complete %v\n", r.Source, len(r.Finalized), len(r.Pending), r.Complete)
	}
	if derived {
		fmt.Fprintln(w, "derived from worker_generations: the capture predates process_completeness")
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "ROLE\tPID\tSTATE\tSELECTED\tTRIGGER\tRECORDS\tACTIVITY\tEND\tCOMMAND")
	for _, g := range p.Generations {
		selected := "yes"
		if !g.Selected {
			selected = "no"
		}
		fmt.Fprintf(tw, "%s\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", g.Role, g.Process, g.State, selected,
			firstNonEmpty(g.FinalizeTrigger, "-"), strconv.FormatUint(g.Records, 10), strconv.FormatUint(g.ActivityRecords, 10),
			firstNonEmpty(g.End, "-"), firstNonEmpty(g.Command, "-"))
	}
	return tw.Flush()
}
