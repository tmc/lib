package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"

	stepplan "github.com/tmc/lib/nvidia/x/ir/plan"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const planCheckUsage = "usage: cudaprof plan-check -plan ops.json [-skip N] [-steps N] [-json] <capture.pprof|capture-dir>"

// runPlanCheckCommand implements "cudaprof plan-check": it compares the
// kernel launches a capture recorded, in launch order, with a step plan's
// launch ops (a JSON array of [stepplan.LaunchOp]) and reports the first
// divergence. It fails when the launches diverge.
func runPlanCheckCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("plan-check", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	planPath := fs.String("plan", "", "read the plan's launch ops, a JSON array of stepplan.LaunchOp, from `FILE`")
	skip := fs.Int("skip", 0, "ignore the first `N` recorded launches, such as warmup")
	steps := fs.Int("steps", 1, "expect the plan `N` times in a row")
	jsonOut := fs.Bool("json", false, "print the result as JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, planCheckUsage)
			return err
		}
		return fmt.Errorf("plan-check: %w", err)
	}
	if fs.NArg() != 1 || *planPath == "" {
		return errors.New(planCheckUsage)
	}
	if *skip < 0 || *steps < 1 {
		return fmt.Errorf("plan-check: invalid -skip %d or -steps %d", *skip, *steps)
	}
	data, err := os.ReadFile(*planPath)
	if err != nil {
		return fmt.Errorf("plan-check: %w", err)
	}
	var step []stepplan.LaunchOp
	if err := json.Unmarshal(data, &step); err != nil {
		return fmt.Errorf("plan-check: read %s: %w", *planPath, err)
	}
	if len(step) == 0 {
		return fmt.Errorf("plan-check: %s has no launch ops", *planPath)
	}
	cap, err := readCapturePath(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("plan-check: %w", err)
	}
	_, records, err := decodeCompleteCapture(cap, 0, 0)
	if err != nil {
		return fmt.Errorf("plan-check: %w", err)
	}
	launches := recordedLaunches(records)
	if *skip > len(launches) {
		return fmt.Errorf("plan-check: -skip %d, but the capture recorded %d launches", *skip, len(launches))
	}
	launches = launches[*skip:]
	var plan []stepplan.LaunchOp
	for range *steps {
		plan = append(plan, step...)
	}
	res := planCheckResult{Ops: len(plan), Launches: len(launches)}
	if d := stepplan.CheckLaunches(plan, launches); d != nil {
		res.Divergence = &planDivergence{
			Op:      d.Op,
			Launch:  d.Launch + *skip,
			Step:    d.Op / len(step),
			Field:   d.Field,
			Message: d.Error(),
		}
	}
	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(res); err != nil {
			return err
		}
	} else if res.Divergence == nil {
		fmt.Fprintf(stdout, "%d launches carry out the %d-op plan\n", res.Launches, res.Ops)
	} else {
		fmt.Fprintf(stdout, "diverged at step %d: %s\n", res.Divergence.Step, res.Divergence.Message)
	}
	if res.Divergence != nil {
		return fmt.Errorf("plan-check: launches diverge from the plan at op %d", res.Divergence.Op)
	}
	return nil
}

type planCheckResult struct {
	Ops        int             `json:"ops"`
	Launches   int             `json:"launches"`
	Divergence *planDivergence `json:"divergence,omitempty"`
}

type planDivergence struct {
	Op      int    `json:"op"`
	Launch  int    `json:"launch"` // index among all recorded launches
	Step    int    `json:"step"`
	Field   string `json:"field"`
	Message string `json:"message"`
}

// recordedLaunches returns the kernel launches of records in launch order:
// by correlation id, which the API assigns as launches are issued, and by
// start time among the nodes of one graph launch, which share it.
func recordedLaunches(records timeline.Records) []stepplan.Launch {
	var ks []timeline.Activity
	for _, a := range records.Activities {
		if a.Subtype == "kernel" {
			ks = append(ks, a)
		}
	}
	sort.SliceStable(ks, func(i, j int) bool {
		if ks[i].Correlation != ks[j].Correlation {
			return ks[i].Correlation < ks[j].Correlation
		}
		return ks[i].Start < ks[j].Start
	})
	ls := make([]stepplan.Launch, len(ks))
	for i, a := range ks {
		ls[i].Name = a.Name
		for d := range 3 {
			ls[i].Grid[d], ls[i].Block[d] = uint32(a.Grid[d]), uint32(a.Block[d])
		}
	}
	return ls
}
