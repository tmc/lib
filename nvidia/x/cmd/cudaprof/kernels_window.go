package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"regexp"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// A windowRequest selects a capture's window by name rather than by phase
// index. The capture's windows are its profiler ranges, its NVTX ranges and
// the supplied ones; see package window.
type windowRequest struct {
	spec string
	// names are the names of the profiler ranges, in the order the target
	// opened them. Range i without one is "phase<i>".
	names []string
	// supplied are windows read from -window-file.
	supplied     cudaprof.Set
	suppliedPath string
	// warmup, when present, clips every selected window at one cutoff
	// determined from the capture's device activity.
	warmup *gapOptions
}

// windowFlags are the flags that build a windowRequest.
type windowFlags struct {
	spec, names, file string
}

func (f *windowFlags) register(fs *flag.FlagSet) {
	fs.StringVar(&f.spec, "window", "", "measure the named window `[source:]name[#i]`: a profiler range, an NVTX range or a supplied window; every occurrence of the name unless #i picks one")
	fs.StringVar(&f.names, "name-windows", "", "comma-separated `names` for the capture's profiler ranges, in the order the target opened them")
	fs.StringVar(&f.file, "window-file", "", "`file` of supplied windows: lines of \"name start_ns end_ns\" or \"name start|stop ns\" on the capture's clock")
}

// request returns the request the flags make, or nil when none of them was
// given. With needSpec a request must name a window.
func (f *windowFlags) request(needSpec bool) (*windowRequest, error) {
	if f.spec == "" && f.names == "" && f.file == "" {
		return nil, nil
	}
	req := &windowRequest{spec: f.spec, suppliedPath: f.file}
	if f.names != "" {
		req.names = strings.Split(f.names, ",")
	}
	if f.file != "" {
		file, err := os.Open(f.file)
		if err != nil {
			return nil, fmt.Errorf("-window-file: %w", err)
		}
		defer file.Close()
		if req.supplied, err = cudaprof.ParseWindow(file); err != nil {
			return nil, fmt.Errorf("-window-file %s: %w", f.file, err)
		}
	}
	if needSpec && req.spec == "" {
		return nil, errors.New("-name-windows and -window-file name windows; select one with -window")
	}
	return req, nil
}

// captureWindows returns every window of a decoded capture.
//
// Profiler ranges come from the qualified phase receipt, so a capture whose
// receipt is UNREAD has none. Supplied windows are timestamps taken by
// another process: they share a clock with the device records only when the
// agent unified CUPTI's clock with the monotonic clock, and are refused
// otherwise.
func captureWindows(status captureResult, records timeline.Records, req windowRequest) (cudaprof.Set, error) {
	var pairs []cudaprof.Pair
	switch r := status.PhaseReceipt; {
	case r != nil && len(r.Phases) > 0:
		for _, p := range r.Phases {
			pairs = append(pairs, cudaprof.Pair{Start: int64(p.StartTimestamp), End: int64(p.StopTimestamp)})
		}
	case r != nil && r.Status == "MEASURED":
		pairs = append(pairs, cudaprof.Pair{Start: int64(r.StartTimestamp), End: int64(r.StopTimestamp)})
	}
	profiler, err := cudaprof.FromPairs(pairs, req.names)
	if err != nil {
		if len(pairs) == 0 {
			return nil, fmt.Errorf("-name-windows: the capture has no qualified profiler range (phase receipt %s)", status.PhaseReceipt)
		}
		return nil, fmt.Errorf("-name-windows: %w", err)
	}
	if len(req.supplied) > 0 {
		var cap phaseCapability
		if len(status.Capability) == 0 || json.Unmarshal(status.Capability, &cap) != nil || !cap.ClocksUnified {
			return nil, fmt.Errorf("-window-file %s: the capture does not record clocks_unified, so supplied timestamps share no clock with its device records", req.suppliedPath)
		}
	}
	return cudaprof.Merge(profiler, cudaprof.FromRanges(records.Ranges), req.supplied), nil
}

// selectNamedWindow takes the window from the capture's named windows.
func (s *CompareSide) selectNamedWindow(status captureResult, records timeline.Records, req windowRequest) error {
	set, err := captureWindows(status, records, req)
	if err != nil {
		return err
	}
	sel, err := set.Select(req.spec)
	if err != nil {
		if records.UnpairedMarkers > 0 {
			err = fmt.Errorf("%w; %d NVTX marker(s) found no partner, so a range left open when the capture ended is not a window", err, records.UnpairedMarkers)
		}
		return err
	}
	if req.warmup != nil {
		var capture CompareSide
		if err := capture.selectWindow(nil, -1, records); err != nil {
			return err
		}
		if err := capture.cutWarmup(records, *req.warmup); err != nil {
			return err
		}
		var remaining []cudaprof.LaunchWindow
		for _, w := range sel.Windows {
			if w.End > capture.StartTimestamp {
				w.Start = max(w.Start, capture.StartTimestamp)
				remaining = append(remaining, w)
			}
		}
		if len(remaining) == 0 {
			return fmt.Errorf("-window %s: no occurrence remains after capture warmup", req.spec)
		}
		s.Warmup = capture.Warmup
		before := sel.Nanos()
		sel = cudaprof.Of(req.spec, remaining...)
		s.WarmupNanos = before - sel.Nanos()
	}
	s.Selection = &sel
	s.Window = "window " + req.spec
	s.StartTimestamp, s.StopTimestamp = sel.Bounds()
	s.WindowNote = fmt.Sprintf("%d %s window(s) covering %d ns", len(sel.Windows), sel.Windows[0].Source, sel.Nanos())
	s.Clocks = &compareClocks{NotRecorded: "the window was selected by name"}
	if w := sel.Windows[0]; len(sel.Windows) == 1 && w.Source == cudaprof.Profiler && status.PhaseReceipt != nil {
		s.Clocks = rangeClocks(status.PhaseReceipt.Edges, uint64(w.Start), uint64(w.End))
	}
	return nil
}

// selection returns the intervals the side is measured over: its named
// windows, or the one interval [StartTimestamp, StopTimestamp).
func (s *CompareSide) selection() cudaprof.WindowSelection {
	if s.Selection != nil {
		return *s.Selection
	}
	return cudaprof.Of("", cudaprof.LaunchWindow{Start: s.StartTimestamp, End: s.StopTimestamp})
}

// WindowList is the output of "cudaprof kernels -windows".
type WindowList struct {
	Capture         string          `json:"capture"`
	Windows         []cudaprof.Name `json:"windows"`
	UnpairedMarkers int             `json:"unpaired_nvtx_markers"`
	PhaseReceipt    string          `json:"phase_receipt"`
}

// listWindows returns the windows a capture can be measured over.
func listWindows(cap *cudaprof.Capture, opts compareOptions) (*WindowList, error) {
	status, records, err := decodeCompleteCapture(cap, opts.maxRecords, opts.journalBytes)
	if err != nil {
		return nil, err
	}
	if err := timeline.CheckSingleProcess(records, "kernels"); err != nil {
		return nil, err
	}
	var req windowRequest
	if opts.window != nil {
		req = *opts.window
	}
	set, err := captureWindows(status, records, req)
	if err != nil {
		return nil, err
	}
	l := &WindowList{Windows: set.Names(), UnpairedMarkers: records.UnpairedMarkers, PhaseReceipt: status.PhaseReceipt.String()}
	if r := status.PhaseReceipt; r != nil && len(r.Phases) > 0 {
		l.PhaseReceipt = fmt.Sprintf("%d qualified ranges; select one with -window or -phase", len(r.Phases))
	}
	if l.Windows == nil {
		l.Windows = []cudaprof.Name{}
	}
	return l, nil
}

func (l *WindowList) write(w io.Writer) error {
	fmt.Fprintf(w, "capture %s\n", l.Capture)
	fmt.Fprintf(w, "profiler ranges: %s\n", l.PhaseReceipt)
	if l.UnpairedMarkers > 0 {
		fmt.Fprintf(w, "note: %d NVTX marker(s) found no partner; a range still open when the capture ended is not a window\n", l.UnpairedMarkers)
	}
	if len(l.Windows) == 0 {
		fmt.Fprintln(w, "no windows: the capture has no qualified profiler range and no NVTX range.")
		fmt.Fprintln(w, "Capture with --capture-range=cudaProfilerApi, push NVTX ranges in the target, or supply -window-file.")
		return nil
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "count\ttotal ns\tfirst start\t  window")
	for _, n := range l.Windows {
		fmt.Fprintf(tw, "%d\t%d\t%d\t  %s:%s\n", n.Count, n.Nanos, n.First, n.Source, n.Name)
	}
	return tw.Flush()
}

// A StepCount is the number of workload steps a window holds and where the
// number came from. Optional speculative decoding metadata is populated only
// when present in the capture's markers.
type StepCount struct {
	Steps          int    `json:"steps"`
	Source         string `json:"source"`
	DraftTokens    *int   `json:"draft_tokens,omitempty"`
	AcceptedTokens *int   `json:"accepted_tokens,omitempty"`
	SpecAlgo       string `json:"spec_algo,omitempty"`
	SpecStage      string `json:"spec_stage,omitempty"`
}

// countSteps resolves a -per-step value against the records inside sel:
//
//	N            a count the user supplies
//	replays      the CUDA graph replays, when one graph was replayed
//	replays:ID   the replays of graph ID
//	nvtx:NAME    the NVTX ranges named NAME
//	kernel:RE    the launches of the kernels matching RE
func countSteps(spec string, sel cudaprof.WindowSelection, inside []timeline.Activity, records timeline.Records) (*StepCount, error) {
	steps := &StepCount{Source: spec}
	switch {
	case spec == "replays" || strings.HasPrefix(spec, "replays:"):
		var envelopes []timeline.Activity
		for _, g := range records.Graphs {
			if sel.Place(g.Start, g.End) == cudaprof.Inside {
				envelopes = append(envelopes, g)
			}
		}
		replays, err := cudaprof.Replays(inside, envelopes)
		if err != nil {
			return nil, fmt.Errorf("-per-step %s: %w", spec, err)
		}
		graphs := cudaprof.Graphs(replays)
		if id, ok := strings.CutPrefix(spec, "replays:"); ok {
			n, err := strconv.ParseUint(id, 10, 32)
			if err != nil {
				return nil, fmt.Errorf("-per-step %s: graph id: %w", spec, err)
			}
			for _, g := range graphs {
				if g.GraphID == uint32(n) {
					steps.Steps += g.Replays
				}
			}
			break
		}
		if len(graphs) > 1 {
			var ids []string
			for _, g := range graphs {
				ids = append(ids, fmt.Sprintf("%d (%d replays)", g.GraphID, g.Replays))
			}
			return nil, fmt.Errorf("-per-step replays: the window replays %d graphs: %s; name one, as in replays:%d", len(graphs), strings.Join(ids, ", "), graphs[0].GraphID)
		}
		if len(graphs) == 1 {
			steps.Steps = graphs[0].Replays
		}
	case strings.HasPrefix(spec, "nvtx:"):
		name := strings.TrimPrefix(spec, "nvtx:")
		for _, r := range records.Ranges {
			if r.Name == name && r.End > r.Start && sel.Place(r.Start, r.End) == cudaprof.Inside {
				steps.Steps++
			}
		}
	case strings.HasPrefix(spec, "kernel:"):
		re, err := regexp.Compile(strings.TrimPrefix(spec, "kernel:"))
		if err != nil {
			return nil, fmt.Errorf("-per-step %s: %w", spec, err)
		}
		steps.Steps = cudaprof.CountKernelStats(inside, re)
	default:
		n, err := strconv.Atoi(spec)
		if err != nil {
			return nil, fmt.Errorf("-per-step %q: want a count, replays, replays:ID, nvtx:NAME or kernel:RE", spec)
		}
		if n <= 0 {
			return nil, fmt.Errorf("-per-step %d: the count must be positive", n)
		}
		steps.Steps, steps.Source = n, "supplied"
	}
	if steps.Steps == 0 {
		return nil, fmt.Errorf("-per-step %s: the window holds no such step", spec)
	}
	if len(records.Ranges) > 0 {
		meta, _ := advise.ExtractSpecMetadataFromRanges(records.Ranges, func(start, end int64) bool {
			return sel.Place(start, end) == cudaprof.Inside
		})
		steps.DraftTokens = meta.DraftTokens
		steps.AcceptedTokens = meta.AcceptedTokens
		steps.SpecAlgo = meta.SpecAlgo
		steps.SpecStage = meta.SpecStage
	}
	return steps, nil
}

const windowMarkUsage = "usage: cudaprof window-mark [-o FILE] NAME start|stop"

// runWindowMarkCommand implements "cudaprof window-mark": it stamps one edge
// of a supplied window with the monotonic clock, the clock an agent with
// unified clocks stamps device records with, and appends it to a file
// -window-file reads. A controller that cannot instrument its target runs it
// around the work it wants measured.
//
// The stamp is taken when this process runs, which is some milliseconds
// after the controller decided to mark: a window marked this way suits
// phases that last much longer than a process start.
func runWindowMarkCommand(args []string, stdout io.Writer, now func() (uint64, bool)) error {
	fs := flag.NewFlagSet("window-mark", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	out := fs.String("o", "", "append the edge to `file` instead of printing it")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, windowMarkUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("window-mark: %w\n%s", err, windowMarkUsage)
	}
	if fs.NArg() != 2 {
		return errors.New(windowMarkUsage)
	}
	name, edge := fs.Arg(0), fs.Arg(1)
	if name == "" || strings.HasPrefix(name, "#") || len(strings.Fields(name)) != 1 {
		return fmt.Errorf("window-mark: window name %q must be one word that does not begin with #", name)
	}
	if edge != "start" && edge != "stop" {
		return fmt.Errorf("window-mark: edge is start or stop, not %q", edge)
	}
	ns, ok := now()
	if !ok {
		return errors.New("window-mark: this system has no monotonic clock to share with an agent")
	}
	line := fmt.Sprintf("%s %s %d\n", name, edge, ns)
	if *out == "" {
		_, err := io.WriteString(stdout, line)
		return err
	}
	f, err := os.OpenFile(*out, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o666)
	if err != nil {
		return fmt.Errorf("window-mark: %w", err)
	}
	if _, err := f.WriteString(line); err != nil {
		f.Close()
		return fmt.Errorf("window-mark: %w", err)
	}
	return f.Close()
}
