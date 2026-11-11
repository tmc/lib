package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

const diagUsage = `Usage: cudaprof diag [-steps FILE] [-events=false] JOURNAL|DIR...

Reads the timing diagnostics an agent wrote under --diag-timing
(CUDAPROF_DIAG_TIMING=1) and prints them as one JSON object: every span of
the agent's own work -- journal writes (socket sends under stream), CUPTI
flushes, buffer completions, admission waits, module image files -- with its
start and end in CLOCK_MONOTONIC nanoseconds, its bytes, its record count and
the thread that did it; each period's argument-copy fold; the finalized
record's accounting; and, per thread, the spans it ran and the slowest
argument copies it launched, so the threads that waited for admission can be
told apart from those that launched.

DIR is a record --dir directory or a sink --journal-dir directory.

-steps names a file of the workload's step boundaries, one step per line as
"START_NS END_NS" or "STEP START_NS END_NS", taken with CLOCK_MONOTONIC
(Python's time.monotonic_ns on Linux, the clock the agent stamps with).
Each step is then given the spans that overlap it, by kind, and the summary
compares the steps at or above the p99 duration with the rest, admission
waits split by thread.

A thread is PID:TID, TID as gettid(2) gives it. A journal from an agent that
recorded no thread ids reports TID 0.
`

// diagSpan is one span of the agent's own work, and the thread whose time
// it took.
type diagSpan struct {
	Kind    string `json:"kind"`
	StartNS uint64 `json:"start_ns"`
	EndNS   uint64 `json:"end_ns"`
	Bytes   uint64 `json:"bytes"`
	Count   uint32 `json:"count"`
	PID     uint64 `json:"pid"`
	TID     uint64 `json:"tid"`
}

// diagWireSpan is a span as the agent writes it: [kind, start, end, bytes,
// count, tid], or without tid from an agent that recorded none.
type diagWireSpan struct{ diagSpan }

func (w *diagWireSpan) UnmarshalJSON(b []byte) error {
	s := &w.diagSpan
	var v []json.RawMessage
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	if len(v) != 5 && len(v) != 6 {
		return fmt.Errorf("diag span has %d fields, want 5 or 6", len(v))
	}
	for i, dst := range []any{&s.Kind, &s.StartNS, &s.EndNS, &s.Bytes, &s.Count, &s.TID}[:len(v)] {
		if err := json.Unmarshal(v[i], dst); err != nil {
			return fmt.Errorf("diag span field %d: %w", i, err)
		}
	}
	if s.EndNS < s.StartNS {
		return fmt.Errorf("diag %s span ends before it starts", s.Kind)
	}
	return nil
}

// diagCopySlow is one of a period's slowest argument copies, and the
// thread that launched.
type diagCopySlow struct {
	EnterNS     uint64 `json:"enter_ns"`
	ExitNS      uint64 `json:"exit_ns"`
	Correlation uint32 `json:"correlation"`
	Queried     bool   `json:"queried"`
	TID         uint64 `json:"tid"`
}

// diagCopyPeriod is one period's fold of the launches' argument copies.
// Hist[i] counts copies of [2^i, 2^(i+1)) nanoseconds, the first bucket
// from 0 and the last open above.
type diagCopyPeriod struct {
	Seq     uint64         `json:"seq"`
	StartNS uint64         `json:"start_ns"`
	EndNS   uint64         `json:"end_ns"`
	Count   uint64         `json:"count"`
	SumNS   uint64         `json:"sum_ns"`
	MaxNS   uint64         `json:"max_ns"`
	Queried uint64         `json:"queried"`
	Hist    []uint64       `json:"hist"`
	Slowest []diagCopySlow `json:"slowest"`
	PID     uint64         `json:"pid"`
}

// diagPayload is one kind 15 record.
type diagPayload struct {
	Kind     string         `json:"kind"`
	Type     string         `json:"type"`
	Seq      uint64         `json:"seq"`
	Part     uint32         `json:"part"`
	Output   string         `json:"output"`
	Overflow uint64         `json:"overflow"`
	Events   []diagWireSpan `json:"events"`
	Last     bool           `json:"last"`

	Start   uint64     `json:"start"`
	End     uint64     `json:"end"`
	Count   uint64     `json:"count"`
	SumNS   uint64     `json:"sum_ns"`
	MaxNS   uint64     `json:"max_ns"`
	Queried uint64     `json:"queried"`
	Hist    []uint64   `json:"hist"`
	Slowest [][]uint64 `json:"slowest"`
}

// diagJournal is what one journal says about the agent's timing.
// Complete says the journal was finalized and no span was lost to
// overflow; spans noted after the last diag record are in Totals as
// unemitted, and the finalized record's own write follows them all.
type diagJournal struct {
	Path     string           `json:"path"`
	PID      uint64           `json:"pid"`
	Output   string           `json:"output,omitempty"`
	Complete bool             `json:"complete"`
	Overflow uint64           `json:"overflow"`
	Spans    []diagSpan       `json:"spans,omitempty"`
	ArgsCopy []diagCopyPeriod `json:"args_copy,omitempty"`
	Totals   json.RawMessage  `json:"totals"`
}

// diagReport is the diag command's output.
type diagReport struct {
	Clock    string        `json:"clock"`
	Journals []diagJournal `json:"journals"`
	Threads  []diagThread  `json:"threads,omitempty"`
	Steps    []diagStep    `json:"steps,omitempty"`
	Summary  *diagSummary  `json:"summary,omitempty"`
}

// diagThread is what one thread did, by kind of span: how many and their
// nanoseconds, summed. SlowCopies counts the slowest argument copies it
// made, which only a launching thread makes; buffer_complete spans are
// CUPTI's completion thread's and write spans the drain's.
type diagThread struct {
	Thread     string                    `json:"thread"`
	PID        uint64                    `json:"pid"`
	TID        uint64                    `json:"tid"`
	Kinds      map[string]diagThreadKind `json:"kinds,omitempty"`
	SlowCopies uint64                    `json:"slow_copies,omitempty"`
}

type diagThreadKind struct {
	Spans uint64 `json:"spans"`
	NS    uint64 `json:"ns"`
}

func diagThreadKey(pid, tid uint64) string { return fmt.Sprintf("%d:%d", pid, tid) }

// diagOverlap is the spans of one kind that overlap a step: how many, their
// bytes, and the nanoseconds of the step they cover, summed.
type diagOverlap struct {
	Spans     uint64 `json:"spans"`
	Bytes     uint64 `json:"bytes"`
	OverlapNS uint64 `json:"overlap_ns"`
}

// diagStep is one workload step and the agent's work that overlapped it.
// SlowCopies counts the slowest argument copies, as their periods name them,
// that overlap the step. AdmitWaitByThread is the admit_wait overlap_ns
// split by the thread that waited.
type diagStep struct {
	Step              int64                  `json:"step"`
	StartNS           uint64                 `json:"start_ns"`
	EndNS             uint64                 `json:"end_ns"`
	DurNS             uint64                 `json:"dur_ns"`
	Kinds             map[string]diagOverlap `json:"kinds"`
	SlowCopies        uint64                 `json:"slow_copies"`
	AdmitWaitByThread map[string]uint64      `json:"admit_wait_by_thread,omitempty"`
}

// diagSummary compares the tail steps, those at or above the p99 duration,
// with the rest: for each kind, the mean overlapped nanoseconds per step and
// the share of steps any span of the kind overlapped, and the mean admission
// wait per step by the thread that waited.
type diagSummary struct {
	Steps     int         `json:"steps"`
	P99NS     uint64      `json:"p99_ns"`
	TailSteps []int64     `json:"tail_steps"`
	Tail      diagCompare `json:"tail"`
	Rest      diagCompare `json:"rest"`
}

type diagCompare struct {
	Steps             int                `json:"steps"`
	MeanDurNS         float64            `json:"mean_dur_ns"`
	MeanOverlapNS     map[string]float64 `json:"mean_overlap_ns"`
	Touched           map[string]float64 `json:"touched"`
	AdmitWaitByThread map[string]float64 `json:"admit_wait_by_thread,omitempty"`
}

func runDiagCommand(args []string, stdout io.Writer) error {
	f := flag.NewFlagSet("diag", flag.ContinueOnError)
	f.SetOutput(stdout)
	steps := f.String("steps", "", "file of step boundaries, CLOCK_MONOTONIC nanoseconds")
	events := f.Bool("events", true, "include every span in the output")
	f.Usage = func() { fmt.Fprint(f.Output(), diagUsage); f.PrintDefaults() }
	if err := f.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if f.NArg() == 0 {
		f.Usage()
		return errors.New("diag needs a journal or a directory of journals")
	}
	paths, err := diagPaths(f.Args())
	if err != nil {
		return err
	}
	report := diagReport{Clock: "CLOCK_MONOTONIC"}
	var spans []diagSpan
	var copies []diagCopyPeriod
	for _, p := range paths {
		j, err := readDiagJournal(p)
		if err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		spans = append(spans, j.Spans...)
		copies = append(copies, j.ArgsCopy...)
		if !*events {
			j.Spans = nil
		}
		report.Journals = append(report.Journals, j)
	}
	report.Threads = diagThreads(spans, copies)
	if *steps != "" {
		s, err := readDiagSteps(*steps)
		if err != nil {
			return err
		}
		report.Steps = joinDiagSteps(s, spans, copies)
		report.Summary = summarizeDiagSteps(report.Steps)
	}
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(report)
}

// diagPaths expands each directory argument into the journals it holds.
func diagPaths(args []string) ([]string, error) {
	var out []string
	for _, a := range args {
		info, err := os.Stat(a)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			out = append(out, a)
			continue
		}
		var found []string
		for _, pattern := range []string{"process-*/capture.journal", "*.journal"} {
			m, err := filepath.Glob(filepath.Join(a, pattern))
			if err != nil {
				return nil, err
			}
			found = append(found, m...)
		}
		if len(found) == 0 {
			return nil, fmt.Errorf("%s holds no journal", a)
		}
		sort.Strings(found)
		out = append(out, found...)
	}
	return out, nil
}

// readDiagJournal decodes one journal's diag records and finalized
// accounting. A journal written without diagnostics has none and is
// reported as such, not refused.
func readDiagJournal(path string) (diagJournal, error) {
	j := diagJournal{Path: path, Totals: json.RawMessage("null")}
	f, err := os.Open(path)
	if err != nil {
		return j, err
	}
	defer f.Close()
	d := wire.NewDecoder(bufio.NewReader(f), wire.Limits{MaxPayload: 1 << 20, MaxRecords: 1 << 30})
	finalized := false
	var seq uint64
	open := false
	for {
		r, err := d.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return j, err
		}
		j.PID = r.Process
		switch r.Kind {
		case wire.KindFinalized:
			var fin struct {
				Diag json.RawMessage `json:"diag"`
			}
			if err := json.Unmarshal(r.Payload, &fin); err != nil {
				return j, fmt.Errorf("decode finalized record: %w", err)
			}
			if len(fin.Diag) > 0 {
				j.Totals = fin.Diag
			}
			finalized = true
		case wire.KindDiag:
			var p diagPayload
			if err := json.Unmarshal(r.Payload, &p); err != nil {
				return j, fmt.Errorf("decode diag record: %w", err)
			}
			switch p.Type {
			case "io":
				if open && (p.Seq != seq || p.Part == 0) || !open && p.Part != 0 {
					return j, fmt.Errorf("diag io record seq %d part %d out of order", p.Seq, p.Part)
				}
				seq, open = p.Seq, !p.Last
				j.Output, j.Overflow = p.Output, p.Overflow
				for _, e := range p.Events {
					s := e.diagSpan
					s.PID = r.Process
					j.Spans = append(j.Spans, s)
				}
			case "args_copy":
				c := diagCopyPeriod{Seq: p.Seq, StartNS: p.Start, EndNS: p.End, Count: p.Count, SumNS: p.SumNS, MaxNS: p.MaxNS, Queried: p.Queried, Hist: p.Hist, PID: r.Process}
				for _, s := range p.Slowest {
					if len(s) != 4 && len(s) != 5 {
						return j, fmt.Errorf("diag slowest copy has %d fields, want 4 or 5", len(s))
					}
					cs := diagCopySlow{EnterNS: s[0], ExitNS: s[1], Correlation: uint32(s[2]), Queried: s[3] != 0}
					if len(s) == 5 {
						cs.TID = s[4]
					}
					c.Slowest = append(c.Slowest, cs)
				}
				j.ArgsCopy = append(j.ArgsCopy, c)
			default:
				return j, fmt.Errorf("diag record of type %q", p.Type)
			}
		}
	}
	var totals struct {
		Kinds map[string]struct {
			Overflow uint64 `json:"overflow"`
		} `json:"kinds"`
	}
	if err := json.Unmarshal(j.Totals, &totals); err != nil {
		return j, fmt.Errorf("decode finalized diag: %w", err)
	}
	var overflow uint64
	for _, k := range totals.Kinds {
		overflow += k.Overflow
	}
	j.Complete = finalized && totals.Kinds != nil && overflow == 0 && !open
	return j, nil
}

type diagBounds struct {
	step       int64
	start, end uint64
}

// readDiagSteps reads step boundaries: "START END" or "STEP START END" per
// line, blank lines and #-comments skipped. Steps without an index are
// numbered by their order from 0. They must not overlap.
func readDiagSteps(path string) ([]diagBounds, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []diagBounds
	sc := bufio.NewScanner(f)
	for line := 1; sc.Scan(); line++ {
		text := strings.TrimSpace(sc.Text())
		if text == "" || strings.HasPrefix(text, "#") {
			continue
		}
		fields := strings.Fields(text)
		b := diagBounds{step: int64(len(out))}
		var err error
		switch len(fields) {
		case 2:
		case 3:
			if b.step, err = strconv.ParseInt(fields[0], 10, 64); err != nil {
				return nil, fmt.Errorf("%s:%d: step: %w", path, line, err)
			}
			fields = fields[1:]
		default:
			return nil, fmt.Errorf("%s:%d: want START_NS END_NS or STEP START_NS END_NS", path, line)
		}
		if b.start, err = strconv.ParseUint(fields[0], 10, 64); err != nil {
			return nil, fmt.Errorf("%s:%d: start: %w", path, line, err)
		}
		if b.end, err = strconv.ParseUint(fields[1], 10, 64); err != nil {
			return nil, fmt.Errorf("%s:%d: end: %w", path, line, err)
		}
		if b.end < b.start {
			return nil, fmt.Errorf("%s:%d: step ends before it starts", path, line)
		}
		out = append(out, b)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	slices.SortFunc(out, func(a, b diagBounds) int { return cmpUint64(a.start, b.start) })
	for i := 1; i < len(out); i++ {
		if out[i].start < out[i-1].end {
			return nil, fmt.Errorf("%s: steps %d and %d overlap", path, out[i-1].step, out[i].step)
		}
	}
	return out, nil
}

func cmpUint64(a, b uint64) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

// joinDiagSteps gives each step the spans and slow copies that overlap it.
// A span across a boundary counts in both steps, with only its share of
// each in overlap_ns.
func joinDiagSteps(bounds []diagBounds, spans []diagSpan, copies []diagCopyPeriod) []diagStep {
	steps := make([]diagStep, len(bounds))
	for i, b := range bounds {
		steps[i] = diagStep{Step: b.step, StartNS: b.start, EndNS: b.end, DurNS: b.end - b.start, Kinds: map[string]diagOverlap{}}
	}
	// each calls fn for every step [start, end] overlaps.
	each := func(start, end uint64, fn func(*diagStep, uint64)) {
		i := sort.Search(len(steps), func(i int) bool { return steps[i].EndNS > start })
		for ; i < len(steps) && steps[i].StartNS < end; i++ {
			fn(&steps[i], min(end, steps[i].EndNS)-max(start, steps[i].StartNS))
		}
	}
	for _, s := range spans {
		each(s.StartNS, s.EndNS, func(st *diagStep, ns uint64) {
			o := st.Kinds[s.Kind]
			o.Spans++
			o.Bytes += s.Bytes
			o.OverlapNS += ns
			st.Kinds[s.Kind] = o
			if s.Kind == "admit_wait" {
				if st.AdmitWaitByThread == nil {
					st.AdmitWaitByThread = map[string]uint64{}
				}
				st.AdmitWaitByThread[diagThreadKey(s.PID, s.TID)] += ns
			}
		})
	}
	for _, c := range copies {
		for _, s := range c.Slowest {
			each(s.EnterNS, s.ExitNS, func(st *diagStep, _ uint64) { st.SlowCopies++ })
		}
	}
	return steps
}

// summarizeDiagSteps splits the steps at the p99 duration, by nearest rank.
func summarizeDiagSteps(steps []diagStep) *diagSummary {
	if len(steps) == 0 {
		return nil
	}
	durs := make([]uint64, len(steps))
	for i, s := range steps {
		durs[i] = s.DurNS
	}
	slices.Sort(durs)
	rank := (99*len(durs) + 99) / 100
	p99 := durs[rank-1]
	sum := &diagSummary{Steps: len(steps), P99NS: p99}
	var tail, rest []diagStep
	for _, s := range steps {
		if s.DurNS >= p99 {
			tail = append(tail, s)
			sum.TailSteps = append(sum.TailSteps, s.Step)
		} else {
			rest = append(rest, s)
		}
	}
	sum.Tail, sum.Rest = compareDiagSteps(tail), compareDiagSteps(rest)
	return sum
}

func compareDiagSteps(steps []diagStep) diagCompare {
	c := diagCompare{Steps: len(steps), MeanOverlapNS: map[string]float64{}, Touched: map[string]float64{}}
	if len(steps) == 0 {
		return c
	}
	n := float64(len(steps))
	for _, s := range steps {
		c.MeanDurNS += float64(s.DurNS) / n
		for k, o := range s.Kinds {
			c.MeanOverlapNS[k] += float64(o.OverlapNS) / n
			c.Touched[k] += 1 / n
		}
		for t, ns := range s.AdmitWaitByThread {
			if c.AdmitWaitByThread == nil {
				c.AdmitWaitByThread = map[string]float64{}
			}
			c.AdmitWaitByThread[t] += float64(ns) / n
		}
	}
	return c
}

// diagThreads totals the spans and slowest copies by thread, the threads
// that waited longest for admission first.
func diagThreads(spans []diagSpan, copies []diagCopyPeriod) []diagThread {
	byKey := map[string]*diagThread{}
	thread := func(pid, tid uint64) *diagThread {
		k := diagThreadKey(pid, tid)
		t := byKey[k]
		if t == nil {
			t = &diagThread{Thread: k, PID: pid, TID: tid}
			byKey[k] = t
		}
		return t
	}
	for _, s := range spans {
		t := thread(s.PID, s.TID)
		if t.Kinds == nil {
			t.Kinds = map[string]diagThreadKind{}
		}
		k := t.Kinds[s.Kind]
		k.Spans++
		k.NS += s.EndNS - s.StartNS
		t.Kinds[s.Kind] = k
	}
	for _, c := range copies {
		for _, s := range c.Slowest {
			thread(c.PID, s.TID).SlowCopies++
		}
	}
	out := make([]diagThread, 0, len(byKey))
	for _, t := range byKey {
		out = append(out, *t)
	}
	slices.SortFunc(out, func(a, b diagThread) int {
		if c := cmpUint64(b.Kinds["admit_wait"].NS, a.Kinds["admit_wait"].NS); c != 0 {
			return c
		}
		return strings.Compare(a.Thread, b.Thread)
	})
	return out
}
