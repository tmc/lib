package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

const timersUsage = `usage: cudaprof timers [-json] [-iket] path...

Timers checks where each function reads SR_CLOCKLO, SR_CLOCKHI and
SR_GLOBALTIMER relative to the scoreboard waits of the work between the
reads (see sass.CheckTimers), and reports, for functions that read
SR_GLOBALTIMER, the IKET schedule check of sass.VerifyGlobalTimerSchedule.
A path is a capture (every module it retained), a .cubin, which nvdisasm
disassembles with encodings, or an nvdisasm listing made with -hex.

The scoreboard check needs sm_121a control codes. A function it cannot
check is listed as unchecked, never as clean. Timers exits with status 1
if any function has a scoreboard violation, a function with timer reads
could not be checked, or a module could not be read. With -iket, an IKET
schedule violation also fails; without it, IKET results are informational,
since their rules hold only for IKET-instrumented kernels.`

// A timerModule is the timer placement of one module.
type timerModule struct {
	Name           string         `json:"name"`
	SHA256         string         `json:"sha256,omitempty"`
	Target         string         `json:"target,omitempty"`
	Unread         string         `json:"unread,omitempty"`
	Functions      int            `json:"functions"`
	TimerFunctions int            `json:"timer_functions"` // functions with at least one timer read
	ClockFunctions int            `json:"clock_functions"`
	GlobalTimerFns int            `json:"globaltimer_functions"`
	Checked        int            `json:"checked"`
	Unchecked      int            `json:"unchecked"`
	Violating      int            `json:"violating"` // checked functions with a scoreboard violation
	Counts         map[string]int `json:"counts"`    // scoreboard violations by kind
	IKETViolating  int            `json:"iket_violating"`
	Reports        []timerRecord  `json:"reports"`
}

type timerRecord struct {
	Function         string           `json:"function"`
	Reads            []uint64         `json:"reads"`
	ClockReads       int              `json:"clock_reads"`
	GlobalTimerReads int              `json:"globaltimer_reads"`
	Status           string           `json:"status"` // "clean", "violations" or "unchecked"
	Unchecked        string           `json:"unchecked,omitempty"`
	PartialWaits     int              `json:"partial_waits,omitempty"`
	Violations       []timerViolation `json:"violations,omitempty"`
	IKET             *timerIKETRecord `json:"iket,omitempty"`
}

type timerViolation struct {
	Kind         string `json:"kind"`
	Read         uint64 `json:"read"`
	Producer     uint64 `json:"producer"`
	ProducerInst string `json:"producer_inst"`
	Wait         uint64 `json:"wait,omitempty"`
	End          uint64 `json:"end,omitempty"`
}

type timerIKETRecord struct {
	TimerReads int      `json:"timer_reads"`
	Reasons    []string `json:"reasons,omitempty"` // one per violation, as "reason@pc"
	Error      string   `json:"error,omitempty"`
}

func runTimersCommand(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("timers", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	jsonOut := fs.Bool("json", false, "write JSON")
	iket := fs.Bool("iket", false, "fail on IKET schedule violations")
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w\n%s", err, timersUsage)
	}
	if fs.NArg() == 0 {
		return errors.New(timersUsage)
	}
	var mods []*timerModule
	for _, path := range fs.Args() {
		ms, err := readWaitModules(path, true)
		if err != nil {
			return err
		}
		for _, m := range ms {
			mods = append(mods, censusTimers(m))
		}
	}
	if *jsonOut {
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		if err := enc.Encode(mods); err != nil {
			return err
		}
	} else {
		printTimers(w, mods)
	}
	return gateTimers(mods, *iket)
}

func censusTimers(wm *waitModule) *timerModule {
	m := &timerModule{Name: wm.Name, SHA256: wm.SHA256, Unread: wm.Unread, Counts: make(map[string]int)}
	if wm.disasm == nil {
		return m
	}
	m.Target = wm.disasm.Target
	arch := sass.Arch(wm.disasm.Target)
	for _, fn := range wm.disasm.Functions {
		m.Functions++
		r := sass.CheckTimers(fn, arch)
		if len(r.Reads) == 0 {
			continue
		}
		m.TimerFunctions++
		if r.ClockReads > 0 {
			m.ClockFunctions++
		}
		if r.GlobalTimerReads > 0 {
			m.GlobalTimerFns++
		}
		rec := timerRecord{
			Function: fn.Name, Reads: r.Reads, ClockReads: r.ClockReads, GlobalTimerReads: r.GlobalTimerReads,
			Unchecked: r.Unchecked, PartialWaits: r.PartialWaits,
		}
		switch {
		case !r.Checked():
			rec.Status = "unchecked"
			m.Unchecked++
		case len(r.Violations) > 0:
			rec.Status = "violations"
			m.Checked++
			m.Violating++
		default:
			rec.Status = "clean"
			m.Checked++
		}
		text := make(map[uint64]string, len(fn.Instructions))
		for _, inst := range fn.Instructions {
			text[inst.Address] = strings.TrimSpace(strings.Join([]string{inst.Predicate, inst.Opcode, inst.Operands}, " "))
		}
		for _, v := range r.Violations {
			m.Counts[string(v.Kind)]++
			rec.Violations = append(rec.Violations, timerViolation{
				Kind: string(v.Kind), Read: v.Read, Producer: v.Producer, ProducerInst: text[v.Producer], Wait: v.Wait, End: v.End,
			})
		}
		if r.GlobalTimerReads > 0 {
			rec.IKET = iketSchedule(fn)
			if len(rec.IKET.Reasons) > 0 {
				m.IKETViolating++
			}
		}
		m.Reports = append(m.Reports, rec)
	}
	return m
}

// iketSchedule runs the IKET schedule check over fn's listing lines.
func iketSchedule(fn *sass.Function) *timerIKETRecord {
	lines := make([]string, len(fn.Instructions))
	for i, inst := range fn.Instructions {
		lines[i] = inst.Raw
	}
	rep, err := sass.VerifyGlobalTimerSchedule(strings.Join(lines, "\n"))
	r := &timerIKETRecord{TimerReads: rep.TimerReads}
	for _, v := range rep.Violations {
		r.Reasons = append(r.Reasons, v.Reason+"@"+v.PC)
	}
	if err != nil && len(rep.Violations) == 0 {
		r.Error = err.Error()
	}
	return r
}

func printTimers(w io.Writer, mods []*timerModule) {
	kinds := []sass.TimerKind{sass.EndReadBeforeWait, sass.StartReadBeforeWait, sass.StoreUnfenced}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprint(tw, "MODULE\tTARGET\tFUNCS\tTIMED\tCHECKED\tUNCHECKED\tVIOLATING")
	for _, k := range kinds {
		fmt.Fprintf(tw, "\t%s", strings.ToUpper(string(k)))
	}
	fmt.Fprintln(tw, "\tIKET")
	for _, m := range mods {
		fmt.Fprintf(tw, "%s\t%s\t%d\t%d\t%d\t%d\t%d", m.Name, m.Target, m.Functions, m.TimerFunctions, m.Checked, m.Unchecked, m.Violating)
		for _, k := range kinds {
			fmt.Fprintf(tw, "\t%d", m.Counts[string(k)])
		}
		fmt.Fprintf(tw, "\t%d", m.IKETViolating)
		if m.Unread != "" {
			fmt.Fprintf(tw, "\tUNREAD: %s", m.Unread)
		}
		fmt.Fprintln(tw)
	}
	tw.Flush()
	fmt.Fprintln(w)
	tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "FUNCTION\tSTATUS\tKIND\tREAD\tPRODUCER\tDETAIL")
	for _, m := range mods {
		for _, r := range m.Reports {
			switch r.Status {
			case "unchecked":
				fmt.Fprintf(tw, "%s\tunchecked\t\t\t\t%s\n", r.Function, r.Unchecked)
			case "clean":
				fmt.Fprintf(tw, "%s\tclean\t\t\t\t\n", r.Function)
			}
			for _, v := range r.Violations {
				detail := ""
				if v.Kind == string(sass.StartReadBeforeWait) {
					detail = fmt.Sprintf("waited at %#x, before the read at %#x", v.Wait, v.End)
				}
				fmt.Fprintf(tw, "%s\tviolation\t%s\t%#x\t%#x %s\t%s\n", r.Function, v.Kind, v.Read, v.Producer, v.ProducerInst, detail)
			}
			if r.IKET != nil {
				iket := "iket clean"
				switch {
				case len(r.IKET.Reasons) > 0:
					iket = "iket " + strings.Join(r.IKET.Reasons, " ")
				case r.IKET.Error != "":
					iket = "iket: " + r.IKET.Error
				}
				fmt.Fprintf(tw, "%s\tiket\t\t\t\t%s\n", r.Function, iket)
			}
		}
	}
	tw.Flush()
}

// gateTimers returns an error if a function has a scoreboard violation (or,
// with iket, an IKET schedule violation), a function with timer reads was
// not checked, or a module could not be read.
func gateTimers(mods []*timerModule, iket bool) error {
	var violating, unchecked, iketViolating, unread int
	for _, m := range mods {
		violating += m.Violating
		unchecked += m.Unchecked
		iketViolating += m.IKETViolating
		if m.Unread != "" {
			unread++
		}
	}
	if !iket {
		iketViolating = 0
	}
	if violating+unchecked+iketViolating+unread == 0 {
		return nil
	}
	return fmt.Errorf("timers: %d functions with misplaced timer reads, %d with IKET schedule violations, %d unchecked, %d modules unread", violating, iketViolating, unchecked, unread)
}
