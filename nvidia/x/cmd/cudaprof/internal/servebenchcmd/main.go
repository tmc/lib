package servebenchcmd

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
)

func Run(args []string) int {
	if err := run(args, os.Stdout, os.Stderr); err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(os.Stderr, "servebench:", err)
		}
		return 1
	}
	return 0
}

func run(args []string, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		return errors.New("usage: servebench run|ladder|compare|summary|mock|trace [flags]")
	}
	switch args[0] {
	case "run":
		return runCmd(args[1:], stdout, stderr)
	case "ladder":
		return ladderCmd(args[1:], stdout, stderr)
	case "compare":
		return compareCmd(args[1:], stdout, stderr)
	case "mock":
		return mockCmd(args[1:], stdout, stderr)
	case "trace":
		return traceCmd(args[1:], stdout, stderr)
	case "summary":
		if len(args) != 2 {
			return errors.New("usage: servebench summary R.json")
		}
		r, err := readRecord(args[1])
		if err != nil {
			return err
		}
		return printSummary(stdout, r)
	}
	return fmt.Errorf("unknown command %q", args[0])
}

// printSummary prints a record's identity and one line per load point.
func printSummary(w io.Writer, r *Record) error {
	fmt.Fprintf(w, "engine %s\n", r.Engine.label())
	fmt.Fprintf(w, "model %s rev %s dtype %s\n", r.Model.ID, orNone(r.Model.Revision), r.Model.DType)
	if r.GPU != nil && r.GPU.Error == "" {
		fmt.Fprintf(w, "gpu %d %s driver %s sm %s/%s MHz\n", r.GPU.Index, r.GPU.Name, r.GPU.Driver, r.GPU.ClockSMMHz, r.GPU.MaxSMMHz)
	} else {
		fmt.Fprintf(w, "gpu unknown\n")
	}
	if r.CUDAToolkit != "" || r.CuBLASLtVersion != "" || r.NVRTCVersion != "" {
		fmt.Fprintf(w, "cuda toolkit %s cublaslt %s nvrtc %s\n", orNone(r.CUDAToolkit), orNone(r.CuBLASLtVersion), orNone(r.NVRTCVersion))
	}
	fmt.Fprintf(w, "workload sha256=%.12s n=%d repeat=%d\n", r.Workload.Hash, r.Workload.N, r.Workload.Repeat)
	if r.Contended {
		var who []string
		for _, a := range r.ContendedBy {
			who = append(who, fmt.Sprintf("%d:%s", a.PID, a.Name))
		}
		if len(who) == 0 {
			who = append(who, "GPU process sample failed")
		}
		fmt.Fprintf(w, "CONTENDED: %s\n", strings.Join(who, " "))
	}
	for i := range r.Points {
		fmt.Fprintln(w, pointLine(&r.Points[i]))
	}
	return nil
}

func pointLine(p *Point) string {
	if !p.Valid {
		return fmt.Sprintf("c=%d INVALID: %s", p.Concurrency, p.Invalid)
	}
	s := p.Summary
	hit := "-"
	if pc := p.PrefixCache; pc != nil && pc.Available {
		hit = fmt.Sprintf("%.1f%%", pc.HitRate*100)
	}
	bound := ""
	if p.EffectiveConcurrency > p.Concurrency {
		bound += fmt.Sprintf(" effective_c=%d", p.EffectiveConcurrency)
	}
	if p.OfferedLoadBound {
		bound += " offered_load_bound=true"
	}
	if s.EmptyVisible > 0 {
		bound += fmt.Sprintf(" empty_visible=%d", s.EmptyVisible)
	}
	return fmt.Sprintf("c=%d ok=%d/%d out_tok/s=%.1f req/s=%.3f goodput=%.3f ttft_p50_ms=%.1f ttft_p99_ms=%.1f tpot_p50_ms=%.2f itl_p50_ms=%.2f e2e_p50_ms=%.1f prefix_hit=%s%s",
		p.Concurrency, s.Requests-s.Failed, s.Requests, s.OutputRate, s.RequestRate, s.Goodput,
		s.TTFT.Median*1e3, s.TTFT.P99*1e3, s.TPOT.Median*1e3, s.ITL.Median*1e3, s.E2E.Median*1e3, hit, bound)
}
