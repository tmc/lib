// Package equivcmd implements "cudabin equiv", which tries to prove two
// elementwise PTX kernels equivalent with an SMT solver.
//
// Usage:
//
//	cudabin equiv [flags] ref.ptx cand.ptx
//
// Each launch flag takes a .launch file or the same key=value pairs
// separated by commas: threads (block size), elems_per_program (a
// ceil(n/elems_per_program) grid), grid (a fixed grid), offset (byte
// offset of argument 0 from the allocation alignment) and align (the
// allocation alignment, default 256).
//
// The exit status is 0 when every obligation is proved, 1 when one is
// refuted, 2 on a usage error and 3 otherwise.
package equivcmd

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/host/equiv"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxequiv"
)

const usage = `usage: cudabin equiv [flags] ref.ptx cand.ptx

Tries to prove that cand computes what ref computes, bit for bit, for every
element count n the contract allows. Verdicts are proved (by z3, under the
PTX semantics of package ptxequiv), refuted (z3 counterexample, reproduced by
concrete replay) or unknown.

Flags:
`

// Run runs the subcommand with args and returns the exit status.
func Run(args []string) int {
	return run(args, os.Stdout, os.Stderr)
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("equiv", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprint(stderr, usage)
		fs.PrintDefaults()
	}
	refKernel := fs.String("ref-kernel", "", "reference kernel name (default: the only entry)")
	candKernel := fs.String("cand-kernel", "", "candidate kernel name (default: the only entry)")
	refLaunch := fs.String("ref-launch", "threads=128,elems_per_program=128", "reference launch: .launch file or key=value list")
	candLaunch := fs.String("cand-launch", "threads=128,elems_per_program=128", "candidate launch: .launch file or key=value list")
	argSpec := fs.String("args", "in:a:4,in:b:4,out:c:4,count:n", "contract arguments role:name[:elembytes], mapped to the first kernel parameters in order")
	nmax := fs.Uint64("n-max", 1<<31-1, "largest element count n")
	nmult := fs.Uint64("n-multiple", 1, "n is a multiple of this")
	z3 := fs.String("z3", "z3", "path to the z3 executable")
	timeout := fs.Duration("timeout", 10*time.Minute, "per-query solver timeout")
	asJSON := fs.Bool("json", false, "print the report as JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 2 {
		fs.Usage()
		return 2
	}
	c := &equiv.Contract{NMax: *nmax, NMultiple: *nmult}
	if err := parseArgs(*argSpec, c); err != nil {
		fmt.Fprintf(stderr, "cudabin equiv: -args: %v\n", err)
		return 2
	}
	ref, err := load(fs.Arg(0), *refKernel)
	if err != nil {
		fmt.Fprintf(stderr, "cudabin equiv: %v\n", err)
		return 2
	}
	cand, err := load(fs.Arg(1), *candKernel)
	if err != nil {
		fmt.Fprintf(stderr, "cudabin equiv: %v\n", err)
		return 2
	}
	rl, err := parseLaunch(*refLaunch, len(ref.Params()), len(c.Args))
	if err != nil {
		fmt.Fprintf(stderr, "cudabin equiv: -ref-launch: %v\n", err)
		return 2
	}
	cl, err := parseLaunch(*candLaunch, len(cand.Params()), len(c.Args))
	if err != nil {
		fmt.Fprintf(stderr, "cudabin equiv: -cand-launch: %v\n", err)
		return 2
	}
	r, err := equiv.Check(context.Background(), &equiv.Z3{Path: *z3, Timeout: *timeout}, c, ref, rl, cand, cl)
	if err != nil {
		fmt.Fprintf(stderr, "cudabin equiv: %v\n", err)
		return 2
	}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(jsonReport(r, rl, cl, c)); err != nil {
			fmt.Fprintf(stderr, "cudabin equiv: %v\n", err)
			return 2
		}
	} else {
		fmt.Fprintf(stdout, "ref  %s: %s\ncand %s: %s\ncontract: n in [0, %d]", r.Ref, rl, r.Cand, cl, c.NMax)
		if c.NMultiple > 1 {
			fmt.Fprintf(stdout, ", n %% %d == 0", c.NMultiple)
		}
		fmt.Fprintln(stdout)
		for _, f := range r.Findings {
			fmt.Fprintf(stdout, "%-8s %-4s %s", f.Verdict, f.Kernel, f.Name)
			if f.Detail != "" && f.Verdict != equiv.Proved {
				fmt.Fprintf(stdout, "\n         %s", f.Detail)
			}
			fmt.Fprintln(stdout)
		}
		fmt.Fprintf(stdout, "verdict: %s\n", r.Verdict)
	}
	switch r.Verdict {
	case equiv.Proved:
		return 0
	case equiv.Refuted:
		return 1
	}
	return 3
}

func load(path, name string) (*ptxequiv.Kernel, error) {
	src, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	k, err := ptxequiv.Parse(src, name)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return k, nil
}

func parseArgs(spec string, c *equiv.Contract) error {
	for _, f := range strings.Split(spec, ",") {
		parts := strings.Split(strings.TrimSpace(f), ":")
		if len(parts) < 2 {
			return fmt.Errorf("bad argument %q", f)
		}
		a := equiv.Arg{Name: parts[1]}
		switch parts[0] {
		case "in":
			a.Role = equiv.In
		case "out":
			a.Role = equiv.Out
		case "count":
			a.Role = equiv.Count
		default:
			return fmt.Errorf("bad role %q", parts[0])
		}
		if a.Role != equiv.Count {
			if len(parts) != 3 {
				return fmt.Errorf("argument %q needs an element size", f)
			}
			n, err := strconv.Atoi(parts[2])
			if err != nil || n <= 0 {
				return fmt.Errorf("bad element size in %q", f)
			}
			a.ElemBytes = n
		}
		c.Args = append(c.Args, a)
	}
	return nil
}

// parseLaunch parses a launch spec for a kernel with nparams parameters;
// the first nargs parameters are the contract arguments in order.
func parseLaunch(spec string, nparams, nargs int) (*equiv.Launch, error) {
	text := spec
	if !strings.Contains(spec, "=") {
		b, err := os.ReadFile(spec)
		if err != nil {
			return nil, err
		}
		text = string(b)
	}
	l := &equiv.Launch{}
	var offset uint64
	for _, f := range strings.FieldsFunc(text, func(r rune) bool { return r == ',' || r == '\n' }) {
		f = strings.TrimSpace(f)
		if f == "" || strings.HasPrefix(f, "#") {
			continue
		}
		k, v, ok := strings.Cut(f, "=")
		if !ok {
			return nil, fmt.Errorf("bad field %q", f)
		}
		n, err := strconv.ParseUint(strings.TrimSpace(v), 10, 64)
		if err != nil {
			return nil, fmt.Errorf("bad value in %q", f)
		}
		switch strings.TrimSpace(k) {
		case "threads":
			l.Block = int(n)
		case "elems_per_program":
			l.ElemsPerBlock = int(n)
		case "grid":
			l.Grid = n
		case "offset":
			offset = n
		case "align":
			l.Align = n
		default:
			return nil, fmt.Errorf("unknown key %q", k)
		}
	}
	if (l.ElemsPerBlock > 0) == (l.Grid > 0) {
		return nil, fmt.Errorf("need exactly one of elems_per_program and grid")
	}
	if offset != 0 {
		l.Offset = map[int]uint64{0: offset}
	}
	if nparams < nargs {
		return nil, fmt.Errorf("kernel has %d parameters, contract %d arguments", nparams, nargs)
	}
	for i := 0; i < nparams; i++ {
		if i < nargs {
			l.Params = append(l.Params, i)
		} else {
			l.Params = append(l.Params, -1)
		}
	}
	return l, nil
}

type jsonFinding struct {
	Kernel    string  `json:"kernel"`
	Name      string  `json:"name"`
	Verdict   string  `json:"verdict"`
	Detail    string  `json:"detail,omitempty"`
	ElapsedMS float64 `json:"elapsed_ms"`
}

type report struct {
	Ref        string        `json:"ref"`
	Cand       string        `json:"cand"`
	RefLaunch  string        `json:"ref_launch"`
	CandLaunch string        `json:"cand_launch"`
	NMax       uint64        `json:"n_max"`
	NMult      uint64        `json:"n_multiple,omitempty"`
	Verdict    string        `json:"verdict"`
	Findings   []jsonFinding `json:"findings"`
}

func jsonReport(r *equiv.Report, rl, cl *equiv.Launch, c *equiv.Contract) *report {
	out := &report{Ref: r.Ref, Cand: r.Cand, RefLaunch: rl.String(), CandLaunch: cl.String(), NMax: c.NMax, NMult: c.NMultiple, Verdict: r.Verdict.String()}
	for _, f := range r.Findings {
		out.Findings = append(out.Findings, jsonFinding{
			Kernel: f.Kernel, Name: f.Name, Verdict: f.Verdict.String(), Detail: f.Detail,
			ElapsedMS: float64(f.Elapsed.Microseconds()) / 1000,
		})
	}
	return out
}
