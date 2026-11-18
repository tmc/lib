package main

import (
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"regexp"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func decodeOrDisassembleCUBIN(cubin []byte) (*sass.Disassembly, error) {
	dis, err := sass.Native.DisassembleCUBIN(cubin)
	if errors.Is(err, cuda.ErrUnsupported) {
		return (sass.NvdisasmSource{}).DisassembleCUBIN(cubin)
	}
	return dis, err
}

const effectsUsage = `usage: cudaprof effects [-json] [-library REGEXP] [-min FRACTION] capture

Effects reads the effect contract of every kernel the capture launched
from the module image it ran from: the target the cubin was compiled
for, suffix included, the registers and shared memory the cubin records, and, from the SASS, the
alignment each pointer parameter needs, what is read and written through
it, and whether every asynchronous copy is waited for before use.

Each clause of each kernel is derived or not, with the reason. A kernel is
covered when every clause is derived. Kernels whose names match -library
(cuBLASLt and its nvjet kernels, cuBLAS, CUTLASS, NCCL, cuDNN) are listed apart and never
counted as covered; a launch with no module image is counted, as not
covered. With -min, effects exits with status 1 when the covered share of
the other launched kernels is below FRACTION.`

// defaultLibrary matches the kernels of NCCL, cuBLAS, cuBLASLt (including
// the nvjet kernels it generates), CUTLASS and cuDNN, mangled or not.
const defaultLibrary = `(?i)^(_Z\w*?)?(nccl|cublas|nvjet_|cutlass|cudnn|sm\d+_xmma|ampere_|turing_|volta_|hopper_)`

// An effectsRow is the contract coverage of one launched kernel.
type effectsRow struct {
	Kernel   string            `json:"kernel"`
	Module   string            `json:"module,omitempty"`
	SHA256   string            `json:"cubin_sha256,omitempty"`
	Launches int               `json:"launches"`
	Library  bool              `json:"library,omitempty"`
	Target   string            `json:"target,omitempty"`
	Clauses  map[string]string `json:"clauses"` // clause -> "" when derived, else why not
	Covered  bool              `json:"covered"`
	Params   []paramEffect     `json:"params,omitempty"`
}

type paramEffect struct {
	Ordinal int    `json:"ordinal"`
	Access  string `json:"access"`            // "r", "w", "rw"
	Align   int    `json:"align"`             // what a launch must give
	Widest  int    `json:"widest"`            // what the widest access needs
	Checked int    `json:"checked,omitempty"` // tested at run time to this
	Extent  int64  `json:"extent"`
}

// effectsReport is the coverage of one capture.
type effectsReport struct {
	Kernels  []effectsRow   `json:"kernels"`
	Ours     int            `json:"ours"`    // launched kernels outside the library
	Covered  int            `json:"covered"` // of Ours, with every clause derived
	Library  int            `json:"library"` // launched library kernels, never covered
	ByClause map[string]int `json:"derived_by_clause"`
}

func runEffectsCommand(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("effects", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	jsonOut := fs.Bool("json", false, "write JSON")
	library := fs.String("library", defaultLibrary, "regular expression matching library kernel names")
	min := fs.Float64("min", 0, "exit 1 if the covered share of our launched kernels is below `FRACTION`")
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w\n%s", err, effectsUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(effectsUsage)
	}
	lib, err := regexp.Compile(*library)
	if err != nil {
		return fmt.Errorf("-library: %w", err)
	}
	cap, err := readCapturePathLimits(fs.Arg(0), cudaprof.Limits{})
	if err != nil {
		return fmt.Errorf("read capture %s: %w", fs.Arg(0), err)
	}
	r, err := captureEffects(cap, lib)
	if err != nil {
		return err
	}
	if *jsonOut {
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		if err := enc.Encode(r); err != nil {
			return err
		}
	} else {
		printEffects(w, r)
	}
	if *min > 0 && (r.Ours == 0 || float64(r.Covered) < *min*float64(r.Ours)) {
		return fmt.Errorf("effects: contracts derived for %d of %d launched kernels, below %g", r.Covered, r.Ours, *min)
	}
	return nil
}

// A launchKey names a launched kernel by its module and symbol: two
// modules can define a kernel of the same name.
type launchKey struct {
	module string // the sample's module_id label, or ""
	name   string
}

// launchedKernels counts the kernel launches in cap's profile by module
// and symbol, after attributing unlabelled launches by symbol.
func launchedKernels(cap *cudaprof.Capture) map[launchKey]int {
	inferModules(cap)
	n := make(map[launchKey]int)
	if cap.Profile == nil {
		return n
	}
	for _, s := range cap.Profile.Sample {
		if subtype := s.Label["subtype"]; len(subtype) == 1 && subtype[0] != "kernel" {
			continue
		}
		name := launchName(s)
		if name == "" {
			continue
		}
		var mod string
		if ids := s.Label["module_id"]; len(ids) == 1 {
			mod = ids[0]
		}
		n[launchKey{mod, name}]++
	}
	return n
}

func launchName(s *profile.Sample) string {
	for _, key := range []string{"name", "kernel"} {
		if v := s.Label[key]; len(v) == 1 && v[0] != "" {
			return v[0]
		}
	}
	return ""
}

// captureEffects reads the contract of every kernel cap launched.
func captureEffects(cap *cudaprof.Capture, lib *regexp.Regexp) (*effectsReport, error) {
	launched := launchedKernels(cap)
	if len(launched) == 0 {
		return nil, errors.New("effects: the capture launched no kernels")
	}
	byLabel := make(map[string]cudaprof.Module)
	for _, m := range cap.Modules {
		if l := moduleLabel(m); l != "" {
			byLabel[l] = m
		}
	}
	type module struct {
		im  *sass.CubinImage
		dis *sass.Disassembly
		err error
	}
	modules := make(map[string]*module)
	open := func(label string) *module {
		if m, ok := modules[label]; ok {
			return m
		}
		m := new(module)
		modules[label] = m
		mod, ok := byLabel[label]
		cubin := cap.Files[mod.Code.CUBIN]
		switch {
		case label == "" || !ok:
			m.err = errors.New("launch names no captured module")
			return m
		case len(cubin) == 0:
			m.err = errors.New("module image not captured")
			return m
		}
		if m.im, m.err = sass.OpenCubin(cubin); m.err != nil {
			return m
		}
		// The module's own listing, or its own cubin disassembled: never
		// another module's listing, which may define the same symbol.
		if listing := cap.Files[mod.Code.SASS]; mod.Code.SASS != "" && len(listing) > 0 {
			m.dis, m.err = sass.ParseString(string(listing))
		} else {
			m.dis, m.err = decodeOrDisassembleCUBIN(cubin)
		}
		return m
	}
	r := &effectsReport{ByClause: make(map[string]int)}
	for key, launches := range launched {
		row := effectsRow{Kernel: key.name, Module: key.module, Launches: launches, Library: lib.MatchString(key.name), Clauses: make(map[string]string)}
		m := open(key.module)
		var c *sass.Contract
		err := m.err
		if err == nil {
			sum := m.im.SHA256()
			row.SHA256 = hex.EncodeToString(sum[:])
			if fn := m.dis.Function(key.name); fn == nil {
				err = errors.New("kernel not in the module's disassembly")
			} else {
				c, err = m.im.Contract(fn, key.name)
			}
		}
		for _, cl := range sass.Clauses {
			why := ""
			if err != nil {
				why = err.Error()
			} else if ok, reason := c.Derived(cl); !ok {
				why = reason
			}
			row.Clauses[cl.String()] = why
		}
		if c != nil {
			if c.Target.SM != 0 {
				row.Target = c.Target.String()
			}
			row.Covered = c.Complete() && !row.Library
			if c.Effects != nil {
				for _, p := range c.Effects.Params {
					row.Params = append(row.Params, paramEffect{Ordinal: ordinal(c.Layout, p.Offset), Access: rw(p.Read, p.Write), Align: p.Required(), Widest: p.Align, Checked: p.Checked, Extent: p.Extent})
				}
			}
		}
		if row.Library {
			r.Library++
		} else {
			r.Ours++
			if row.Covered {
				r.Covered++
			}
			for cl, why := range row.Clauses {
				if why == "" {
					r.ByClause[cl]++
				}
			}
		}
		r.Kernels = append(r.Kernels, row)
	}
	slices.SortFunc(r.Kernels, func(a, b effectsRow) int {
		if a.Library != b.Library {
			if a.Library {
				return 1
			}
			return -1
		}
		if c := strings.Compare(a.Kernel, b.Kernel); c != 0 {
			return c
		}
		return strings.Compare(a.Module, b.Module)
	})
	return r, nil
}

func ordinal(l sass.ParamLayout, off int) int {
	if p, ok := l.Param(off); ok {
		return p.Ordinal
	}
	return -1
}

func rw(r, w bool) string {
	switch {
	case r && w:
		return "rw"
	case w:
		return "w"
	}
	return "r"
}

func printEffects(w io.Writer, r *effectsReport) {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprint(tw, "KERNEL\tMODULE\tCUBIN\tLAUNCHES\tTARGET")
	for _, cl := range sass.Clauses {
		fmt.Fprintf(tw, "\t%s", strings.ToUpper(cl.String()))
	}
	fmt.Fprintln(tw, "\tCOVERED")
	var reasons []string
	for _, k := range r.Kernels {
		sha := k.SHA256
		if len(sha) > 12 {
			sha = sha[:12]
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%d\t%s", k.Kernel, k.Module, sha, k.Launches, k.Target)
		for _, cl := range sass.Clauses {
			mark := "derived"
			if why := k.Clauses[cl.String()]; why != "" {
				mark = "-"
				reasons = append(reasons, fmt.Sprintf("%s %s: %s", k.Kernel, cl, why))
			}
			fmt.Fprintf(tw, "\t%s", mark)
		}
		switch {
		case k.Library:
			fmt.Fprintln(tw, "\tlibrary")
		case k.Covered:
			fmt.Fprintln(tw, "\tyes")
		default:
			fmt.Fprintln(tw, "\tno")
		}
	}
	tw.Flush()
	if len(reasons) > 0 {
		fmt.Fprintln(w)
		for _, s := range slices.Compact(reasons) {
			fmt.Fprintln(w, s)
		}
	}
	fmt.Fprintln(w)
	pct := 0.0
	if r.Ours > 0 {
		pct = 100 * float64(r.Covered) / float64(r.Ours)
	}
	fmt.Fprintf(w, "contracts derived for %d of %d launched kernels (%.0f%%); %d library kernels listed apart\n", r.Covered, r.Ours, pct, r.Library)
	for _, cl := range sass.Clauses {
		fmt.Fprintf(w, "  %-9s derived for %d of %d\n", cl, r.ByClause[cl.String()], r.Ours)
	}
}
