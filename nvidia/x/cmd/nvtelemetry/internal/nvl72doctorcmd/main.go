package nvl72doctorcmd

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

func Run(args []string) int { return run(args, os.Stdout, os.Stderr) }

// probeFacts probes this node. Tests replace it.
var probeFacts = probeNode

func run(args []string, out, errout io.Writer) int {
	fs := flag.NewFlagSet("nvl72doctor", flag.ContinueOnError)
	fs.SetOutput(errout)
	profileName := fs.String("profile", "gb300-nvl72", "rack profile: gb300-nvl72 or gb200-nvl72")
	imexNodes := fs.Int("imex-nodes", 0, "nodes the IMEX domain must list; default the profile's, one per compute tray")
	jsonOutput := fs.Bool("json", false, "write the facts and checks as JSON")
	factsFile := fs.String("facts", "", "evaluate saved facts instead of probing this node")
	saveFacts := fs.String("save-facts", "", "write the observed facts, redacted, to this file")
	noRedact := fs.Bool("no-redact", false, "with -save-facts, write host names, UUIDs, bus IDs and paths as observed")
	redactKey := fs.String("redact-key", "", "file holding the key for -save-facts redaction tokens, created if missing (default a new key per run)")
	doNCCL := fs.Bool("nccl", true, "run the NCCL all-reduce and all-to-all sweeps (uses the GPUs)")
	doCompile := fs.Bool("compile", true, "compile the kernel suite with nvcc")
	archList := fs.String("arch", "", "comma-separated compile targets; default the node's and the profile's sm_XYa")
	nvcc := fs.String("nvcc", "", "nvcc path; default the cudatool search")
	maxBytes := fs.Int("nccl-max-bytes", 256<<20, "largest NCCL message, bytes")
	timeout := fs.Duration("timeout", 5*time.Minute, "limit for each NCCL sweep and each compile")
	root := fs.String("root", "/", "prefix for /dev paths, for tests")
	buildDir := fs.String("build-cubins", "", "build the rack kernel list for each -arch into `dir`, with cubins.json per target and plan.json for runbook pack, and exit")
	loadDir := fs.String("load-cubins", "", "check the cubin set in `dir` against this node's GPUs (or -facts) and load each cubin, and exit")
	cubinsJSON := fs.String("cubins-json", "", "with -load-cubins, write the result to `file` (default standard output)")
	expectRefused := fs.Bool("expect-refused", false, "with -load-cubins, the set is a control that every GPU must refuse")
	probe := fs.String("probe", "", "internal child probe")
	ncclOp := fs.String("nccl-op", "", "internal: collective for -probe=nccl")
	ncclGPUs := fs.Int("nccl-gpus", 0, "internal: GPUs for -probe=nccl")
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 || *timeout <= 0 || *maxBytes < 1<<10 || *imexNodes < 0 {
		fmt.Fprintln(errout, "nvl72doctor: no arguments, a positive -timeout, -nccl-max-bytes >= 1024 and -imex-nodes >= 0 required")
		return 2
	}
	if *probe == "nccl" {
		if err := ncclProbe(*ncclOp, *ncclGPUs, *maxBytes, out); err != nil {
			fmt.Fprintln(errout, "nvl72doctor:", err)
			return 1
		}
		return 0
	} else if *probe != "" {
		fmt.Fprintln(errout, "nvl72doctor: unknown probe", *probe)
		return 2
	}
	p, ok := profiles[*profileName]
	if !ok {
		fmt.Fprintln(errout, "nvl72doctor: unknown profile", *profileName)
		return 2
	}
	if *imexNodes > 0 {
		p.Rack.Trays = *imexNodes
	}
	switch {
	case *buildDir != "" && *loadDir != "":
		fmt.Fprintln(errout, "nvl72doctor: -build-cubins and -load-cubins are separate steps")
		return 2
	case *buildDir != "":
		return runBuild(*buildDir, *nvcc, buildArchs(*archList, p), *timeout, out, errout)
	case *loadDir != "":
		return runLoad(*loadDir, *factsFile, *cubinsJSON, *expectRefused, out, errout)
	}

	var f Facts
	if *factsFile != "" {
		data, err := os.ReadFile(*factsFile)
		if err == nil {
			err = json.Unmarshal(data, &f)
		}
		if err != nil {
			fmt.Fprintln(errout, "nvl72doctor:", err)
			return 2
		}
	} else {
		ctx := context.Background()
		f.Schema = 3
		probeFacts(ctx, &f, *nvcc, *root)
		if *doNCCL && f.NVMLError == "" {
			var err error
			f.NCCL, err = runNCCL(ctx, len(f.GPUs), *maxBytes, *timeout)
			if err != nil {
				f.NCCLError = err.Error()
			}
		}
		if *doCompile && f.NVCC.Error == "" {
			f.Compile = compileSuite(ctx, f.NVCC.Path, compileArchs(*archList, f, p), *timeout)
		}
		if *saveFacts != "" {
			var red *sys.Redactor
			if !*noRedact {
				key, err := sys.LoadKey(*redactKey)
				if err != nil {
					fmt.Fprintln(errout, "nvl72doctor:", err)
					return 2
				}
				red = sys.NewRedactor(key, sys.HostValues(), nil)
			}
			if err := writeFacts(*saveFacts, f, red); err != nil {
				fmt.Fprintln(errout, "nvl72doctor:", err)
				return 1
			}
		}
	}

	checks := Evaluate(f, p)
	if err := writeReport(out, f, p, checks, *jsonOutput); err != nil {
		fmt.Fprintln(errout, "nvl72doctor:", err)
		return 1
	}
	for _, c := range checks {
		if c.Status == "fail" {
			return 1
		}
	}
	return 0
}

// writeFacts writes f to file as JSON. Unless red is nil, it first
// replaces what identifies the host with tokens, and it writes nothing if
// anything that must not leave the host remains.
func writeFacts(file string, f Facts, red *sys.Redactor) error {
	f.Redacted = red != nil
	data, err := json.MarshalIndent(f, "", "  ")
	if err != nil {
		return err
	}
	if red != nil {
		data = red.Replace(data)
		if hits := red.Scan(data); len(hits) > 0 {
			return fmt.Errorf("save facts: %s left after redaction; not written", strings.Join(slices.Sorted(maps.Keys(hits)), ", "))
		}
	}
	return os.WriteFile(file, append(data, '\n'), 0o644)
}

// compileArchs returns the -arch list, or the node's GPU architectures
// and the profile's, each with the "a" suffix.
func compileArchs(list string, f Facts, p Profile) []string {
	if list != "" {
		return strings.Split(list, ",")
	}
	var archs []string
	for _, g := range f.GPUs {
		if a := g.Arch(); a != "" && !slices.Contains(archs, a+"a") {
			archs = append(archs, a+"a")
		}
	}
	if !slices.Contains(archs, p.Arch()) {
		archs = append(archs, p.Arch())
	}
	return archs
}

// buildArchs returns the -arch list for -build-cubins, or by default the
// profile's target, then the other datacenter Blackwell target and
// sm_121a, built as control sets the rack must refuse.
func buildArchs(list string, p Profile) []string {
	if list != "" {
		return strings.Split(list, ",")
	}
	other := "sm_100a"
	if p.Arch() == other {
		other = "sm_103a"
	}
	return []string{p.Arch(), other, "sm_121a"}
}

func runBuild(dir, nvcc string, archs []string, timeout time.Duration, out, errout io.Writer) int {
	ctx := context.Background()
	t := probeNVCC(ctx, nvcc)
	if t.Error != "" {
		fmt.Fprintln(errout, "nvl72doctor: nvcc:", t.Error)
		return 1
	}
	ms, err := buildCubins(ctx, t.Path, dir, archs, timeout)
	if err == nil {
		err = writeJSONFile(filepath.Join(dir, "plan.json"), rackPlan(ms))
	}
	if err != nil {
		fmt.Fprintln(errout, "nvl72doctor:", err)
		return 1
	}
	code := 0
	for _, m := range ms {
		fmt.Fprintf(out, "%s %s: %d cubins, %s\n", m.Status, m.Target, len(m.Cubins), m.Toolkit)
		other := map[string]int{} // "status check" -> kernels
		for _, c := range m.Cubins {
			for _, kc := range c.Checks {
				switch kc.Status {
				case "pass":
				case "fail":
					fmt.Fprintf(out, "  fail %s %s: %s\n", c.Kernel, kc.Name, kc.Detail)
				default:
					other[kc.Status+" "+kc.Name]++
				}
			}
		}
		for _, k := range slices.Sorted(maps.Keys(other)) {
			fmt.Fprintf(out, "  %s: %d kernels\n", k, other[k])
		}
		for _, n := range m.NoDevice {
			fmt.Fprintf(out, "  no device build %s: %s\n", n.Kernel, n.Reason)
		}
		if m.Status != "pass" {
			code = 1
		}
	}
	return code
}

func runLoad(dir, factsFile, file string, expectRefused bool, out, errout io.Writer) int {
	var (
		devs    []cudaDevice
		version int
		derr    error
		source  = "driver"
	)
	if factsFile != "" {
		var f Facts
		data, err := os.ReadFile(factsFile)
		if err == nil {
			err = json.Unmarshal(data, &f)
		}
		if err != nil {
			fmt.Fprintln(errout, "nvl72doctor:", err)
			return 2
		}
		devs, version, source = factsDevices(f), f.CUDADriverVersion, "facts"
	} else {
		devs, version, derr = openDevices()
	}
	p, err := preflightCubins(dir, devs, version, derr, expectRefused, source)
	if err != nil {
		fmt.Fprintln(errout, "nvl72doctor:", err)
		return 1
	}
	w := out
	if file != "" {
		if err := writeJSONFile(file, p); err != nil {
			fmt.Fprintln(errout, "nvl72doctor:", err)
			return 1
		}
		fmt.Fprintf(out, "%s %s: %d records %s\n", p.Status, p.Target, len(p.Records), p.Reason)
	} else {
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		if err := enc.Encode(p); err != nil {
			fmt.Fprintln(errout, "nvl72doctor:", err)
			return 1
		}
	}
	if p.Status == "FAIL" {
		return 1
	}
	return 0
}

func writeReport(w io.Writer, f Facts, p Profile, checks []Check, jsonOutput bool) error {
	if jsonOutput {
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		return enc.Encode(struct {
			Profile string  `json:"profile"`
			Facts   Facts   `json:"facts"`
			Checks  []Check `json:"checks"`
		}{p.Name, f, checks})
	}
	if _, err := fmt.Fprintf(w, "nvl72doctor: %s on %s (%s)\n", p.Name, orText(f.Host, "unknown host"), f.OS); err != nil {
		return err
	}
	for _, c := range checks {
		ev := ""
		if c.Evidence != "" {
			ev = " [" + c.Evidence + "]"
		}
		if _, err := fmt.Fprintf(w, "%-4s %s%s\n     %s\n", c.Status, c.Name, ev, c.Detail); err != nil {
			return err
		}
	}
	return nil
}
