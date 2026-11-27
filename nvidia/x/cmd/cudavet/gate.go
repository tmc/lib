package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

type gateReport struct {
	Pass          bool         `json:"pass"`
	PTXPath       string       `json:"ptx_path"`
	PTXSHA256     string       `json:"ptx_sha256"`
	TargetArch    string       `json:"target_arch,omitempty"`
	Kernels       []gateKernel `json:"kernels"`
	RejectReasons []string     `json:"reject_reasons,omitempty"`
}

type gateKernel struct {
	Name        string              `json:"name"`
	Verdict     layout.SyncVerdict  `json:"verdict"`
	Assumptions []string            `json:"assumptions,omitempty"`
	Witness     *layout.SyncWitness `json:"witness,omitempty"`
}

type kvInt64Flag map[string]int64

func (m *kvInt64Flag) String() string {
	if m == nil || len(*m) == 0 {
		return ""
	}
	var parts []string
	for k, v := range *m {
		parts = append(parts, fmt.Sprintf("%s=%d", k, v))
	}
	return strings.Join(parts, ",")
}

func (m *kvInt64Flag) Set(s string) error {
	if *m == nil {
		*m = make(map[string]int64)
	}
	for _, item := range strings.Split(s, ",") {
		item = strings.TrimSpace(item)
		if item == "" {
			continue
		}
		k, raw, ok := strings.Cut(item, "=")
		k = strings.TrimSpace(k)
		raw = strings.TrimSpace(raw)
		if !ok || k == "" || raw == "" {
			return fmt.Errorf("expected key=value, got %q", item)
		}
		v, err := strconv.ParseInt(raw, 0, 64)
		if err != nil {
			return fmt.Errorf("bad integer for %q: %w", k, err)
		}
		(*m)[k] = v
	}
	return nil
}

func parseDim3Flag(s string) ([3]int, error) {
	if strings.TrimSpace(s) == "" {
		return [3]int{}, nil
	}
	parts := strings.Split(s, ",")
	if len(parts) > 3 {
		return [3]int{}, fmt.Errorf("expected at most 3 dimensions, got %q", s)
	}
	out := [3]int{1, 1, 1}
	for i, p := range parts {
		v, err := strconv.Atoi(strings.TrimSpace(p))
		if err != nil || v <= 0 {
			return [3]int{}, fmt.Errorf("dimension %q must be a positive integer", p)
		}
		out[i] = v
	}
	return out, nil
}

func parseCTAFlag(s string) ([3]int, error) {
	if strings.TrimSpace(s) == "" {
		return [3]int{}, nil
	}
	parts := strings.Split(s, ",")
	if len(parts) > 3 {
		return [3]int{}, fmt.Errorf("expected at most 3 coordinates, got %q", s)
	}
	var out [3]int
	for i, p := range parts {
		v, err := strconv.Atoi(strings.TrimSpace(p))
		if err != nil || v < 0 {
			return [3]int{}, fmt.Errorf("coordinate %q must be a non-negative integer", p)
		}
		out[i] = v
	}
	return out, nil
}

func runGateVet(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cudavet gate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var (
		ptxPath          string
		kernelName       string
		blockStr         string
		gridStr          string
		ctaStr           string
		argMap           kvInt64Flag
		tensorBytesMap   kvInt64Flag
		electLowest      bool
		allowUnsupported bool
		asJSON           bool
	)
	fs.StringVar(&ptxPath, "ptx", "", "candidate PTX file to check")
	fs.StringVar(&kernelName, "kernel", "", "entry kernel name to check (default: all entries)")
	fs.StringVar(&blockStr, "block", "", "block dimensions X[,Y[,Z]] (default: kernel .reqntid)")
	fs.StringVar(&gridStr, "grid", "", "grid dimensions X[,Y[,Z]] (default: 1,1,1)")
	fs.StringVar(&ctaStr, "cta", "", "CTA coordinates X[,Y[,Z]] within grid (default: 0,0,0)")
	fs.Var(&argMap, "arg", "scalar kernel argument name=value (repeatable or comma-separated)")
	fs.Var(&tensorBytesMap, "tensor-bytes", "TMA tensor-map bytes name=value (repeatable or comma-separated)")
	fs.BoolVar(&electLowest, "elect-lowest", false, "assume elect.sync elects the lowest active lane")
	fs.BoolVar(&allowUnsupported, "allow-unsupported", false, "treat CheckSync unsupported verdicts as non-fatal")
	fs.BoolVar(&asJSON, "json", false, "emit structured JSON verdict")
	fs.Usage = func() {
		fmt.Fprintf(stderr, "Usage: cudavet gate [flags] [-ptx] file.ptx\n\n")
		fmt.Fprintf(stderr, "Runs layout.CheckSync mbarrier well-synchronization gating on PTX.\n\n")
		fs.PrintDefaults()
	}

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	fail := func(err error) int {
		fmt.Fprintf(stderr, "cudavet gate: %v\n", err)
		return 2
	}

	if ptxPath == "" {
		if fs.NArg() != 1 {
			return fail(errors.New("PTX file required via -ptx or a single positional argument"))
		}
		ptxPath = fs.Arg(0)
	} else if fs.NArg() != 0 {
		return fail(errors.New("unexpected positional arguments with -ptx"))
	}

	block, err := parseDim3Flag(blockStr)
	if err != nil {
		return fail(fmt.Errorf("-block: %w", err))
	}
	grid, err := parseDim3Flag(gridStr)
	if err != nil {
		return fail(fmt.Errorf("-grid: %w", err))
	}
	cta, err := parseCTAFlag(ctaStr)
	if err != nil {
		return fail(fmt.Errorf("-cta: %w", err))
	}

	raw, err := os.ReadFile(ptxPath)
	if err != nil {
		return fail(err)
	}
	mod, err := ptx.ParseBytes(raw)
	if err != nil {
		return fail(fmt.Errorf("parse %s: %w", ptxPath, err))
	}

	var targets []*ptx.Kernel
	for _, k := range mod.Kernels {
		if !k.Entry || !k.Body {
			continue
		}
		if kernelName != "" && k.Name != kernelName {
			continue
		}
		targets = append(targets, k)
	}
	if len(targets) == 0 {
		if kernelName != "" {
			return fail(fmt.Errorf("kernel %q not found in %s", kernelName, ptxPath))
		}
		return fail(fmt.Errorf("no entry kernels found in %s", ptxPath))
	}

	sum := sha256.Sum256(raw)
	arch, _, _ := strings.Cut(mod.Target, ",")
	report := gateReport{
		Pass:       true,
		PTXPath:    ptxPath,
		PTXSHA256:  hex.EncodeToString(sum[:]),
		TargetArch: strings.TrimSpace(arch),
	}

	launch := layout.SyncLaunch{
		Block:       block,
		Grid:        grid,
		CTA:         cta,
		Args:        map[string]int64(argMap),
		TensorBytes: map[string]int64(tensorBytesMap),
		ElectLowest: electLowest,
	}

	for _, k := range targets {
		res, err := layout.CheckSync(k, launch)
		if err != nil {
			return fail(fmt.Errorf("%s: %w", k.Name, err))
		}
		gk := gateKernel{
			Name:        k.Name,
			Verdict:     res.Verdict,
			Assumptions: res.Assumptions,
			Witness:     res.Witness,
		}
		report.Kernels = append(report.Kernels, gk)
		switch res.Verdict {
		case layout.SyncAccepted, layout.SyncNoBarriers:
		case layout.SyncUnsupported:
			if !allowUnsupported {
				report.Pass = false
				report.RejectReasons = append(report.RejectReasons, formatGateReason(k.Name, res))
			}
		default:
			report.Pass = false
			report.RejectReasons = append(report.RejectReasons, formatGateReason(k.Name, res))
		}
	}

	if asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			return fail(err)
		}
	} else {
		status := "PASS"
		if !report.Pass {
			status = "FAIL"
		}
		if _, err := fmt.Fprintf(stdout, "%s %s (%s)\n", status, report.PTXPath, report.TargetArch); err != nil {
			return fail(err)
		}
		for _, k := range report.Kernels {
			if _, err := fmt.Fprintf(stdout, "  %s: %s\n", k.Name, k.Verdict); err != nil {
				return fail(err)
			}
		}
		for _, reason := range report.RejectReasons {
			if _, err := fmt.Fprintf(stdout, "  reject: %s\n", reason); err != nil {
				return fail(err)
			}
		}
	}
	if !report.Pass {
		return 1
	}
	return 0
}

func formatGateReason(kernel string, res *layout.SyncResult) string {
	if res.Witness == nil {
		return fmt.Sprintf("%s: checksync %s", kernel, res.Verdict)
	}
	return fmt.Sprintf("%s: checksync %s (%s lines=%v): %s",
		kernel, res.Verdict, res.Witness.Check, res.Witness.Lines, res.Witness.Message)
}
