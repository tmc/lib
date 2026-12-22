package sancheck

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/host/cubincheck"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

// FormatVersion identifies the sanitizer gate receipt schema.
const FormatVersion = "sancheckreceipt/v0"

// Tool names one NVIDIA Compute Sanitizer sub-tool or the in-process sanpatch oracle.
type Tool string

const (
	ToolMemcheck  Tool = "memcheck"
	ToolRacecheck Tool = "racecheck"
	ToolSynccheck Tool = "synccheck"
	ToolInitcheck Tool = "initcheck"
	ToolSanpatch  Tool = "sanpatch"
)

// ExternalTools returns the four external compute-sanitizer tools in gate order.
func ExternalTools() []Tool {
	return []Tool{ToolMemcheck, ToolRacecheck, ToolSynccheck, ToolInitcheck}
}

// AllTools returns sanpatch followed by the four external compute-sanitizer tools.
func AllTools() []Tool {
	return []Tool{ToolSanpatch, ToolMemcheck, ToolRacecheck, ToolSynccheck, ToolInitcheck}
}

// ParseTools parses a comma-separated list of sanitizer tools (or "all").
func ParseTools(raw string) ([]Tool, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" || strings.EqualFold(raw, "all") {
		return AllTools(), nil
	}
	var out []Tool
	seen := make(map[Tool]bool)
	for _, part := range strings.Split(raw, ",") {
		name := strings.ToLower(strings.TrimSpace(part))
		if name == "" {
			continue
		}
		var tool Tool
		switch name {
		case "all":
			for _, t := range AllTools() {
				if !seen[t] {
					seen[t] = true
					out = append(out, t)
				}
			}
			continue
		case "sanpatch":
			tool = ToolSanpatch
		case "memcheck":
			tool = ToolMemcheck
		case "racecheck":
			tool = ToolRacecheck
		case "synccheck":
			tool = ToolSynccheck
		case "initcheck":
			tool = ToolInitcheck
		default:
			return nil, fmt.Errorf("sancheck: unknown tool %q", part)
		}
		if !seen[tool] {
			seen[tool] = true
			out = append(out, tool)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("sancheck: empty tool list")
	}
	return out, nil
}

// WantKernel reports whether kernel (belonging to family) is selected by
// SANCHECK_KERNELS and SANCHECK_FILTER environment variables.
func WantKernel(kernel, family string) bool {
	return wantKernelWith(os.Getenv, kernel, family)
}

func wantKernelWith(getenv func(string) string, kernel, family string) bool {
	if raw := strings.TrimSpace(getenv("SANCHECK_KERNELS")); raw != "" {
		for _, p := range strings.Split(raw, ",") {
			if strings.TrimSpace(p) == kernel {
				return true
			}
		}
		return false
	}
	if raw := strings.TrimSpace(getenv("SANCHECK_FILTER")); raw != "" {
		for _, p := range strings.Split(raw, ",") {
			p = strings.TrimSpace(p)
			if p == family || p == kernel {
				return true
			}
		}
		return false
	}
	return true
}

// WantFamily reports whether any kernel in kernels (or family itself) is
// selected by SANCHECK_KERNELS / SANCHECK_FILTER.
func WantFamily(family string, kernels ...string) bool {
	if len(kernels) == 0 {
		return WantKernel(family, family)
	}
	for _, k := range kernels {
		if WantKernel(k, family) {
			return true
		}
	}
	return false
}

// Finding is one parsed diagnostic emitted by compute-sanitizer or sanpatch.
type Finding struct {
	Severity string `json:"severity"` // "error" or "warning"
	Headline string `json:"headline"`
	PC       string `json:"pc,omitempty"`
	Detail   string `json:"detail,omitempty"`
}

// Entry records one kernel x tool x shape execution result.
type Entry struct {
	Kernel        string          `json:"kernel"`
	Tool          Tool            `json:"tool"`
	ToolVersion   string          `json:"tool_version"`
	DriverVersion string          `json:"driver_version,omitempty"`
	TargetSM      string          `json:"target_sm,omitempty"`
	ShapeSource   string          `json:"shape_source"` // "tested", "edge", or "fuzz"
	Shape         map[string]int  `json:"shape"`
	Verdict       receipt.Verdict `json:"verdict"`
	ErrorCount    int             `json:"error_count"`
	Findings      []Finding       `json:"findings,omitempty"`
	DurationMS    int64           `json:"duration_ms,omitempty"`
}

// SoundnessBug records a contradiction where static SASS proofs claimed a
// kernel was safe (e.g. SharedInBounds or barrier-clean) while dynamic
// instrumentation flagged a violation in the same bug class.
type SoundnessBug struct {
	Code          string         `json:"code"` // always "PROVER_SOUNDNESS_BUG"
	Kernel        string         `json:"kernel"`
	Check         string         `json:"check"` // "smembounds" or "barrier"
	StaticVerdict string         `json:"static_verdict"`
	DynamicTool   Tool           `json:"dynamic_tool"`
	Shape         map[string]int `json:"shape"`
	Message       string         `json:"message"`
}

// Receipt is the top-level JSON receipt emitted by the sanitizer gate.
type Receipt struct {
	Format          string          `json:"format"`
	CreatedAt       string          `json:"created_at"`
	Verdict         receipt.Verdict `json:"verdict"`
	DriverVersion   string          `json:"driver_version,omitempty"`
	TargetSM        string          `json:"target_sm,omitempty"`
	KernelsChecked  int             `json:"kernels_checked"`
	KernelsExcluded int             `json:"kernels_excluded"`
	KernelsTotal    int             `json:"kernels_total"`
	SoundnessBugs   []SoundnessBug  `json:"soundness_bugs,omitempty"`
	Entries         []Entry         `json:"entries"`
}

// WriteJSON encodes r as indented JSON to path, creating parent directories.
func (r *Receipt) WriteJSON(path string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return fmt.Errorf("sancheck: mkdir receipt dir: %w", err)
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		return fmt.Errorf("sancheck: encode receipt: %w", err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		return fmt.Errorf("sancheck: write receipt %s: %w", path, err)
	}
	return nil
}

// FindBinary resolves a modern compute-sanitizer binary, preferring explicit
// SANCHECK_COMPUTE_SANITIZER, CUDA_HOME/CUDA_PATH, and /usr/local/cuda-13.5..12
// over stale /usr/bin installations.
func FindBinary() (string, error) {
	return findBinaryWith(os.Getenv, os.Stat, exec.LookPath)
}

func findBinaryWith(
	getenv func(string) string,
	stat func(string) (os.FileInfo, error),
	lookPath func(string) (string, error),
) (string, error) {
	if explicit := strings.TrimSpace(getenv("SANCHECK_COMPUTE_SANITIZER")); explicit != "" {
		if _, err := stat(explicit); err == nil {
			return explicit, nil
		}
		return "", fmt.Errorf("sancheck: SANCHECK_COMPUTE_SANITIZER=%q not found", explicit)
	}

	var candidates []string
	for _, env := range []string{"CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"} {
		if root := strings.TrimSpace(getenv(env)); root != "" {
			candidates = append(candidates, filepath.Join(root, "bin", "compute-sanitizer"))
		}
	}
	candidates = append(candidates,
		"/usr/local/cuda-13.5/bin/compute-sanitizer",
		"/usr/local/cuda-13.4/bin/compute-sanitizer",
		"/usr/local/cuda-13/bin/compute-sanitizer",
		"/usr/local/cuda/bin/compute-sanitizer",
		"/usr/local/cuda-12.8/bin/compute-sanitizer",
		"/usr/local/cuda-12/bin/compute-sanitizer",
	)
	for _, c := range candidates {
		if _, err := stat(c); err == nil {
			return c, nil
		}
	}
	if p, err := lookPath("compute-sanitizer"); err == nil {
		// Reject stale /usr/bin/compute-sanitizer unless explicitly requested via env.
		if filepath.Clean(p) == "/usr/bin/compute-sanitizer" {
			return "", fmt.Errorf("sancheck: refusing stale %s (prepend /usr/local/cuda/bin or set SANCHECK_COMPUTE_SANITIZER)", p)
		}
		return p, nil
	}
	return "", errors.New("sancheck: compute-sanitizer not found in CUDA toolkit paths or PATH")
}

// ToolArgs returns the canonical compute-sanitizer flags for tool.
func ToolArgs(tool Tool) ([]string, error) {
	switch tool {
	case ToolMemcheck:
		return []string{"--tool", "memcheck", "--leak-check=full", "--error-exitcode=1"}, nil
	case ToolRacecheck:
		return []string{"--tool", "racecheck", "--racecheck-report=all", "--error-exitcode=1"}, nil
	case ToolSynccheck:
		return []string{"--tool", "synccheck", "--error-exitcode=1"}, nil
	case ToolInitcheck:
		return []string{"--tool", "initcheck", "--error-exitcode=1"}, nil
	default:
		return nil, fmt.Errorf("sancheck: unsupported external tool %q", tool)
	}
}

// ToolVersion queries compute-sanitizer --version.
func ToolVersion(ctx context.Context, bin string) string {
	out, err := exec.CommandContext(ctx, bin, "--version").CombinedOutput()
	if err != nil {
		return "unknown"
	}
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "Version ") {
			return strings.TrimSpace(strings.TrimPrefix(line, "Version "))
		}
	}
	return strings.TrimSpace(strings.Split(string(out), "\n")[0])
}

// DriverVersion queries nvidia-smi for the active driver version, or returns "".
func DriverVersion(ctx context.Context) string {
	out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader").Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(strings.Split(string(out), "\n")[0])
}

// RunResult holds the parsed output of one external compute-sanitizer invocation.
type RunResult struct {
	Tool       Tool
	ExitCode   int
	ErrorCount int
	Findings   []Finding
	RawOutput  string
	Duration   time.Duration
}

// Run executes bin with tool wrapping targetCmd and targetArgs.
func Run(ctx context.Context, bin string, tool Tool, targetCmd string, targetArgs ...string) (RunResult, error) {
	return RunWithEnv(ctx, bin, tool, nil, targetCmd, targetArgs...)
}

// RunWithEnv executes bin with tool wrapping targetCmd and targetArgs,
// appending extraEnv (KEY=VALUE) to the child process environment.
func RunWithEnv(ctx context.Context, bin string, tool Tool, extraEnv []string, targetCmd string, targetArgs ...string) (RunResult, error) {
	return RunInDir(ctx, bin, tool, "", extraEnv, targetCmd, targetArgs...)
}

// RunInDir executes bin with tool wrapping targetCmd and targetArgs in workDir
// (when non-empty), appending extraEnv (KEY=VALUE) to the child environment.
func RunInDir(ctx context.Context, bin string, tool Tool, workDir string, extraEnv []string, targetCmd string, targetArgs ...string) (RunResult, error) {
	flags, err := ToolArgs(tool)
	if err != nil {
		return RunResult{}, err
	}
	args := make([]string, 0, len(flags)+1+len(targetArgs))
	args = append(args, flags...)
	args = append(args, targetCmd)
	args = append(args, targetArgs...)

	start := time.Now()
	cmd := exec.CommandContext(ctx, bin, args...)
	if workDir != "" {
		cmd.Dir = workDir
	}
	if len(extraEnv) > 0 {
		cmd.Env = append(os.Environ(), extraEnv...)
	}
	out, runErr := cmd.CombinedOutput()
	dur := time.Since(start)

	res := RunResult{
		Tool:      tool,
		RawOutput: string(out),
		Duration:  dur,
	}
	if runErr != nil {
		var exitErr *exec.ExitError
		if errors.As(runErr, &exitErr) {
			res.ExitCode = exitErr.ExitCode()
		} else {
			return res, fmt.Errorf("sancheck: exec %s (%s): %w", bin, tool, runErr)
		}
	}
	res.ErrorCount, res.Findings = ParseOutput(res.RawOutput)
	if res.ExitCode != 0 && res.ErrorCount == 0 && len(res.Findings) == 0 {
		res.ErrorCount = 1
		res.Findings = []Finding{{
			Severity: "error",
			Headline: fmt.Sprintf("compute-sanitizer %s exited with status %d", tool, res.ExitCode),
		}}
	}
	return res, nil
}

var (
	reErrorSummary = regexp.MustCompile(`ERROR SUMMARY:\s+(\d+)\s+error`)
	reSanHeadline  = regexp.MustCompile(`^=========\s+(.+)$`)
)

// ParseOutput extracts the error count and structured headlines from
// compute-sanitizer stdout/stderr.
func ParseOutput(out string) (int, []Finding) {
	var findings []Finding
	errCount := 0
	for _, raw := range strings.Split(out, "\n") {
		line := strings.TrimSpace(raw)
		m := reSanHeadline.FindStringSubmatch(line)
		if len(m) != 2 {
			continue
		}
		body := strings.TrimSpace(m[1])
		if body == "" ||
			strings.HasPrefix(body, "COMPUTE-SANITIZER") ||
			strings.HasPrefix(body, "Saved host backtrace") ||
			strings.HasPrefix(body, "Host Frame:") ||
			strings.HasPrefix(body, "at 0x") ||
			strings.HasPrefix(body, "by thread ") ||
			strings.HasPrefix(body, "Address ") ||
			strings.HasPrefix(body, "Device Frame:") ||
			strings.HasPrefix(body, "LEAK SUMMARY: 0 bytes leaked") ||
			strings.HasPrefix(body, "RACECHECK SUMMARY: 0 hazards") ||
			strings.HasPrefix(body, "INITCHECK SUMMARY: 0 ") {
			continue
		}
		if sm := reErrorSummary.FindStringSubmatch(body); len(sm) == 2 {
			if n, err := strconv.Atoi(sm[1]); err == nil {
				errCount = n
			}
			continue
		}
		sev := "error"
		if strings.HasPrefix(body, "Warning:") || strings.Contains(body, "Hazard (Warning)") {
			sev = "warning"
		}
		findings = append(findings, Finding{
			Severity: sev,
			Headline: body,
		})
	}
	if errCount == 0 {
		for _, f := range findings {
			if f.Severity == "error" {
				errCount++
			}
		}
	}
	return errCount, findings
}

// StaticProofSummary summarizes what sass.CheckSharedBounds and
// sass.CheckBarriers statically proved for one kernel.
type StaticProofSummary struct {
	Kernel        string
	SharedProved  bool // true iff every shared access was SharedInBounds
	BarrierProved bool // true iff CheckBarriers returned zero issues
}

// AnalyzeStaticCubin runs sass.CheckSharedBounds and sass.CheckBarriers on
// kernelName inside cubin using fail-closed cubincheck bounds.
func AnalyzeStaticCubin(cubin []byte, kernelName string, dynSmem int64, block [3]int) (StaticProofSummary, error) {
	sum := StaticProofSummary{Kernel: kernelName}
	target, err := cudasass.ReadTarget(bytes.NewReader(cubin))
	if err != nil {
		return sum, fmt.Errorf("sancheck: static read target: %w", err)
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return sum, fmt.Errorf("sancheck: static open cubin: %w", err)
	}
	defer ef.Close()

	kernels, err := elfinspect.Kernels(ef)
	if err != nil {
		return sum, fmt.Errorf("sancheck: static decode nvinfo: %w", err)
	}
	var k elfinspect.Kernel
	found := false
	for _, cand := range kernels {
		if cand.Name == kernelName {
			k = cand
			found = true
			break
		}
	}
	if !found {
		return sum, fmt.Errorf("sancheck: static kernel %q not found in cubin", kernelName)
	}

	fn, _, err := cubincheck.Decode(cubin, kernelName)
	if err != nil {
		return sum, fmt.Errorf("sancheck: static decode %q: %w", kernelName, err)
	}

	dev, err := cudasass.LookupDevice(target.String())
	if err != nil {
		dev, _ = cudasass.LookupDevice(fmt.Sprintf("sm_%d", target.SM))
	}

	if lim, ok := cubincheck.SharedLimit(k, target.SM, dynSmem, dev, block); ok {
		accesses, sErr := cudasass.CheckSharedBounds(fn, lim)
		if sErr == nil {
			allInBounds := true
			for _, a := range accesses {
				if a.Verdict != cudasass.SharedInBounds {
					allInBounds = false
					break
				}
			}
			sum.SharedProved = allInBounds
		}
	}

	maxThreads := k.MaxNTID[0] * k.MaxNTID[1] * k.MaxNTID[2]
	if issues, bErr := cudasass.CheckBarriers(fn, k.ReqNTID, maxThreads); bErr == nil && len(issues) == 0 {
		sum.BarrierProved = true
	}

	return sum, nil
}

// CrossCheckStatic compares static SASS proofs against dynamic sanitizer
// entries and returns a PROVER_SOUNDNESS_BUG for every contradiction where
// static proof claimed safety but dynamic tooling caught a fault.
func CrossCheckStatic(proof StaticProofSummary, entries []Entry) []SoundnessBug {
	var bugs []SoundnessBug
	for _, e := range entries {
		if e.Kernel != proof.Kernel || e.Verdict != receipt.Fail {
			continue
		}
		for _, f := range e.Findings {
			hl := strings.ToLower(f.Headline)
			if proof.SharedProved &&
				(e.Tool == ToolMemcheck || e.Tool == ToolSanpatch) &&
				(strings.Contains(hl, "shared") && (strings.Contains(hl, "out of bounds") || strings.Contains(hl, "invalid __shared__") || strings.Contains(hl, "shared_oob"))) {
				bugs = append(bugs, SoundnessBug{
					Code:          "PROVER_SOUNDNESS_BUG",
					Kernel:        proof.Kernel,
					Check:         "smembounds",
					StaticVerdict: "SharedInBounds",
					DynamicTool:   e.Tool,
					Shape:         e.Shape,
					Message:       fmt.Sprintf("static SASS proved SharedInBounds, but %s flagged: %s", e.Tool, f.Headline),
				})
			}
			if proof.BarrierProved &&
				(e.Tool == ToolSynccheck || e.Tool == ToolSanpatch) &&
				(strings.Contains(hl, "barrier") || strings.Contains(hl, "divergent") || strings.Contains(hl, "syncthreads")) {
				bugs = append(bugs, SoundnessBug{
					Code:          "PROVER_SOUNDNESS_BUG",
					Kernel:        proof.Kernel,
					Check:         "barrier",
					StaticVerdict: "no-barrier-issues",
					DynamicTool:   e.Tool,
					Shape:         e.Shape,
					Message:       fmt.Sprintf("static SASS proved barriers clean, but %s flagged: %s", e.Tool, f.Headline),
				})
			}
		}
	}
	return bugs
}
