package traysup

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"slices"
	"strings"
)

// DefaultCubinVetChecks are the cudavet cubin checks run automatically before
// staging or patching a kernel slot onto a tray.
var DefaultCubinVetChecks = []string{"features", "headroom", "resources"}

// CubinVetFinding is one structured diagnostic emitted by "cudavet cubin -json".
type CubinVetFinding struct {
	Posn     string `json:"posn"`
	Check    string `json:"check"`
	Severity string `json:"severity"`
	Kernel   string `json:"kernel,omitempty"`
	PC       string `json:"pc,omitempty"`
	Message  string `json:"message"`
}

// CubinVetReceipt records the outcome of running cubin preflight checks.
type CubinVetReceipt struct {
	Status   string            `json:"status"` // "passed" or "failed"
	Checks   []string          `json:"checks"`
	File     string            `json:"file,omitempty"`
	SHA256   string            `json:"cubin_sha256,omitempty"`
	SM       int               `json:"sm,omitempty"`
	Target   string            `json:"target,omitempty"`
	Findings []CubinVetFinding `json:"findings,omitempty"`
}

// BlockingFindings returns the error-severity findings in r.
func (r *CubinVetReceipt) BlockingFindings() []CubinVetFinding {
	if r == nil {
		return nil
	}
	var out []CubinVetFinding
	for _, f := range r.Findings {
		if f.Severity == "error" {
			out = append(out, f)
		}
	}
	return out
}

// CubinVetError reports a failed cubin preflight check along with its receipt.
type CubinVetError struct {
	Receipt *CubinVetReceipt
	Err     error
}

func (e *CubinVetError) Error() string {
	if e == nil {
		return "cubin vet failed"
	}
	if e.Err != nil {
		return fmt.Sprintf("cubin vet failed: %v", e.Err)
	}
	if n := len(e.Receipt.BlockingFindings()); n > 0 {
		return fmt.Sprintf("cubin vet failed with %d blocking finding(s)", n)
	}
	return "cubin vet failed"
}

func (e *CubinVetError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

// CubinVetter checks a cubin file before a kernel slot is patched onto a tray.
type CubinVetter interface {
	VetCubin(ctx context.Context, path string, checks []string) (*CubinVetReceipt, error)
}

// CubinVetFunc adapts a function to [CubinVetter].
type CubinVetFunc func(ctx context.Context, path string, checks []string) (*CubinVetReceipt, error)

// VetCubin calls f(ctx, path, checks).
func (f CubinVetFunc) VetCubin(ctx context.Context, path string, checks []string) (*CubinVetReceipt, error) {
	return f(ctx, path, checks)
}

// ExecCubinVetter runs "cudavet cubin -checks <checks> -json <path>" in a
// subprocess. If Binary is empty, "cudavet" is resolved via PATH.
type ExecCubinVetter struct {
	Binary string
	Args   []string
}

type cudavetJSONReport struct {
	File     string            `json:"file"`
	SHA256   string            `json:"cubin_sha256"`
	SM       int               `json:"sm"`
	Target   string            `json:"target"`
	OK       bool              `json:"ok"`
	Findings []CubinVetFinding `json:"findings"`
}

// VetCubin invokes cudavet cubin on path with -json and the requested checks
// (defaulting to [DefaultCubinVetChecks]), failing closed on blocking findings
// or runner errors.
func (v ExecCubinVetter) VetCubin(ctx context.Context, path string, checks []string) (*CubinVetReceipt, error) {
	if len(checks) == 0 {
		checks = DefaultCubinVetChecks
	}
	checksCopy := slices.Clone(checks)
	rec := &CubinVetReceipt{
		Status: "failed",
		Checks: checksCopy,
	}
	if strings.TrimSpace(path) == "" {
		return rec, &CubinVetError{Receipt: rec, Err: errors.New("empty cubin path")}
	}
	bin := v.Binary
	if bin == "" {
		bin = "cudavet"
	}
	args := make([]string, 0, 5+len(v.Args))
	args = append(args, "cubin", "-checks", strings.Join(checksCopy, ","), "-json")
	args = append(args, v.Args...)
	args = append(args, path)

	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	runErr := cmd.Run()

	var rep cudavetJSONReport
	if stdout.Len() > 0 {
		if jerr := json.Unmarshal(stdout.Bytes(), &rep); jerr == nil {
			rec.File = rep.File
			rec.SHA256 = rep.SHA256
			rec.SM = rep.SM
			rec.Target = rep.Target
			rec.Findings = rep.Findings
			if runErr == nil && rep.OK {
				rec.Status = "passed"
				return rec, nil
			}
			if !rep.OK {
				n := len(rec.BlockingFindings())
				if n == 0 {
					return rec, &CubinVetError{Receipt: rec, Err: errors.New("cudavet reported ok=false")}
				}
				return rec, &CubinVetError{Receipt: rec, Err: fmt.Errorf("%d blocking finding(s)", n)}
			}
		}
	}
	if runErr != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg != "" {
			return rec, &CubinVetError{Receipt: rec, Err: fmt.Errorf("%w: %s", runErr, msg)}
		}
		return rec, &CubinVetError{Receipt: rec, Err: runErr}
	}
	return rec, &CubinVetError{Receipt: rec, Err: errors.New("cudavet produced invalid or empty JSON report")}
}
