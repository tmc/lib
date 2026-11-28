package hotswap

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strings"

	hostelf "github.com/tmc/lib/nvidia/x/host/elf"
)

// DefaultCubinVetChecks are the cudavet cubin checks run automatically when a
// kernel slot is staged, before booking a GPU lease or tray.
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

// CubinVetReceipt records the outcome of running cubin staging checks.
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

func cloneCubinVetReceipt(r *CubinVetReceipt) *CubinVetReceipt {
	if r == nil {
		return nil
	}
	cp := *r
	cp.Status = strings.Clone(cp.Status)
	cp.File = strings.Clone(cp.File)
	cp.SHA256 = strings.Clone(cp.SHA256)
	cp.Target = strings.Clone(cp.Target)
	if r.Checks != nil {
		cp.Checks = make([]string, len(r.Checks))
		for i, c := range r.Checks {
			cp.Checks[i] = strings.Clone(c)
		}
	}
	if r.Findings != nil {
		cp.Findings = make([]CubinVetFinding, len(r.Findings))
		for i, f := range r.Findings {
			cp.Findings[i] = CubinVetFinding{
				Posn:     strings.Clone(f.Posn),
				Check:    strings.Clone(f.Check),
				Severity: strings.Clone(f.Severity),
				Kernel:   strings.Clone(f.Kernel),
				PC:       strings.Clone(f.PC),
				Message:  strings.Clone(f.Message),
			}
		}
	}
	return &cp
}

// CubinVetError reports a failed staging cubin vet check along with its receipt.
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

// CubinVetter checks a compiled CUBIN image during kernel slot staging before
// booking a GPU lease or tray.
type CubinVetter interface {
	VetCubin(ctx context.Context, cubin []byte, checks []string) (*CubinVetReceipt, error)
}

// CubinVetFunc adapts a function to [CubinVetter].
type CubinVetFunc func(ctx context.Context, cubin []byte, checks []string) (*CubinVetReceipt, error)

// VetCubin calls f(ctx, cubin, checks).
func (f CubinVetFunc) VetCubin(ctx context.Context, cubin []byte, checks []string) (*CubinVetReceipt, error) {
	return f(ctx, cubin, checks)
}

// ExecCubinVetter runs "cudavet cubin -checks <checks> -json <file>" in a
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

// VetCubin writes cubin to a temporary file, invokes cudavet cubin with -json
// and the requested checks (defaulting to [DefaultCubinVetChecks]), and fails
// closed on blocking findings or runner errors.
func (v ExecCubinVetter) VetCubin(ctx context.Context, cubin []byte, checks []string) (*CubinVetReceipt, error) {
	if len(checks) == 0 {
		checks = DefaultCubinVetChecks
	}
	checksCopy := slices.Clone(checks)
	rec := &CubinVetReceipt{
		Status: "failed",
		Checks: checksCopy,
	}
	if len(cubin) == 0 {
		return rec, &CubinVetError{Receipt: rec, Err: errors.New("empty cubin image")}
	}
	tmp, err := os.CreateTemp("", "hotswap-stage-*.cubin")
	if err != nil {
		return rec, &CubinVetError{Receipt: rec, Err: fmt.Errorf("create temp cubin: %w", err)}
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if _, err := tmp.Write(cubin); err != nil {
		_ = tmp.Close()
		return rec, &CubinVetError{Receipt: rec, Err: fmt.Errorf("write temp cubin: %w", err)}
	}
	if err := tmp.Close(); err != nil {
		return rec, &CubinVetError{Receipt: rec, Err: fmt.Errorf("close temp cubin: %w", err)}
	}

	bin := v.Binary
	if bin == "" {
		bin = "cudavet"
	}
	args := make([]string, 0, 5+len(v.Args))
	args = append(args, "cubin", "-checks", strings.Join(checksCopy, ","), "-json")
	args = append(args, v.Args...)
	args = append(args, tmpPath)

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

// CubinVetConfig configures automatic cubin staging checks on a [Service].
type CubinVetConfig struct {
	// Vetter runs cubin checks before a kernel slot books a GPU lease or tray.
	// A nil Vetter uses the default [ExecCubinVetter].
	Vetter CubinVetter
	// Skip opts out of automatic cubin vetting for tests or callers that stage
	// synthetic non-ELF bytes.
	Skip bool
}

// ConfigureCubinVet sets the cubin staging vet configuration for s. It is a
// package-level function rather than a Service method so remote HTTP callers
// cannot disable or replace staging checks.
func ConfigureCubinVet(s *Service, cfg CubinVetConfig) {
	if s == nil {
		return
	}
	s.mu.Lock()
	s.cubinVetter = cfg.Vetter
	s.skipCubinVet = cfg.Skip
	s.mu.Unlock()
}

// vetCompilation runs the staging cubin vet hook on c before any GPU lease or
// tray is booked. Without a custom vetter, explicit PTX compilations do not
// require CUBIN vetting.
func (s *Service) vetCompilation(ctx context.Context, c *Compilation) (*CubinVetReceipt, error) {
	s.mu.Lock()
	skip := s.skipCubinVet
	vetter := s.cubinVetter
	s.mu.Unlock()
	if skip {
		return nil, nil
	}
	cubin, err := c.nativeImage()
	checks := slices.Clone(DefaultCubinVetChecks)
	if err != nil {
		rec := &CubinVetReceipt{Status: "failed", Checks: checks}
		return rec, &CubinVetError{Receipt: rec, Err: err}
	}
	if vetter == nil {
		if c.ptxOnly {
			return nil, nil
		}
		f, err := hostelf.OpenCubin(bytes.NewReader(cubin))
		if err != nil {
			rec := &CubinVetReceipt{Status: "failed", Checks: checks}
			return rec, &CubinVetError{Receipt: rec, Err: fmt.Errorf("read cubin: %w", err)}
		}
		f.Close()
		if f.Machine != elf.EM_CUDA {
			rec := &CubinVetReceipt{Status: "failed", Checks: checks}
			return rec, &CubinVetError{Receipt: rec, Err: fmt.Errorf("cubin has ELF machine %v, want %v", f.Machine, elf.EM_CUDA)}
		}
		vetter = ExecCubinVetter{}
	}
	rec, vetErr := vetter.VetCubin(ctx, cubin, checks)
	if rec != nil && len(rec.Checks) == 0 {
		rec.Checks = checks
	}
	if vetErr != nil {
		if rec == nil {
			rec = &CubinVetReceipt{Status: "failed", Checks: checks}
		} else if rec.Status == "" {
			rec.Status = "failed"
		}
		var ce *CubinVetError
		if !errors.As(vetErr, &ce) {
			vetErr = &CubinVetError{Receipt: rec, Err: vetErr}
		}
		return rec, vetErr
	}
	if rec != nil && len(rec.BlockingFindings()) > 0 {
		rec.Status = "failed"
		return rec, &CubinVetError{
			Receipt: rec,
			Err:     fmt.Errorf("%d blocking finding(s)", len(rec.BlockingFindings())),
		}
	}
	if rec == nil {
		rec = &CubinVetReceipt{Status: "passed", Checks: checks}
	} else if rec.Status == "" {
		rec.Status = "passed"
	}
	return rec, nil
}
