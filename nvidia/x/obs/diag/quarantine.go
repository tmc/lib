package diag

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"time"
)

// QuarantineFill is the float32 NaN bit pattern written over every output
// element before a quarantined launch. An element that still holds it
// afterwards was not written. A reference may not contain it.
const QuarantineFill uint32 = 0x7fc0dead

// Quarantine verdicts. The empty verdict is not a pass.
const (
	// QuarantinePass means the launch finished within its deadline, wrote
	// every output element, left every other byte unchanged and matched the
	// reference bit for bit, and every sanitizer pass that ran was clean.
	QuarantinePass = "pass"

	// QuarantineDeadline means the launch did not finish within
	// [QuarantineSpec.Deadline]: the child gave up waiting, or the parent
	// killed it. The name matches the cause
	// [github.com/tmc/lib/nvidia/x/tile/mega.AbortDeadline], but the
	// mechanism here is the host's: an arbitrary kernel has no abort word.
	QuarantineDeadline = "deadline"

	// QuarantineFault means the launch returned a device error, or the
	// child died or exited without a valid verdict.
	QuarantineFault = "fault"

	// QuarantineOutOfBounds means a byte outside every declared output
	// changed: the kernel wrote to an input or past an output's end.
	QuarantineOutOfBounds = "out-of-bounds"

	// QuarantineUnwritten means an output element still held QuarantineFill.
	QuarantineUnwritten = "unwritten"

	// QuarantineMismatch means an output element differed from the reference.
	QuarantineMismatch = "mismatch"

	// QuarantineSanitizer means the launch passed but a compute-sanitizer
	// pass reported errors.
	QuarantineSanitizer = "sanitizer"

	// QuarantineNoLease means the child did not inherit a gpu-lock lease
	// and so did not touch the GPU.
	QuarantineNoLease = "no-lease"
)

// Environment variables that make a process a quarantine child.
const (
	quarantineRequestEnv = "DIAG_QUARANTINE_REQUEST"
	quarantineVerdictEnv = "DIAG_QUARANTINE_VERDICT"
)

// maxQuarantineList bounds each list in a verdict.
const maxQuarantineList = 16

// A QuarantineSpec is one launch to try in a child process.
type QuarantineSpec struct {
	// Launch is the kernel, geometry, arguments and initial allocation
	// contents. It must be valid ([ReproLaunch.Validate]).
	Launch *ReproLaunch

	// Outputs names the buffer arguments the kernel must write. Each must
	// have a nonzero size that is a multiple of 4: elements are compared as
	// float32 bits.
	Outputs []string

	// Reference holds the expected bytes of each output, by name.
	Reference map[string][]byte

	// Deadline bounds the launch, from submission to completion.
	Deadline time.Duration
}

// A QuarantineConfig says how to start the child.
type QuarantineConfig struct {
	// Command is the child's argument vector. Its program must call
	// [ServeQuarantine] before doing anything else. Empty means the
	// running executable with no arguments.
	Command []string

	// Env holds extra KEY=VALUE pairs appended to the parent's environment.
	// The child needs the parent's gpu-lock lease (GPU_LOCK_HELD and
	// GPU_LOCKDIR), which it inherits from that environment.
	Env []string

	// Dir receives the request, verdict and child output files, which are
	// kept. Empty means a temporary directory removed on return.
	Dir string

	// Startup bounds everything in the child except the launch: process
	// start, CUDA initialization, module load and copies. The parent kills
	// the child at Deadline+Startup. Zero means one minute.
	Startup time.Duration

	// Sanitizers lists compute-sanitizer tools to run the child under after
	// a passing launch, one run each. A tool that cannot run is recorded,
	// never counted as clean.
	Sanitizers []Tool

	// SanitizerPath is the compute-sanitizer executable; empty means search.
	SanitizerPath string

	// SanitizerDeadline replaces Deadline in sanitizer runs, which are
	// much slower. Zero means 100 times Deadline.
	SanitizerDeadline time.Duration
}

// A QuarantineVerdict is the result of one quarantined launch. The child
// writes it as JSON; the parent writes it when the child cannot.
type QuarantineVerdict struct {
	Version  int
	Verdict  string
	Reason   string `json:",omitempty"`
	LaunchID string
	Nonce    string

	// PID is the process that ran the launch; 0 when none reported.
	PID int

	// Killed reports that the parent killed the child at its deadline.
	Killed bool `json:",omitempty"`

	// OutOfBounds lists changed byte spans outside the outputs, and
	// OutOfBoundsBytes counts all changed bytes.
	OutOfBounds      []QuarantineSpan `json:",omitempty"`
	OutOfBoundsBytes int              `json:",omitempty"`

	// Unwritten lists element ranges that still held QuarantineFill, and
	// UnwrittenElements counts them.
	Unwritten         []QuarantineRange `json:",omitempty"`
	UnwrittenElements int               `json:",omitempty"`

	// Mismatches lists the first written elements that differ from the
	// reference, and MismatchElements counts them.
	Mismatches       []QuarantineElement `json:",omitempty"`
	MismatchElements int                 `json:",omitempty"`

	Sanitizers []QuarantineSanitizerRun `json:",omitempty"`

	// Stderr is the tail of the child's standard error, for diagnosis.
	Stderr string `json:",omitempty"`

	Duration time.Duration
}

// OK reports whether v is a pass.
func (v *QuarantineVerdict) OK() bool { return v != nil && v.Verdict == QuarantinePass }

// A QuarantineSpan is a changed byte span in one allocation.
type QuarantineSpan struct {
	Allocation     int
	Offset, Length int
}

// A QuarantineRange is a half-open range of float32 elements in one output.
type QuarantineRange struct {
	Output     string
	Start, End int
}

// A QuarantineElement is one output element that differs from the reference.
type QuarantineElement struct {
	Output    string
	Index     int
	Got, Want uint32
}

// A QuarantineSanitizerRun records one compute-sanitizer pass.
type QuarantineSanitizerRun struct {
	Tool Tool
	// Ran reports that the tool produced a verdict. When false, Reason
	// says why, and the pass proves nothing.
	Ran     bool
	Outcome string
	Defect  bool
	Reason  string `json:",omitempty"`
}

type quarantineRequest struct {
	Version int
	Nonce   string
	Spec    QuarantineSpec
}

// Quarantine runs spec's launch once in a child process with its own CUDA
// context and returns the verdict. The child prefills every output with
// QuarantineFill, launches, and compares every allocation byte afterwards.
// The parent kills the child's process group if it outlives
// Deadline+Startup, so a hung or faulting kernel never touches the caller's
// process or context.
//
// The returned error is non-nil only when spec or cfg is invalid, the
// request cannot be written, or ctx is canceled; everything the candidate
// does is reported in the verdict.
func Quarantine(ctx context.Context, spec QuarantineSpec, cfg QuarantineConfig) (*QuarantineVerdict, error) {
	if ctx == nil {
		return nil, errors.New("quarantine: nil context")
	}
	if err := spec.validate(); err != nil {
		return nil, fmt.Errorf("quarantine: %w", err)
	}
	argv := cfg.Command
	if len(argv) == 0 {
		exe, err := os.Executable()
		if err != nil {
			return nil, fmt.Errorf("quarantine: %w", err)
		}
		argv = []string{exe}
	}
	startup := cfg.Startup
	if startup == 0 {
		startup = time.Minute
	}
	if startup < 0 || cfg.SanitizerDeadline < 0 {
		return nil, errors.New("quarantine: negative startup or sanitizer deadline")
	}
	dir := cfg.Dir
	if dir == "" {
		d, err := os.MkdirTemp("", "quarantine-")
		if err != nil {
			return nil, fmt.Errorf("quarantine: %w", err)
		}
		defer os.RemoveAll(d)
		dir = d
	}
	start := time.Now()
	v, err := runQuarantineChild(ctx, spec, argv, cfg.Env, dir, "launch", startup)
	if err != nil {
		return nil, err
	}
	if v.OK() && len(cfg.Sanitizers) > 0 {
		sdl := cfg.SanitizerDeadline
		if sdl == 0 {
			sdl = 100 * spec.Deadline
		}
		for _, tool := range cfg.Sanitizers {
			s, err := sanitizeQuarantineChild(ctx, spec, argv, cfg.Env, dir, tool, cfg.SanitizerPath, sdl, startup)
			if err != nil {
				return nil, err
			}
			v.Sanitizers = append(v.Sanitizers, s)
			if s.Defect && v.Verdict == QuarantinePass {
				v.Verdict = QuarantineSanitizer
				v.Reason = fmt.Sprintf("%s reported errors", tool)
			}
		}
	}
	v.Duration = time.Since(start)
	return v, nil
}

func (s *QuarantineSpec) validate() error {
	l := s.Launch
	if err := l.Validate(); err != nil {
		return err
	}
	if s.Deadline <= 0 {
		return errors.New("deadline must be positive")
	}
	if len(s.Outputs) == 0 {
		return errors.New("no outputs")
	}
	if len(s.Reference) != len(s.Outputs) {
		return errors.New("reference must name exactly the outputs")
	}
	type span struct{ alloc, lo, hi int }
	var spans []span
	for _, name := range s.Outputs {
		i := slices.IndexFunc(l.Arguments, func(a Argument) bool { return a.Name == name })
		if i < 0 || !l.Arguments[i].Buffer {
			return fmt.Errorf("output %s is not a buffer argument", name)
		}
		a := l.Arguments[i]
		if a.Size == 0 || a.Size%4 != 0 {
			return fmt.Errorf("output %s has %d bytes, want a nonzero multiple of 4", name, a.Size)
		}
		ref, ok := s.Reference[name]
		if !ok || uint64(len(ref)) != a.Size {
			return fmt.Errorf("reference for %s has %d bytes, want %d", name, len(ref), a.Size)
		}
		for j := 0; j < len(ref); j += 4 {
			if binary.LittleEndian.Uint32(ref[j:]) == QuarantineFill {
				return fmt.Errorf("reference for %s holds the fill pattern at element %d", name, j/4)
			}
		}
		k := l.allocation(a.Address, a.Size)
		lo := int(a.Address - l.Allocations[k].Address)
		sp := span{k, lo, lo + int(a.Size)}
		for _, o := range spans {
			if o.alloc == sp.alloc && sp.lo < o.hi && o.lo < sp.hi {
				return fmt.Errorf("output %s overlaps another output", name)
			}
		}
		spans = append(spans, sp)
	}
	return nil
}

// outputSpans returns each output's allocation index and byte offset, in
// s.Outputs order. s must be valid.
func (s *QuarantineSpec) outputSpans() (alloc, offset []int) {
	l := s.Launch
	for _, name := range s.Outputs {
		i := slices.IndexFunc(l.Arguments, func(a Argument) bool { return a.Name == name })
		a := l.Arguments[i]
		k := l.allocation(a.Address, a.Size)
		alloc = append(alloc, k)
		offset = append(offset, int(a.Address-l.Allocations[k].Address))
	}
	return alloc, offset
}

// prefill returns the initial allocation contents: the captured bytes, with
// every output element set to QuarantineFill. s must be valid.
func (s *QuarantineSpec) prefill() [][]byte {
	data := make([][]byte, len(s.Launch.Allocations))
	for i, b := range s.Launch.Allocations {
		data[i] = bytes.Clone(b.Data)
	}
	alloc, offset := s.outputSpans()
	for i, name := range s.Outputs {
		out := data[alloc[i]][offset[i] : offset[i]+len(s.Reference[name])]
		for j := 0; j < len(out); j += 4 {
			binary.LittleEndian.PutUint32(out[j:], QuarantineFill)
		}
	}
	return data
}

// classify compares the allocations after a completed launch with before,
// the prefilled contents, and sets v's verdict and evidence. Precedence is
// out-of-bounds, then unwritten, then mismatch.
func (s *QuarantineSpec) classify(before, after [][]byte, v *QuarantineVerdict) {
	alloc, offset := s.outputSpans()
	isOutput := make([][]bool, len(before))
	for i := range before {
		isOutput[i] = make([]bool, len(before[i]))
	}
	for i, name := range s.Outputs {
		for j := range s.Reference[name] {
			isOutput[alloc[i]][offset[i]+j] = true
		}
	}
	for k := range before {
		run := -1
		flush := func(end int) {
			if run >= 0 {
				if len(v.OutOfBounds) < maxQuarantineList {
					v.OutOfBounds = append(v.OutOfBounds, QuarantineSpan{k, run, end - run})
				}
				run = -1
			}
		}
		for j := range before[k] {
			if !isOutput[k][j] && after[k][j] != before[k][j] {
				v.OutOfBoundsBytes++
				if run < 0 {
					run = j
				}
				continue
			}
			flush(j)
		}
		flush(len(before[k]))
	}
	for i, name := range s.Outputs {
		ref := s.Reference[name]
		got := after[alloc[i]][offset[i] : offset[i]+len(ref)]
		run := -1
		flush := func(end int) {
			if run >= 0 {
				if len(v.Unwritten) < maxQuarantineList {
					v.Unwritten = append(v.Unwritten, QuarantineRange{name, run, end})
				}
				run = -1
			}
		}
		for e := 0; e < len(ref)/4; e++ {
			g := binary.LittleEndian.Uint32(got[4*e:])
			w := binary.LittleEndian.Uint32(ref[4*e:])
			switch {
			case g == QuarantineFill:
				v.UnwrittenElements++
				if run < 0 {
					run = e
				}
				continue
			case g != w:
				v.MismatchElements++
				if len(v.Mismatches) < maxQuarantineList {
					v.Mismatches = append(v.Mismatches, QuarantineElement{name, e, g, w})
				}
			}
			flush(e)
		}
		flush(len(ref) / 4)
	}
	switch {
	case v.OutOfBoundsBytes > 0:
		v.Verdict = QuarantineOutOfBounds
		v.Reason = fmt.Sprintf("%d bytes outside the outputs changed", v.OutOfBoundsBytes)
	case v.UnwrittenElements > 0:
		v.Verdict = QuarantineUnwritten
		v.Reason = fmt.Sprintf("%d output elements were not written", v.UnwrittenElements)
	case v.MismatchElements > 0:
		v.Verdict = QuarantineMismatch
		v.Reason = fmt.Sprintf("%d output elements differ from the reference", v.MismatchElements)
	default:
		v.Verdict = QuarantinePass
		v.Reason = ""
	}
}

func newNonce() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}

// writeRequest writes a request for spec with deadline d under dir and
// returns its path and nonce.
func writeRequest(spec QuarantineSpec, d time.Duration, dir, name string) (path, nonce string, err error) {
	nonce, err = newNonce()
	if err != nil {
		return "", "", err
	}
	spec.Deadline = d
	b, err := json.Marshal(quarantineRequest{Version: 1, Nonce: nonce, Spec: spec})
	if err != nil {
		return "", "", err
	}
	path = filepath.Join(dir, name+".request.json")
	if err := os.WriteFile(path, b, 0o600); err != nil {
		return "", "", err
	}
	return path, nonce, nil
}

func childEnv(env []string, request, verdict string) []string {
	return append(append(os.Environ(), env...), quarantineRequestEnv+"="+request, quarantineVerdictEnv+"="+verdict)
}

// runQuarantineChild runs one child and returns its verdict, or one the
// parent synthesizes when the child was killed or left no valid verdict.
func runQuarantineChild(ctx context.Context, spec QuarantineSpec, argv, env []string, dir, name string, startup time.Duration) (*QuarantineVerdict, error) {
	request, nonce, err := writeRequest(spec, spec.Deadline, dir, name)
	if err != nil {
		return nil, fmt.Errorf("quarantine: write request: %w", err)
	}
	verdictPath := filepath.Join(dir, name+".verdict.json")
	os.Remove(verdictPath)
	stderr := &capBuffer{limit: 64 << 10}
	stdout := &capBuffer{limit: 64 << 10}
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Env = childEnv(env, request, verdictPath)
	cmd.Stdout, cmd.Stderr = stdout, stderr
	cmd.WaitDelay = 5 * time.Second
	runCtx, cancel := context.WithTimeout(ctx, spec.Deadline+startup)
	defer cancel()
	runErr := runContext(runCtx, cmd)
	errText, _ := stderr.result()
	outText, _ := stdout.result()
	os.WriteFile(filepath.Join(dir, name+".stderr"), []byte(errText), 0o600)
	os.WriteFile(filepath.Join(dir, name+".stdout"), []byte(outText), 0o600)
	if ctx.Err() != nil {
		return nil, fmt.Errorf("quarantine: %w", ctx.Err())
	}
	v := &QuarantineVerdict{Version: 1, LaunchID: spec.Launch.ID, Nonce: nonce, Stderr: tail(errText, 4<<10)}
	if errors.Is(runCtx.Err(), context.DeadlineExceeded) {
		v.Verdict = QuarantineDeadline
		v.Killed = true
		v.Reason = fmt.Sprintf("child outlived deadline %v plus startup %v and was killed", spec.Deadline, startup)
		return v, nil
	}
	got, err := readVerdict(verdictPath, spec.Launch.ID, nonce)
	if err != nil {
		v.Verdict = QuarantineFault
		v.Reason = fmt.Sprintf("child exited (%v) without a valid verdict: %v", exitText(runErr), err)
		return v, nil
	}
	if runErr != nil {
		v.Verdict = QuarantineFault
		v.PID = got.PID
		v.Reason = fmt.Sprintf("child wrote verdict %q, then exited: %v", got.Verdict, runErr)
		return v, nil
	}
	got.Stderr = v.Stderr
	return got, nil
}

// sanitizeQuarantineChild runs one child under compute-sanitizer tool.
func sanitizeQuarantineChild(ctx context.Context, spec QuarantineSpec, argv, env []string, dir string, tool Tool, path string, deadline, startup time.Duration) (QuarantineSanitizerRun, error) {
	s := QuarantineSanitizerRun{Tool: tool}
	name := "sanitizer-" + string(tool)
	request, nonce, err := writeRequest(spec, deadline, dir, name)
	if err != nil {
		return s, fmt.Errorf("quarantine: write request: %w", err)
	}
	verdictPath := filepath.Join(dir, name+".verdict.json")
	os.Remove(verdictPath)
	res, err := RunSanitizer(ctx, Config{
		Tool:        tool,
		MissingTool: MissingToolFail,
		Path:        path,
		Env:         childEnv(env, request, verdictPath),
		Timeout:     deadline + startup,
		LogDir:      dir,
	}, argv[0], argv[1:]...)
	if err != nil {
		return s, fmt.Errorf("quarantine: %w", err)
	}
	if ctx.Err() != nil {
		return s, fmt.Errorf("quarantine: %w", ctx.Err())
	}
	s.Outcome = res.Outcome.String()
	if res.Outcome == OutcomeToolFailure {
		s.Reason = fmt.Sprint(res.Err)
		return s, nil
	}
	s.Ran = true
	s.Defect = res.FoundDefect()
	if _, err := readVerdict(verdictPath, spec.Launch.ID, nonce); err != nil && !s.Defect {
		// A clean report from a child that never launched proves nothing.
		s.Ran = false
		s.Reason = fmt.Sprintf("child left no valid verdict: %v", err)
	}
	return s, nil
}

// readVerdict reads and checks a child's verdict file.
func readVerdict(path, launchID, nonce string) (*QuarantineVerdict, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var v QuarantineVerdict
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&v); err != nil {
		return nil, fmt.Errorf("decode verdict: %w", err)
	}
	if dec.Decode(new(any)) != io.EOF {
		return nil, errors.New("decode verdict: trailing data")
	}
	if v.Version != 1 || v.LaunchID != launchID || v.Nonce != nonce {
		return nil, errors.New("verdict is for another request")
	}
	switch v.Verdict {
	case QuarantinePass, QuarantineDeadline, QuarantineFault, QuarantineOutOfBounds,
		QuarantineUnwritten, QuarantineMismatch, QuarantineNoLease:
	default:
		return nil, fmt.Errorf("unknown verdict %q", v.Verdict)
	}
	if v.Killed || len(v.Sanitizers) > 0 {
		return nil, errors.New("verdict claims parent-only fields")
	}
	return &v, nil
}

func exitText(err error) string {
	if err == nil {
		return "status 0"
	}
	return err.Error()
}

func tail(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[len(s)-n:]
}
