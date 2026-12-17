package diag

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"time"
)

// Quarantine verdicts. The empty verdict is not a pass.
const (
	// QuarantinePass means the launch finished within its deadline, wrote
	// every output element, left every other byte and both guard bands of
	// every allocation unchanged, and matched the reference bit for bit.
	QuarantinePass = "pass"

	// QuarantineDeadline means the launch did not finish within
	// [QuarantineSpec.Deadline]: the child gave up waiting, or the parent
	// killed it. The name matches the cause
	// [github.com/tmc/lib/nvidia/x/tile/mega.AbortDeadline], but the
	// mechanism here is the host's: an arbitrary kernel has no abort word.
	QuarantineDeadline = "deadline"

	// QuarantineFault means the launch returned a device error, or the
	// child died or exited without a valid report and output bytes.
	QuarantineFault = "fault"

	// QuarantineOutOfBounds means a byte outside every declared output
	// changed: the kernel wrote to an input, to slack in an allocation, or
	// to the guard band before or after one.
	QuarantineOutOfBounds = "out-of-bounds"

	// QuarantineUnwritten means an output element still held the fill.
	QuarantineUnwritten = "unwritten"

	// QuarantineMismatch means an output element differed from the reference.
	QuarantineMismatch = "mismatch"

	// QuarantineSanitizer means a compute-sanitizer run reported errors.
	QuarantineSanitizer = "sanitizer"

	// QuarantineNoLease means the child did not inherit a gpu-lock lease
	// and so did not touch the GPU.
	QuarantineNoLease = "no-lease"
)

// QuarantineGuard is the size of the guard band the child allocates before
// and after every allocation.
const QuarantineGuard = 4096

// Child report statuses.
const (
	childCompleted = "completed"
	childDeadline  = "deadline"
	childFault     = "fault"
	childNoLease   = "no-lease"
)

// Environment variables that make a process a quarantine child.
const (
	quarantineRequestEnv = "DIAG_QUARANTINE_REQUEST"
	quarantineReportEnv  = "DIAG_QUARANTINE_REPORT"
	quarantineOutputEnv  = "DIAG_QUARANTINE_OUTPUT"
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
	// float32 bits. Every output is overwritten with the fill before the
	// launch, so a kernel that reads its output (y += x), or reads another
	// argument aliasing an output, sees NaN and fails with a mismatch.
	Outputs []string

	// Reference holds the expected bytes of each output, by name. It stays
	// in the parent: the child never sees it.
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

	// Dir receives the request, report, output and log files, which are
	// kept. Empty means a temporary directory removed on return.
	Dir string

	// Startup bounds everything in the child except the launch: process
	// start, CUDA initialization, module load and copies. The parent kills
	// the child at Deadline+Startup. Zero means one minute.
	Startup time.Duration

	// Sanitizers lists compute-sanitizer tools to run the child under after
	// a passing launch, one run each. Each run's output bytes are classified
	// like the first run's. A tool that cannot run leaves the verdict a
	// pass but makes [QuarantineVerdict.OK] false.
	Sanitizers []Tool

	// SanitizerPath is the compute-sanitizer executable; empty means search.
	SanitizerPath string

	// SanitizerDeadline replaces Deadline in sanitizer runs, which are
	// much slower. Zero means 100 times Deadline.
	SanitizerDeadline time.Duration
}

// A QuarantineVerdict is the parent's verdict on one quarantined launch.
type QuarantineVerdict struct {
	Verdict  string
	Reason   string `json:",omitempty"`
	LaunchID string

	// Fill is the float32 NaN bit pattern this run wrote over every output
	// element. It is chosen at random per run and differs from every
	// reference element, but a kernel can still see an all-NaN output, so
	// a hostile kernel can tell it is quarantined.
	Fill uint32

	// PID is the child that ran the launch; 0 when none reported.
	PID int

	// Killed reports that the parent killed the child at its deadline.
	Killed bool `json:",omitempty"`

	// OutOfBounds lists changed byte spans outside the outputs, and
	// OutOfBoundsBytes counts all changed bytes. Offsets are relative to the
	// start of the captured allocation: a negative offset is in the guard
	// band before it, an offset at or past its length in the one after.
	OutOfBounds      []QuarantineSpan `json:",omitempty"`
	OutOfBoundsBytes int              `json:",omitempty"`

	// Unwritten lists element ranges that still held Fill, and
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

// OK reports whether v is a pass and every requested sanitizer run ran.
func (v *QuarantineVerdict) OK() bool {
	if v == nil || v.Verdict != QuarantinePass {
		return false
	}
	for _, s := range v.Sanitizers {
		if !s.Ran {
			return false
		}
	}
	return true
}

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

// A QuarantineSanitizerRun records one compute-sanitizer run.
type QuarantineSanitizerRun struct {
	Tool Tool

	// Ran reports that the tool produced a report and the child under it
	// completed a passing launch. When false, Reason says why, and the run
	// proves nothing about the tool's checks.
	Ran     bool
	Outcome string
	Defect  bool

	// Verdict is the parent's verdict on the launch under the tool.
	Verdict string `json:",omitempty"`
	Reason  string `json:",omitempty"`
}

// A quarantineRequest is everything the child gets. It holds no outputs
// and no reference: the child launches and returns bytes, and only the
// parent decides what they mean.
type quarantineRequest struct {
	Version  int
	Nonce    string
	Launch   *ReproLaunch // allocations already prefilled
	Guard    []byte       // written before and after every allocation
	Deadline time.Duration
}

// A quarantineReport is what the child says about its run. When Status is
// completed, the output file holds every allocation with its guard bands,
// in order, and has OutputBytes bytes with SHA-256 OutputSHA256.
type quarantineReport struct {
	Version      int
	Nonce        string
	LaunchID     string
	PID          int
	Status       string
	Reason       string `json:",omitempty"`
	OutputBytes  int
	OutputSHA256 string `json:",omitempty"`
}

// Quarantine runs spec's launch once in a child process with its own CUDA
// context and returns the verdict. The parent prefills every output with a
// random NaN, surrounds every allocation with random guard bands, and sends
// the child only the launch and those bytes. The child launches and returns
// every byte afterwards, and the parent classifies them against the
// reference, which never leaves the parent. The parent kills the child's
// process group if it outlives Deadline+Startup, so a hung or faulting
// kernel never touches the caller's process or context.
//
// The child does not outlive the parent. A child that has called
// [ServeQuarantine] kills itself when the parent dies, even by SIGKILL,
// also under a shell or compute-sanitizer if that passes open file
// descriptors on to it. On Linux the kernel also kills the process the
// parent started, whatever it is doing. Like any killed process, a child
// blocked uninterruptibly in the driver is gone only when that call returns.
//
// On a node where GPU code can reach host memory, a hostile kernel can read
// the fill and guard values in the child and restore them, so out-of-bounds
// and unwritten detection are best effort against it. It cannot learn the
// reference, so passing still requires the correct output bytes.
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
	fill, err := spec.chooseFill()
	if err != nil {
		return nil, fmt.Errorf("quarantine: %w", err)
	}
	guard := make([]byte, QuarantineGuard)
	if _, err := rand.Read(guard); err != nil {
		return nil, fmt.Errorf("quarantine: %w", err)
	}
	r := &quarantineRun{spec: spec, fill: fill, guard: guard, argv: argv, env: cfg.Env, dir: dir, startup: startup}
	start := time.Now()
	v, err := r.run(ctx, "launch", spec.Deadline)
	if err != nil {
		return nil, err
	}
	if v.Verdict == QuarantinePass && len(cfg.Sanitizers) > 0 {
		sdl := cfg.SanitizerDeadline
		if sdl == 0 {
			sdl = 100 * spec.Deadline
		}
		for _, tool := range cfg.Sanitizers {
			s, sv, err := r.sanitize(ctx, tool, cfg.SanitizerPath, sdl)
			if err != nil {
				return nil, err
			}
			v.Sanitizers = append(v.Sanitizers, s)
			if v.Verdict != QuarantinePass {
				continue
			}
			switch {
			case s.Defect:
				v.Verdict = QuarantineSanitizer
				v.Reason = fmt.Sprintf("%s reported errors", tool)
			case sv != nil && sv.Verdict != QuarantinePass:
				// The launch under the tool is a launch too: a deadline,
				// fault or wrong output there refuses the candidate.
				v.Verdict = sv.Verdict
				v.Reason = fmt.Sprintf("under %s: %s", tool, sv.Reason)
				v.Killed = sv.Killed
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

// chooseFill returns a random quiet NaN that is not the canonical CUDA NaN
// and appears in no reference element.
func (s *QuarantineSpec) chooseFill() (uint32, error) {
	used := make(map[uint32]bool)
	for _, ref := range s.Reference {
		for j := 0; j+4 <= len(ref); j += 4 {
			used[binary.LittleEndian.Uint32(ref[j:])] = true
		}
	}
	var b [4]byte
	for range 64 {
		if _, err := rand.Read(b[:]); err != nil {
			return 0, err
		}
		fill := 0x7fc00000 | binary.LittleEndian.Uint32(b[:])&0x003fffff
		if fill != 0x7fffffff && fill != 0x7fc00000 && !used[fill] && math.IsNaN(float64(math.Float32frombits(fill))) {
			return fill, nil
		}
	}
	return 0, errors.New("no fill pattern absent from the reference")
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

// prefill returns each allocation's captured bytes with every output
// element set to fill. s must be valid.
func (s *QuarantineSpec) prefill(fill uint32) [][]byte {
	data := make([][]byte, len(s.Launch.Allocations))
	for i, b := range s.Launch.Allocations {
		data[i] = bytes.Clone(b.Data)
	}
	alloc, offset := s.outputSpans()
	for i, name := range s.Outputs {
		out := data[alloc[i]][offset[i] : offset[i]+len(s.Reference[name])]
		for j := 0; j < len(out); j += 4 {
			binary.LittleEndian.PutUint32(out[j:], fill)
		}
	}
	return data
}

// guarded returns data with guard before and after every allocation.
func guarded(data [][]byte, guard []byte) [][]byte {
	out := make([][]byte, len(data))
	for i, d := range data {
		out[i] = slices.Concat(guard, d, guard)
	}
	return out
}

// classify compares the allocations after a completed launch with before,
// both including guard bands of g bytes, and sets v's verdict and
// evidence. Precedence is out-of-bounds, then unwritten, then mismatch.
func (s *QuarantineSpec) classify(before, after [][]byte, g int, fill uint32, v *QuarantineVerdict) {
	alloc, offset := s.outputSpans()
	isOutput := make([][]bool, len(before))
	for i := range before {
		isOutput[i] = make([]bool, len(before[i]))
	}
	for i, name := range s.Outputs {
		for j := range s.Reference[name] {
			isOutput[alloc[i]][g+offset[i]+j] = true
		}
	}
	for k := range before {
		run := -1
		flush := func(end int) {
			if run >= 0 {
				if len(v.OutOfBounds) < maxQuarantineList {
					v.OutOfBounds = append(v.OutOfBounds, QuarantineSpan{k, run - g, end - run})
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
		got := after[alloc[i]][g+offset[i] : g+offset[i]+len(ref)]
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
			gb := binary.LittleEndian.Uint32(got[4*e:])
			w := binary.LittleEndian.Uint32(ref[4*e:])
			switch {
			case gb == fill:
				v.UnwrittenElements++
				if run < 0 {
					run = e
				}
				continue
			case gb != w:
				v.MismatchElements++
				if len(v.Mismatches) < maxQuarantineList {
					v.Mismatches = append(v.Mismatches, QuarantineElement{name, e, gb, w})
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

// A quarantineRun is one candidate's state across its child runs.
type quarantineRun struct {
	spec    QuarantineSpec
	fill    uint32
	guard   []byte
	argv    []string
	env     []string
	dir     string
	startup time.Duration
}

// files writes the request for a child run named name and returns the
// paths of its request, report and output files and its nonce.
func (r *quarantineRun) files(name string, deadline time.Duration) (request, report, output, nonce string, err error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", "", "", "", err
	}
	nonce = hex.EncodeToString(b[:])
	l := *r.spec.Launch
	l.Allocations = slices.Clone(l.Allocations)
	for i, data := range r.spec.prefill(r.fill) {
		l.Allocations[i].Data = data
	}
	body, err := json.Marshal(quarantineRequest{Version: 1, Nonce: nonce, Launch: &l, Guard: r.guard, Deadline: deadline})
	if err != nil {
		return "", "", "", "", err
	}
	request = filepath.Join(r.dir, name+".request.json")
	report = filepath.Join(r.dir, name+".report.json")
	output = filepath.Join(r.dir, name+".output")
	os.Remove(report)
	os.Remove(output)
	if err := os.WriteFile(request, body, 0o600); err != nil {
		return "", "", "", "", err
	}
	return request, report, output, nonce, nil
}

func childEnv(env []string, request, report, output string) []string {
	return append(append(os.Environ(), env...),
		quarantineRequestEnv+"="+request, quarantineReportEnv+"="+report, quarantineOutputEnv+"="+output)
}

// run runs one child and returns the parent's verdict on it.
func (r *quarantineRun) run(ctx context.Context, name string, deadline time.Duration) (*QuarantineVerdict, error) {
	request, report, output, nonce, err := r.files(name, deadline)
	if err != nil {
		return nil, fmt.Errorf("quarantine: write request: %w", err)
	}
	stderr := &capBuffer{limit: 64 << 10}
	stdout := &capBuffer{limit: 64 << 10}
	cmd := exec.Command(r.argv[0], r.argv[1:]...)
	cmd.Env = childEnv(r.env, request, report, output)
	cmd.Stdout, cmd.Stderr = stdout, stderr
	cmd.WaitDelay = 5 * time.Second
	runCtx, cancel := context.WithTimeout(ctx, deadline+r.startup)
	defer cancel()
	runErr := runContext(runCtx, cmd)
	errText, _ := stderr.result()
	outText, _ := stdout.result()
	logErr := errors.Join(
		os.WriteFile(filepath.Join(r.dir, name+".stderr"), []byte(errText), 0o600),
		os.WriteFile(filepath.Join(r.dir, name+".stdout"), []byte(outText), 0o600))
	if ctx.Err() != nil {
		return nil, fmt.Errorf("quarantine: %w", ctx.Err())
	}
	v := &QuarantineVerdict{LaunchID: r.spec.Launch.ID, Fill: r.fill, Stderr: tail(errText, 4<<10)}
	if logErr != nil {
		v.Stderr += fmt.Sprintf("\n(quarantine: save child output: %v)", logErr)
	}
	if errors.Is(runCtx.Err(), context.DeadlineExceeded) {
		v.Verdict = QuarantineDeadline
		v.Killed = true
		v.Reason = fmt.Sprintf("child outlived deadline %v plus startup %v and was killed", deadline, r.startup)
		if errors.Is(runErr, errAbandoned) {
			v.Reason += "; it did not exit and may still hold the GPU (blocked in the driver)"
		}
		return v, nil
	}
	r.judge(v, report, output, nonce, runErr)
	return v, nil
}

// judge reads a finished child's report and output and sets v.
func (r *quarantineRun) judge(v *QuarantineVerdict, report, output, nonce string, runErr error) {
	rep, err := readReport(report, r.spec.Launch.ID, nonce)
	if err != nil {
		v.Verdict = QuarantineFault
		v.Reason = fmt.Sprintf("child exited (%v) without a valid report: %v", exitText(runErr), err)
		return
	}
	v.PID = rep.PID
	if runErr != nil {
		v.Verdict = QuarantineFault
		v.Reason = fmt.Sprintf("child reported %q, then exited: %v", rep.Status, runErr)
		return
	}
	switch rep.Status {
	case childCompleted:
	case childDeadline:
		v.Verdict = QuarantineDeadline
		v.Reason = rep.Reason
		return
	case childNoLease:
		v.Verdict = QuarantineNoLease
		v.Reason = rep.Reason
		return
	default:
		v.Verdict = QuarantineFault
		v.Reason = rep.Reason
		return
	}
	before := guarded(r.spec.prefill(r.fill), r.guard)
	after, err := readOutput(output, before, rep)
	if err != nil {
		v.Verdict = QuarantineFault
		v.Reason = fmt.Sprintf("child output: %v", err)
		return
	}
	r.spec.classify(before, after, len(r.guard), r.fill, v)
}

// sanitize runs one child under compute-sanitizer tool and returns the
// record and, when the child left a report, the parent's verdict on it.
func (r *quarantineRun) sanitize(ctx context.Context, tool Tool, path string, deadline time.Duration) (QuarantineSanitizerRun, *QuarantineVerdict, error) {
	s := QuarantineSanitizerRun{Tool: tool}
	name := "sanitizer-" + string(tool)
	request, report, output, nonce, err := r.files(name, deadline)
	if err != nil {
		return s, nil, fmt.Errorf("quarantine: write request: %w", err)
	}
	res, err := RunSanitizer(ctx, Config{
		Tool:        tool,
		MissingTool: MissingToolFail,
		Path:        path,
		Env:         childEnv(r.env, request, report, output),
		Timeout:     deadline + r.startup,
		LogDir:      r.dir,
	}, r.argv[0], r.argv[1:]...)
	if err != nil {
		return s, nil, fmt.Errorf("quarantine: %w", err)
	}
	if ctx.Err() != nil {
		return s, nil, fmt.Errorf("quarantine: %w", ctx.Err())
	}
	s.Outcome = res.Outcome.String()
	s.Defect = res.FoundDefect()
	if res.Outcome == OutcomeToolFailure {
		s.Reason = fmt.Sprint(res.Err)
		if errors.Is(res.Err, ErrToolNotFound) {
			return s, nil, nil
		}
	}
	v := &QuarantineVerdict{LaunchID: r.spec.Launch.ID, Fill: r.fill}
	if errors.Is(res.Err, ErrTimeout) {
		v.Verdict = QuarantineDeadline
		v.Killed = true
		v.Reason = fmt.Sprintf("child outlived deadline %v plus startup %v and was killed", deadline, r.startup)
	} else {
		// The tool's exit status reports its own findings, not the
		// child's; the report and output decide the launch.
		r.judge(v, report, output, nonce, nil)
	}
	s.Verdict = v.Verdict
	switch {
	case res.Outcome == OutcomeToolFailure:
	case v.Verdict != QuarantinePass:
		s.Reason = fmt.Sprintf("launch under the tool: %s: %s", v.Verdict, v.Reason)
	default:
		s.Ran = true
	}
	return s, v, nil
}

// readReport reads and checks a child's report file.
func readReport(path, launchID, nonce string) (*quarantineReport, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var rep quarantineReport
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&rep); err != nil {
		return nil, fmt.Errorf("decode report: %w", err)
	}
	if dec.Decode(new(any)) != io.EOF {
		return nil, errors.New("decode report: trailing data")
	}
	if rep.Version != 1 || rep.LaunchID != launchID || rep.Nonce != nonce {
		return nil, errors.New("report is for another request")
	}
	switch rep.Status {
	case childCompleted, childDeadline, childFault, childNoLease:
	default:
		return nil, fmt.Errorf("unknown status %q", rep.Status)
	}
	return &rep, nil
}

// readOutput reads a completed child's output file and splits it into
// allocations shaped like before.
func readOutput(path string, before [][]byte, rep *quarantineReport) ([][]byte, error) {
	want := 0
	for _, b := range before {
		want += len(b)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, int64(want)+1))
	if err != nil {
		return nil, err
	}
	if len(b) != want || rep.OutputBytes != want {
		return nil, fmt.Errorf("%d bytes (report says %d), want %d", len(b), rep.OutputBytes, want)
	}
	sum := sha256.Sum256(b)
	if hex.EncodeToString(sum[:]) != rep.OutputSHA256 {
		return nil, errors.New("digest differs from the report")
	}
	after := make([][]byte, len(before))
	for i, x := range before {
		after[i], b = b[:len(x)], b[len(x):]
	}
	return after, nil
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
