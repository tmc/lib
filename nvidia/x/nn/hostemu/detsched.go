package hostemu

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const detSchedHeader = "detsched.h"

//go:embed detsched.h
var detSchedHeaderBytes []byte

// HazardGlobalRace, HazardDeadlock, and HazardSpinStuck extend [HazardKind]
// for detsched reports.
const (
	HazardGlobalRace HazardKind = "global_memory_race"
	HazardDeadlock   HazardKind = "deadlock"
	HazardSpinStuck  HazardKind = "spin_stuck"
)

// DetStatus classifies the outcome of one deterministic fiber launch.
//
// Proved statuses (never trigger on step budget alone):
//   - [DetDeadlock]: tier-1 structural deadlock where runnable is empty while
//     live fibers remain blocked in __syncthreads, grid.sync, or
//     eg_det_spin_until (always outranks [DetSpinStuck] when both apply).
//   - [DetSpinStuck]: tier-2 proved unannotated spin-stuck, strictly when
//     runnable is empty, zero fibers are blocked in sync/grid/spin, every
//     watched address is unchanged across the probe, no other fiber can still
//     write it, and every watch-parked fiber confirms a closed architectural
//     state cycle (callee-saved registers and active fiber stack repeating
//     identically across consecutive watched polls with zero writes and zero
//     clock advance, within the M = 2048 poll probe window and 64-entry state
//     ring). Assumes no untracked mutable C++ globals outside the fiber stack
//     and tracked memory.
//
// Heuristic / budget-exhaustion status:
//   - [DetHang]: deterministic MaxSteps budget expired before completion (not
//     a proof of deadlock or spin-stuck). A live counter-bounded retry loop
//     mutates its counter in registers/stack on every poll and therefore never
//     returns [DetSpinStuck] or emits [HazardSpinStuck]; if it completes
//     M = 2048 unchanged watched polls without a confirmed cycle, it continues
//     until [DetOK] or [DetHang] and sets [DetResult.Diagnostic] to
//     "spin suspected (M-poll heuristic)".
type DetStatus uint32

const (
	DetOK        DetStatus = 0
	DetDeadlock  DetStatus = 1
	DetHang      DetStatus = 2
	DetTrap      DetStatus = 3
	DetInvalid   DetStatus = 4
	DetSpinStuck DetStatus = 5
)

func (s DetStatus) String() string {
	switch s {
	case DetOK:
		return "ok"
	case DetDeadlock:
		return "deadlock"
	case DetHang:
		return "hang"
	case DetTrap:
		return "trap"
	case DetInvalid:
		return "invalid"
	case DetSpinStuck:
		return "spin_stuck"
	default:
		return fmt.Sprintf("DetStatus(%d)", uint32(s))
	}
}

// DetConflictKind classifies a cross-fiber memory access conflict.
type DetConflictKind uint32

const (
	DetConflictRAW DetConflictKind = 1
	DetConflictWAR DetConflictKind = 2
	DetConflictWAW DetConflictKind = 3
)

func (c DetConflictKind) String() string {
	switch c {
	case DetConflictRAW:
		return "RAW"
	case DetConflictWAR:
		return "WAR"
	case DetConflictWAW:
		return "WAW"
	default:
		return fmt.Sprintf("DetConflictKind(%d)", uint32(c))
	}
}

// DetHazard describes one race or deadlock observed during a detsched launch.
type DetHazard struct {
	Kind         HazardKind
	BlockA       uint32
	FiberA       uint32
	BlockB       uint32
	FiberB       uint32
	SiteA        uint32
	SiteB        uint32
	ConflictKind DetConflictKind
	Detail       string
}

// DetBufferSpec describes one pointer parameter passed to a kernel.
type DetBufferSpec struct {
	Name  string
	CType string // element C type, e.g. "float" or "unsigned"
}

// DetScalarSpec describes one scalar parameter passed to a kernel.
type DetScalarSpec struct {
	Name  string
	CType string // scalar C type, e.g. "int", "unsigned", "float"
}

// DetKernel configures the one-time compilation of a persistent detsched worker.
type DetKernel struct {
	// Source is the C++ kernel source defining KernelName. It is compiled as its
	// own translation unit so clang -fsanitize-coverage instruments only kernel
	// basic blocks (L1), not the scheduler or pipe runtime.
	Source string

	// KernelName is the __global__ function name to dispatch.
	KernelName string

	// Buffers and Scalars list the kernel's parameters in declaration order:
	// all buffer pointers precede scalars unless ArgOrder is provided.
	Buffers []DetBufferSpec
	Scalars []DetScalarSpec

	// ArgExprs optionally supplies the exact C++ argument list passed to
	// KernelName(...), referencing bufs[i] and scalars[j]. If empty, buffers
	// are passed first in order, followed by scalars.
	ArgExprs []string

	// Flags are extra C++ compiler flags passed to both TUs.
	Flags []string

	// L2Counters is the fixed size of the L2 conflict-pair counter array.
	// Zero defaults to 4096.
	L2Counters int

	// SanCov enables clang -fsanitize-coverage=inline-8bit-counters,pc-table on
	// the kernel TU for L1 branch coverage.
	SanCov bool

	// Compiler overrides Compiler() when non-empty.
	Compiler string
}

// DetLayout identifies the deterministic counter layout of a compiled worker.
type DetLayout struct {
	L1Counters    int
	L2Counters    int
	TotalCounters int
	Digest        string
}

// DetLaunch configures one execution sent over the pipe to a [DetWorker].
type DetLaunch struct {
	Grid        Dim3
	Block       Dim3
	SMCount     int // defaults to 48 if <= 0
	BlocksPerSM int // defaults to 1 if <= 0
	SharedBytes int
	MaxSteps    int // deterministic fiber-step watchdog; defaults to 200000 if <= 0

	// Tape feeds one byte per schedule point when UseSeed is false.
	Tape []byte

	// UseSeed selects SplitMix64 seed replay instead of tape bytes.
	UseSeed bool
	Seed    uint64

	// DisableL2 skips L2 conflict-pair counter updates when true.
	DisableL2 bool

	// FrozenClock keeps eg_det_globaltimer() / clock64() frozen at 0ns when
	// true (control arm), instead of advancing deterministically from the tape.
	FrozenClock bool

	Scalars []uint64
	Buffers [][]byte
}

// DetResult is the output, hazard report, and coverage counters from one launch.
type DetResult struct {
	Status       DetStatus
	TapeUsed     int
	TapeOverrun  bool
	ScheduleHash uint64
	Steps        uint64
	Buffers      [][]byte
	Hazards      []DetHazard
	L1           []byte
	L2           []byte

	// Diagnostic carries an optional non-hazard runtime note (for example,
	// "spin suspected (M-poll heuristic)" when a fiber polled an unchanged
	// address for M = 2048 probes without confirming a closed state cycle).
	// Diagnostic notes never indicate a proved hazard.
	Diagnostic string
}

// ErrWorkerTimeout is returned when a launch exceeds its Go-side context deadline
// and the persistent worker had to be terminated and restarted.
var ErrWorkerTimeout = errors.New("hostemu: detsched worker timed out")

// DetWorker is a compiled, persistent single-OS-thread fiber worker communicating
// over stdin/stdout pipes. It is safe for sequential calls from a single caller
// or concurrent calls (serialized internally).
type DetWorker struct {
	mu          sync.Mutex
	binPath     string
	numBuffers  int
	l2Counters  int
	layout      DetLayout
	digestInput []byte

	cmd    *exec.Cmd
	stdin  *bufio.Writer
	stdinC io.Closer
	stdout *bufio.Reader
	stderr bytes.Buffer
	closed bool
}

// CompileDetWorker builds a persistent detsched worker binary in dir and starts it.
func CompileDetWorker(ctx context.Context, dir string, k DetKernel) (*DetWorker, error) {
	if k.KernelName == "" {
		return nil, fmt.Errorf("detsched: KernelName is required")
	}
	cxx := k.Compiler
	if cxx == "" {
		var err error
		cxx, err = Compiler()
		if err != nil {
			return nil, err
		}
	}
	l2Size := k.L2Counters
	if l2Size <= 0 {
		l2Size = 4096
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("detsched: mkdir %s: %w", dir, err)
	}
	if err := os.WriteFile(filepath.Join(dir, detSchedHeader), detSchedHeaderBytes, 0o644); err != nil {
		return nil, fmt.Errorf("detsched: write header: %w", err)
	}

	// Build kernel TU (instrumented with SanCov when k.SanCov is true).
	var ksrc strings.Builder
	ksrc.WriteString("#define EG_DET_KERNEL_TU 1\n")
	fmt.Fprintf(&ksrc, "#define EG_DET_L2_SIZE %d\n", l2Size)
	ksrc.WriteString("#include \"detsched.h\"\n")
	ksrc.WriteString("#line 1 \"kernel\"\n")
	ksrc.WriteString(RewriteExternShared(k.Source))
	ksrc.WriteString("\n\nextern \"C\" void eg_det_dispatch_kernel(std::vector<eg_det_buf>& bufs, const std::vector<uint64_t>& scalars) {\n")
	ksrc.WriteString("    (void)bufs; (void)scalars;\n")
	ksrc.WriteString("    " + k.KernelName + "(")
	if len(k.ArgExprs) > 0 {
		ksrc.WriteString(strings.Join(k.ArgExprs, ", "))
	} else {
		args := make([]string, 0, len(k.Buffers)+len(k.Scalars))
		for i, b := range k.Buffers {
			ctype := b.CType
			if ctype == "" {
				ctype = "uint8_t"
			}
			args = append(args, fmt.Sprintf("reinterpret_cast<%s*>(bufs[%d].data())", ctype, i))
		}
		for i, s := range k.Scalars {
			ctype := s.CType
			if ctype == "" {
				ctype = "int"
			}
			if ctype == "float" {
				args = append(args, fmt.Sprintf("__uint_as_float(static_cast<uint32_t>(scalars[%d]))", i))
			} else {
				args = append(args, fmt.Sprintf("static_cast<%s>(scalars[%d])", ctype, i))
			}
		}
		ksrc.WriteString(strings.Join(args, ", "))
	}
	ksrc.WriteString(");\n}\n")

	kernelCC := filepath.Join(dir, "kernel.cc")
	if err := os.WriteFile(kernelCC, []byte(ksrc.String()), 0o644); err != nil {
		return nil, fmt.Errorf("detsched: write kernel.cc: %w", err)
	}

	// Build worker TU (uninstrumented so L1 sees only kernel basic blocks).
	var wsrc strings.Builder
	wsrc.WriteString("#define EG_DET_WORKER_TU 1\n")
	fmt.Fprintf(&wsrc, "#define EG_DET_L2_SIZE %d\n", l2Size)
	wsrc.WriteString("#include \"detsched.h\"\n\n")
	wsrc.WriteString("extern \"C\" void eg_det_dispatch_kernel(std::vector<eg_det_buf>& bufs, const std::vector<uint64_t>& scalars);\n\n")
	wsrc.WriteString("int main() {\n")
	fmt.Fprintf(&wsrc, "    return eg_det_worker_main(%d, eg_det_dispatch_kernel);\n", len(k.Buffers))
	wsrc.WriteString("}\n")

	workerCC := filepath.Join(dir, "worker.cc")
	if err := os.WriteFile(workerCC, []byte(wsrc.String()), 0o644); err != nil {
		return nil, fmt.Errorf("detsched: write worker.cc: %w", err)
	}

	commonFlags := []string{"-std=c++20", "-O1", "-w", "-I", dir}
	commonFlags = append(commonFlags, k.Flags...)

	kernelObj := filepath.Join(dir, "kernel.o")
	kArgs := append([]string(nil), commonFlags...)
	if k.SanCov {
		kArgs = append(kArgs, "-fsanitize-coverage=inline-8bit-counters,pc-table")
	}
	kArgs = append(kArgs, "-c", kernelCC, "-o", kernelObj)
	if err := runDetCompile(ctx, cxx, kArgs); err != nil {
		return nil, fmt.Errorf("detsched compile kernel.cc: %w", err)
	}

	workerObj := filepath.Join(dir, "worker.o")
	wArgs := append([]string(nil), commonFlags...)
	wArgs = append(wArgs, "-c", workerCC, "-o", workerObj)
	if err := runDetCompile(ctx, cxx, wArgs); err != nil {
		return nil, fmt.Errorf("detsched compile worker.cc: %w", err)
	}

	binPath := filepath.Join(dir, "detworker")
	linkArgs := []string{"-std=c++20", "-O1", "-w"}
	for _, f := range k.Flags {
		if isDetLinkFlag(f) {
			linkArgs = append(linkArgs, f)
		}
	}
	linkArgs = append(linkArgs, kernelObj, workerObj, "-o", binPath)
	if err := runDetCompile(ctx, cxx, linkArgs); err != nil {
		return nil, fmt.Errorf("detsched link: %w", err)
	}

	// Build deterministic digest input from sources, compiler banner, target, and flags.
	verOut, _ := exec.CommandContext(ctx, cxx, "--version").Output()
	var digBuf bytes.Buffer
	fmt.Fprintf(&digBuf, "goos=%s\ngoarch=%s\nsancov=%v\nl2=%d\n", runtime.GOOS, runtime.GOARCH, k.SanCov, l2Size)
	fmt.Fprintf(&digBuf, "cxx=%s\n", strings.TrimSpace(string(verOut)))
	fmt.Fprintf(&digBuf, "flags=%s\n", strings.Join(k.Flags, " "))
	digBuf.WriteString("---detsched.h---\n")
	digBuf.Write(detSchedHeaderBytes)
	digBuf.WriteString("---kernel.cc---\n")
	digBuf.WriteString(ksrc.String())

	w := &DetWorker{
		binPath:     binPath,
		numBuffers:  len(k.Buffers),
		l2Counters:  l2Size,
		digestInput: digBuf.Bytes(),
	}
	if err := w.startLocked(); err != nil {
		return nil, err
	}
	return w, nil
}

func isDetLinkFlag(f string) bool {
	for _, pfx := range []string{"-fsanitize", "-fno-sanitize", "-g", "-L", "-l", "-Wl,"} {
		if strings.HasPrefix(f, pfx) {
			return true
		}
	}
	return false
}

func runDetCompile(ctx context.Context, cxx string, args []string) error {
	cmd := exec.CommandContext(ctx, cxx, args...)
	cmd.WaitDelay = time.Second
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("%v\n%s", err, out)
	}
	return nil
}

func (w *DetWorker) startLocked() error {
	cmd := exec.Command(w.binPath)
	w.stderr.Reset()
	cmd.Stderr = &w.stderr
	inPipe, err := cmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("detsched stdin pipe: %w", err)
	}
	outPipe, err := cmd.StdoutPipe()
	if err != nil {
		inPipe.Close()
		return fmt.Errorf("detsched stdout pipe: %w", err)
	}
	if err := cmd.Start(); err != nil {
		inPipe.Close()
		outPipe.Close()
		return fmt.Errorf("detsched start worker: %w", err)
	}
	r := bufio.NewReaderSize(outPipe, 64*1024)
	var hello [16]byte
	if _, err := io.ReadFull(r, hello[:]); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return fmt.Errorf("detsched read hello: %w (stderr: %s)", err, w.stderr.String())
	}
	if string(hello[0:4]) != "DET1" {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return fmt.Errorf("detsched bad hello magic %q", hello[0:4])
	}
	l1Count := int(binary.LittleEndian.Uint32(hello[4:8]))
	l2Count := int(binary.LittleEndian.Uint32(hello[8:12]))
	nbufs := int(binary.LittleEndian.Uint32(hello[12:16]))
	if nbufs != w.numBuffers {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return fmt.Errorf("detsched hello buffers=%d want %d", nbufs, w.numBuffers)
	}

	h := sha256.New()
	h.Write(w.digestInput)
	fmt.Fprintf(h, "\nl1=%d\nl2=%d\n", l1Count, l2Count)
	w.layout = DetLayout{
		L1Counters:    l1Count,
		L2Counters:    l2Count,
		TotalCounters: l1Count + l2Count,
		Digest:        "sha256:" + hex.EncodeToString(h.Sum(nil)),
	}
	w.cmd = cmd
	w.stdinC = inPipe
	w.stdin = bufio.NewWriterSize(inPipe, 64*1024)
	w.stdout = r
	return nil
}

func (w *DetWorker) killLocked(forceKill bool) string {
	if w.stdinC != nil {
		_ = w.stdinC.Close()
		w.stdinC = nil
		w.stdin = nil
	}
	if w.cmd != nil {
		if forceKill && w.cmd.Process != nil {
			_ = w.cmd.Process.Kill()
		} else if w.cmd.Process != nil {
			// Process closed stdout (likely exiting or crashing under ASan);
			// let it flush stderr briefly before forcing SIGKILL.
			proc := w.cmd.Process
			done := make(chan struct{})
			go func() {
				t := time.NewTimer(2 * time.Second)
				defer t.Stop()
				select {
				case <-done:
				case <-t.C:
					_ = proc.Kill()
				}
			}()
			_ = w.cmd.Wait()
			close(done)
			w.cmd = nil
			w.stdout = nil
			return strings.TrimSpace(w.stderr.String())
		}
		_ = w.cmd.Wait()
		w.cmd = nil
	}
	w.stdout = nil
	return strings.TrimSpace(w.stderr.String())
}

// Layout returns the worker's deterministic L1/L2 counter layout and digest.
func (w *DetWorker) Layout() DetLayout {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.layout
}

// Close stops the persistent worker process.
func (w *DetWorker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closed {
		return nil
	}
	w.closed = true
	if w.stdinC != nil {
		_ = w.stdinC.Close()
		w.stdinC = nil
		w.stdin = nil
	}
	if w.cmd != nil {
		err := w.cmd.Wait()
		w.cmd = nil
		w.stdout = nil
		return err
	}
	return nil
}

// Run executes one deterministic launch on the persistent worker.
// If ctx expires or is canceled while waiting on the worker, the worker is
// killed (and restarted lazily on the next call), returning [ErrWorkerTimeout]
// on deadline expiry or [context.Canceled] on cancellation.
func (w *DetWorker) Run(ctx context.Context, l DetLaunch) (*DetResult, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closed {
		return nil, errors.New("detsched: worker closed")
	}
	if err := ctx.Err(); err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return nil, fmt.Errorf("%w: %v", ErrWorkerTimeout, err)
		}
		return nil, err
	}
	if w.cmd == nil {
		if err := w.startLocked(); err != nil {
			return nil, err
		}
	}
	if len(l.Buffers) != w.numBuffers {
		return nil, fmt.Errorf("detsched: got %d buffers, worker expects %d", len(l.Buffers), w.numBuffers)
	}

	// Arm watchdog tied to ctx so deadline expiry or cancellation kills a hung worker.
	var ctxKilled atomic.Bool
	var stopWatch func() bool
	var watchDone chan struct{}
	if ctx.Done() != nil {
		proc := w.cmd.Process
		watchDone = make(chan struct{})
		stopWatch = context.AfterFunc(ctx, func() {
			defer close(watchDone)
			ctxKilled.Store(true)
			if proc != nil {
				_ = proc.Kill()
			}
		})
	}

	res, err := w.roundTripLocked(l)
	if stopWatch != nil && !stopWatch() {
		<-watchDone
	}
	if err != nil {
		cerr := ctx.Err()
		killedByCtx := ctxKilled.Load() || cerr != nil
		stderrOut := w.killLocked(killedByCtx)
		if errors.Is(cerr, context.DeadlineExceeded) {
			return nil, fmt.Errorf("%w: %v", ErrWorkerTimeout, err)
		}
		if errors.Is(cerr, context.Canceled) {
			return nil, cerr
		}
		if stderrOut != "" {
			return nil, fmt.Errorf("%w (stderr: %s)", err, stderrOut)
		}
		return nil, err
	}
	if ctxKilled.Load() {
		_ = w.killLocked(true)
	}
	return res, nil
}

func (w *DetWorker) roundTripLocked(l DetLaunch) (*DetResult, error) {
	gx, gy, gz := max(1, l.Grid.X), max(1, l.Grid.Y), max(1, l.Grid.Z)
	bx, by, bz := max(1, l.Block.X), max(1, l.Block.Y), max(1, l.Block.Z)
	sm := l.SMCount
	if sm <= 0 {
		sm = 48
	}
	bpsm := l.BlocksPerSM
	if bpsm <= 0 {
		bpsm = 1
	}
	maxSteps := l.MaxSteps
	if maxSteps <= 0 {
		maxSteps = 200000
	}
	var mode uint32
	if l.UseSeed {
		mode = 1
	}
	var flags uint32 = 1 // reset counters per input
	if !l.DisableL2 {
		flags |= 2
	}
	if l.FrozenClock {
		flags |= 4
	}

	var hdr [64]byte
	copy(hdr[0:4], "REQ1")
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(gx))
	binary.LittleEndian.PutUint32(hdr[8:12], uint32(gy))
	binary.LittleEndian.PutUint32(hdr[12:16], uint32(gz))
	binary.LittleEndian.PutUint32(hdr[16:20], uint32(bx))
	binary.LittleEndian.PutUint32(hdr[20:24], uint32(by))
	binary.LittleEndian.PutUint32(hdr[24:28], uint32(bz))
	binary.LittleEndian.PutUint32(hdr[28:32], uint32(sm))
	binary.LittleEndian.PutUint32(hdr[32:36], uint32(bpsm))
	binary.LittleEndian.PutUint32(hdr[36:40], uint32(max(0, l.SharedBytes)))
	binary.LittleEndian.PutUint32(hdr[40:44], uint32(maxSteps))
	binary.LittleEndian.PutUint32(hdr[44:48], mode)
	binary.LittleEndian.PutUint64(hdr[48:56], l.Seed)
	binary.LittleEndian.PutUint32(hdr[56:60], flags)
	binary.LittleEndian.PutUint32(hdr[60:64], uint32(len(l.Tape)))

	if _, err := w.stdin.Write(hdr[:]); err != nil {
		return nil, fmt.Errorf("detsched write header: %w", err)
	}
	if len(l.Tape) > 0 {
		if _, err := w.stdin.Write(l.Tape); err != nil {
			return nil, fmt.Errorf("detsched write tape: %w", err)
		}
	}
	if err := writeU32(w.stdin, uint32(len(l.Scalars))); err != nil {
		return nil, err
	}
	for _, s := range l.Scalars {
		if err := writeU64(w.stdin, s); err != nil {
			return nil, err
		}
	}
	if err := writeU32(w.stdin, uint32(len(l.Buffers))); err != nil {
		return nil, err
	}
	for _, b := range l.Buffers {
		if err := writeU32(w.stdin, uint32(len(b))); err != nil {
			return nil, err
		}
		if len(b) > 0 {
			if _, err := w.stdin.Write(b); err != nil {
				return nil, err
			}
		}
	}
	if err := w.stdin.Flush(); err != nil {
		return nil, fmt.Errorf("detsched flush request: %w", err)
	}

	var rspHdr [36]byte
	if _, err := io.ReadFull(w.stdout, rspHdr[:]); err != nil {
		return nil, fmt.Errorf("detsched read response: %w", err)
	}
	if string(rspHdr[0:4]) != "RSP1" {
		return nil, fmt.Errorf("detsched bad response magic %q", rspHdr[0:4])
	}
	rspFlags := binary.LittleEndian.Uint32(rspHdr[12:16])
	res := &DetResult{
		Status:       DetStatus(binary.LittleEndian.Uint32(rspHdr[4:8])),
		TapeUsed:     int(binary.LittleEndian.Uint32(rspHdr[8:12])),
		TapeOverrun:  (rspFlags & 1) != 0,
		ScheduleHash: binary.LittleEndian.Uint64(rspHdr[16:24]),
		Steps:        binary.LittleEndian.Uint64(rspHdr[24:32]),
	}
	if (rspFlags & 2) != 0 {
		res.Diagnostic = "spin suspected (M-poll heuristic)"
	}
	nhaz := int(binary.LittleEndian.Uint32(rspHdr[32:36]))
	if nhaz > 0 {
		res.Hazards = make([]DetHazard, nhaz)
		for i := range nhaz {
			var hbuf [36]byte
			if _, err := io.ReadFull(w.stdout, hbuf[:]); err != nil {
				return nil, fmt.Errorf("detsched read hazard %d: %w", i, err)
			}
			msgLen := int(binary.LittleEndian.Uint32(hbuf[32:36]))
			msg := make([]byte, msgLen)
			if msgLen > 0 {
				if _, err := io.ReadFull(w.stdout, msg); err != nil {
					return nil, fmt.Errorf("detsched read hazard msg %d: %w", i, err)
				}
			}
			kind := HazardGlobalRace
			switch binary.LittleEndian.Uint32(hbuf[0:4]) {
			case 2:
				kind = HazardSharedRace
			case 3:
				kind = HazardDeadlock
			case 4:
				kind = HazardSpinStuck
			}
			res.Hazards[i] = DetHazard{
				Kind:         kind,
				BlockA:       binary.LittleEndian.Uint32(hbuf[4:8]),
				FiberA:       binary.LittleEndian.Uint32(hbuf[8:12]),
				BlockB:       binary.LittleEndian.Uint32(hbuf[12:16]),
				FiberB:       binary.LittleEndian.Uint32(hbuf[16:20]),
				SiteA:        binary.LittleEndian.Uint32(hbuf[20:24]),
				SiteB:        binary.LittleEndian.Uint32(hbuf[24:28]),
				ConflictKind: DetConflictKind(binary.LittleEndian.Uint32(hbuf[28:32])),
				Detail:       string(msg),
			}
		}
	}

	l1Len, err := readU32(w.stdout)
	if err != nil {
		return nil, err
	}
	res.L1 = make([]byte, l1Len)
	if l1Len > 0 {
		if _, err := io.ReadFull(w.stdout, res.L1); err != nil {
			return nil, err
		}
	}
	l2Len, err := readU32(w.stdout)
	if err != nil {
		return nil, err
	}
	res.L2 = make([]byte, l2Len)
	if l2Len > 0 {
		if _, err := io.ReadFull(w.stdout, res.L2); err != nil {
			return nil, err
		}
	}

	nbufs, err := readU32(w.stdout)
	if err != nil {
		return nil, err
	}
	res.Buffers = make([][]byte, nbufs)
	for i := range nbufs {
		blen, err := readU32(w.stdout)
		if err != nil {
			return nil, err
		}
		buf := make([]byte, blen)
		if blen > 0 {
			if _, err := io.ReadFull(w.stdout, buf); err != nil {
				return nil, err
			}
		}
		res.Buffers[i] = buf
	}
	return res, nil
}

func writeU32(w io.Writer, v uint32) error {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], v)
	_, err := w.Write(b[:])
	return err
}

func writeU64(w io.Writer, v uint64) error {
	var b [8]byte
	binary.LittleEndian.PutUint64(b[:], v)
	_, err := w.Write(b[:])
	return err
}

func readU32(r io.Reader) (uint32, error) {
	var b [4]byte
	if _, err := io.ReadFull(r, b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}
