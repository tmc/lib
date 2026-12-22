package sanpatch

import (
	"context"
	_ "embed"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/sanitizer"
)

// DefaultSymbol is the global-memory device patch callback exported by [BoundsPatchSource].
const DefaultSymbol = "sanpatch_global_memaccess"

// SharedSymbol is the shared-memory bounds device patch callback exported by [BoundsPatchSource].
const SharedSymbol = "sanpatch_shared_memaccess"

// BarrierSymbol is the CTA barrier divergence device patch callback exported by [BoundsPatchSource].
const BarrierSymbol = "sanpatch_barrier"

// Violation kind tags encoded in the high byte of [Violation.Flags].
const (
	KindMask           uint32 = 0xff000000
	KindGlobalOOB      uint32 = 0x01000000
	KindSharedOOB      uint32 = 0x02000000
	KindBarrierDiverge uint32 = 0x04000000
)

// Hook pairs a Compute Sanitizer instruction class with the device callback
// symbol exported by the patch cubin.
type Hook struct {
	Instruction sanitizer.InstructionId
	Symbol      string
}

// SharedAndBarrierHooks returns the optional shared-memory bounds and CTA
// barrier divergence hooks exported by [BoundsPatchSource].
func SharedAndBarrierHooks() []Hook {
	return []Hook{
		{Instruction: sanitizer.InstructionSharedMemoryAccess, Symbol: SharedSymbol},
		{Instruction: sanitizer.InstructionBarrier, Symbol: BarrierSymbol},
	}
}

// MaxRanges is the fixed capacity of registered device address intervals in
// [Tracker], matching SANPATCH_MAX_RANGES in patch_bounds.cu.
const MaxRanges = 16

// BoundsPatchSource is the embedded CUDA C++ source for the non-poisoning
// global-memory bounds-checking device patch.
//
//go:embed patch_bounds.cu
var BoundsPatchSource string

// Range describes a half-open legal device address interval [Lo, Hi).
type Range struct {
	Lo uint64
	Hi uint64
}

// Contains reports whether the byte access [addr, addr+size) lies wholly
// within [r.Lo, r.Hi) without uint64 wraparound.
func (r Range) Contains(addr uint64, size uint32) bool {
	if r.Hi < r.Lo {
		return false
	}
	end := addr + uint64(size)
	if end < addr {
		return false
	}
	return addr >= r.Lo && end <= r.Hi
}

// Violation captures the first out-of-bounds memory access recorded by the
// device patch during a launch.
type Violation struct {
	PC    uint64
	Addr  uint64
	Size  uint32
	Flags uint32
}

// Tracker mirrors struct SanPatchTracker in patch_bounds.cu byte-for-byte.
// The device patch updates Accesses, Violations, and First* atomically; the
// host stages Ranges and RangeCount before each launch and snapshots the
// result after stream synchronization.
type Tracker struct {
	Accesses           uint64
	Violations         uint64
	FirstPC            uint64
	FirstAddr          uint64
	FirstSize          uint32
	FirstFlags         uint32
	RangeCount         uint32
	Reserved           uint32
	Ranges             [MaxRanges]Range
	SharedLimit        uint64
	SharedAccesses     uint64
	SharedViolations   uint64
	BarrierHits        uint64
	BarrierDivergences uint64
}

// SetSharedLimit configures the legal CTA shared-memory window [0, bytes)
// checked by [SharedSymbol]. Passing 0 leaves shared-memory bounds unarmed
// while still counting shared accesses.
func (t *Tracker) SetSharedLimit(bytes uint64) {
	t.SharedLimit = bytes
}

// SetRanges replaces the active legal device ranges on t. Passing zero ranges
// leaves t unarmed (counting accesses for liveness without checking bounds).
func (t *Tracker) SetRanges(ranges ...Range) error {
	if len(ranges) > MaxRanges {
		return fmt.Errorf("sanpatch: %d ranges exceeds MaxRanges (%d)", len(ranges), MaxRanges)
	}
	for i, r := range ranges {
		if r.Hi < r.Lo {
			return fmt.Errorf("sanpatch: range[%d] invalid: lo=%#x > hi=%#x", i, r.Lo, r.Hi)
		}
	}
	t.Ranges = [MaxRanges]Range{}
	copy(t.Ranges[:], ranges)
	t.RangeCount = uint32(len(ranges))
	return nil
}

// ResetCounters zeroes access and violation counters while preserving the
// registered legal ranges and shared-memory limit.
func (t *Tracker) ResetCounters() {
	t.Accesses = 0
	t.Violations = 0
	t.FirstPC = 0
	t.FirstAddr = 0
	t.FirstSize = 0
	t.FirstFlags = 0
	t.SharedAccesses = 0
	t.SharedViolations = 0
	t.BarrierHits = 0
	t.BarrierDivergences = 0
}

// Violation returns the first violation recorded in t, if any.
func (t *Tracker) Violation() (Violation, bool) {
	if t.Violations == 0 {
		return Violation{}, false
	}
	return Violation{
		PC:    t.FirstPC,
		Addr:  t.FirstAddr,
		Size:  t.FirstSize,
		Flags: t.FirstFlags,
	}, true
}

// CheckAccess evaluates one global memory access against t using the exact
// rules of sanpatch_global_memaccess in patch_bounds.cu. It returns true when
// the access is permitted (or t is unarmed) and false when a violation is
// recorded.
func (t *Tracker) CheckAccess(pc, addr uint64, size, flags uint32) bool {
	t.Accesses++
	if t.RangeCount == 0 {
		return true
	}
	n := int(t.RangeCount)
	if n > MaxRanges {
		n = MaxRanges
	}
	end := addr + uint64(size)
	if end >= addr {
		for i := range n {
			if addr >= t.Ranges[i].Lo && end <= t.Ranges[i].Hi {
				return true
			}
		}
	}
	if t.Violations == 0 {
		t.FirstPC = pc
		t.FirstAddr = addr
		t.FirstSize = size
		t.FirstFlags = (flags & 0x00ffffff) | KindGlobalOOB
	}
	t.Violations++
	return false
}

// CheckSharedAccess evaluates one shared-memory access against t.SharedLimit
// using the exact rules of sanpatch_shared_memaccess in patch_bounds.cu.
func (t *Tracker) CheckSharedAccess(pc, offset uint64, size, flags uint32) bool {
	t.SharedAccesses++
	if t.SharedLimit == 0 {
		return true
	}
	end := offset + uint64(size)
	if end >= offset && end <= t.SharedLimit {
		return true
	}
	t.SharedViolations++
	if t.Violations == 0 {
		t.FirstPC = pc
		t.FirstAddr = offset
		t.FirstSize = size
		t.FirstFlags = (flags & 0x00ffffff) | KindSharedOOB
	}
	t.Violations++
	return false
}

// CheckBarrier evaluates one full-CTA warp barrier arrival using the exact
// rules of sanpatch_barrier in patch_bounds.cu.
func (t *Tracker) CheckBarrier(pc uint64, barIndex, activeMask, expectedMask uint32) bool {
	t.BarrierHits++
	if activeMask == expectedMask {
		return true
	}
	t.BarrierDivergences++
	if t.Violations == 0 {
		t.FirstPC = pc
		t.FirstAddr = uint64(activeMask)
		t.FirstSize = expectedMask
		t.FirstFlags = KindBarrierDiverge | (barIndex & 0xff)
	}
	t.Violations++
	return false
}

// Stats summarizes the patching and instrumentation health of an [Oracle].
type Stats struct {
	ModulesPatched int
	PatchErrors    int
	Accesses       uint64
	Violations     uint64
	LastPatchErr   error
}

// ErrLivenessFailed is returned by [CheckLiveness] when instrumentation is
// absent or failed to install.
var ErrLivenessFailed = errors.New("sanpatch: liveness check failed")

// ErrNoTracker is returned by [Oracle.Snapshot] when no active device [Tracker]
// exists for the requested CUDA context (for example before any module load or
// after context destruction / [Oracle.Close]).
var ErrNoTracker = errors.New("sanpatch: no tracker allocated for context")

// CheckLiveness enforces fail-closed instrumentation liveness (Gate 6 Rule 5).
// A worker that ran a warm-up launch with zero patched modules, zero observed
// accesses, or any patch installation error must fail loudly rather than
// scoring inputs unsanitized.
func CheckLiveness(st Stats) error {
	if st.PatchErrors > 0 {
		if st.LastPatchErr != nil {
			return fmt.Errorf("%w: %d patch error(s), last: %v", ErrLivenessFailed, st.PatchErrors, st.LastPatchErr)
		}
		return fmt.Errorf("%w: %d patch error(s)", ErrLivenessFailed, st.PatchErrors)
	}
	if st.ModulesPatched <= 0 {
		return fmt.Errorf("%w: zero modules patched", ErrLivenessFailed)
	}
	if st.Accesses == 0 {
		return fmt.Errorf("%w: zero instrumented accesses observed", ErrLivenessFailed)
	}
	return nil
}

// Config configures an in-process Compute Sanitizer [Oracle].
type Config struct {
	// PatchCubin holds raw cubin ELF bytes compiled with
	// nvcc --cubin --compile-as-tools-patch. If empty, PatchCubinPath is read.
	PatchCubin []byte

	// PatchCubinPath locates a compiled patch cubin on disk when PatchCubin is empty.
	PatchCubinPath string

	// Symbol is the device callback function name to attach. Empty defaults to
	// [DefaultSymbol].
	Symbol string

	// Instruction is the sanitizer instruction class to patch. Zero defaults to
	// [sanitizer.InstructionGlobalMemoryAccess].
	Instruction sanitizer.InstructionId

	// ExtraHooks registers additional instruction callbacks exported by the
	// same patch cubin (for example [SharedAndBarrierHooks]).
	ExtraHooks []Hook

	// ContextLog receives subscription results and process-local context
	// handles from module and launch callbacks. Its Write must not call
	// CUDA. A nil writer disables logging.
	ContextLog io.Writer
}

type ctxState struct {
	mu         sync.Mutex // lock order: o.mu -> cs.mu (never acquire o.mu while holding cs.mu)
	devTracker uintptr
	hostStage  *Tracker // persistent heap staging buffer outliving MemcpyHostToDeviceAsync
	patchesAdd bool
	freed      bool
}

type sanOps struct {
	alloc                 func(ctx driver.Context, size uint) (uintptr, error)
	free                  func(ctx driver.Context, devPtr uintptr) error
	addPatches            func(image unsafe.Pointer, ctx driver.Context) error
	patchInstructions     func(id sanitizer.InstructionId, mod sanitizer.Module, sym string) error
	patchModule           func(mod sanitizer.Module) error
	getStreamHandle       func(ctx driver.Context, stream driver.Stream) (sanitizer.StreamHandle, error)
	streamSync            func(h sanitizer.StreamHandle) error
	memcpyH2DAsync        func(h sanitizer.StreamHandle, dst uintptr, src unsafe.Pointer, count uint) error
	memcpyD2H             func(h sanitizer.StreamHandle, dst unsafe.Pointer, src uintptr, count uint) error
	setLaunchCallbackData func(l sanitizer.LaunchHandle, fn sanitizer.Function, h sanitizer.StreamHandle, userdata uintptr) error
	setCallbackData       func(fn sanitizer.Function, userdata uintptr) error
}

func defaultSanOps() sanOps {
	return sanOps{
		alloc:             sanitizer.Alloc,
		free:              sanitizer.Free,
		addPatches:        sanitizer.AddPatches,
		patchInstructions: sanitizer.PatchInstructions,
		patchModule:       sanitizer.PatchModule,
		getStreamHandle:   sanitizer.GetStreamHandle,
		streamSync: func(h sanitizer.StreamHandle) error {
			return h.Synchronize()
		},
		memcpyH2DAsync: func(h sanitizer.StreamHandle, dst uintptr, src unsafe.Pointer, count uint) error {
			return h.MemcpyHostToDeviceAsync(dst, src, count)
		},
		memcpyD2H: func(h sanitizer.StreamHandle, dst unsafe.Pointer, src uintptr, count uint) error {
			return h.MemcpyDeviceToHost(dst, src, count)
		},
		setLaunchCallbackData: func(l sanitizer.LaunchHandle, fn sanitizer.Function, h sanitizer.StreamHandle, userdata uintptr) error {
			return l.SetCallbackData(fn, h, userdata)
		},
		setCallbackData: sanitizer.SetCallbackData,
	}
}

// Oracle owns the process's single Compute Sanitizer subscription, attaches a
// verified device patch cubin on every module load, stages per-launch legal
// buffer ranges into device memory, and reads back access and violation counts.
//
// Create an Oracle before the process makes its first CUDA call so the
// sanitizer observes context creation and module loads. Launches on a given
// context must be serialized with [Oracle.Snapshot] (at most one in-flight
// launch per context).
type Oracle struct {
	sub         subscription
	cubin       []byte
	info        PatchCubinInfo
	symbol      string
	instruction sanitizer.InstructionId
	extraHooks  []Hook
	ops         sanOps

	contextLog     io.Writer
	contextLogMu   sync.Mutex
	mu             sync.Mutex
	closed         bool
	staged         Tracker
	contexts       map[driver.Context]*ctxState
	modulesPatched int
	patchErrors    int
	lastPatchErr   error
	lastSnapshot   Tracker
}

// Install loads libsanitizer-public.so from the CUDA toolkit, verifies the
// patch cubin via [VerifyPatchCubin] (Control 0), subscribes in-process, and
// enables resource and launch callbacks.
//
// Install must be called before any CUDA context or module is created.
func Install(cfg Config) (*Oracle, error) {
	symbol := cfg.Symbol
	if symbol == "" {
		symbol = DefaultSymbol
	}
	instr := cfg.Instruction
	if instr == 0 {
		instr = sanitizer.InstructionGlobalMemoryAccess
	}

	cubin := cfg.PatchCubin
	if len(cubin) == 0 {
		if cfg.PatchCubinPath == "" {
			return nil, fmt.Errorf("sanpatch: install: PatchCubin or PatchCubinPath is required")
		}
		var err error
		cubin, err = os.ReadFile(cfg.PatchCubinPath)
		if err != nil {
			return nil, fmt.Errorf("sanpatch: install: read cubin %q: %w", cfg.PatchCubinPath, err)
		}
	} else {
		cubin = append([]byte(nil), cubin...)
	}

	syms := make([]string, 0, 1+len(cfg.ExtraHooks))
	syms = append(syms, symbol)
	extraHooks := make([]Hook, len(cfg.ExtraHooks))
	for i, h := range cfg.ExtraHooks {
		if h.Instruction == 0 || h.Symbol == "" {
			return nil, fmt.Errorf("sanpatch: install: extra hook[%d] requires instruction and symbol", i)
		}
		extraHooks[i] = h
		syms = append(syms, h.Symbol)
	}
	info, err := VerifyPatchCubinSymbols(cubin, syms...)
	if err != nil {
		return nil, fmt.Errorf("sanpatch: install: %w", err)
	}

	if err := sanitizer.LoadFromToolkit(); err != nil {
		return nil, fmt.Errorf("sanpatch: install: load sanitizer: %w", err)
	}

	o := &Oracle{
		cubin:       cubin,
		info:        info,
		symbol:      symbol,
		instruction: instr,
		extraHooks:  extraHooks,
		ops:         defaultSanOps(),
		contextLog:  cfg.ContextLog,
		contexts:    make(map[driver.Context]*ctxState),
	}

	if err := o.installSubscription(func() (subscription, error) {
		return sanitizer.SubscribeFunc(o.onCallback, 0)
	}); err != nil {
		return nil, err
	}
	return o, nil
}

type subscription interface {
	EnableDomain(bool, sanitizer.CallbackDomain) error
	Unsubscribe() error
}

func (o *Oracle) installSubscription(subscribe func() (subscription, error)) error {
	sub, err := subscribe()
	o.logSubscriptionResult("subscribe", err)
	if err != nil {
		return fmt.Errorf("sanpatch: install: subscribe: %w", err)
	}
	for _, dom := range []sanitizer.CallbackDomain{sanitizer.CbDomainResource, sanitizer.CbDomainLaunch} {
		err := sub.EnableDomain(true, dom)
		o.logSubscriptionResult("enable-"+dom.String(), err)
		if err != nil {
			_ = sub.Unsubscribe()
			return fmt.Errorf("sanpatch: install: enable domain %v: %w", dom, err)
		}
	}
	o.sub = sub
	return nil
}

func (o *Oracle) logSubscriptionResult(operation string, err error) {
	if o.contextLog == nil {
		return
	}
	o.contextLogMu.Lock()
	defer o.contextLogMu.Unlock()
	switch {
	case err == nil:
		fmt.Fprintf(o.contextLog, "sanpatch operation=%s result=0\n", operation)
	default:
		var result sanitizer.Result
		if errors.As(err, &result) {
			fmt.Fprintf(o.contextLog, "sanpatch operation=%s result=%d error=%q\n", operation, result.Code(), err)
		} else {
			fmt.Fprintf(o.contextLog, "sanpatch operation=%s result=unavailable error=%q\n", operation, err)
		}
	}
}

// Info returns the validated ELF metadata of the installed patch cubin.
func (o *Oracle) Info() PatchCubinInfo { return o.info }

// SetRanges configures the legal device address intervals checked by subsequent
// kernel launches. Pass zero ranges to run an unarmed warm-up launch that still
// increments access counters for [CheckLiveness].
func (o *Oracle) SetRanges(ranges ...Range) error {
	o.mu.Lock()
	defer o.mu.Unlock()
	if err := o.staged.SetRanges(ranges...); err != nil {
		return err
	}
	o.staged.ResetCounters()
	return nil
}

// SetSharedLimit configures the legal CTA shared-memory window [0, bytes)
// checked by [SharedSymbol] on subsequent launches. Passing 0 leaves shared
// bounds unarmed.
func (o *Oracle) SetSharedLimit(bytes uint64) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.staged.SetSharedLimit(bytes)
	o.staged.ResetCounters()
}

// Snapshot synchronizes stream and reads back the device [Tracker] for ctx.
// Launches on ctx must be serialized with Snapshot. If no active tracker exists
// for ctx (before module load or after context destruction / [Oracle.Close]),
// Snapshot returns an error wrapping [ErrNoTracker].
func (o *Oracle) Snapshot(ctx driver.Context, stream driver.Stream) (Tracker, error) {
	o.mu.Lock()
	cs := o.contexts[ctx]
	if cs == nil {
		patchErr := o.lastPatchErr
		o.mu.Unlock()
		if patchErr != nil {
			return Tracker{}, fmt.Errorf("sanpatch: snapshot: %w (patch error: %v)", ErrNoTracker, patchErr)
		}
		return Tracker{}, fmt.Errorf("sanpatch: snapshot: %w", ErrNoTracker)
	}
	// Hand-over-hand lock (o.mu -> cs.mu) prevents context destruction or Close
	// from freeing cs.devTracker while Synchronize / MemcpyDeviceToHost runs.
	cs.mu.Lock()
	o.mu.Unlock()

	if cs.freed || cs.devTracker == 0 {
		cs.mu.Unlock()
		return Tracker{}, fmt.Errorf("sanpatch: snapshot: %w", ErrNoTracker)
	}
	devPtr := cs.devTracker

	hStream, err := o.ops.getStreamHandle(ctx, stream)
	if err != nil {
		cs.mu.Unlock()
		return Tracker{}, fmt.Errorf("sanpatch: snapshot: stream handle: %w", err)
	}
	if err := o.ops.streamSync(hStream); err != nil {
		cs.mu.Unlock()
		return Tracker{}, fmt.Errorf("sanpatch: snapshot: stream sync: %w", err)
	}
	var snap Tracker
	if err := o.ops.memcpyD2H(hStream, unsafe.Pointer(&snap), devPtr, uint(unsafe.Sizeof(snap))); err != nil {
		cs.mu.Unlock()
		return Tracker{}, fmt.Errorf("sanpatch: snapshot: memcpy device to host: %w", err)
	}
	cs.mu.Unlock()

	o.mu.Lock()
	o.lastSnapshot = snap
	o.mu.Unlock()
	return snap, nil
}

// Stats returns the current patching and instrumentation health snapshot.
func (o *Oracle) Stats() Stats {
	o.mu.Lock()
	defer o.mu.Unlock()
	return Stats{
		ModulesPatched: o.modulesPatched,
		PatchErrors:    o.patchErrors,
		Accesses:       o.lastSnapshot.Accesses,
		Violations:     o.lastSnapshot.Violations,
		LastPatchErr:   o.lastPatchErr,
	}
}

// Close unsubscribes from Compute Sanitizer and frees device trackers after
// waiting for any in-flight [Oracle.Snapshot] or launch staging to finish.
func (o *Oracle) Close() error {
	o.mu.Lock()
	if o.closed {
		o.mu.Unlock()
		return nil
	}
	o.closed = true
	sub := o.sub
	ctxs := o.contexts
	o.contexts = nil
	o.mu.Unlock()

	var firstErr error
	if sub != nil {
		if err := sub.Unsubscribe(); err != nil {
			firstErr = err
		}
	}
	for cuCtx, cs := range ctxs {
		if cs == nil {
			continue
		}
		if err := o.freeCtxState(cuCtx, cs); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func (o *Oracle) freeCtxState(cuCtx driver.Context, cs *ctxState) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if cs.freed || cs.devTracker == 0 {
		cs.freed = true
		cs.devTracker = 0
		cs.hostStage = nil
		return nil
	}
	devPtr := cs.devTracker
	cs.freed = true
	cs.devTracker = 0
	cs.hostStage = nil
	return o.ops.free(cuCtx, devPtr)
}

func (o *Oracle) recordPatchErr(err error) {
	o.mu.Lock()
	o.patchErrors++
	o.lastPatchErr = err
	o.mu.Unlock()
}

func (o *Oracle) onCallback(_ uintptr, domain sanitizer.CallbackDomain, cbid uint32, cbdata unsafe.Pointer) {
	if cbdata == nil {
		return
	}
	switch domain {
	case sanitizer.CbDomainResource:
		o.onResource(sanitizer.CallbackIdResource(cbid), cbdata)
	case sanitizer.CbDomainLaunch:
		o.onLaunch(sanitizer.CallbackIdLaunch(cbid), cbdata)
	}
}

func (o *Oracle) logContext(event string, ctx driver.Context) {
	if o.contextLog == nil {
		return
	}
	o.contextLogMu.Lock()
	defer o.contextLogMu.Unlock()
	_, _ = fmt.Fprintf(o.contextLog, "sanpatch callback=%s context=%#x\n", event, uintptr(ctx))
}

func (o *Oracle) onResource(cbid sanitizer.CallbackIdResource, cbdata unsafe.Pointer) {
	switch cbid {
	case sanitizer.CbidResourceContextDestroyStarting:
		cd := (*sanitizer.ResourceContextData)(cbdata)
		o.logContext("context-destroy-starting", cd.Context)
		o.mu.Lock()
		cs := o.contexts[cd.Context]
		delete(o.contexts, cd.Context)
		o.mu.Unlock()
		if cs != nil {
			_ = o.freeCtxState(cd.Context, cs)
		}
		return
	case sanitizer.CbidResourceModuleLoaded:
	default:
		return
	}
	md := (*sanitizer.ResourceModuleData)(cbdata)
	o.logContext("module-loaded", md.Context)

	o.mu.Lock()
	if o.closed {
		o.mu.Unlock()
		return
	}
	cs := o.contexts[md.Context]
	if cs == nil {
		cs = &ctxState{hostStage: new(Tracker)}
		o.contexts[md.Context] = cs
	}
	cs.mu.Lock()
	o.mu.Unlock()

	if cs.freed {
		cs.mu.Unlock()
		return
	}

	if cs.devTracker == 0 {
		o.logContext("tracker-alloc-begin", md.Context)
		devPtr, err := o.ops.alloc(md.Context, uint(unsafe.Sizeof(Tracker{})))
		if err != nil {
			o.logContext("tracker-alloc-error", md.Context)
			cs.mu.Unlock()
			o.recordPatchErr(fmt.Errorf("alloc tracker: %w", err))
			return
		}
		cs.devTracker = devPtr
		o.logContext("tracker-alloc-return", md.Context)
	}

	if !cs.patchesAdd {
		if err := o.ops.addPatches(unsafe.Pointer(&o.cubin[0]), md.Context); err != nil {
			runtime.KeepAlive(o.cubin)
			cs.mu.Unlock()
			o.recordPatchErr(fmt.Errorf("add patches (sm_%d): %w", o.info.Arch, err))
			return
		}
		runtime.KeepAlive(o.cubin)
		cs.patchesAdd = true
	}

	if err := o.ops.patchInstructions(o.instruction, md.Module, o.symbol); err != nil {
		cs.mu.Unlock()
		o.recordPatchErr(fmt.Errorf("patch instructions %q: %w", o.symbol, err))
		return
	}
	for _, h := range o.extraHooks {
		if err := o.ops.patchInstructions(h.Instruction, md.Module, h.Symbol); err != nil {
			cs.mu.Unlock()
			o.recordPatchErr(fmt.Errorf("patch instructions %q: %w", h.Symbol, err))
			return
		}
	}
	if err := o.ops.patchModule(md.Module); err != nil {
		cs.mu.Unlock()
		o.recordPatchErr(fmt.Errorf("patch module: %w", err))
		return
	}
	cs.mu.Unlock()

	o.mu.Lock()
	o.modulesPatched++
	o.mu.Unlock()
}

func (o *Oracle) onLaunch(cbid sanitizer.CallbackIdLaunch, cbdata unsafe.Pointer) {
	if cbid != sanitizer.CbidLaunchBegin {
		return
	}
	ld := (*sanitizer.LaunchData)(cbdata)
	o.logContext("launch-begin", ld.Context)
	o.logContext("launch-api", ld.ApiContext)

	o.mu.Lock()
	if o.closed {
		o.mu.Unlock()
		return
	}
	cs := o.contexts[ld.Context]
	if cs == nil {
		o.mu.Unlock()
		return
	}
	staged := o.staged
	staged.ResetCounters()
	// Hand-over-hand lock (o.mu -> cs.mu) guarantees cs.devTracker and
	// cs.hostStage stay alive across H2D staging and callback binding.
	cs.mu.Lock()
	o.mu.Unlock()

	if cs.freed || cs.devTracker == 0 || cs.hostStage == nil {
		cs.mu.Unlock()
		return
	}
	devPtr := cs.devTracker
	*cs.hostStage = staged

	hStream := ld.HStream
	if hStream == 0 {
		var err error
		hStream, err = o.ops.getStreamHandle(ld.Context, ld.Stream)
		if err != nil {
			cs.mu.Unlock()
			o.recordPatchErr(fmt.Errorf("resolve launch stream handle: %w", err))
			return
		}
	}
	if hStream == 0 {
		cs.mu.Unlock()
		o.recordPatchErr(fmt.Errorf("resolve launch stream handle: zero handle"))
		return
	}
	if err := o.ops.memcpyH2DAsync(hStream, devPtr, unsafe.Pointer(cs.hostStage), uint(unsafe.Sizeof(*cs.hostStage))); err != nil {
		cs.mu.Unlock()
		o.recordPatchErr(fmt.Errorf("stage tracker: %w", err))
		return
	}

	if ld.HLaunch != 0 {
		if err := o.ops.setLaunchCallbackData(ld.HLaunch, ld.Function, hStream, devPtr); err == nil {
			cs.mu.Unlock()
			return
		}
	}
	if err := o.ops.setCallbackData(ld.Function, devPtr); err != nil {
		cs.mu.Unlock()
		o.recordPatchErr(fmt.Errorf("set callback data: %w", err))
		return
	}
	cs.mu.Unlock()
}

// CompilePatchCubin compiles [BoundsPatchSource] with nvcc for arch (for
// example "sm_121a" or "sm_86") using --cubin --compile-as-tools-patch, runs
// [VerifyPatchCubin] (Control 0), and returns the verified cubin bytes.
//
// Raw --cubin is used rather than --fatbin because arch-specific suffixes such
// as sm_121a are rejected inside fatbin wrappers by sanitizerAddPatches.
func CompilePatchCubin(ctx context.Context, nvcc, arch, dir string) ([]byte, PatchCubinInfo, error) {
	if nvcc == "" {
		return nil, PatchCubinInfo{}, fmt.Errorf("sanpatch: compile patch cubin: nvcc path is required")
	}
	if arch == "" {
		return nil, PatchCubinInfo{}, fmt.Errorf("sanpatch: compile patch cubin: target arch is required")
	}
	incDir, err := findSanitizerIncludeDir(nvcc)
	if err != nil {
		return nil, PatchCubinInfo{}, fmt.Errorf("sanpatch: compile patch cubin: %w", err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, PatchCubinInfo{}, fmt.Errorf("sanpatch: compile patch cubin: mkdir %s: %w", dir, err)
	}
	srcPath := filepath.Join(dir, "patch_bounds.cu")
	if err := os.WriteFile(srcPath, []byte(BoundsPatchSource), 0o644); err != nil {
		return nil, PatchCubinInfo{}, fmt.Errorf("sanpatch: compile patch cubin: write source: %w", err)
	}
	outPath := filepath.Join(dir, fmt.Sprintf("patch_bounds_%s.cubin", arch))
	cmd := exec.CommandContext(ctx, nvcc,
		"-arch="+arch,
		"--cubin",
		"--compile-as-tools-patch",
		"-I"+incDir,
		"-o", outPath,
		srcPath,
	)
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, PatchCubinInfo{}, fmt.Errorf("sanpatch: nvcc %s: %w\n%s", arch, err, strings.TrimSpace(string(out)))
	}
	cubin, err := os.ReadFile(outPath)
	if err != nil {
		return nil, PatchCubinInfo{}, fmt.Errorf("sanpatch: read compiled cubin: %w", err)
	}
	info, err := VerifyPatchCubin(cubin, DefaultSymbol)
	if err != nil {
		return nil, info, err
	}
	return cubin, info, nil
}

func findSanitizerIncludeDir(nvcc string) (string, error) {
	var candidates []string
	if nvcc != "" {
		binDir := filepath.Dir(nvcc)
		root := filepath.Dir(binDir)
		candidates = append(candidates, filepath.Join(root, "compute-sanitizer", "include"))
	}
	for _, env := range []string{"CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"} {
		if v := os.Getenv(env); v != "" {
			candidates = append(candidates, filepath.Join(v, "compute-sanitizer", "include"))
		}
	}
	for _, root := range []string{"/usr/local/cuda", "/usr/local/cuda-13", "/usr/local/cuda-12", "/opt/cuda"} {
		candidates = append(candidates, filepath.Join(root, "compute-sanitizer", "include"))
	}
	for _, dir := range candidates {
		if _, err := os.Stat(filepath.Join(dir, "sanitizer_patching.h")); err == nil {
			return dir, nil
		}
	}
	return "", fmt.Errorf("sanitizer_patching.h not found near %q or standard CUDA roots", nvcc)
}
