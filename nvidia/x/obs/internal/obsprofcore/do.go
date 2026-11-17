package obsprofcore

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"runtime"
	"runtime/pprof"
	"sort"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cuda/nvtx"
)

var nextCorrID uint64

var pushExternalID = cupti.ActivityPushExternalCorrelationId
var popExternalID = cupti.ActivityPopExternalCorrelationId

// Correlation dispositions. A reader must never have to infer from an absent
// external-correlation record whether correlation was asked for, was refused,
// or simply found nothing to correlate.
const (
	// CorrelationOff means Do pushes no external correlation ID. This is the
	// default: the first push loads libcupti into the process, which a
	// labelling helper must not do uninvited.
	CorrelationOff = "off"
	// CorrelationPushing means every region so far pushed and popped its ID.
	CorrelationPushing = "pushing"
	// CorrelationUnavailable means correlation was enabled but libcupti or
	// the external-correlation symbols are not callable in this process.
	CorrelationUnavailable = "unavailable"
	// CorrelationPushFailed means CUPTI rejected a push.
	CorrelationPushFailed = "push_failed"
	// CorrelationPopMismatch means a pop returned an ID other than the one
	// this region pushed, so the per-thread stack was not the one entered.
	CorrelationPopMismatch = "pop_mismatch"
)

// correlationKind is the namespace Do pushes into, or Invalid when correlation
// is off. It is read on every region, so it is atomic rather than mutex-guarded.
var correlationKind atomic.Int32

// correlationDisposition holds one of the Correlation* constants. It only ever
// moves away from CorrelationPushing: a failure is sticky, because a reader
// asking after the fact needs to know a push failed, not that the last one
// happened to succeed.
var correlationDisposition atomic.Value

// Correlate makes Do push id onto the calling thread's CUPTI external
// correlation stack for kind, so that every CUPTI activity recorded inside the
// region is preceded by an ActivityExternalCorrelation record naming it. That
// is what lets [LabelExternal] label a kernel with the Go region it was
// launched from.
//
// It is opt-in because the first push loads libcupti into the process. Passing
// [cupti.ExternalCorrelationKindInvalid] turns correlation back off.
//
// Custom0 is the conventional namespace for a first-party framework, and is
// what CUDAPROF_CORRELATE selects. A target that also pushes another framework's
// scopes -- PyTorch uses Custom0 and Custom1 -- publishes two namespaces, and a
// consumer joins only the lowest-numbered one; the capture reports the rest as
// unjoined rather than as work nothing was pushed for.
//
// Correlate is safe to call from any goroutine, but a region already running
// keeps the kind it entered with.
func Correlate(kind cupti.ExternalCorrelationKind) {
	correlationKind.Store(int32(kind))
	if kind == cupti.ExternalCorrelationKindInvalid {
		correlationDisposition.Store(CorrelationOff)
		return
	}
	correlationDisposition.Store(CorrelationPushing)
}

// CorrelationDisposition reports whether Do is pushing external correlation
// IDs, and if not, why. It returns one of the Correlation* constants.
func CorrelationDisposition() string {
	d, _ := correlationDisposition.Load().(string)
	if d == "" {
		return CorrelationOff
	}
	return d
}

// failCorrelation records a sticky failure. The kind is left in place so a
// caller can see what was attempted.
func failCorrelation(d string) { correlationDisposition.Store(d) }

func init() {
	correlationDisposition.Store(CorrelationOff)
	// CUDAPROF_CORRELATE lets a capture enable correlation in a target whose
	// source does not call Correlate, which is the whole injected-agent path:
	// the agent is preloaded by the launcher, not linked by the program.
	if v := os.Getenv("CUDAPROF_CORRELATE"); v != "" && v != "0" {
		Correlate(cupti.ExternalCorrelationKindCustom0)
	}
}

// Do calls f with a context containing labels, brackets the call with an NVTX
// range when NVTX is available, and pushes a CUPTI external correlation ID for
// the region when [Correlate] has enabled it. Recorded GPU observations inherit
// labels only when the caller passes the labeled context to the recording method.
//
// When correlation is enabled via [Correlate], Do captures the host Go call stack
// at the Do call site once using [runtime.Callers] and keys it by the pushed external
// correlation ID. Granularity: the stack is the stack of the Do call site (not
// per-launch); all device activities launched within f inherit this call site stack
// when joined by exact external correlation ID.
//
// Both brackets are per-thread: NVTX range nesting and the CUPTI external
// correlation stack belong to the calling OS thread, and CUPTI attributes an ID
// only to activities launched from the thread holding it. A goroutine may move
// between OS threads at any preemption point, which would pop a stack it never
// pushed and leave launches from the new thread uncorrelated. So Do pins the
// goroutine with [runtime.LockOSThread] for the duration of f whenever it has
// pushed something thread-local, in the same way [x/cuda.Context.Run] does. A
// Do with neither bracket active does not pin and costs nothing beyond
// [pprof.Do].
func Do(ctx context.Context, labels pprof.LabelSet, f func(ctx context.Context)) {
	do(ctx, labels, f)
}

// DoID calls Do and returns the external ID when the CUPTI push succeeds.
// It returns zero when correlation is off or the push fails.
func DoID(ctx context.Context, labels pprof.LabelSet, f func(ctx context.Context)) uint64 {
	return do(ctx, labels, f)
}

func do(ctx context.Context, labels pprof.LabelSet, f func(ctx context.Context)) uint64 {
	leave := enterStack("scope_entry", 4)
	defer leave()
	var externalID uint64
	pprof.Do(ctx, labels, func(labeledCtx context.Context) {
		corrID := atomic.AddUint64(&nextCorrID, 1)
		entered := pushCorrelation(labeledCtx, corrID)
		if entered.cupti {
			externalID = corrID
		}
		if entered.pinned {
			defer runtime.UnlockOSThread()
		}
		defer popCorrelation(corrID, entered)

		f(labeledCtx)
	})
	return externalID
}

// Labels returns a pprof.LabelSet for the given key/value pairs.
func Labels(args ...string) pprof.LabelSet {
	return pprof.Labels(args...)
}

// Label returns a copy of ctx in which the pprof label with the given key is set to value.
func Label(ctx context.Context, key, value string) context.Context {
	return pprof.WithLabels(ctx, pprof.Labels(key, value))
}

const maxCallstackFrames = 64

// ExternalStacksEnv names the target-side file used to retain stacks outside
// the target heap for controller ingestion.
const ExternalStacksEnv = "CUDAPROF_EXTERNAL_STACKS"

var (
	externalStacksMu    sync.RWMutex
	externalStacks      = make(map[externalStackKey][][]string)
	externalStackBudget = 4096
	externalStackCount  int
	externalStackLosses uint64

	externalLabelsMu    sync.RWMutex
	externalLabels      = make(map[externalStackKey]map[string]string)
	externalLabelBudget = 4096
	externalLabelCount  int
	externalLabelLosses uint64

	activeExternalMu    sync.RWMutex
	activeExternalStack = make(map[cupti.ExternalCorrelationKind][]uint64)
)

type externalStackKey struct {
	kind cupti.ExternalCorrelationKind
	id   uint64
}

// ExternalStack returns the captured stack in the custom0 correlation namespace.
func ExternalStack(id uint64) ([]string, bool) {
	return ExternalStackKind(cupti.ExternalCorrelationKindCustom0, id)
}

// RecordExternalStack records a stack in the custom0 correlation namespace.
func RecordExternalStack(id uint64, stack []string) {
	RecordExternalStackKind(cupti.ExternalCorrelationKindCustom0, id, stack)
}

// ExternalStackKind returns the captured Go call stack for the given external kind and ID,
// or false if no stack was recorded.
// Granularity: the stack is the stack of the Do call site (not per-launch).
func ExternalStackKind(kind cupti.ExternalCorrelationKind, id uint64) ([]string, bool) {
	externalStacksMu.RLock()
	defer externalStacksMu.RUnlock()
	stacks := externalStacks[externalStackKey{kind: kind, id: id}]
	if len(stacks) == 0 {
		return nil, false
	}
	stack := stacks[0]
	res := make([]string, len(stack))
	copy(res, stack)
	return res, true
}

// RecordExternalStackKind records a call stack for the given external correlation ID.
// The caller selects the external kind and ID namespace for one capture by
// setting CUDAPROF_EXTERNAL_STACKS before starting the target. Changing the
// variable during a capture splits records across sidecars.
// Granularity: the stack is the stack of the Do call site (not per-launch).
func RecordExternalStackKind(kind cupti.ExternalCorrelationKind, id uint64, stack []string) bool {
	if id == 0 || stack == nil {
		return false
	}
	externalStacksMu.Lock()
	defer externalStacksMu.Unlock()
	if !validExternalStackFrames(stack) {
		externalStackLosses++
		_ = appendExternalStackLoss(externalStackLosses)
		return false
	}
	key := externalStackKey{kind: kind, id: id}
	for _, existing := range externalStacks[key] {
		if equalCallstack(existing, stack) {
			return true
		}
	}
	if externalStackBudget <= 0 || externalStackCount >= externalStackBudget {
		externalStackLosses++
		_ = appendExternalStackLoss(externalStackLosses)
		return false
	}
	s := make([]string, len(stack))
	copy(s, stack)
	record := ExternalStackRecord{ExternalKind: uint32(kind), ExternalID: id, Frames: s}
	if err := appendExternalStackRecord(record, externalStackLosses); err != nil {
		externalStackLosses++
		_ = appendExternalStackLoss(externalStackLosses)
		return false
	}
	externalStacks[key] = append(externalStacks[key], s)
	externalStackCount++
	return true
}

func validExternalStackFrames(stack []string) bool {
	if len(stack) == 0 || len(stack) > maxCallstackFrames+1 {
		return false
	}
	var size int
	for _, frame := range stack {
		if frame == "" || len(frame) > 4096 {
			return false
		}
		size += len(frame)
		if size > 8192 {
			return false
		}
	}
	return true
}

// ResetExternalStacks clears all captured external call stacks.
func ResetExternalStacks() {
	externalStacksMu.Lock()
	defer externalStacksMu.Unlock()
	closeExternalStackSidecar()
	externalStacks = make(map[externalStackKey][][]string)
	externalStackCount = 0
	externalStackLosses = 0
}

// ExternalStackLosses reports stacks that were not retained after the budget filled.
func ExternalStackLosses() uint64 {
	externalStacksMu.RLock()
	defer externalStacksMu.RUnlock()
	return externalStackLosses
}

// ExternalStacksSnapshot returns a copy of all captured call stacks for kind,
// keyed by external correlation ID.
func ExternalStacksSnapshot(kind cupti.ExternalCorrelationKind) map[uint64][]string {
	externalStacksMu.RLock()
	defer externalStacksMu.RUnlock()
	out := make(map[uint64][]string)
	for key, stacks := range externalStacks {
		if key.kind != kind || len(stacks) == 0 {
			continue
		}
		cp := make([]string, len(stacks[0]))
		copy(cp, stacks[0])
		out[key.id] = cp
	}
	return out
}

// ExternalLabels returns the captured pprof label map in the custom0 correlation
// namespace for id, or false if no labels were recorded.
func ExternalLabels(id uint64) (map[string]string, bool) {
	return ExternalLabelsKind(cupti.ExternalCorrelationKindCustom0, id)
}

// ExternalLabelsKind returns the captured pprof label map for the given external
// kind and ID, or false if no labels were recorded.
func ExternalLabelsKind(kind cupti.ExternalCorrelationKind, id uint64) (map[string]string, bool) {
	externalLabelsMu.RLock()
	defer externalLabelsMu.RUnlock()
	labels, ok := externalLabels[externalStackKey{kind: kind, id: id}]
	if !ok || len(labels) == 0 {
		return nil, false
	}
	res := make(map[string]string, len(labels))
	for k, v := range labels {
		res[k] = v
	}
	return res, true
}

// RecordExternalLabels records a pprof label map in the custom0 correlation namespace.
func RecordExternalLabels(id uint64, labels map[string]string) bool {
	return RecordExternalLabelsKind(cupti.ExternalCorrelationKindCustom0, id, labels)
}

// RecordExternalLabelsKind records a pprof label map for the given external
// correlation kind and ID.
func RecordExternalLabelsKind(kind cupti.ExternalCorrelationKind, id uint64, labels map[string]string) bool {
	if id == 0 || len(labels) == 0 {
		return false
	}
	externalLabelsMu.Lock()
	defer externalLabelsMu.Unlock()
	key := externalStackKey{kind: kind, id: id}
	if _, exists := externalLabels[key]; !exists {
		if externalLabelBudget <= 0 || externalLabelCount >= externalLabelBudget {
			externalLabelLosses++
			return false
		}
		externalLabelCount++
	}
	cp := make(map[string]string, len(labels))
	for k, v := range labels {
		cp[k] = v
	}
	externalLabels[key] = cp
	return true
}

// ExternalLabelsSnapshot returns a copy of all captured label maps for kind,
// keyed by external correlation ID.
func ExternalLabelsSnapshot(kind cupti.ExternalCorrelationKind) map[uint64]map[string]string {
	externalLabelsMu.RLock()
	defer externalLabelsMu.RUnlock()
	out := make(map[uint64]map[string]string)
	for key, labels := range externalLabels {
		if key.kind != kind || len(labels) == 0 {
			continue
		}
		cp := make(map[string]string, len(labels))
		for k, v := range labels {
			cp[k] = v
		}
		out[key.id] = cp
	}
	return out
}

// ResetExternalLabels clears all captured external correlation label maps.
func ResetExternalLabels() {
	externalLabelsMu.Lock()
	defer externalLabelsMu.Unlock()
	externalLabels = make(map[externalStackKey]map[string]string)
	externalLabelCount = 0
	externalLabelLosses = 0
}

// ExternalLabelLosses reports label maps that were not retained after the budget filled.
func ExternalLabelLosses() uint64 {
	externalLabelsMu.RLock()
	defer externalLabelsMu.RUnlock()
	return externalLabelLosses
}

// ActiveExternalID returns the innermost external correlation ID currently
// pushed for kind, or false if no Do scope is active for kind.
func ActiveExternalID(kind cupti.ExternalCorrelationKind) (uint64, bool) {
	activeExternalMu.RLock()
	defer activeExternalMu.RUnlock()
	stack := activeExternalStack[kind]
	if len(stack) == 0 {
		return 0, false
	}
	return stack[len(stack)-1], true
}

func pushActiveExternalID(kind cupti.ExternalCorrelationKind, id uint64) {
	if id == 0 {
		return
	}
	activeExternalMu.Lock()
	activeExternalStack[kind] = append(activeExternalStack[kind], id)
	activeExternalMu.Unlock()
}

func popActiveExternalID(kind cupti.ExternalCorrelationKind, id uint64) {
	activeExternalMu.Lock()
	stack := activeExternalStack[kind]
	for i := len(stack) - 1; i >= 0; i-- {
		if stack[i] == id {
			activeExternalStack[kind] = append(stack[:i], stack[i+1:]...)
			break
		}
	}
	activeExternalMu.Unlock()
}

func captureCallerLabels(ctx context.Context, kind cupti.ExternalCorrelationKind, id uint64) {
	if ctx == nil {
		return
	}
	var m map[string]string
	pprof.ForLabels(ctx, func(key, value string) bool {
		if m == nil {
			m = make(map[string]string, 4)
		}
		m[key] = value
		return true
	})
	if len(m) == 0 {
		return
	}
	RecordExternalLabelsKind(kind, id, m)
}

// ExternalStackRecord associates a Do call-site stack with one CUPTI external
// correlation namespace and ID.
type ExternalStackRecord struct {
	ExternalKind uint32   `json:"external_kind"`
	ExternalID   uint64   `json:"external_id"`
	Process      uint64   `json:"process,omitempty"`
	Frames       []string `json:"frames"`
}

// ExternalStackTable is the bounded, portable sidecar written next to a capture journal.
type ExternalStackTable struct {
	Version int    `json:"version"`
	Losses  uint64 `json:"losses"`
	// LossesLowerBound distinguishes checkpointed sidecar counts from the
	// exact in-memory count returned by WriteExternalStackTable.
	LossesLowerBound bool `json:"losses_lower_bound,omitempty"`
	// DiscardedRecords counts sidecar rows or trailing fragments discarded by
	// the controller. It is not a count of proven lost call stacks. A bounded
	// file omission may contain more records than the reported lower bound.
	DiscardedRecords           uint64                `json:"discarded_records,omitempty"`
	DiscardedRecordsLowerBound bool                  `json:"discarded_records_lower_bound,omitempty"`
	Stacks                     []ExternalStackRecord `json:"stacks"`
}

// WriteExternalStackTable writes the retained stacks in deterministic JSON.
// A capture can attach the table next to its CUPTI journal.
func WriteExternalStackTable(w io.Writer) error {
	if w == nil {
		return fmt.Errorf("cudaprof: nil external stack table writer")
	}
	externalStacksMu.RLock()
	table := ExternalStackTable{Version: 1, Losses: externalStackLosses, Stacks: make([]ExternalStackRecord, 0, externalStackCount)}
	for key, stacks := range externalStacks {
		for _, frames := range stacks {
			copied := append([]string(nil), frames...)
			table.Stacks = append(table.Stacks, ExternalStackRecord{ExternalKind: uint32(key.kind), ExternalID: key.id, Frames: copied})
		}
	}
	externalStacksMu.RUnlock()
	sort.Slice(table.Stacks, func(i, j int) bool {
		if table.Stacks[i].ExternalKind == table.Stacks[j].ExternalKind {
			if table.Stacks[i].ExternalID != table.Stacks[j].ExternalID {
				return table.Stacks[i].ExternalID < table.Stacks[j].ExternalID
			}
			return compareCallstacks(table.Stacks[i].Frames, table.Stacks[j].Frames) < 0
		}
		return table.Stacks[i].ExternalKind < table.Stacks[j].ExternalKind
	})
	if err := json.NewEncoder(w).Encode(table); err != nil {
		return fmt.Errorf("cudaprof: write external stack table: %w", err)
	}
	return nil
}

func equalCallstack(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func compareCallstacks(a, b []string) int {
	for i := 0; i < len(a) && i < len(b); i++ {
		if cmp := strings.Compare(a[i], b[i]); cmp != 0 {
			return cmp
		}
	}
	return len(a) - len(b)
}

func captureCallerStack(kind cupti.ExternalCorrelationKind, id uint64) {
	if !externalStackBudgetAvailable() {
		recordExternalStackLoss()
		return
	}
	var rpc [maxCallstackFrames + 1]uintptr
	n := runtime.Callers(2, rpc[:])
	if n == 0 {
		return
	}
	RecordExternalStackKind(kind, id, formatCallstack(rpc[:n]))
}

func formatCallstack(pcs []uintptr) []string {
	truncated := len(pcs) > maxCallstackFrames
	if len(pcs) > maxCallstackFrames {
		pcs = pcs[:maxCallstackFrames]
	}
	frames := runtime.CallersFrames(pcs)
	var leafToRoot []string
	for {
		frame, more := frames.Next()
		if frame.Function != "" {
			leafToRoot = append(leafToRoot, frame.Function)
		}
		if !more {
			break
		}
	}
	var filtered []string
	for _, fn := range leafToRoot {
		if strings.HasPrefix(fn, "github.com/tmc/lib/nvidia/x/cudaprof.Do") ||
			strings.HasPrefix(fn, "github.com/tmc/lib/nvidia/x/cudaprof.do") ||
			strings.HasPrefix(fn, "github.com/tmc/lib/nvidia/x/cudaprof.pushCorrelation") ||
			strings.HasPrefix(fn, "github.com/tmc/lib/nvidia/x/cudaprof.captureCallerStack") ||
			strings.HasPrefix(fn, "github.com/tmc/lib/nvidia/x/obs/cudaprof.Do") ||
			strings.HasPrefix(fn, "github.com/tmc/lib/nvidia/x/obs/cudaprof.do") ||
			strings.HasPrefix(fn, "github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore.Do") ||
			strings.HasPrefix(fn, "github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore.do") ||
			strings.HasPrefix(fn, "github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore.pushCorrelation") ||
			strings.HasPrefix(fn, "github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore.captureCallerStack") ||
			strings.HasPrefix(fn, "runtime/pprof.Do") {
			continue
		}
		filtered = append(filtered, fn)
	}
	if len(filtered) == 0 {
		filtered = leafToRoot
	}
	// Folded stack format uses root-first ordering (ancestor;...;leaf).
	rootToLeaf := make([]string, len(filtered))
	for i, fn := range filtered {
		rootToLeaf[len(filtered)-1-i] = fn
	}
	if truncated && len(rootToLeaf) != 0 {
		rootToLeaf = append([]string{"[truncated]"}, rootToLeaf...)
	}
	return rootToLeaf
}

func externalStackBudgetAvailable() bool {
	externalStacksMu.RLock()
	defer externalStacksMu.RUnlock()
	return externalStackBudget > 0 && externalStackCount < externalStackBudget
}

func recordExternalStackLoss() {
	externalStacksMu.Lock()
	defer externalStacksMu.Unlock()
	externalStackLosses++
	_ = appendExternalStackLoss(externalStackLosses)
}

// regionBrackets records what a region actually entered, so its exit unwinds
// exactly that and no more. It travels on the stack from push to pop rather
// than through package state, because a nested Do may enter a different set
// than its parent and two goroutines hold different regions concurrently.
type regionBrackets struct {
	pinned, nvtx, cupti bool
	kind                cupti.ExternalCorrelationKind
}

// pushCorrelation enters the region's thread-local brackets and reports which
// it entered. It pins before pushing anything, so no bracket can be entered on
// one thread and left on another.
func pushCorrelation(ctx context.Context, id uint64) (entered regionBrackets) {
	wantNVTX := nvtx.Enabled()
	kind := cupti.ExternalCorrelationKind(correlationKind.Load())
	wantCUPTI := kind != cupti.ExternalCorrelationKindInvalid
	if !wantNVTX && !wantCUPTI {
		return entered
	}
	runtime.LockOSThread()
	entered.pinned = true
	if wantNVTX {
		var parts []string
		pprof.ForLabels(ctx, func(key, value string) bool {
			parts = append(parts, key+"="+value)
			return true
		})
		msg := "cudaprof.Do"
		if len(parts) > 0 {
			msg += " (" + strings.Join(parts, ", ") + ")"
		}
		nvtx.RangePush(msg)
		entered.nvtx = true
	}
	if wantCUPTI {
		// A push that fails is recorded rather than retried: the symbol is
		// either callable in this process or it is not, and a region that
		// silently skipped its push would be indistinguishable from one whose
		// kernels the framework never scoped.
		if err := pushExternalID(kind, id); err != nil {
			if _, ok := err.(*cupti.SymbolError); ok || !cupti.Loaded() {
				failCorrelation(CorrelationUnavailable)
			} else {
				failCorrelation(CorrelationPushFailed)
			}
		} else {
			entered.cupti = true
			entered.kind = kind
			captureCallerStack(kind, id)
			captureCallerLabels(ctx, kind, id)
			pushActiveExternalID(kind, id)
		}
	}
	return entered
}

// popCorrelation leaves exactly the brackets pushCorrelation entered, in
// reverse order. The popped correlation ID is checked against the one this
// region pushed: CUPTI pops the calling thread's stack, so a mismatch means the
// region left on a thread other than the one it entered, and every activity
// recorded since is attributed to the wrong scope.
func popCorrelation(id uint64, entered regionBrackets) {
	if entered.cupti {
		popActiveExternalID(entered.kind, id)
		got, err := popExternalID(entered.kind)
		switch {
		case err != nil:
			failCorrelation(CorrelationPushFailed)
		case got != id:
			failCorrelation(CorrelationPopMismatch)
		}
	}
	if entered.nvtx {
		nvtx.RangePop()
	}
}

// CurrentCorrelationKind returns the currently configured external correlation kind.
func CurrentCorrelationKind() cupti.ExternalCorrelationKind {
	return cupti.ExternalCorrelationKind(correlationKind.Load())
}

// SwapCorrelationHooksForTest swaps pushExternalID/popExternalID for package tests.
func SwapCorrelationHooksForTest(push func(cupti.ExternalCorrelationKind, uint64) error, pop func(cupti.ExternalCorrelationKind) (uint64, error)) func() {
	oldPush, oldPop := pushExternalID, popExternalID
	pushExternalID, popExternalID = push, pop
	return func() { pushExternalID, popExternalID = oldPush, oldPop }
}

// SwapExternalLabelBudgetForTest swaps externalLabelBudget for package tests.
func SwapExternalLabelBudgetForTest(n int) func() {
	old := externalLabelBudget
	externalLabelBudget = n
	return func() { externalLabelBudget = old }
}
