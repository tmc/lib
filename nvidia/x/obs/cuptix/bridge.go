package cuptix

import (
	"context"
	"errors"
	"math"
	"runtime/pprof"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

type ModuleID struct {
	CRC uint64
}

// CodeLocation identifies the source, assembly, and CUBIN coordinates for a kernel PC.
type CodeLocation struct {
	KernelName  string
	SourceFile  string
	SourceLine  int64
	PTXFile     string
	PTXLine     int64
	TileFile    string
	TileLine    int64
	TileSource  string // Embedded Tile IR source line, when available.
	SASSFile    string
	SASSLine    int64
	CUBINOffset uint64 // Absolute byte offset within the CUBIN ELF image.
	Resolved    bool   // True if the kernel and instruction were successfully located.
	InlinedAt   []ptx.Location
}

// CodeResolver resolves a kernel function and function-relative PC offset to its source
// coordinates and CUBIN-absolute offset.
type CodeResolver interface {
	ResolvePC(mod ModuleID, kernelName string, pcOffset uint64) CodeLocation
}

// ProfileBridge routes native PC sampling batches into a cudaprof session.
//
// The session writes only the sample types the caller selected with
// [cudaprof.Session.SetSampleTypes], which selects rather than declares: an
// unknown name is rejected, but a valid name left out of the selection is
// dropped without a word while the bridge goes on counting into it. Select at
// least [StallSampleTypes] plus "pc_samples" and "inst_executed", which
// RecordBatch writes for every batch, and ask [ProfileBridge.DroppedSampleTypes]
// what the selection left out.
type ProfileBridge struct {
	Session   *obsprofcore.Session
	Inventory ReasonInventory
	Resolver  CodeResolver // optional
	// PTXOffsets indexes the byte offset of each one-based PTX line, as
	// [cudaprof.PTXLineOffsets] returns it. Without it a PTX frame carries no
	// address, and pprof's address granularity is blind to the samples that
	// have real instruction addresses. Optional.
	PTXOffsets []uint64
	// HostFrames reports the host-side frames to attach above the device frames
	// for a resolved location, outermost last. It is called once per PC, so a
	// caller can return the stack that launched that kernel; returning a single
	// stack for every location makes every row filter alike and attributes the
	// device work to whatever host code happened to be running. Optional.
	HostFrames func(loc CodeLocation) []obsprofcore.Frame
	// LabelFunc supplies additional context labels for a resolved location.
	// Optional.
	LabelFunc func(loc CodeLocation) map[string]string
	// UnmappedStalls accumulates, per native reason name, the samples of
	// reasons this package does not model. They reach no sample type, so a
	// nonempty map means the stall breakdown is not the whole measurement.
	UnmappedStalls map[string]int64
	// filled records every sample type RecordBatch counted into, which is the
	// half of DroppedSampleTypes the session cannot report.
	filled map[string]bool
	// ReasonSamples accumulates every reason's samples under its native name,
	// modelled or not. Routing says where a reason would be counted;
	// ReasonSamples says how much was, which is what makes the routing
	// falsifiable against the same capture. It is also the only place the
	// long_scoreboard and lg_throttle split survives, and that split is the
	// difference between waiting on load data and a full memory queue, which
	// stall_mem alone cannot tell apart though they call for opposite fixes.
	ReasonSamples map[string]int64

	// TotalSamples is the sum of non-companion sample counts attached to named
	// PCs that RecordBatch accepted across all recorded batches. It excludes
	// empty-name PCs and dropped samples. Use DroppedSamples and
	// UnattributedSamples with TotalSamples to understand samples that are not
	// represented by the named-PC breakdown.
	TotalSamples int64
	// DroppedSamples sums samples CUPTI or its buffers reported as lost.
	DroppedSamples uint64
	// UnattributedSamples sums non-companion counts attached to PCs without a
	// kernel name. These cannot be assigned to a named profile stack.
	UnattributedSamples uint64
	// StallOther is the sum of unmapped stall samples across all recorded batches.
	StallOther int64
	// StallCoverage reports modelled named-PC samples divided by named,
	// unattributed, and dropped samples. A value below one includes incomplete
	// coverage caused by either unmapped stalls or samples not assigned to a
	// named kernel. It is nil when no named-PC samples were recorded.
	StallCoverage *float64
	// StallOtherShare reports StallOther divided by named, unattributed, and
	// dropped samples. It is nil when no named-PC samples were recorded.
	StallOtherShare *float64
}

// RecordBatch records all valid PC samples and stall reasons in batch into the profile session.
//
// Every sample carries a "kernel" label. A sample whose PC did not resolve also
// carries "pc_offset", the function-relative offset in hex, because an
// unresolved location is identical for every address sampled in a kernel and
// the offset would otherwise be dropped. Resolved samples carry no "pc_offset":
// their leaf frame's address already locates the PC.
func (b *ProfileBridge) RecordBatch(ctx context.Context, batch Batch) error {
	if b == nil || b.Session == nil {
		return errors.New("cuptipcsampling: nil profile session")
	}
	if !batch.Valid {
		return errors.New("cuptipcsampling: invalid sampling batch")
	}
	if err := b.checkBatchCounts(batch); err != nil {
		return err
	}
	if ^uint64(0)-b.DroppedSamples < batch.DroppedSamples {
		return errors.New("cuptipcsampling: dropped sample count overflow")
	}
	b.DroppedSamples += batch.DroppedSamples

	for _, pc := range batch.PCs {
		if pc.Name == "" {
			var n uint64
			for _, r := range pc.Reasons {
				if isCompanion(b.Inventory.Lookup(r.Index)) {
					continue
				}
				if ^uint64(0)-n < uint64(r.Samples) {
					return errors.New("cuptipcsampling: unattributed sample count overflow")
				}
				n += uint64(r.Samples)
			}
			if ^uint64(0)-b.UnattributedSamples < n {
				return errors.New("cuptipcsampling: unattributed sample count overflow")
			}
			b.UnattributedSamples += n
			continue
		}

		var vals obsprofcore.SampleValues
		var totalSamples int64
		var selectedSamples int64

		for _, r := range pc.Reasons {
			count := int64(r.Samples)
			if count == 0 {
				continue
			}
			name := b.Inventory.Lookup(r.Index)
			if b.ReasonSamples == nil {
				b.ReasonSamples = make(map[string]int64)
			}
			b.ReasonSamples[name] += count
			// A _not_issued count is a companion over a subset of the cycles
			// its base reason already counted, so only base reasons add to the
			// sample total. Measured on a GB10 capture: base reasons sum to
			// 2938, exactly CUPTI's own total_samples, while adding the
			// companions gives 5527.
			if !isCompanion(name) {
				totalSamples += count
			}
			// The selected reason's own companion has to be recognised here
			// too. classifyStall has no selected case for its recursion to
			// land on, so a name that reaches it falls through to the
			// unmapped tally under a reason this package does model.
			if isSelected(strings.TrimSuffix(strings.ToLower(name), "_not_issued")) {
				if !isCompanion(name) {
					selectedSamples += count
				}
				continue
			}
			if !classifyStall(name, count, &vals) {
				// Counted twice on purpose, because the two records answer
				// different questions and neither substitutes for the other:
				// stall_other puts the warps in the profile, where a reader
				// sees that the breakdown is not complete, and UnmappedStalls
				// keeps the per-name detail in the manifest, which is the only
				// place the reason's name survives at all.
				//
				// Without the sample type, the same reason's presence depended
				// on which API produced the capture -- the SASS path counted it
				// and this one did not -- which is the asymmetry the routing
				// was supposed to have removed.
				if !isCompanion(name) {
					vals.StallOther += count
				}
				if b.UnmappedStalls == nil {
					b.UnmappedStalls = make(map[string]int64)
				}
				b.UnmappedStalls[name] += count
			}
		}

		if totalSamples == 0 {
			continue
		}
		b.TotalSamples += totalSamples
		b.StallOther += vals.StallOther
		// PC samples count occurrences at an address, which is a different
		// thing from the launch counts the samples type carries; summing the
		// two would make neither readable.
		vals.PCSamples = totalSamples
		if selectedSamples > 0 {
			vals.InstExecuted = selectedSamples
		}

		var loc CodeLocation
		if b.Resolver != nil {
			loc = b.Resolver.ResolvePC(ModuleID{CRC: pc.CRC}, pc.Name, pc.Offset)
		}
		if loc.KernelName == "" {
			loc.KernelName = pc.Name
		}

		var frames []obsprofcore.Frame

		// Leaf: SASS instruction
		sassFile := loc.SASSFile
		if sassFile == "" {
			sassFile = "kernels.sass"
		}
		var leafAddr uint64
		if loc.Resolved {
			leafAddr = obsprofcore.DefaultMappingStart + loc.CUBINOffset
		}
		frames = append(frames, obsprofcore.Frame{
			FunctionName: loc.KernelName + ".SASS",
			FileName:     sassFile,
			Line:         loc.SASSLine,
			Address:      leafAddr,
		})

		// Intermediate: PTX virtual ISA (if resolved)
		if loc.PTXLine > 0 {
			ptxFile := loc.PTXFile
			if ptxFile == "" {
				ptxFile = "kernels.ptx"
			}
			var ptxAddr uint64
			if int(loc.PTXLine) < len(b.PTXOffsets) {
				ptxAddr = obsprofcore.PTXMappingStart + b.PTXOffsets[loc.PTXLine]
			}
			frames = append(frames, obsprofcore.Frame{
				FunctionName: loc.KernelName + ".PTX",
				FileName:     ptxFile,
				Line:         loc.PTXLine,
				Address:      ptxAddr,
			})
		}

		if loc.TileLine > 0 && loc.TileFile != "" {
			frames = append(frames, obsprofcore.Frame{FunctionName: loc.KernelName + ".TileIR", FileName: loc.TileFile, Line: loc.TileLine})
		}

		// Inlined frames (innermost first)
		for _, inl := range loc.InlinedAt {
			if inl.Line > 0 {
				file := inl.File
				if file == "" {
					file = "kernels.cu"
				}
				frames = append(frames, obsprofcore.Frame{
					FunctionName: loc.KernelName + ".inlined",
					FileName:     file,
					Line:         int64(inl.Line),
				})
			}
		}

		// Top device frame: CUDA source line (if resolved)
		if loc.SourceLine > 0 {
			srcFile := loc.SourceFile
			if srcFile == "" {
				srcFile = "kernels.cu"
			}
			frames = append(frames, obsprofcore.Frame{
				FunctionName: loc.KernelName,
				FileName:     srcFile,
				Line:         loc.SourceLine,
			})
		}

		if b.HostFrames != nil {
			frames = append(frames, b.HostFrames(loc)...)
		}

		sampleCtx := ctx
		if loc.KernelName != "" || !loc.Resolved || b.LabelFunc != nil {
			var pairs []string
			if loc.KernelName != "" {
				pairs = append(pairs, "kernel", loc.KernelName)
			}
			// An unresolved leaf carries address 0 and line 0, so every
			// unresolved PC in a kernel is the same pprof location however many
			// distinct addresses were sampled: the sample count stays honest
			// and the distinctness is silently gone. Measured on a ds4-min
			// prefill, 649,032 unique PCs collapsed to one location per kernel.
			//
			// The offset is the one datum the hardware gave, so it is carried
			// as a label rather than dropped. It does not go in the leaf's
			// Address: a function-relative offset in a field a consumer
			// resolves against a mapping would resolve cleanly against the
			// wrong thing instead of announcing itself, and nothing records a
			// kernel load base that would make it a real address. A label
			// makes no claim about addressing. A resolved sample needs none,
			// since its leaf address already carries the PC.
			if !loc.Resolved {
				pairs = append(pairs, "pc_offset", "0x"+strconv.FormatUint(pc.Offset, 16))
			}
			if b.LabelFunc != nil {
				for k, v := range b.LabelFunc(loc) {
					pairs = append(pairs, k, v)
				}
			}
			sampleCtx = pprof.WithLabels(ctx, pprof.Labels(pairs...))
		}

		b.note(vals)
		b.Session.RecordStackSample(sampleCtx, vals, frames)
	}

	coverageDenominator := uint64(b.TotalSamples)
	if ^uint64(0)-coverageDenominator < b.DroppedSamples || ^uint64(0)-coverageDenominator-b.DroppedSamples < b.UnattributedSamples {
		return errors.New("cuptipcsampling: coverage sample count overflow")
	}
	coverageDenominator += b.DroppedSamples + b.UnattributedSamples
	if b.TotalSamples > 0 {
		cov := float64(b.TotalSamples-b.StallOther) / float64(coverageDenominator)
		b.StallCoverage = &cov
		share := float64(b.StallOther) / float64(coverageDenominator)
		b.StallOtherShare = &share
	} else {
		b.StallCoverage = nil
		b.StallOtherShare = nil
	}

	return nil
}

// note records the sample types vals counts into. The pairing is written out
// rather than derived because cudaprof names a sample type and this package
// names a field, and nothing connects the two but this list; TestBridgeNotes
// AllItFills checks it against what RecordBatch actually wrote.
func (b *ProfileBridge) note(vals obsprofcore.SampleValues) {
	for name, n := range map[string]int64{
		"pc_samples":         vals.PCSamples,
		"inst_executed":      vals.InstExecuted,
		"stall_scoreboard":   vals.StallScoreboard,
		"stall_wait":         vals.StallWait,
		"stall_barrier":      vals.StallBarrier,
		"stall_sync":         vals.StallSync,
		"stall_membar":       vals.StallMembar,
		"stall_math":         vals.StallMath,
		"stall_mem":          vals.StallMem,
		"stall_branch":       vals.StallBranch,
		"stall_fetch":        vals.StallFetch,
		"stall_drain":        vals.StallDrain,
		"stall_dispatch":     vals.StallDispatch,
		"stall_not_selected": vals.StallNotSelected,
		"stall_other":        vals.StallOther,
	} {
		if n != 0 {
			if b.filled == nil {
				b.filled = make(map[string]bool)
			}
			b.filled[name] = true
		}
	}
}

// DroppedSampleTypes reports the sample types this bridge counted into that
// the session does not write, in the order [cudaprof.SampleTypeNames] gives
// them. It is empty for a session that selected everything the bridge filled,
// and empty before the first batch is recorded.
//
// The selection is what a profile carries, and omitting a valid name from it
// is silent by construction: the caller declares what it means to record and
// the bridge cannot know what that was. What the bridge does know is what it
// filled, and comparing that against the session's own types turns an omitted
// column into something a caller can report rather than a measurement that
// leaves no trace. Ask after the last batch and before Close.
//
// It covers RecordBatch only. The values RecordSASSMetric writes are
// classified inside cudaprof, so a type filled only by a SASS metric is not
// tracked here.
func (b *ProfileBridge) DroppedSampleTypes() []string {
	if b == nil || b.Session == nil || len(b.filled) == 0 {
		return nil
	}
	carried := b.Session.SampleTypes()
	var dropped []string
	for _, name := range obsprofcore.SampleTypeNames() {
		if b.filled[name] && !slices.Contains(carried, name) {
			dropped = append(dropped, name)
		}
	}
	return dropped
}

// StallSampleTypes reports the cudaprof sample types this package's stall
// classification counts into, in the order [cudaprof.SampleTypeNames] gives
// them. A caller selects them instead of restating them:
//
//	prof.SetSampleTypes(append(cuptipcsampling.StallSampleTypes(), "pc_samples", "inst_executed")...)
//
// It is the stall set and nothing else. RecordBatch also writes pc_samples,
// the base-reason total at each PC, and inst_executed, the samples of the
// reason counting warps the scheduler selected; both are written for every
// batch, so a caller recording batches selects them too. samples and gpu_time
// are the caller's own: they hold one row per launch and the bridge records no
// launches.
func StallSampleTypes() []string {
	return []string{
		"stall_scoreboard",
		"stall_wait",
		"stall_math",
		"stall_mem",
		"stall_branch",
		"stall_fetch",
		"stall_drain",
		"stall_dispatch",
		"stall_not_selected",
		// A reason classifyStall does not model counts here rather than
		// vanishing, so the set is not the arms of that switch: it is the
		// arms plus the one that says the breakdown is incomplete.
		"stall_other",
		"stall_barrier",
		"stall_sync",
		"stall_membar",
	}
}

// RecordSASSMetric records a decoded SASS instruction metric into the profile session.
func (b *ProfileBridge) RecordSASSMetric(ctx context.Context, sm SASSMetric, filename string, line int64) error {
	if b == nil || b.Session == nil {
		return errors.New("cuptipcsampling: nil profile session")
	}
	if filename == "" {
		filename = "kernels.sass"
	}
	b.Session.RecordSASSMetric(ctx, sm.KernelName, filename, line, sm.ToCudaprof())
	return nil
}

// isCompanion reports whether name is the _not_issued companion of another
// reason rather than a reason of its own.
func isCompanion(name string) bool {
	return strings.HasSuffix(strings.ToLower(name), "_not_issued")
}

// isSelected reports whether name is the reason counting warps the scheduler
// selected, which is issued work rather than a stall. CUPTI names reasons in
// full, as smsp__pcsamp_warps_issue_stalled_selected, so an equality test
// against the short name matches nothing a native inventory reports; the
// suffix has to carry the stalled_ qualifier to keep not_selected out.
func isSelected(name string) bool {
	lower := strings.ToLower(name)
	return lower == "selected" || strings.HasSuffix(lower, "stalled_selected")
}

// Routing reports, for every reason the inventory names, where that reason's
// count goes in the profile: a sample type name, "companion" for a _not_issued
// reason whose count is deliberately discarded as a subset of its base reason,
// or "unmapped" for a reason this package does not model and reports only in
// the unmapped tally.
//
// It exists because the reconciliation identity cannot see a count in the wrong
// bucket: the identity sums every stall type, so routing a fetch stall to
// stall_mem leaves it closed. Recording this map beside a capture makes the
// classifier's decisions auditable from the artifact, including for reasons the
// hardware never sampled on that run. Routing is a pure function of the reason
// name, so one entry per name is total coverage.
func (inv ReasonInventory) Routing() map[string]string {
	routing := make(map[string]string, len(inv.Reasons))
	for _, r := range inv.Reasons {
		routing[r.Name] = reasonRouting(r.Name)
	}
	return routing
}

func reasonRouting(name string) string {
	if isSelected(strings.TrimSuffix(strings.ToLower(name), "_not_issued")) {
		if isCompanion(name) {
			return "companion"
		}
		return "inst_executed"
	}
	if isCompanion(name) {
		if reasonRouting(strings.TrimSuffix(strings.ToLower(name), "_not_issued")) == "unmapped" {
			return "unmapped"
		}
		return "companion"
	}
	var vals obsprofcore.SampleValues
	if !classifyStall(name, 1, &vals) {
		return "unmapped"
	}
	switch {
	case vals.StallScoreboard != 0:
		return "stall_scoreboard"
	case vals.StallWait != 0:
		return "stall_wait"
	case vals.StallBarrier != 0:
		return "stall_barrier"
	case vals.StallSync != 0:
		return "stall_sync"
	case vals.StallMembar != 0:
		return "stall_membar"
	case vals.StallMath != 0:
		return "stall_math"
	case vals.StallMem != 0:
		return "stall_mem"
	case vals.StallBranch != 0:
		return "stall_branch"
	case vals.StallFetch != 0:
		return "stall_fetch"
	case vals.StallDrain != 0:
		return "stall_drain"
	case vals.StallDispatch != 0:
		return "stall_dispatch"
	case vals.StallNotSelected != 0:
		return "stall_not_selected"
	}
	return "unmapped"
}

// classifyStall maps a native stall reason name to a cudaprof stall metric. It
// covers two naming schemes: the modern smsp__pcsamp_warps_issue_stalled_*
// reasons the PC sampling API reports, and the legacy stall enum of the
// activity API, whose names are the only witnesses several arms below have.
//
// Order matters, because the names overlap by substring. Taking both
// vocabularies together, three names match more than one arm and so depend on
// the order: membar (wait before the bare mem of the memory arm),
// memory_dependency (scoreboard before memory) and constant_memory_dependency
// (constant before both). Each is pinned by a row in the routing test, because
// reordering the switch moves their counts between buckets with every other
// test still green, and TestArmCollisionsArePinned recomputes the set from this
// source so the list above cannot go stale without a failure.
func classifyStall(reasonName string, count int64, vals *obsprofcore.SampleValues) bool {
	name := strings.ToLower(reasonName)
	// CUPTI reports each reason twice: smsp__pcsamp_warps_issue_stalled_<r>
	// and the _not_issued companion counting the subset of those cycles where
	// the scheduler issued nothing. Adding both counts the same samples twice,
	// which is what made the stall totals run about 1.9x the collected sample
	// count. NVIDIA's own pc_sampling_start_stop output shows the pairing
	// plainly: long_scoreboard 23 beside long_scoreboard_not_issued 23. The
	// companion is mapped, so it stays out of the unmapped tally, but only the
	// base reason is added.
	if base, ok := strings.CutSuffix(name, "_not_issued"); ok {
		// Classify the base reason to decide, but discard the count: a reason
		// this function does not model stays visible as unmapped under its own
		// full name rather than vanishing.
		var discard obsprofcore.SampleValues
		return classifyStall(base, count, &discard)
	}
	switch {
	// Waits: synchronization, memory barriers, and dependencies on a result
	// whose latency is fixed. Checked before the memory throttle arm below,
	// which the bare mem of membar would otherwise reach. That ordering is
	// measured, not assumed: a __threadfence loop on a GB10 at driver
	// 580.173.02 puts 86.80% of 263890 samples in membar, so reversing the two
	// arms moves 229055 samples from stall_membar to stall_mem. The part and the
	// driver are named because that is what makes the number checkable by a
	// reader who has not run the kernel.
	//
	// exec_dependency is the legacy activity-API name for a warp waiting on a
	// non-memory input, a union of what the PC sampling API splits into wait and
	// short_scoreboard. A union can only be routed to its dominant member, and
	// the measurement says wait: a dependent FMA chain on the same GB10 reports
	// wait 71.88% against short_scoreboard 0.06%, because a fixed-latency result is
	// resolved with compiler-inserted stall cycles rather than a scoreboard slot.
	//
	// The four kinds of wait are kept apart, because each has its own fix.
	// membar is tested before barrier only for clarity: "membar" does not
	// contain "barrier".
	case strings.Contains(name, "membar"):
		vals.StallMembar += count
		return true
	case strings.Contains(name, "barrier"):
		vals.StallBarrier += count
		return true
	case strings.Contains(name, "sync"):
		vals.StallSync += count
		return true
	case strings.Contains(name, "wait") || strings.Contains(name, "exec_dependency"):
		vals.StallWait += count
		return true

	// Constant-cache misses, before the dependency arm below: the legacy name
	// is constant_memory_dependency, which contains memory_dependency, and the
	// modern equivalent imc_miss is a memory stall rather than a wait on a
	// result the SM has already asked for.
	case strings.Contains(name, "constant") || strings.Contains(name, "imc"):
		vals.StallMem += count
		return true

	// short_scoreboard is a wait on a fixed-latency arithmetic or shared-memory
	// result, which ClassifyPipelineStall calls StallCategoryExecution. It has
	// to be peeled off before the general arm below, because it contains
	// "scoreboard" and would otherwise be routed to memory along with the
	// reasons that really are memory. TestArmCollisionsArePinned pins this
	// order; do not reorder these two arms.
	case strings.Contains(name, "short_scoreboard"):
		vals.StallScoreboard += count
		return true

	// Register scoreboard dependencies on a result whose latency is not known
	// at compile time: the warp is blocked waiting for load data. This is
	// StallCategoryMemory in ClassifyPipelineStall, so it is counted as memory
	// here. memory_dependency is the legacy activity-API name for the same
	// wait long_scoreboard reports, and lands in the same bucket, so the
	// breakdown does not depend on which API produced the capture.
	//
	// Both named long_scoreboard and generic scoreboard waits used to be
	// counted as stall_scoreboard together with short_scoreboard, which merged
	// a memory reason with an execution one and left stall_mem holding only
	// the throttles. On a memory-bound GB10 capture that read
	// stall_scoreboard 1861 against stall_mem 51 -- 1387 of the 1861 were
	// long_scoreboard, so the number a reader consults for "am I memory bound"
	// carried 1.8% of the mass on a workload that is nothing but memory.
	//
	// The cost is that a data wait and a full queue (lg_throttle) now share a
	// sample type, and that distinction is real. It survives per reason in
	// ReasonSamples, which is where to read it.
	case strings.Contains(name, "scoreboard") || strings.Contains(name, "memory_dependency"):
		vals.StallMem += count
		return true

	// Arithmetic and math pipeline throttle
	case strings.Contains(name, "math") || strings.Contains(name, "pipe_busy") || strings.Contains(name, "pipe_throttle"):
		vals.StallMath += count
		return true

	// Memory sub-system stalls and throttles
	case strings.Contains(name, "mem") || strings.Contains(name, "lg_throttle") || strings.Contains(name, "mio_throttle") ||
		strings.Contains(name, "texture") || strings.Contains(name, "tex_throttle") || strings.Contains(name, "dram"):
		vals.StallMem += count
		return true

	// Front-end: the warp has no instruction to issue yet. The instruction
	// cache miss behind no_instructions is a fetch stall, not a data stall, so
	// it gets its own type rather than joining stall_mem.
	case strings.Contains(name, "no_instruction") || strings.Contains(name, "inst_fetch"):
		vals.StallFetch += count
		return true

	case strings.Contains(name, "branch"):
		vals.StallBranch += count
		return true

	case strings.Contains(name, "drain"):
		vals.StallDrain += count
		return true

	case strings.Contains(name, "dispatch"):
		vals.StallDispatch += count
		return true

	// Not a stall in the usual sense: the warp was ready and the scheduler
	// issued a different one. It is reported among the stall reasons, so it is
	// counted here, but it measures issue contention rather than latency.
	case strings.Contains(name, "not_selected"):
		vals.StallNotSelected += count
		return true

	default:
		return false
	}
}

// checkBatchCounts checks the complete batch before recording any profile samples.
// Profile values are signed, even though native counters are unsigned.
func (b *ProfileBridge) checkBatchCounts(batch Batch) error {
	total, other := b.TotalSamples, b.StallOther
	dropped, unattributed := b.DroppedSamples, b.UnattributedSamples
	if total < 0 || other < 0 || other > total {
		return errors.New("cuptipcsampling: invalid accumulated sample counts")
	}
	if math.MaxUint64-dropped < batch.DroppedSamples {
		return errors.New("cuptipcsampling: dropped sample count overflow")
	}
	dropped += batch.DroppedSamples
	reasons := make(map[string]int64)
	unmapped := make(map[string]int64)
	for _, pc := range batch.PCs {
		for _, r := range pc.Reasons {
			name := b.Inventory.Lookup(r.Index)
			count := int64(r.Samples)
			if pc.Name == "" {
				if !isCompanion(name) {
					if math.MaxUint64-unattributed < uint64(count) {
						return errors.New("cuptipcsampling: unattributed sample count overflow")
					}
					unattributed += uint64(count)
				}
				continue
			}
			if count == 0 {
				continue
			}
			if b.ReasonSamples[name] < 0 || math.MaxInt64-b.ReasonSamples[name] < reasons[name] || math.MaxInt64-b.ReasonSamples[name]-reasons[name] < count {
				return errors.New("cuptipcsampling: reason sample count overflow")
			}
			reasons[name] += count
			if !isCompanion(name) {
				if math.MaxInt64-total < count {
					return errors.New("cuptipcsampling: total sample count overflow")
				}
				total += count
			}
			var values obsprofcore.SampleValues
			if !isSelected(strings.TrimSuffix(strings.ToLower(name), "_not_issued")) && !classifyStall(name, count, &values) {
				if b.UnmappedStalls[name] < 0 || math.MaxInt64-b.UnmappedStalls[name] < unmapped[name] || math.MaxInt64-b.UnmappedStalls[name]-unmapped[name] < count {
					return errors.New("cuptipcsampling: unmapped sample count overflow")
				}
				unmapped[name] += count
				if !isCompanion(name) {
					if math.MaxInt64-other < count {
						return errors.New("cuptipcsampling: other sample count overflow")
					}
					other += count
				}
			}
		}
	}
	denominator := uint64(total)
	if math.MaxUint64-denominator < dropped || math.MaxUint64-denominator-dropped < unattributed {
		return errors.New("cuptipcsampling: coverage sample count overflow")
	}
	return nil
}
