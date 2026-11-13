package cudamega

import (
	_ "embed"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudataskgraph"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

//go:embed cudasrc/schedule_worker.cu
var scheduleWorker string

// ScheduleSource renders schedule_worker, the CUDA C++ worker that walks a
// [Schedule] of p, for p's target.
//
// The worker is generated per program, not per schedule: the schedule is
// data, passed as the image [Schedule.Bytes] returns, so a [Waves] schedule
// and every [PerSM] schedule of p run on the same compiled worker. What it
// keeps from [Program.Source]'s worker is the admission contract and the
// abort codes: it refuses a launch geometry other than p's grid, and a
// schedule image whose list count differs, with [stepdesc.AbortBadLaunch]; a zero or
// oversized extent or zero epoch with [stepdesc.AbortBadExtent]; a nonzero
// completion or queue word at entry with [stepdesc.AbortStaleCompletion]; and it
// joins every CTA at entry, so a CTA that is not co-resident ends the launch
// with [stepdesc.AbortSpinExhausted] instead of a hang. Each wait polls at most
// Grid.SpinLimit times, and a counter above its target is
// [stepdesc.AbortBadCompletion]. A descriptor whose words are out of range, or that
// signals its counter after claiming from a queue of no tiles, is refused on
// the device with [stepdesc.AbortBadLaunch]; [Schedule.Verify] is the full check and
// belongs on the host.
//
// CTA-scope ordering here is __syncthreads and a block fence, not the
// mbarrier [Program.Source] uses.
//
// The source has been compiled with NVRTC but never launched: nothing has
// run a schedule on a GPU.
func (p *Program) ScheduleSource() (string, error) {
	if err := p.schedulable(); err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString("#include <cuda_runtime.h>\n\n")
	fmt.Fprintf(&b, "constexpr unsigned task_count = %d;\n", len(p.steps))
	fmt.Fprintf(&b, "constexpr unsigned grid_ctas = %d;\n", p.grid.CTAs)
	fmt.Fprintf(&b, "constexpr unsigned grid_threads = %d;\n", p.grid.ThreadsPerCTA)
	fmt.Fprintf(&b, "constexpr unsigned long long spin_limit = %dull;\n", p.grid.spinLimit())
	fmt.Fprintf(&b, "constexpr int schedule_magic = %#x, schedule_header = %d;\n", ScheduleMagic, ScheduleHeader)
	fmt.Fprintf(&b, "constexpr int desc_words = %d, desc_op = %d, desc_task = %d, desc_tile = %d, desc_tiles = %d;\n",
		DescWords, DescOp, DescTask, DescTile, DescTiles)
	fmt.Fprintf(&b, "constexpr int desc_signal = %d, desc_queue = %d, desc_waits = %d, desc_wait = %d, max_waits = %d;\n",
		DescSignal, DescQueue, DescWaits, DescWait, MaxWaits)
	fmt.Fprintf(&b, "constexpr int op_tile = %d, op_claim = %d;\n", OpTile, OpClaim)
	if err := p.writeOps(&b); err != nil {
		return "", err
	}

	// A counter is loaded at its producer's release scope, the widest scope
	// any edge out of it is ordered at.
	b.WriteString("__device__ unsigned load_completed(const unsigned *completed, int slot) {\n  unsigned v = 0u;\n  switch (slot) {\n")
	for i, s := range p.steps {
		scope, err := ptxScope(s.ReleaseScope)
		if err != nil {
			return "", fmt.Errorf("task %q: %w", s.Task.ID, err)
		}
		fmt.Fprintf(&b, "  case %d: asm volatile(\"ld.acquire.%s.u32 %%0, [%%1];\" : \"=r\"(v) : \"l\"(completed + %d) : \"memory\"); break;\n", i, scope, i)
	}
	b.WriteString("  }\n  return v;\n}\n")

	// run_tile performs elements e of task with e/blockDim.x = tile mod
	// tiles: under Waves, tile is the CTA's place in the owner range and
	// tiles is the range's width, which is the share Program.Source gives it.
	b.WriteString("__device__ void run_tile(const unsigned *input, unsigned *scratch, unsigned n, int task, unsigned tile, unsigned tiles) {\n  switch (task) {\n")
	for i, s := range p.steps {
		fmt.Fprintf(&b, "  case %d: {\n", i)
		for k, d := range s.Deps {
			f, err := scheduleFence(s.EdgeScope[k])
			if err != nil {
				return "", fmt.Errorf("task %q: %w", s.Task.ID, err)
			}
			fmt.Fprintf(&b, "    %s // acquire of task %d\n", f, d)
		}
		args := make([]string, 0)
		for j, d := range p.inputSources(i) {
			base := "input"
			if d >= 0 {
				base = "scratch + " + p.offsetExpression(d)
			}
			fmt.Fprintf(&b, "    const unsigned *x%d = %s;\n", j, base)
			args = append(args, fmt.Sprintf("x%d[e]", j))
		}
		fmt.Fprintf(&b, "    for (size_t e = (size_t)tile*blockDim.x + threadIdx.x; e < %s; e += (size_t)tiles*blockDim.x)\n", p.extentExpression(i))
		fmt.Fprintf(&b, "      scratch[%s + e] = op_%d(%s);\n", p.offsetExpression(i), i, strings.Join(args, ", "))
		f, err := scheduleFence(s.ReleaseScope)
		if err != nil {
			return "", fmt.Errorf("task %q: %w", s.Task.ID, err)
		}
		fmt.Fprintf(&b, "    %s // release\n    return;\n  }\n", f)
	}
	b.WriteString("  }\n}\n")

	var checks string
	if p.bound {
		checks = (&cudaSource{p: p}).boundChecks()
	}
	entry := entryProtocol("start_order+1",
		staleCheck("completed", "task_count")+staleCheck("queue_head", "(unsigned long long)queues"),
		p.grid.spinLimit())
	fmt.Fprintf(&b, scheduleWorker,
		stepdesc.AbortBadLaunch, stepdesc.AbortBadExtent, p.grid.MaxElements, checks, entry,
		stepdesc.AbortBadCompletion, stepdesc.AbortSpinExhausted)
	return b.String(), nil
}

// scheduleFence is the fence the schedule worker orders an edge or a release
// with at scope s.
//
// On the acquire side (an edge, at the top of run_tile) the fence is
// redundant for ordering at ScopeDevice: the producer's tid0 runs
// __threadfence then atomicAdd after the barrier, a release pattern that
// covers every thread's stores, and the consumer's tid0 reads the
// completed counter with ld.acquire at the producer's release scope
// before the __syncthreads that carries the order to every thread that
// then reads scratch. fence.acquire.gpu, or no fence, would be valid
// there. On sm_121a fence.sc.gpu lowers to MEMBAR.SC.GPU and CCTL.IVALL;
// fence.acquire.gpu (sm_90 and later only; ptxas rejects it for sm_80 and
// sm_89) lowers to CCTL.IVALL alone. The fence stays because nothing
// times this worker: it is compiled, never launched. See acquireFence for
// what the same edge costs in Program.Source's worker.
func scheduleFence(s cudataskgraph.Scope) (string, error) {
	switch s {
	case cudataskgraph.ScopeCTA:
		return "__threadfence_block();", nil
	case cudataskgraph.ScopeDevice:
		return `asm volatile("fence.sc.gpu;" ::: "memory");`, nil
	case cudataskgraph.ScopeSystem:
		return `asm volatile("fence.sc.sys;" ::: "memory");`, nil
	}
	return "", fmt.Errorf("no fence is defined for scope %s", scopeName(s))
}
