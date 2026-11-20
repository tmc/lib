package limiter

// occupancyCaveat qualifies every action that raises occupancy. Occupancy
// bounds residency, not throughput: it pays only while the kernel is
// latency-bound, and freeing the resource can cost more than it buys.
const occupancyCaveat = " Occupancy bounds residency, not throughput: A/B it."

// atCeiling is the fraction of a measured ceiling from which only doing
// less work helps.
const atCeiling = 0.85

// actions returns the ranked changes that could move limiter l.
func actions(l Limiter, s *signals) []Action {
	var out []Action
	add := func(a Action) { out = append(out, a) }
	switch l {
	case MemoryBandwidth:
		if s.loadEff >= 0 && s.loadEff < 0.6 {
			add(Action{ID: "coalesce-global", Relieves: MemoryBandwidth, Watch: "global_load_efficiency", Advise: "uncoalesced-label",
				Text: "Global loads use under 60% of each sector they fetch: make adjacent threads read adjacent addresses, or stage through shared memory, so fewer bytes move per useful byte."})
		}
		if s.dram >= atCeiling {
			add(Action{ID: "reduce-bytes", Relieves: MemoryBandwidth, Watch: "duration",
				Text: "Memory runs at the measured ceiling, so only moving fewer bytes helps: narrower types (FP8, FP4, int8 weights), fusing a producer or consumer to drop a round trip, or skipping work."})
		} else {
			add(Action{ID: "more-bytes-in-flight", Relieves: MemoryBandwidth, Watch: "dram_bandwidth",
				Text: "Memory is busy but below the measured ceiling: issue wider loads (128-bit), more independent loads per thread, or asynchronous copies (cp.async, TMA) to keep more requests outstanding."})
			add(Action{ID: "reduce-bytes", Relieves: MemoryBandwidth, Watch: "duration",
				Text: "Move fewer bytes: narrower types, fusing a producer or consumer to drop a round trip, or skipping work."})
		}
		add(Action{ID: "reuse-on-chip", Relieves: MemoryBandwidth, Watch: "dram_bandwidth",
			Text: "Read each byte from memory once: tile so that reused data stays in shared memory or registers instead of returning to L2 and DRAM."})
	case L2:
		add(Action{ID: "reuse-on-chip", Relieves: L2, Watch: "l2_throughput",
			Text: "L2 serves most of the traffic: stage reused tiles in shared memory or registers so repeated reads stop going to L2."})
		if s.loadEff >= 0 && s.loadEff < 0.6 {
			add(Action{ID: "coalesce-global", Relieves: L2, Watch: "global_load_efficiency", Advise: "uncoalesced-label",
				Text: "Global loads use under 60% of each sector: coalesce them so each L2 sector delivers more useful bytes."})
		}
		add(Action{ID: "reduce-bytes", Relieves: L2, Watch: "duration",
			Text: "Move fewer bytes through L2: narrower types or fused passes."})
	case Issue:
		if s.threadsPerInst >= 0 && s.threadsPerInst < 24 {
			add(Action{ID: "fix-divergence", Relieves: Issue, Watch: "threads_per_instruction",
				Text: "Each issued instruction runs on under 24 of 32 threads: reduce branch divergence or predicated-off lanes so each issue does more work."})
		}
		add(Action{ID: "fewer-instructions", Relieves: Issue, Watch: "duration",
			Text: "The schedulers issue on most cycles, so the kernel is bound by its instruction count: use vector loads and stores, hoist index arithmetic out of loops, and unroll to cut loop overhead."})
		add(Action{ID: "use-tensor-cores", Relieves: Issue, Watch: "tensor_pipe", Advise: "tensor-path",
			Text: "If the work is matrix multiply-accumulate on scalar FMA, move it to MMA instructions, which do far more work per issue."})
	case TensorPipe:
		add(Action{ID: "narrower-mma", Relieves: TensorPipe, Watch: "duration",
			Text: "The tensor pipe is busy on most cycles: a narrower MMA type (FP8 or FP4 block-scaled) raises the peak if accuracy allows."})
		add(Action{ID: "overlap-epilogue", Relieves: TensorPipe, Watch: "tensor_pipe",
			Text: "Keep the tensor pipe fed: overlap loads and epilogue with MMA (warp specialization, double buffering) so no cycle goes without an MMA."})
	case Latency:
		mem, exec := s.share(groupMemory), s.share(groupExec)
		memFirst := mem >= exec
		memory := Action{ID: "more-memory-parallelism", Relieves: Latency, Watch: "stall.long_scoreboard", Advise: "stall-scoreboard",
			Text: "Warps wait on memory loads with no unit busy: put more independent loads in flight per thread (unroll, vectorize), prefetch with cp.async or TMA, or double buffer so loads overlap math."}
		chains := Action{ID: "break-dependency-chains", Relieves: Latency, Watch: "stall.short_scoreboard", Advise: "stall-fixed-latency",
			Text: "Warps wait on the result of the previous instruction: interleave independent work (more accumulators, unrolled loops) so dependent instructions are not back to back."}
		if memFirst {
			add(memory)
			add(chains)
		} else {
			add(chains)
			add(memory)
		}
		add(Action{ID: "raise-occupancy", Relieves: Latency, Watch: "achieved_occupancy", Advise: "occupancy",
			Text: "More resident warps hide the same latency: cut registers or shared memory per block." + occupancyCaveat})
	case Occupancy:
		l := s.in.Launch
		if ctas := l.CTAs(); ctas > 0 && l.SMs > 0 && ctas < l.SMs {
			add(Action{ID: "more-ctas", Relieves: Occupancy, Watch: "sm_active", Advise: "grid-starvation",
				Text: "The grid has fewer blocks than the device has SMs, so some SMs never run: split the work into more blocks (split-K, smaller tiles, a persistent loop over more work items)."})
		} else if s.smActive >= 0 && s.smActive < lowSMActive {
			add(Action{ID: "more-ctas", Relieves: Occupancy, Watch: "sm_active", Advise: "grid-starvation",
				Text: "SMs are idle for much of the kernel: make more, smaller blocks, or balance the work so the last wave does not run alone."})
		}
		add(Action{ID: "raise-occupancy", Relieves: Occupancy, Watch: "achieved_occupancy", Advise: "occupancy",
			Text: "Too few warps are resident to hide latency: cut registers (__launch_bounds__, fewer live values) or shared memory per block." + occupancyCaveat})
		add(Action{ID: "more-memory-parallelism", Relieves: Occupancy, Watch: "duration",
			Text: "Or hide latency within each warp instead: more independent loads and accumulators per thread."})
	case Barrier:
		add(Action{ID: "balance-warps", Relieves: Barrier, Watch: "stall.barrier", Advise: "iket-warp-skew",
			Text: "Warps wait at barriers for slower warps: give every warp the same work between barriers."})
		add(Action{ID: "fewer-barriers", Relieves: Barrier, Watch: "stall.barrier",
			Text: "Synchronize less: use warp-level primitives where a block barrier is not needed, or split producer and consumer warps with mbarriers so a barrier waits only on the data it needs."})
	}
	return out
}
