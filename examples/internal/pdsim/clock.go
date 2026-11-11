package pdsim

import (
	"math"
	"sort"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// gpuClock is one GPU's state in a per-GPU clock run. While busy, its step
// started at start and ends at end; rows are taken from its requests when
// the step starts and delivered when it ends.
type gpuClock struct {
	pending, live []*simReq
	busy          bool
	start, end    float64
	decodeRows    int
	finished      []*simReq
}

func (g *gpuClock) hasWork() bool { return len(g.pending) > 0 || len(g.live) > 0 }

// runPerGPU simulates a node of mixed GPUs that each step on their own
// clock: a GPU's step lasts as long as its own rows take, so requests on a
// lightly loaded GPU do not wait for a heavily loaded one. The router
// places each request on arrival. Every GPU packs its steps as the
// lockstep router path does, up to MaxStepRows rows and MaxBatch slots
// admitted by the serving rule.
func runPerGPU(cfg SimConfig, policy Policy, specs []RequestSpec, concurrency int, closedLoop bool) SimMetrics {
	m := cfg.Model
	if m == nil {
		m = DefaultL4Llama1BCostModel()
	}
	numGPUs := max(1, cfg.NumGPUs)
	fail := func(msg string) SimMetrics {
		return SimMetrics{PolicyName: policy.Name(), Level: cfg.Level, NumGPUs: numGPUs, Error: msg}
	}
	switch {
	case cfg.Planner != nil:
		return fail("pdsim: step planner supports single-GPU runs only")
	case cfg.BatchWait > 0 || cfg.BurstCoalesce > 0:
		return fail("pdsim: batch wait and burst coalescing support single-GPU runs only")
	case cfg.Router == nil || numGPUs < 2:
		return fail("pdsim: per-GPU clocks need a router and at least two GPUs")
	}
	// A policy that could change roles mid-run would be ignored here, so
	// only a static all-mixed one is accepted.
	static, ok := policy.(*StaticPolicy)
	if !ok {
		return fail("pdsim: per-GPU clocks need a static policy")
	}
	alloc := static.Decide(ClusterState{Level: cfg.Level, NumGPUs: numGPUs, TotalSMs: m.TotalSMs, SMGranularity: m.SMGranularity, MaxStepRows: m.MaxStepRows})
	if alloc.PrefillGPUs+alloc.DecodeGPUs > 0 {
		return fail("pdsim: per-GPU clocks need every GPU mixed")
	}
	n := len(specs)
	if n == 0 {
		return SimMetrics{PolicyName: policy.Name(), Level: cfg.Level, NumGPUs: numGPUs}
	}
	check := envelopeCheck{env: m.Envelope}

	var (
		gpus       = make([]gpuClock, numGPUs)
		completed  []*simReq
		futureArrs []*simReq
		nextIdx    int
		admitted   int
		now        float64
		prefill    int
		decode     int
	)
	newSimReq := func(sp RequestSpec, worker int, arrMS float64) *simReq {
		sp.ArrivalTime = DurationFromMS(arrMS)
		out := max(1, sp.OutputTokens)
		return &simReq{spec: sp, worker: worker, gpu: -1, arrivalMS: arrMS, remPrompt: sp.PromptTokens, remDecode: out - 1, itlsMS: make([]float64, 0, out)}
	}
	if closedLoop {
		for w := range min(concurrency, n) {
			futureArrs = append(futureArrs, newSimReq(specs[w], w, m.WorkerDispatchStaggerMS*float64(w)))
		}
		nextIdx = len(futureArrs)
	} else {
		for i, sp := range specs {
			futureArrs = append(futureArrs, newSimReq(sp, i, float64(sp.ArrivalTime)/float64(time.Millisecond)))
		}
		nextIdx = n
	}
	sortFuture := func() {
		sort.SliceStable(futureArrs, func(i, j int) bool { return futureArrs[i].arrivalMS < futureArrs[j].arrivalMS })
	}
	sortFuture()
	atCap := func() bool {
		return !closedLoop && concurrency > 0 && admitted-len(completed) >= concurrency
	}
	complete := func(r *simReq, t float64) {
		r.endMS = t
		completed = append(completed, r)
		if closedLoop && nextIdx < n {
			futureArrs = append(futureArrs, newSimReq(specs[nextIdx], r.worker, t+m.ClientTurnaroundMS))
			nextIdx++
			sortFuture()
		}
	}
	route := func(r *simReq) {
		loads := make([]GPULoad, numGPUs)
		for i := range gpus {
			for _, q := range gpus[i].pending {
				loads[i].Queued++
				loads[i].QueuedTokens += q.remPrompt
			}
			loads[i].Active = len(gpus[i].live)
		}
		g := cfg.Router.Route(r.spec, loads)
		if g < 0 || g >= numGPUs {
			g = 0
		}
		r.gpu = g
		gpus[g].pending = append(gpus[g].pending, r)
	}
	// start begins g's next step at now, taking its decode rows and as
	// many prompt rows as fit.
	start := func(gi int) {
		g := &gpus[gi]
		d := min(len(g.live), cfg.MaxBatch)
		waiting, running := waitingRunning(g.pending)
		slots := continuousbatch.Admit(waiting, cfg.MaxBatch, running+len(g.live))
		room := max(0, m.MaxStepRows-d)
		p := 0
		g.finished = g.finished[:0]
		for _, r := range g.pending {
			if room == 0 {
				break
			}
			if !r.startedP {
				if slots <= 0 {
					continue
				}
				slots--
			}
			k := min(room, r.remPrompt)
			r.remPrompt -= k
			r.startedP = true
			room -= k
			p += k
			if r.remPrompt == 0 {
				g.finished = append(g.finished, r)
			}
		}
		if p > 0 {
			prefill++
		}
		if d > 0 {
			decode++
		}
		ctx := meanContext(g.live, func(i int) bool { return i < d })
		check.step(d, p, ctx)
		if cfg.ObserveStep != nil {
			waiting, running := waitingRunning(g.pending)
			cfg.ObserveStep(StepRecord{StartMS: now, GPU: gi, DecodeRows: d, PromptRows: p, ContextTokens: ctx, Running: running + len(g.live), Waiting: waiting})
		}
		g.busy, g.start, g.end, g.decodeRows = true, now, now+m.StepDurationMS(d, p), d
	}
	// finish delivers g's step at its end.
	finish := func(g *gpuClock) {
		t := g.end
		still := g.live[:0:0]
		for i, r := range g.live {
			if i >= g.decodeRows {
				still = append(still, r)
				continue
			}
			r.itlsMS = append(r.itlsMS, t-r.lastTokMS)
			r.lastTokMS = t
			r.generated++
			r.remDecode--
			if r.remDecode <= 0 {
				complete(r, t)
			} else {
				still = append(still, r)
			}
		}
		g.live = still
		done := make(map[*simReq]bool, len(g.finished))
		for _, r := range g.finished {
			done[r] = true
			r.firstTokMS, r.lastTokMS, r.ttftMS, r.generated = t, t, t-r.arrivalMS, 1
			if r.remDecode <= 0 {
				complete(r, t)
			} else {
				g.live = append(g.live, r)
			}
		}
		rem := g.pending[:0]
		for _, r := range g.pending {
			if !done[r] {
				rem = append(rem, r)
			}
		}
		g.pending = rem
		g.busy = false
	}

	for len(completed) < n {
		for i := range gpus {
			if g := &gpus[i]; !g.busy && g.hasWork() {
				start(i)
			}
		}
		next := -1
		for i := range gpus {
			if gpus[i].busy && (next < 0 || gpus[i].end < gpus[next].end) {
				next = i
			}
		}
		arrival := math.Inf(1)
		if len(futureArrs) > 0 && !atCap() {
			arrival = futureArrs[0].arrivalMS
		}
		if next < 0 && math.IsInf(arrival, 1) {
			break
		}
		// An arrival at or before a step's end is routed on the state the
		// running steps leave until they end, as the lockstep path does.
		if next < 0 || arrival <= gpus[next].end+1e-9 {
			now = max(now, arrival)
			r := futureArrs[0]
			futureArrs = futureArrs[1:]
			admitted++
			route(r)
			continue
		}
		now = gpus[next].end
		finish(&gpus[next])
	}
	out := summarizeSimMetrics(cfg, policy.Name(), concurrency, completed, now, 0, 0, prefill, decode)
	check.record(&out)
	return out
}
