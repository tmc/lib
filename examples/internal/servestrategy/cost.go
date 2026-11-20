package servestrategy

import (
	"bytes"
	"errors"
	"fmt"
	"time"

	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/nvidia/x/host/eval/agenttrace"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// The bases of cost terms, pdsim's four (DECISIONS 2026-11-19 pdsim PP):
// [measured] read from a capture, [derived] computed exactly from
// configuration or recorded inputs, [model] from a model whose
// calibration does not cover the case, [unverified] from unmeasured
// constants.
const (
	Measured   = pdsim.PPBasisMeasured
	Derived    = pdsim.PPBasisDerived
	Model      = pdsim.PPBasisModel
	Unverified = pdsim.PPBasisUnverified
)

// A Term of a cost is one labelled number.
type CostTerm struct {
	Metric string
	Value  float64
	Unit   string
	Basis  pdsim.PPBasis
	Source string
}

// A Cost is a priced strategy: its terms, the objective extraction
// ranks by, and the objective's basis.
type Cost struct {
	Terms []CostTerm
	// Goodput is pdsim's goodput in tokens per second under the
	// workload's SLO, the objective; its basis is GoodputBasis.
	Goodput      float64
	GoodputBasis pdsim.PPBasis
	TTFTP99MS    float64
	// ExtrapolatedSteps and EnvelopeOwed are pdsim's: steps outside the
	// cost model's measured envelope, and whether it records none.
	ExtrapolatedSteps int
	EnvelopeOwed      bool
}

// Term returns the term named metric, or false.
func (c Cost) Term(metric string) (CostTerm, bool) {
	for _, t := range c.Terms {
		if t.Metric == metric {
			return t, true
		}
	}
	return CostTerm{}, false
}

// An UnpricedError reports a strategy that changes a setting pdsim
// cannot price on the hardware. Such a strategy is not ranked.
type UnpricedError struct {
	Field, Why string
}

func (e *UnpricedError) Error() string { return "unpriced " + e.Field + ": " + e.Why }

// A Workload is a request stream and the SLO goodput is measured
// against.
type Workload struct {
	Name     string
	Source   string
	Requests []Request
	// Concurrency is the closed-loop client count.
	Concurrency int
	SLO         pdsim.SLOConfig
	// IdealHit is the prompt-token fraction one infinite cache would
	// serve (agenttrace.Ceiling, h*).
	IdealHit float64
}

// A Request is one turn of one conversation, in replay order.
type Request struct {
	Conversation, Turn int
	Prompt             []int32
	OutputTokens       int
}

// LongSessionGB10 returns the workload of ais specs/llama-serve-gb10.json
// (ais 61b6120): the agenttrace long-session shape as its ladder
// generates it (-synth long-session -tasks 8 -session-median-tokens
// 4096 -seed 1), 8 concurrent clients, and its SLO (TTFT p99 1000 ms,
// ITL p99 50 ms). Requests are replayed round robin by turn across the
// conversations, which models the ladder's 8 clients with the delay
// scale 0.01 that makes user waits negligible. Token ids come from a
// synthetic pool: only equality of ids matters to a prefix cache.
func LongSessionGB10() (Workload, error) {
	ls := agenttrace.DefaultLongSession()
	ls.MedianTokens = 4096
	var b bytes.Buffer
	if err := agenttrace.Generate(&b, agenttrace.SynthConfig{Shape: agenttrace.LongSession, Tasks: 8, Seed: 1, LongSession: &ls}); err != nil {
		return Workload{}, err
	}
	tasks, err := agenttrace.ReadAll(&b)
	if err != nil {
		return Workload{}, err
	}
	pool := make([]int, 1<<16)
	for i := range pool {
		pool[i] = i + 1
	}
	prompts := agenttrace.BlockPrompter(0, pool)
	ceiling, err := agenttrace.Ceiling(tasks, 16, prompts)
	if err != nil {
		return Workload{}, err
	}
	var convs [][]Request
	for ci, t := range tasks {
		var turns []Request
		for _, a := range t.Agents {
			for i := range a.Events {
				if a.Events[i].Kind != agenttrace.KindGenerate {
					continue
				}
				p, o, err := prompts(t, a, i)
				if err != nil {
					return Workload{}, err
				}
				if p == nil {
					continue
				}
				q := make([]int32, len(p))
				for j, v := range p {
					q[j] = int32(v)
				}
				out := len(o)
				if out == 0 {
					out = a.Events[i].MaxTokens
				}
				turns = append(turns, Request{Conversation: ci, Turn: len(turns), Prompt: q, OutputTokens: max(1, out)})
			}
		}
		convs = append(convs, turns)
	}
	var reqs []Request
	for turn := 0; ; turn++ {
		any := false
		for _, c := range convs {
			if turn < len(c) {
				reqs = append(reqs, c[turn])
				any = true
			}
		}
		if !any {
			break
		}
	}
	return Workload{
		Name:        "llama-serve-gb10 long-session",
		Source:      "agenttrace long-session tasks=8 median=4096 seed=1 (ais ladders/llama-serve-gb10.json trace args); replayed round robin by turn",
		Requests:    reqs,
		Concurrency: 8,
		SLO:         pdsim.SLOConfig{TTFTMax: time.Second, TPOTMax: 100 * time.Millisecond, ITLMax: 50 * time.Millisecond},
		IdealHit:    ceiling.Total.Rate(),
	}, nil
}

// CachedTokens returns the prompt tokens s's prefix cache serves for
// each request of w, replayed in order. With the block prefix cache
// it models the bfloat16 backend's two tiers: each request takes the
// free slot whose resident prompt shares the longest 16-token-aligned
// prefix (serve_slot_kv.go selectFreeSlot, matchedPrefix), and the 256-block
// L2 pool (kv.PrefixBlockCache, the real one) serves a longer match if
// it has one (serve_prefix_cache.go observePromptWithSlot). While a
// request runs, the latest requests of up to Concurrency-1 other
// conversations hold their slots. The
// interleaving is a model of the server's; the cache logic is the
// server's own or a restatement of it.
func CachedTokens(s Strategy, w Workload) ([]int, error) {
	return cachedTokens(s, w, true, servePrefixPoolBlocks)
}

// PoolCachedTokens is CachedTokens with the slot tier off and an L2 pool
// of blocks 16-token blocks: the real kv.PrefixBlockCache replayed over
// w in trace order, with no interleaving model.
func PoolCachedTokens(s Strategy, w Workload, blocks int) ([]int, error) {
	return cachedTokens(s, w, false, blocks)
}

// HitRate returns the prompt-token fraction hits serves of w.
func HitRate(w Workload, hits []int) float64 {
	var prompt, cached int
	for i, r := range w.Requests {
		prompt += len(r.Prompt)
		cached += hits[i]
	}
	if prompt == 0 {
		return 0
	}
	return float64(cached) / float64(prompt)
}

func cachedTokens(s Strategy, w Workload, slotTier bool, poolBlocks int) ([]int, error) {
	hits := make([]int, len(w.Requests))
	switch s.Prefix {
	case "none":
		return hits, nil
	case "block":
	default:
		return nil, &UnpricedError{"prefix", s.Prefix + " prefix cache has no host model"}
	}
	l2, err := cudakv.NewPrefixBlockCache(prefixBlockTokens, poolBlocks)
	if err != nil {
		return nil, err
	}
	switch s.Eviction {
	case "lru":
	case "branch-lru":
		l2.SetEvictionOrder(cudakv.BranchLRUOrder{})
	default:
		return nil, &UnpricedError{"eviction", s.Eviction + " needs the request return predictions the trace does not carry"}
	}
	type slot struct {
		tokens   []int32
		lastUsed int
	}
	slots := make([]slot, s.Slots)
	last := make([]int, len(w.Requests)) // slot each request took
	inFlight := min(w.Concurrency, s.Slots)
	for i, r := range w.Requests {
		// The requests in flight beside r: the latest of each other
		// conversation, up to inFlight-1 of them. r's own previous turn
		// has finished, since a conversation's turns are sequential.
		var busy []int
		seen := map[int]bool{r.Conversation: true}
		for j := i - 1; j >= 0 && len(busy) < inFlight-1; j-- {
			if c := w.Requests[j].Conversation; !seen[c] {
				seen[c] = true
				busy = append(busy, last[j])
			}
		}
		best, bestMatch := -1, -1
		for j := len(slots) - 1; j >= 0; j-- {
			if contains(busy, j) {
				continue
			}
			m := slotMatch(slots[j].tokens, r.Prompt)
			if best < 0 || m > bestMatch || (m == bestMatch && slots[j].lastUsed < slots[best].lastUsed) {
				best, bestMatch = j, m
			}
		}
		cached := bestMatch
		if !slotTier {
			cached = 0
		}
		if m := l2.MatchPrompt(r.Prompt); m.CachedTokens > cached && len(m.Blocks) > 0 {
			cached = m.CachedTokens
		}
		hits[i] = cached
		l2.StoreBlocks(r.Prompt, len(r.Prompt))
		slots[best] = slot{tokens: r.Prompt, lastUsed: i + 1}
		last[i] = best
	}
	return hits, nil
}

func contains(xs []int, x int) bool {
	for _, y := range xs {
		if y == x {
			return true
		}
	}
	return false
}

// slotMatch is serveSlotKV.prefix without the planted mutant: the
// longest common prefix of resident and prompt, capped at len(prompt)-1,
// rounded down to 16 tokens; 0 for a prompt of 16 tokens or fewer.
func slotMatch(resident, prompt []int32) int {
	if len(prompt) <= prefixBlockTokens || len(resident) == 0 {
		return 0
	}
	n := min(len(resident), len(prompt))
	lcp := 0
	for lcp < n && resident[lcp] == prompt[lcp] {
		lcp++
	}
	if lcp >= len(prompt) {
		lcp = len(prompt) - 1
	}
	return lcp / prefixBlockTokens * prefixBlockTokens
}

// rowsPolicy is pdsim's static mixed policy with a prompt row cap.
type rowsPolicy struct{ rows int }

func (p rowsPolicy) Name() string { return fmt.Sprintf("static-mixed-rows-%d", p.rows) }
func (p rowsPolicy) Decide(pdsim.ClusterState) pdsim.Allocation {
	return pdsim.Allocation{MaxPrefillRowsPerStep: p.rows}
}

var errOwed = pdsim.ErrOwed

// basisRank orders bases from strongest to weakest.
func basisRank(b pdsim.PPBasis) int {
	switch b {
	case Measured:
		return 0
	case Derived:
		return 1
	case Model:
		return 2
	}
	return 3
}

// Price returns s's cost on w and hw. Step times come from pdsim's
// DefaultL4Llama1BCostModel, the only Llama-3.2-1B step-cost model in
// the tree; it is calibrated on an L4, so on any other GPU every time
// is [model], and [unverified] if any step falls outside the model's
// measured envelope (decode batch 64, step rows 512). The prefill chunk sets the model's step-row limit, the
// prompt rows per step the policy's cap, the slots its batch limit, and
// the batch wait and burst coalesce the simulator's timers. A cache
// hit removes its tokens from the request's prompt. Strategies that
// change a setting the model cannot price return an *UnpricedError.
func Price(s Strategy, w Workload, hw Hardware) (Cost, error) {
	switch {
	case s.Precision != "bf16":
		return Cost{}, &UnpricedError{"precision", "the step-cost model has no per-precision terms"}
	case s.WeightDType != "bf16":
		return Cost{}, &UnpricedError{"weight_dtype", "the step-cost model has no fp8-weight terms"}
	case s.KV != "dense":
		return Cost{}, &UnpricedError{"kv", "the step-cost model prices the dense bf16 cache only"}
	case s.GreenDecodeSMs != "":
		return Cost{}, &UnpricedError{"green_decode_sms", "the green-split coefficients are L4's (58 SMs, granularity 8) and no GB10 split fit is recorded"}
	case s.UntiledAttention:
		return Cost{}, &UnpricedError{"untiled_attention", "the step-cost model has no attention-kernel terms"}
	case s.Stages > 1 || s.Waves > 0:
		return Cost{}, &UnpricedError{"stages", fmt.Sprintf("pdsim.EvaluatePP needs a GB10 per-op receipt, none in the tree: %v", errOwed)}
	case s.PDRoles != "off":
		return Cost{}, &UnpricedError{"pd_roles", "node P/D transfer costs are L4 PCIe constants"}
	case s.TensorParallel > 1:
		return Cost{}, &UnpricedError{"tensor_parallel", errOwed.Error()}
	case s.BatchInvariant:
		return Cost{}, &UnpricedError{"batch_invariant", "no batch-invariant kernels exist to measure; the cost (expected mostly at small batch) is owed, and would be [model] until measured"}
	}
	hits, err := CachedTokens(s, w)
	if err != nil {
		return Cost{}, err
	}
	pool, err := PoolCachedTokens(s, w, servePrefixPoolBlocks)
	if err != nil {
		return Cost{}, err
	}
	poolHit := HitRate(w, pool)
	model := pdsim.DefaultL4Llama1BCostModel()
	model.MaxStepRows = s.ChunkRows
	cfg := pdsim.DefaultSimConfig(model, pdsim.LevelGPU, 1)
	cfg.MaxBatch = s.Slots
	cfg.SLO = w.SLO
	cfg.BatchWait = time.Duration(s.BatchWaitMS * float64(time.Millisecond))
	cfg.BurstCoalesce = time.Duration(s.BurstCoalesceMS * float64(time.Millisecond))
	reqs := make([]pdsim.RequestSpec, len(w.Requests))
	var prompt, cached int
	for i, r := range w.Requests {
		reqs[i] = pdsim.RequestSpec{ID: i, PromptTokens: len(r.Prompt) - hits[i], OutputTokens: r.OutputTokens}
		prompt += len(r.Prompt)
		cached += hits[i]
	}
	m := pdsim.RunClosedLoop(cfg, rowsPolicy{s.PromptRowsPerStep}, reqs, w.Concurrency)
	timeBasis := Model
	src := "pdsim DefaultL4Llama1BCostModel (L4 sm_89, 30701de16) on " + hw.Name
	if hw.Name == model.Provenance.GPU {
		timeBasis = Derived
	}
	if m.EnvelopeOwed || m.ExtrapolatedSteps > 0 {
		// Steps outside the model's own measured region are
		// extrapolated beyond its calibration: unverified.
		timeBasis = Unverified
		src += fmt.Sprintf("; %d steps outside the measured envelope, envelope owed=%v", m.ExtrapolatedSteps, m.EnvelopeOwed)
	}
	c := Cost{
		Goodput: m.GoodputTokPerSec, GoodputBasis: timeBasis, TTFTP99MS: m.TTFTP99MS,
		ExtrapolatedSteps: m.ExtrapolatedSteps, EnvelopeOwed: m.EnvelopeOwed,
	}
	hitRate := 0.0
	if prompt > 0 {
		hitRate = float64(cached) / float64(prompt)
	}
	c.Terms = []CostTerm{
		{"goodput", m.GoodputTokPerSec, "tok/s", timeBasis, src},
		{"throughput", m.ThroughputTokPerSec, "tok/s", timeBasis, src},
		{"ttft_p99", m.TTFTP99MS, "ms", timeBasis, src},
		{"itl_p99", m.ITLP99MS, "ms", timeBasis, src},
		{"prefix_hit", hitRate, "fraction", Model, "host replay of the slot ledger and the real kv.PrefixBlockCache; interleaving modelled"},
		{"prefix_hit_ideal", w.IdealHit, "fraction", Derived, "agenttrace.Ceiling over the trace (h*)"},
		{"prefix_hit_pool", poolHit, "fraction", Derived, fmt.Sprintf("the real kv.PrefixBlockCache alone (%d blocks of %d tokens), replayed over the trace in order", servePrefixPoolBlocks, prefixBlockTokens)},
	}
	if bound, err := memoryBound(s, hw); err == nil {
		c.Terms = append(c.Terms, CostTerm{"device_bytes", float64(bound), "B", Derived, "memplan.Llama; graph and library bytes 0 until measured"})
	}
	return c, nil
}

// memoryBound returns the bound of s's memory plan.
func memoryBound(s Strategy, hw Hardware) (uint64, error) {
	hw.DeviceBytes = 1 << 62
	p, err := memoryPlan(s, hw)
	if err != nil {
		return 0, err
	}
	return p.Bound(), nil
}

// isUnpriced reports whether err is an *UnpricedError.
func isUnpriced(err error) bool {
	var u *UnpricedError
	return errors.As(err, &u)
}
