package main

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/examples/internal/llmbench"
)

// A PointInfo is what the adapter records about one point beyond its
// llmbench.Point.
type PointInfo struct {
	Concurrency     int           `json:"concurrency"`
	Effective       int           `json:"effective_concurrency"`
	Source          string        `json:"source,omitempty"`
	PromptSetSHA256 string        `json:"prompt_set_sha256"` // llmbench.Point.PromptSet
	Duration        time.Duration `json:"duration_ns"`       // first send to last emission
	Summary         Summary       `json:"summary"`
	Requests        []SGLangInfo  `json:"requests"`
}

// A SGLangInfo is what SGLang reported about one request beyond its
// emitted tokens and logprobs.
type SGLangInfo struct {
	Chunks       int              `json:"chunks"` // stream events that added tokens
	CachedTokens int              `json:"cached_tokens"`
	FinishReason string           `json:"finish_reason"`
	TopLogprobs  [][]TokenLogprob `json:"top_logprobs,omitempty"`
}

// A Summary gives a point's latency at the llmbench boundary, in
// milliseconds, and its output throughput.
type Summary struct {
	TTFTP50       float64 `json:"ttft_p50_ms"`
	TTFTP99       float64 `json:"ttft_p99_ms"`
	TPOTP50       float64 `json:"tpot_p50_ms"`
	TPOTP99       float64 `json:"tpot_p99_ms"`
	OutputTokPerS float64 `json:"output_tok_per_s"`
}

// RunPoint sends wp's warmup prompts, then its measured prompts, each with
// up to wp.Concurrency requests in flight, and returns the measured point.
// Any request that fails or does not check out fails the point.
func (c *Client) RunPoint(ctx context.Context, wp WorkloadPoint) (*llmbench.Point, *PointInfo, error) {
	if _, _, _, err := c.send(ctx, wp.Warmup, wp.Concurrency); err != nil {
		return nil, nil, fmt.Errorf("point c=%d: warmup: %w", wp.Concurrency, err)
	}
	reqs, infos, eff, err := c.send(ctx, wp.Measured, wp.Concurrency)
	if err != nil {
		return nil, nil, fmt.Errorf("point c=%d: %w", wp.Concurrency, err)
	}
	p := &llmbench.Point{Arm: "sglang", Concurrency: wp.Concurrency, Effective: eff, Requests: reqs}
	if err := p.Validate(); err != nil {
		return nil, nil, fmt.Errorf("point c=%d: %w", wp.Concurrency, err)
	}
	info := &PointInfo{Concurrency: wp.Concurrency, Effective: eff, Source: wp.Source, PromptSetSHA256: p.PromptSet(), Requests: infos}
	var tokens int
	for _, r := range reqs {
		info.Duration = max(info.Duration, r.Start+r.Emissions[len(r.Emissions)-1])
		tokens += len(r.Tokens)
	}
	info.Summary = summarize(reqs, tokens, info.Duration)
	return p, info, nil
}

// send runs prompts with up to conc in flight, taking prompts in order,
// and returns the requests in prompt order and the most in flight at once.
func (c *Client) send(ctx context.Context, prompts []Prompt, conc int) ([]llmbench.Request, []SGLangInfo, int, error) {
	now := c.now
	if now == nil {
		now = time.Now
	}
	var (
		reqs     = make([]llmbench.Request, len(prompts))
		infos    = make([]SGLangInfo, len(prompts))
		errOnce  sync.Once
		firstErr error
		next     atomic.Int64
		inflight atomic.Int64
		peak     atomic.Int64
		wg       sync.WaitGroup
		start    = now()
	)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	for range min(conc, len(prompts)) {
		wg.Go(func() {
			for {
				i := int(next.Add(1)) - 1
				if i >= len(prompts) || ctx.Err() != nil {
					return
				}
				n := inflight.Add(1)
				for {
					p := peak.Load()
					if n <= p || peak.CompareAndSwap(p, n) {
						break
					}
				}
				at := now().Sub(start)
				res, err := c.request(ctx, prompts[i])
				inflight.Add(-1)
				if err != nil {
					// The first failure is the cause; the requests it
					// cancels fail after it.
					errOnce.Do(func() { firstErr = fmt.Errorf("request %d: %w", i, err) })
					cancel()
					return
				}
				reqs[i] = llmbench.Request{
					PromptSHA256: llmbench.HashPrompt(prompts[i].InputIDs),
					InputIDs:     prompts[i].InputIDs,
					Start:        at,
					Run:          res.Run,
					Logprobs:     res.Logprobs,
				}
				infos[i] = SGLangInfo{Chunks: res.Chunks, CachedTokens: res.CachedTokens, FinishReason: res.FinishReason, TopLogprobs: res.TopLogprobs}
			}
		})
	}
	wg.Wait()
	if firstErr != nil {
		return nil, nil, 0, firstErr
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, 0, err
	}
	return reqs, infos, int(peak.Load()), nil
}

func (c *Client) request(ctx context.Context, p Prompt) (*Result, error) {
	lines, err := c.Generate(ctx, p)
	if err != nil {
		return nil, err
	}
	res, err := ParseStream(lines)
	if err != nil {
		return nil, err
	}
	if err := res.Check(p); err != nil {
		return nil, err
	}
	return res, nil
}

func summarize(reqs []llmbench.Request, tokens int, d time.Duration) Summary {
	ttft := make([]time.Duration, len(reqs))
	tpot := make([]time.Duration, len(reqs))
	for i := range reqs {
		ttft[i], tpot[i] = reqs[i].TTFT(), reqs[i].TPOT()
	}
	var s Summary
	s.TTFTP50, s.TTFTP99 = percentile(ttft, 50), percentile(ttft, 99)
	s.TPOTP50, s.TPOTP99 = percentile(tpot, 50), percentile(tpot, 99)
	if d > 0 {
		s.OutputTokPerS = float64(tokens) / d.Seconds()
	}
	return s
}

// percentile returns the q-th percentile of xs in milliseconds, linearly
// interpolated between closest ranks.
func percentile(xs []time.Duration, q float64) float64 {
	s := slices.Clone(xs)
	slices.Sort(s)
	pos := q / 100 * float64(len(s)-1)
	i := int(pos)
	if i+1 >= len(s) {
		return ms(s[len(s)-1])
	}
	f := pos - float64(i)
	return ms(s[i])*(1-f) + ms(s[i+1])*f
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
