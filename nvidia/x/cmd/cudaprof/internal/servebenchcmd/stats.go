package servebenchcmd

import (
	"fmt"
	"math"
	"slices"
)

// A Summary aggregates the requests of one load point. Latencies are in
// seconds and throughputs per second of the point's wall time, from the
// first request sent to the last stream ended.
type Summary struct {
	Requests int     `json:"requests"`
	Failed   int     `json:"failed"`
	Short    int     `json:"short"` // output_tokens < max_tokens under ignore_eos
	Duration float64 `json:"duration_s"`

	// EmptyVisible counts completed requests with no visible text (see
	// outcomeEmptyVisible). They add no TTFT, TPOT or ITL sample and do
	// not count toward goodput.
	EmptyVisible int `json:"empty_visible_output"`

	OutputTokens     int     `json:"output_tokens"`
	PromptTokens     int     `json:"prompt_tokens"`  // -1 if the server reported no usage
	UsageMismatch    int     `json:"usage_mismatch"` // requests whose usage count != stream tokens
	RequestRate      float64 `json:"request_throughput"`
	OutputRate       float64 `json:"output_throughput"`
	TotalTokenRate   float64 `json:"total_token_throughput,omitempty"`
	OfferedLoadBound bool    `json:"offered_load_bound,omitempty"` // true when throughput is bounded by open-loop arrival rate
	Goodput          float64 `json:"goodput"`                      // requests/s that met the SLO
	GoodFrac         float64 `json:"good_frac"`                    // fraction of requests that met the SLO

	TTFT Dist `json:"ttft"`
	TPOT Dist `json:"tpot"`
	ITL  Dist `json:"itl"`
	E2E  Dist `json:"e2e"`
}

// A Dist summarizes a sample.
type Dist struct {
	N      int     `json:"n"`
	Mean   float64 `json:"mean"`
	Median float64 `json:"p50"`
	P90    float64 `json:"p90"`
	P99    float64 `json:"p99"`
	Max    float64 `json:"max"`
}

func newDist(xs []float64) Dist {
	if len(xs) == 0 {
		return Dist{}
	}
	s := slices.Clone(xs)
	slices.Sort(s)
	var sum float64
	for _, x := range s {
		sum += x
	}
	return Dist{
		N:      len(s),
		Mean:   sum / float64(len(s)),
		Median: quantile(s, 0.50),
		P90:    quantile(s, 0.90),
		P99:    quantile(s, 0.99),
		Max:    s[len(s)-1],
	}
}

// quantile returns the q-quantile of sorted s by linear interpolation
// between closest ranks.
func quantile(s []float64, q float64) float64 {
	pos := q * float64(len(s)-1)
	lo := math.Floor(pos)
	i := int(lo)
	if i+1 >= len(s) {
		return s[len(s)-1]
	}
	return s[i] + (pos-lo)*(s[i+1]-s[i])
}

// summarize computes the summary of reqs, which ran for duration seconds,
// and reports whether it may be quoted.
func summarize(reqs []Request, duration float64, w *Workload) (*Summary, string) {
	s := &Summary{Requests: len(reqs), Duration: duration, PromptTokens: 0}
	var ttft, tpot, itl, e2e []float64
	good := 0
	for i := range reqs {
		r := &reqs[i]
		if r.Error != "" {
			s.Failed++
			continue
		}
		if w.IgnoreEOS && r.OutputTokens < r.MaxTokens {
			s.Short++
		}
		if r.UsageOutput >= 0 && r.UsageOutput != r.StreamTokens && r.Outcome != outcomeEmptyVisible {
			s.UsageMismatch++
		}
		if r.UsagePrompt < 0 || s.PromptTokens < 0 {
			s.PromptTokens = -1
		} else {
			s.PromptTokens += r.UsagePrompt
		}
		s.OutputTokens += r.OutputTokens
		e2e = append(e2e, r.E2E)
		if r.Outcome == outcomeEmptyVisible {
			s.EmptyVisible++
			continue
		}
		ttft = append(ttft, r.TTFT)
		itl = append(itl, r.ITL...)
		if r.OutputTokens >= 2 {
			tpot = append(tpot, r.TPOT())
		}
		if (w.SLOTTFT <= 0 || r.TTFT <= w.SLOTTFT) && (w.SLOTPOT <= 0 || r.TPOT() <= w.SLOTPOT) {
			good++
		}
	}
	switch {
	case s.Requests == 0:
		return nil, "no requests"
	case s.Failed > 0:
		return nil, fmt.Sprintf("%d of %d requests failed", s.Failed, s.Requests)
	case s.Short > 0:
		return nil, fmt.Sprintf("%d of %d requests stopped before max_tokens under ignore_eos", s.Short, s.Requests)
	case len(ttft) == 0:
		return nil, "no request has a first token"
	case duration <= 0:
		return nil, "zero duration"
	}
	s.RequestRate = float64(s.Requests) / duration
	s.OutputRate = float64(s.OutputTokens) / duration
	if s.PromptTokens >= 0 {
		s.TotalTokenRate = float64(s.PromptTokens+s.OutputTokens) / duration
	}
	s.Goodput = float64(good) / duration
	s.GoodFrac = float64(good) / float64(s.Requests)
	s.TTFT = newDist(ttft)
	s.TPOT = newDist(tpot)
	s.ITL = newDist(itl)
	s.E2E = newDist(e2e)
	return s, ""
}
