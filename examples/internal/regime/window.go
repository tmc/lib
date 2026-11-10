package regime

import (
	"fmt"
	"slices"
	"time"
)

type sample struct {
	at             time.Time
	prompt, output int
}

// A Window summarizes the requests that arrived in the last span of time.
// It is not safe for concurrent use. Use NewWindow to create one.
type Window struct {
	span    time.Duration
	samples []sample // in arrival order
}

// NewWindow returns a window over the given span, which must be positive.
func NewWindow(span time.Duration) (*Window, error) {
	if span <= 0 {
		return nil, fmt.Errorf("window: invalid span %v", span)
	}
	return &Window{span: span}, nil
}

// Add records a request that arrived at t with the given prompt and output
// token counts. Requests may be added in any order, such as the order in
// which they finish.
func (w *Window) Add(t time.Time, promptTokens, outputTokens int) error {
	if promptTokens < 0 || outputTokens < 0 {
		return fmt.Errorf("window: invalid token counts %d and %d", promptTokens, outputTokens)
	}
	i, _ := slices.BinarySearchFunc(w.samples, t, func(s sample, t time.Time) int { return s.at.Compare(t) })
	w.samples = slices.Insert(w.samples, i, sample{t, promptTokens, outputTokens})
	return nil
}

// Features returns the features of the requests that arrived in (t-span, t],
// dropping older ones, and whether there were any.
func (w *Window) Features(t time.Time) (Features, bool) {
	i := 0
	for i < len(w.samples) && !w.samples[i].at.After(t.Add(-w.span)) {
		i++
	}
	w.samples = w.samples[i:]
	var f Features
	n := 0
	for _, s := range w.samples {
		if s.at.After(t) {
			break
		}
		f.PromptTokens += float64(s.prompt)
		f.OutputTokens += float64(s.output)
		n++
	}
	if n == 0 {
		return Features{}, false
	}
	f.ArrivalRate = float64(n) / w.span.Seconds()
	f.PromptTokens /= float64(n)
	f.OutputTokens /= float64(n)
	return f, true
}
