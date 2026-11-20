package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
)

// A Workload is the requests of one process, in token IDs, so that every
// engine receives the same input and no engine's tokenizer is on the
// measured path.
type Workload struct {
	Name   string          `json:"name"`
	Points []WorkloadPoint `json:"points"`
}

// A WorkloadPoint is one load point: Warmup requests are sent first and
// not measured, then Measured requests are sent with Concurrency in flight.
type WorkloadPoint struct {
	Concurrency int      `json:"concurrency"`
	Source      string   `json:"source,omitempty"` // how the prompts were made
	Warmup      []Prompt `json:"warmup"`
	Measured    []Prompt `json:"measured"`
}

// A Prompt is one request's input.
type Prompt struct {
	InputIDs     []int `json:"input_ids"`
	MaxNewTokens int   `json:"max_new_tokens"`
}

// ReadWorkload reads a [Workload] written as JSON and validates it.
func ReadWorkload(r io.Reader) (*Workload, error) {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	var w Workload
	if err := dec.Decode(&w); err != nil {
		return nil, fmt.Errorf("read workload: %w", err)
	}
	if err := w.validate(); err != nil {
		return nil, fmt.Errorf("read workload: %w", err)
	}
	return &w, nil
}

func (w *Workload) validate() error {
	if len(w.Points) == 0 {
		return errors.New("no points")
	}
	for i, p := range w.Points {
		if p.Concurrency < 1 {
			return fmt.Errorf("point %d: concurrency %d", i, p.Concurrency)
		}
		if len(p.Measured) == 0 {
			return fmt.Errorf("point %d: no measured prompts", i)
		}
		for j, q := range append(append([]Prompt{}, p.Warmup...), p.Measured...) {
			if len(q.InputIDs) == 0 || q.MaxNewTokens < 2 {
				return fmt.Errorf("point %d: prompt %d: %d input IDs, max_new_tokens %d, want at least 1 and 2", i, j, len(q.InputIDs), q.MaxNewTokens)
			}
		}
	}
	return nil
}
