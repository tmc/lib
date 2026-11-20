package llmbench

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"time"
)

// A Run is one measured generation request.
type Run struct {
	// Emissions holds the time each output token was emitted, measured
	// from the start of the request. It is nondecreasing.
	Emissions []time.Duration `json:"emissions_ns"`
	// Tokens holds the emitted token IDs, one per emission.
	Tokens []int `json:"tokens"`
}

// Validate reports whether r has at least two emissions, one token per
// emission, and nondecreasing positive emission times.
func (r *Run) Validate() error {
	if len(r.Emissions) < 2 {
		return fmt.Errorf("run: %d emissions, need at least 2", len(r.Emissions))
	}
	if len(r.Tokens) != len(r.Emissions) {
		return fmt.Errorf("run: %d tokens for %d emissions", len(r.Tokens), len(r.Emissions))
	}
	if r.Emissions[0] <= 0 {
		return fmt.Errorf("run: first emission at %v", r.Emissions[0])
	}
	for i := 1; i < len(r.Emissions); i++ {
		if r.Emissions[i] < r.Emissions[i-1] {
			return fmt.Errorf("run: emission %d at %v precedes emission %d at %v", i, r.Emissions[i], i-1, r.Emissions[i-1])
		}
	}
	return nil
}

// TTFT returns the time to the first emitted token.
func (r *Run) TTFT() time.Duration { return r.Emissions[0] }

// TPOT returns the mean interval between consecutive emissions.
func (r *Run) TPOT() time.Duration {
	n := len(r.Emissions)
	return (r.Emissions[n-1] - r.Emissions[0]) / time.Duration(n-1)
}

// A Process is the result of one fresh engine process.
type Process struct {
	Arm    string `json:"arm"`    // engine name, such as "luminal" or "mk"
	Prompt []int  `json:"prompt"` // prompt token IDs as the engine received them
	Warm   []Run  `json:"warm"`   // measured requests after warmup
}

// ProcessFile is the name under which an arm writes its [Process] as JSON
// in its output directory.
const ProcessFile = "llmbench.json"

// ReadProcess reads a [Process] written as JSON and validates it.
func ReadProcess(r io.Reader) (*Process, error) {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	var p Process
	if err := dec.Decode(&p); err != nil {
		return nil, fmt.Errorf("read process: %w", err)
	}
	if err := p.Validate(); err != nil {
		return nil, fmt.Errorf("read process: %w", err)
	}
	return &p, nil
}

// WriteProcess writes p as JSON.
func WriteProcess(w io.Writer, p *Process) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(p); err != nil {
		return fmt.Errorf("write process: %w", err)
	}
	return nil
}

// Validate reports whether p has at least one warm run, every run is
// valid, and every run generated the same tokens.
func (p *Process) Validate() error {
	if len(p.Warm) == 0 {
		return errors.New("process: no warm runs")
	}
	for i := range p.Warm {
		if err := p.Warm[i].Validate(); err != nil {
			return fmt.Errorf("process: warm run %d: %w", i, err)
		}
		if !slices.Equal(p.Warm[i].Tokens, p.Warm[0].Tokens) {
			return fmt.Errorf("process: warm run %d generated different tokens than run 0", i)
		}
	}
	return nil
}

// TTFT returns the median TTFT over p's warm runs.
func (p *Process) TTFT() time.Duration {
	return p.median(func(r *Run) time.Duration { return r.TTFT() })
}

// TPOT returns the median TPOT over p's warm runs.
func (p *Process) TPOT() time.Duration {
	return p.median(func(r *Run) time.Duration { return r.TPOT() })
}

func (p *Process) median(f func(*Run) time.Duration) time.Duration {
	xs := make([]time.Duration, len(p.Warm))
	for i := range p.Warm {
		xs[i] = f(&p.Warm[i])
	}
	slices.Sort(xs)
	n := len(xs)
	if n%2 == 1 {
		return xs[n/2]
	}
	return (xs[n/2-1] + xs[n/2]) / 2
}
