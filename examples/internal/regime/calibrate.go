package regime

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/x/loadprofile"
)

// ErrOwed reports a regime threshold that no recorded load supplies.
var ErrOwed = errors.New("regime: threshold owed: no recorded load")

// FeaturesOf returns the classifier features of a load profile window.
func FeaturesOf(f loadprofile.Features) Features {
	return Features{ArrivalRate: f.ArrivalRate, PromptTokens: f.PromptTokens, OutputTokens: f.OutputTokens}
}

// A RowCount is a number of decode rows and the steps that ran it.
type RowCount struct {
	Rows  int `json:"rows"`
	Steps int `json:"steps"`
}

// A Calibrated regime is a regime read from a recorded load profile, with
// the load its plan should be tuned on.
type Calibrated struct {
	Regime
	Source loadprofile.Source `json:"source"`
	Run    loadprofile.Run    `json:"run"`
	// Windows is the number of full windows of the calibration span
	// that have arrivals.
	Windows int `json:"windows"`
	// DecodeRows counts steps by decode rows, fewest rows first.
	DecodeRows []RowCount `json:"decode_rows"`
	// DecodeContexts counts decode rows by context length.
	DecodeContexts []loadprofile.ContextBucket `json:"decode_contexts"`
}

// FromProfile returns the regime named name that the load recorded in p
// supports. Its prompt and output ranges are the shortest and longest
// prompt and final output of the requests in p, so a window of any span
// over that load has its means inside them. Its arrival rate is at most
// the peak rate of p's arrivals over any interval of the given span, as a
// [Window] of that span ending at an arrival reads it. A window whose span
// is a multiple of span is that many such intervals end to end and cannot
// exceed the peak either. The aligned [loadprofile.Profile.Windows] do not
// bound it: a window straddling two of them can read higher than both.
// The rate has no lower bound: a window that has not yet seen a full span
// of load reads low, and no recording shows a plan that differs at low
// rates.
//
// FromProfile returns an error wrapping ErrOwed if p does not record the
// run's identity, arrivals, or complete output lengths, or if no window
// of the span has arrivals.
func FromProfile(name string, p *loadprofile.Profile, span time.Duration) (Calibrated, error) {
	if p == nil || span <= 0 {
		return Calibrated{}, fmt.Errorf("calibrate %s: no profile or invalid span %v", name, span)
	}
	for _, o := range p.Owed {
		switch o.Input {
		case "run_identity", "arrivals", "output_tokens":
			return Calibrated{}, fmt.Errorf("calibrate %s: %s: %s: %w", name, o.Input, o.Reason, ErrOwed)
		}
	}
	if p.Run == nil {
		return Calibrated{}, fmt.Errorf("calibrate %s: run_identity: %w", name, ErrOwed)
	}
	c := Calibrated{Regime: Regime{Name: name}, Source: p.Source, Run: *p.Run}
	prompt, output := Range{Min: -1}, Range{Min: -1}
	widen := func(r *Range, v float64) {
		if r.Min < 0 || v < r.Min {
			r.Min = v
		}
		r.Max = max(r.Max, v)
	}
	for _, q := range p.Requests {
		widen(&prompt, float64(q.PromptTokens))
		if q.Complete {
			widen(&output, float64(q.OutputTokens))
		}
	}
	if output.Min < 0 {
		return Calibrated{}, fmt.Errorf("calibrate %s: output_tokens: no complete request: %w", name, ErrOwed)
	}
	for _, w := range p.Windows(span) {
		if w.Arrivals > 0 {
			c.Windows++
		}
	}
	if c.Windows == 0 {
		return Calibrated{}, fmt.Errorf("calibrate %s: arrivals: no %v window has one: %w", name, span, ErrOwed)
	}
	c.ArrivalRate.Max = float64(peakArrivals(p.Requests, span)) / span.Seconds()
	c.PromptTokens, c.OutputTokens = prompt, output

	rows := make(map[int]int)
	for _, s := range p.Shapes {
		rows[s.DecodeRows] += s.Steps
	}
	for r, n := range rows {
		c.DecodeRows = append(c.DecodeRows, RowCount{r, n})
	}
	slices.SortFunc(c.DecodeRows, func(a, b RowCount) int { return a.Rows - b.Rows })
	c.DecodeContexts = slices.Clone(p.DecodeContexts)
	return c, nil
}

// peakArrivals returns the most arrivals of rs, sorted by arrival, in any
// interval (t-span, t]. The peak is reached with t at an arrival.
func peakArrivals(rs []loadprofile.Request, span time.Duration) int {
	n, lo := 0, 0
	for hi, q := range rs {
		for !rs[lo].Arrival.After(q.Arrival.Add(-span)) {
			lo++
		}
		n = max(n, hi-lo+1)
	}
	return n
}

// A Calibration is the regimes a server classifies load into, each read
// from a recorded load profile, and the thresholds no recording supplies.
type Calibration struct {
	// Span is the window span the arrival rates were read over.
	Span    Duration           `json:"span"`
	Regimes []Calibrated       `json:"regimes"`
	Owed    []loadprofile.Owed `json:"owed"`
}

// Classifier returns a classifier over c's regimes, in order.
func (c *Calibration) Classifier() (*Classifier, error) {
	rs := make([]Regime, len(c.Regimes))
	for i, r := range c.Regimes {
		rs[i] = r.Regime
	}
	return NewClassifier(rs)
}

// A Duration is a time.Duration that encodes as a string such as "5s".
type Duration time.Duration

func (d Duration) MarshalJSON() ([]byte, error) { return json.Marshal(time.Duration(d).String()) }

func (d *Duration) UnmarshalJSON(b []byte) error {
	var s string
	if err := json.Unmarshal(b, &s); err != nil {
		return err
	}
	v, err := time.ParseDuration(s)
	if err != nil {
		return err
	}
	*d = Duration(v)
	return nil
}
