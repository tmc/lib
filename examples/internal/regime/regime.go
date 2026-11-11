package regime

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"time"
)

// Features summarizes the load over a window.
type Features struct {
	ArrivalRate  float64 `json:"arrival_rate"`  // requests per second
	PromptTokens float64 `json:"prompt_tokens"` // mean prompt length
	OutputTokens float64 `json:"output_tokens"` // mean generated tokens
}

// A Range is the closed interval [Min, Max]. The zero Range is
// unconstrained: it contains every value.
type Range struct {
	Min float64 `json:"min"`
	Max float64 `json:"max"`
}

func (r Range) any() bool { return r == Range{} }

func (r Range) contains(v float64) bool { return r.any() || r.Min <= v && v <= r.Max }

// distance returns how far v lies outside r, measured in log(1+x) so that
// token counts and rates of different scales compare.
func (r Range) distance(v float64) float64 {
	switch {
	case r.any() || r.contains(v):
		return 0
	case v < r.Min:
		return math.Log1p(r.Min) - math.Log1p(v)
	default:
		return math.Log1p(v) - math.Log1p(r.Max)
	}
}

// A Regime is a named box in feature space.
type Regime struct {
	Name         string `json:"name"`
	ArrivalRate  Range  `json:"arrival_rate,omitzero"`
	PromptTokens Range  `json:"prompt_tokens,omitzero"`
	OutputTokens Range  `json:"output_tokens,omitzero"`
}

func (r Regime) ranges() [3]Range { return [3]Range{r.ArrivalRate, r.PromptTokens, r.OutputTokens} }

func (f Features) values() [3]float64 {
	return [3]float64{f.ArrivalRate, f.PromptTokens, f.OutputTokens}
}

// Contains reports whether f lies in every range of r.
func (r Regime) Contains(f Features) bool {
	v := f.values()
	for i, rg := range r.ranges() {
		if !rg.contains(v[i]) {
			return false
		}
	}
	return true
}

func (r Regime) distance(f Features) float64 {
	v := f.values()
	var d float64
	for i, rg := range r.ranges() {
		d += rg.distance(v[i])
	}
	return d
}

func (r Regime) validate() error {
	if r.Name == "" {
		return errors.New("regime has no name")
	}
	for _, rg := range r.ranges() {
		if math.IsNaN(rg.Min) || math.IsNaN(rg.Max) || rg.Min < 0 || rg.Min > rg.Max {
			return fmt.Errorf("regime %s: invalid range [%g, %g]", r.Name, rg.Min, rg.Max)
		}
	}
	return nil
}

// A Classifier maps features to regimes. Use NewClassifier to create one.
type Classifier struct {
	regimes []Regime
}

// NewClassifier returns a classifier over regimes, which are tried in
// order. Names must be distinct.
func NewClassifier(regimes []Regime) (*Classifier, error) {
	if len(regimes) == 0 {
		return nil, errors.New("classifier: no regimes")
	}
	c := new(Classifier)
	for _, r := range regimes {
		if err := c.add(r); err != nil {
			return nil, fmt.Errorf("classifier: %w", err)
		}
	}
	return c, nil
}

func (c *Classifier) add(r Regime) error {
	if err := r.validate(); err != nil {
		return err
	}
	if _, ok := c.lookup(r.Name); ok {
		return fmt.Errorf("regime %s is repeated", r.Name)
	}
	c.regimes = append(c.regimes, r)
	return nil
}

func (c *Classifier) lookup(name string) (Regime, bool) {
	i := slices.IndexFunc(c.regimes, func(r Regime) bool { return r.Name == name })
	if i < 0 {
		return Regime{}, false
	}
	return c.regimes[i], true
}

// Classify returns the first regime containing f and true. If no regime
// contains f, it returns the nearest regime and false.
func (c *Classifier) Classify(f Features) (string, bool) {
	best, bestD := "", math.Inf(1)
	for _, r := range c.regimes {
		d := r.distance(f)
		if d == 0 {
			return r.Name, true
		}
		if d < bestD {
			best, bestD = r.Name, d
		}
	}
	return best, false
}

// Regimes returns the classifier's regimes in order.
func (c *Classifier) Regimes() []Regime { return slices.Clone(c.regimes) }

// An Action is what a Controller asks its caller to do.
type Action int

const (
	None      Action = iota
	Switch           // run the plan of Event.To
	Reextract        // start a background re-extraction for Event.Features
)

func (a Action) String() string {
	switch a {
	case None:
		return "none"
	case Switch:
		return "switch"
	case Reextract:
		return "reextract"
	}
	return fmt.Sprintf("Action(%d)", int(a))
}

// An Event is one Controller decision.
type Event struct {
	Action   Action
	At       time.Time
	From, To string
	Features Features
}

// Stats counts a controller's decisions. Fallbacks counts observations
// outside the hull, run on the nearest in-hull regime.
type Stats struct {
	Observations uint64 `json:"observations"`
	Switches     uint64 `json:"switches"`
	Reextracts   uint64 `json:"reextracts"`
	Fallbacks    uint64 `json:"fallbacks"`
	Admitted     uint64 `json:"admitted"`
	Refused      uint64 `json:"refused"`
}

// A Controller decides when to switch regimes and when to re-extract.
// It is not safe for concurrent use. Use NewController to create one.
type Controller struct {
	cls     *Classifier
	dwell   time.Duration
	current string

	// candidate is the classification differing from current, held
	// since candidateAt.
	candidate   string
	candidateAt time.Time

	// outside is set while observations lie outside the hull, since
	// outsideAt; triggered once this episode has started its
	// re-extraction. pending is set while that re-extraction runs, for
	// the features in pendingFor.
	outside    bool
	outsideAt  time.Time
	triggered  bool
	pending    bool
	pendingFor Features

	stats Stats
}

// NewController returns a controller over cls that starts in regime
// initial. A classification takes effect only after holding for dwell,
// which must be positive.
func NewController(cls *Classifier, initial string, dwell time.Duration) (*Controller, error) {
	if cls == nil {
		return nil, errors.New("controller: nil classifier")
	}
	if dwell <= 0 {
		return nil, fmt.Errorf("controller: invalid dwell %v", dwell)
	}
	if _, ok := cls.lookup(initial); !ok {
		return nil, fmt.Errorf("controller: unknown initial regime %q", initial)
	}
	return &Controller{cls: cls, dwell: dwell, current: initial}, nil
}

// Current returns the regime whose plan should run.
func (c *Controller) Current() string { return c.current }

// Pending reports whether a re-extraction is awaiting Admit or Refuse.
func (c *Controller) Pending() bool { return c.pending }

// Stats returns the controller's counters.
func (c *Controller) Stats() Stats { return c.stats }

// Regimes returns the regimes the controller classifies into, including
// those it has admitted, in order.
func (c *Controller) Regimes() []Regime { return c.cls.Regimes() }

// Observe records features f observed at time t, which must not precede
// earlier observations, and returns the resulting decision.
func (c *Controller) Observe(t time.Time, f Features) Event {
	c.stats.Observations++
	name, in := c.cls.Classify(f)
	if cur, _ := c.cls.lookup(c.current); cur.Contains(f) {
		name, in = c.current, true
	}

	ev := Event{At: t, From: c.current, Features: f}
	switch {
	case in:
		c.outside, c.triggered = false, false
	case !c.outside:
		c.outside, c.outsideAt = true, t
	}
	if !in {
		c.stats.Fallbacks++
		if !c.triggered && !c.pending && t.Sub(c.outsideAt) >= c.dwell {
			c.triggered, c.pending, c.pendingFor = true, true, f
			c.stats.Reextracts++
			ev.Action = Reextract
			return ev
		}
	}

	if name == c.current {
		c.candidate = ""
		return ev
	}
	if name != c.candidate {
		c.candidate, c.candidateAt = name, t
	}
	if t.Sub(c.candidateAt) < c.dwell {
		return ev
	}
	c.current, c.candidate = name, ""
	c.stats.Switches++
	ev.Action, ev.To = Switch, name
	return ev
}

// Admit adds r, the admitted result of the pending re-extraction, to the
// classifier. Later observations it contains classify as r, subject to the
// dwell. Admit fails if no re-extraction is pending, if r is invalid or
// its name is taken, or if r does not contain the features that triggered
// the re-extraction.
func (c *Controller) Admit(r Regime) error {
	if !c.pending {
		return errors.New("admit: no re-extraction pending")
	}
	if !r.Contains(c.pendingFor) {
		return fmt.Errorf("admit: regime %s does not contain the features %+v that triggered it", r.Name, c.pendingFor)
	}
	if err := c.cls.add(r); err != nil {
		return fmt.Errorf("admit: %w", err)
	}
	c.pending = false
	c.stats.Admitted++
	return nil
}

// Refuse records that the pending re-extraction was not admitted. The
// controller stays on the nearest in-hull regime and does not re-extract
// again until the load has returned to the hull and left it.
func (c *Controller) Refuse() error {
	if !c.pending {
		return errors.New("refuse: no re-extraction pending")
	}
	c.pending = false
	c.stats.Refused++
	return nil
}
