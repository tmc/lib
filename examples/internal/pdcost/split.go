package pdcost

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"strings"
)

// A Config identifies one whole serving configuration: the layout, topology,
// chunk size and load a capture was measured under. Labels are categorical
// and Axes numeric, for example Labels{"topology": "tp1"} and
// Axes{"prefill_sm_fraction": 0.25, "chunk_tokens": 512, "concurrency": 4}.
type Config struct {
	Name   string             `json:"name"`
	Labels map[string]string  `json:"labels,omitempty"`
	Axes   map[string]float64 `json:"axes,omitempty"`
}

// A ConfigCapture holds the measured steps of one configuration.
type ConfigCapture struct {
	Config  Config  `json:"config"`
	Capture Capture `json:"capture"`
}

// A Split assigns whole configurations to fitting or hold-out by name. It is
// fixed before any fit; FitSplit records it in the model and EvaluateSplit
// scores only its held-out configurations. Interpolate names the numeric
// axes the fitted coefficients vary over; other axes and all labels only
// bound the fitted range.
type Split struct {
	Name        string   `json:"name"`
	Fit         []string `json:"fit"`
	HeldOut     []string `json:"held_out"`
	Interpolate []string `json:"interpolate,omitempty"`
}

// SHA256 returns a digest of s that ignores the order of its name lists.
func (s Split) SHA256() string {
	s.Fit, s.HeldOut, s.Interpolate = sorted(s.Fit), sorted(s.HeldOut), sorted(s.Interpolate)
	data, _ := json.Marshal(s)
	return fmt.Sprintf("%x", sha256.Sum256(data))
}

func sorted(v []string) []string {
	v = slices.Clone(v)
	sort.Strings(v)
	return v
}

func (s Split) validate() error {
	if s.Name == "" || len(s.Fit) == 0 || len(s.HeldOut) == 0 {
		return fmt.Errorf("pdcost: split needs a name, fit and held-out configurations")
	}
	seen := map[string]bool{}
	for _, name := range append(slices.Clone(s.Fit), s.HeldOut...) {
		if name == "" || seen[name] {
			return fmt.Errorf("pdcost: split configuration %q empty or repeated", name)
		}
		seen[name] = true
	}
	axes := map[string]bool{}
	for _, axis := range s.Interpolate {
		if axis == "" || axes[axis] {
			return fmt.Errorf("pdcost: split axis %q empty or repeated", axis)
		}
		axes[axis] = true
	}
	if len(s.Interpolate) > maxAxes {
		return fmt.Errorf("pdcost: split interpolates more than %d axes", maxAxes)
	}
	return nil
}

// maxAxes bounds the 2^k corner coefficient sets of an interpolated model.
const maxAxes = 4

func (c Config) validate() error {
	if c.Name == "" {
		return fmt.Errorf("pdcost: configuration name required")
	}
	for k, v := range c.Labels {
		if k == "" || v == "" {
			return fmt.Errorf("pdcost: configuration %q has an empty label", c.Name)
		}
	}
	for k, v := range c.Axes {
		if k == "" || !finite(v) {
			return fmt.Errorf("pdcost: configuration %q has an invalid axis %q", c.Name, k)
		}
	}
	return nil
}

func (c Config) clone() *Config {
	c.Labels, c.Axes = maps.Clone(c.Labels), maps.Clone(c.Axes)
	return &c
}

// ConfigRange is the range of the fitted configurations: the label values
// seen for each label and the minimum and maximum of each numeric axis. It is
// an axis-aligned box. The box contains the configurations' convex hull, so
// a configuration inside the range can still lie outside the hull.
type ConfigRange struct {
	Labels map[string][]string `json:"labels,omitempty"`
	Min    map[string]float64  `json:"min,omitempty"`
	Max    map[string]float64  `json:"max,omitempty"`
}

func newRange(configs []Config) (*ConfigRange, error) {
	r := &ConfigRange{Labels: map[string][]string{}, Min: map[string]float64{}, Max: map[string]float64{}}
	first := configs[0]
	for _, c := range configs {
		if !sameKeys(c.Labels, first.Labels) || !sameKeys(c.Axes, first.Axes) {
			return nil, fmt.Errorf("pdcost: fitted configurations %q and %q name different labels or axes", first.Name, c.Name)
		}
		for k, v := range c.Labels {
			if !slices.Contains(r.Labels[k], v) {
				r.Labels[k] = append(r.Labels[k], v)
				sort.Strings(r.Labels[k])
			}
		}
		for k, v := range c.Axes {
			if lo, ok := r.Min[k]; !ok || v < lo {
				r.Min[k] = v
			}
			if hi, ok := r.Max[k]; !ok || v > hi {
				r.Max[k] = v
			}
		}
	}
	if len(r.Labels) == 0 {
		r.Labels = nil
	}
	if len(r.Min) == 0 {
		r.Min, r.Max = nil, nil
	}
	return r, nil
}

func sameKeys[V any](a, b map[string]V) bool {
	if len(a) != len(b) {
		return false
	}
	for k := range a {
		if _, ok := b[k]; !ok {
			return false
		}
	}
	return true
}

func (r *ConfigRange) validate() error {
	for k, values := range r.Labels {
		if k == "" || len(values) == 0 || !slices.IsSorted(values) || len(slices.Compact(slices.Clone(values))) != len(values) || slices.Contains(values, "") {
			return fmt.Errorf("pdcost: invalid configuration range label %q", k)
		}
	}
	if !sameKeys(r.Min, r.Max) {
		return fmt.Errorf("pdcost: invalid configuration range axes")
	}
	for k, lo := range r.Min {
		if hi := r.Max[k]; k == "" || !finite(lo) || !finite(hi) || lo > hi {
			return fmt.Errorf("pdcost: invalid configuration range axis %q", k)
		}
	}
	return nil
}

// Outside reports, in sorted order, each way c lies outside r: a label value
// or label not seen in the fit, an axis value outside its fitted bounds, or
// a fitted label or axis that c lacks. It returns nil when c is inside r.
func (r *ConfigRange) Outside(c Config) []string {
	var out []string
	for k, values := range r.Labels {
		v, ok := c.Labels[k]
		switch {
		case !ok:
			out = append(out, fmt.Sprintf("label %s missing", k))
		case !slices.Contains(values, v):
			out = append(out, fmt.Sprintf("label %s=%s not fitted", k, v))
		}
	}
	for k := range c.Labels {
		if _, ok := r.Labels[k]; !ok {
			out = append(out, fmt.Sprintf("label %s not fitted", k))
		}
	}
	for k, lo := range r.Min {
		v, ok := c.Axes[k]
		switch {
		case !ok:
			out = append(out, fmt.Sprintf("axis %s missing", k))
		case v < lo || v > r.Max[k]:
			out = append(out, fmt.Sprintf("axis %s=%g outside [%g, %g]", k, v, lo, r.Max[k]))
		}
	}
	for k := range c.Axes {
		if _, ok := r.Min[k]; !ok {
			out = append(out, fmt.Sprintf("axis %s not fitted", k))
		}
	}
	sort.Strings(out)
	return out
}

func (m *Model) validateConfigs() error {
	if m.Range == nil {
		if m.Split != nil || len(m.Axes) > 0 || m.Config != nil || len(m.OutOfRange) > 0 {
			return fmt.Errorf("pdcost: configuration fields without a configuration range")
		}
		return nil
	}
	if err := m.Range.validate(); err != nil {
		return err
	}
	if m.Split != nil {
		if err := m.Split.validate(); err != nil {
			return err
		}
	}
	if len(m.Axes) > maxAxes {
		return fmt.Errorf("pdcost: more than %d interpolated axes", maxAxes)
	}
	for i, axis := range m.Axes {
		lo, ok := m.Range.Min[axis]
		if !ok || !(lo < m.Range.Max[axis]) || slices.Contains(m.Axes[:i], axis) {
			return fmt.Errorf("pdcost: interpolated axis %q must vary across fitted configurations", axis)
		}
	}
	if m.Config != nil {
		if len(m.Axes) > 0 {
			return fmt.Errorf("pdcost: bound model keeps interpolated axes")
		}
		if err := m.Config.validate(); err != nil {
			return err
		}
		if !slices.Equal(m.OutOfRange, m.Range.Outside(*m.Config)) {
			return fmt.Errorf("pdcost: out-of-range record does not match configuration")
		}
	} else if len(m.OutOfRange) > 0 {
		return fmt.Errorf("pdcost: out-of-range record without a configuration")
	}
	return nil
}

// weights returns c's multilinear weight at each corner of the interpolated
// axes. Axis values outside the fitted range are clamped to it.
func (m *Model) weights(c Config) ([]float64, error) {
	w := []float64{1}
	for _, axis := range m.Axes {
		v, ok := c.Axes[axis]
		if !ok {
			return nil, fmt.Errorf("pdcost: configuration %q lacks interpolated axis %q", c.Name, axis)
		}
		lo, hi := m.Range.Min[axis], m.Range.Max[axis]
		z := math.Min(1, math.Max(0, (v-lo)/(hi-lo)))
		next := make([]float64, 0, 2*len(w))
		for _, x := range w {
			next = append(next, x*(1-z))
		}
		for _, x := range w {
			next = append(next, x*z)
		}
		w = next
	}
	return w, nil
}

// corners names each corner of the interpolated axes, as "axis=value,...".
func (m *Model) corners() []string {
	names := []string{""}
	for _, axis := range m.Axes {
		var next []string
		for _, v := range []float64{m.Range.Min[axis], m.Range.Max[axis]} {
			for _, name := range names {
				if name != "" {
					name += ","
				}
				next = append(next, fmt.Sprintf("%s%s=%g", name, axis, v))
			}
		}
		names = next
	}
	return names
}

// At returns m bound to configuration c. Interpolated coefficients are
// evaluated at c's axis values, clamped to the fitted range. The result
// records c and, in OutOfRange, how c lies outside the fitted configuration
// range; its predictions are then all marked extrapolated. m is unchanged.
func (m *Model) At(c Config) (*Model, error) {
	if err := m.validate(); err != nil {
		return nil, err
	}
	if m.Range == nil {
		return nil, fmt.Errorf("pdcost: model has no configuration range")
	}
	if err := c.validate(); err != nil {
		return nil, err
	}
	w, err := m.weights(c)
	if err != nil {
		return nil, err
	}
	out := *m
	out.Config = c.clone()
	out.OutOfRange = m.Range.Outside(c)
	out.Axes = nil
	out.Pieces = make([]Piece, len(m.Pieces))
	for i, p := range m.Pieces {
		if len(m.Axes) > 0 {
			ops := map[string]Coefficients{}
			for op := range p.Corners[0] {
				set := make([]Coefficients, len(p.Corners))
				for j, corner := range p.Corners {
					set[j] = corner[op]
				}
				ops[op] = mix(set, w)
			}
			p.Ops, p.Corners = ops, nil
		}
		out.Pieces[i] = p
	}
	if err := out.validate(); err != nil {
		return nil, err
	}
	return &out, nil
}

// FitSplit fits one model to the split's fit configurations, as Fit does,
// after checking that every capture is named by the split exactly once. The
// captures must share measurement kind, commit, GPU, driver and shape. Step
// IDs are prefixed with their configuration name. A held-out capture whose
// run identity equals a fit capture's is refused, and the fitted model
// records no run identity. With interpolated axes,
// every per-op coefficient is multilinear over the axes' fitted range, so a
// held-out value between two fitted values interpolates between their fits.
func FitSplit(s Split, captures []ConfigCapture, cuts []int) (*Model, error) {
	byName, err := s.captures(captures, true)
	if err != nil {
		return nil, err
	}
	var configs []Config
	var samples []Sample
	provenance := byName[s.Fit[0]].Capture.Provenance
	provenance.Sources = nil
	// Each fit configuration is a different run; the merged model has no
	// single run identity.
	provenance.Run = nil
	workloads := map[string]bool{}
	for _, name := range s.Fit {
		cc := byName[name]
		p := cc.Capture.Provenance
		if p.Kind != provenance.Kind || p.Commit != provenance.Commit || p.GPU != provenance.GPU || p.Driver != provenance.Driver || p.Shape != provenance.Shape {
			return nil, fmt.Errorf("pdcost: configuration %q provenance differs from %q", name, s.Fit[0])
		}
		workloads[p.Workload] = true
		provenance.Sources = append(provenance.Sources, p.Sources...)
		configs = append(configs, cc.Config)
	}
	provenance.Workload = strings.Join(opNames(workloads), "+")
	r, err := newRange(configs)
	if err != nil {
		return nil, err
	}
	m := &Model{Range: r, Axes: slices.Clone(s.Interpolate)}
	for _, axis := range m.Axes {
		if lo, ok := r.Min[axis]; !ok || !(lo < r.Max[axis]) {
			return nil, fmt.Errorf("pdcost: interpolated axis %q must vary across fitted configurations", axis)
		}
	}
	var weights [][]float64
	for _, name := range s.Fit {
		cc := byName[name]
		w, err := m.weights(cc.Config)
		if err != nil {
			return nil, err
		}
		for _, sample := range cc.Capture.Samples {
			sample.ID = name + "/" + sample.ID
			samples = append(samples, sample)
			weights = append(weights, w)
		}
	}
	var corners []string
	if len(m.Axes) > 0 {
		corners = m.corners()
	}
	fitted, err := fit(provenance, samples, corners, weights, cuts)
	if err != nil {
		return nil, err
	}
	fitted.Range, fitted.Axes = r, m.Axes
	split := s
	split.Fit, split.HeldOut, split.Interpolate = slices.Clone(s.Fit), slices.Clone(s.HeldOut), slices.Clone(s.Interpolate)
	fitted.Split = &split
	if err := fitted.validate(); err != nil {
		return nil, err
	}
	return fitted, nil
}

// captures indexes captures by configuration name. Every capture must be
// named by s; with all set, every configuration s names must be present,
// otherwise only the held-out ones.
func (s Split) captures(captures []ConfigCapture, all bool) (map[string]ConfigCapture, error) {
	if err := s.validate(); err != nil {
		return nil, err
	}
	named := map[string]bool{}
	for _, name := range s.Fit {
		named[name] = true
	}
	for _, name := range s.HeldOut {
		named[name] = true
	}
	out := map[string]ConfigCapture{}
	for _, cc := range captures {
		if err := cc.Config.validate(); err != nil {
			return nil, err
		}
		if !named[cc.Config.Name] {
			return nil, fmt.Errorf("pdcost: configuration %q is not in split %q", cc.Config.Name, s.Name)
		}
		if _, ok := out[cc.Config.Name]; ok {
			return nil, fmt.Errorf("pdcost: configuration %q repeated", cc.Config.Name)
		}
		if err := validateCapture(cc.Capture); err != nil {
			return nil, fmt.Errorf("pdcost: configuration %q: %w", cc.Config.Name, err)
		}
		out[cc.Config.Name] = cc
	}
	// A held-out capture with a fit capture's run identity is that run
	// relabelled, not a different configuration.
	for _, held := range s.HeldOut {
		h, ok := out[held]
		if !ok || h.Capture.Provenance.Run == nil {
			continue
		}
		for _, fit := range s.Fit {
			f, ok := out[fit]
			if ok && f.Capture.Provenance.Run != nil && f.Capture.Provenance.Run.Digest() == h.Capture.Provenance.Run.Digest() {
				return nil, fmt.Errorf("pdcost: held-out configuration %q has the run identity of fit configuration %q", held, fit)
			}
		}
	}
	want := s.HeldOut
	if all {
		want = append(slices.Clone(s.Fit), s.HeldOut...)
	}
	for _, name := range want {
		if _, ok := out[name]; !ok {
			return nil, fmt.Errorf("pdcost: split configuration %q has no capture", name)
		}
	}
	return out, nil
}

// A ConfigReport scores one held-out configuration. OutOfRange is non-empty
// when the configuration or any of its step compositions lies outside the
// fitted range.
type ConfigReport struct {
	Config     string   `json:"config"`
	OutOfRange []string `json:"out_of_range,omitempty"`
	Report
}

// An ErrorSummary pools absolute relative step errors over configurations.
// Percentiles are nearest-rank. Zero Configs means nothing was scored there.
type ErrorSummary struct {
	Configs       int     `json:"configs"`
	Steps         int     `json:"steps"`
	MedianPercent float64 `json:"median_percent"`
	P90Percent    float64 `json:"p90_percent"`
	MaxPercent    float64 `json:"max_percent"`
}

// A SplitReport scores every held-out configuration of a split, in the
// inside column when it and all its step compositions lie in the fitted
// range, and in the outside column otherwise. No configuration is dropped.
type SplitReport struct {
	Split        string         `json:"split"`
	SHA256       string         `json:"split_sha256"`
	Inside       []ConfigReport `json:"inside"`
	Outside      []ConfigReport `json:"outside"`
	InsideSteps  ErrorSummary   `json:"inside_steps"`
	OutsideSteps ErrorSummary   `json:"outside_steps"`
}

// EvaluateSplit scores the held-out configurations of the split m was fitted
// on. captures must hold each held-out configuration; fit configurations may
// be present and are ignored. Each configuration is checked for training
// leakage as Evaluate does.
func (m *Model) EvaluateSplit(captures []ConfigCapture) (SplitReport, error) {
	if err := m.validate(); err != nil {
		return SplitReport{}, err
	}
	if m.Split == nil {
		return SplitReport{}, fmt.Errorf("pdcost: model was not fitted on a split")
	}
	s := *m.Split
	byName, err := s.captures(captures, false)
	if err != nil {
		return SplitReport{}, err
	}
	out := SplitReport{Split: s.Name, SHA256: s.SHA256()}
	var inside, outside []float64
	for _, name := range s.HeldOut {
		cc := byName[name]
		bound, err := m.At(cc.Config)
		if err != nil {
			return SplitReport{}, err
		}
		r, errs, err := bound.evaluate(cc.Capture, name+"/")
		if err != nil {
			return SplitReport{}, fmt.Errorf("pdcost: configuration %q: %w", name, err)
		}
		cr := ConfigReport{Config: name, OutOfRange: bound.OutOfRange, Report: r}
		if len(bound.OutOfRange) == 0 && r.Extrapolated > 0 {
			cr.OutOfRange = []string{fmt.Sprintf("%d steps outside the fitted composition range", r.Extrapolated)}
		}
		if len(cr.OutOfRange) == 0 {
			out.Inside = append(out.Inside, cr)
			inside = append(inside, errs...)
		} else {
			out.Outside = append(out.Outside, cr)
			outside = append(outside, errs...)
		}
	}
	out.InsideSteps = summarize(len(out.Inside), inside)
	out.OutsideSteps = summarize(len(out.Outside), outside)
	return out, nil
}

func summarize(configs int, errs []float64) ErrorSummary {
	s := ErrorSummary{Configs: configs, Steps: len(errs), MedianPercent: percentile(errs, 50), P90Percent: percentile(errs, 90)}
	for _, e := range errs {
		s.MaxPercent = math.Max(s.MaxPercent, e)
	}
	return s
}

// Shuffled returns a control copy of c whose measurements are permuted across
// steps by a seeded permutation: each step keeps its ID and composition but
// takes another step's host, step and operation times. A model fitted to it
// should not predict held-out steps; if it does, the features carry the
// answer and the model is not learning step cost. The workload is marked as
// a shuffled control.
func Shuffled(c Capture, seed uint64) Capture {
	out := c
	out.Provenance.Sources = slices.Clone(c.Provenance.Sources)
	out.Provenance.Workload += " (shuffled control)"
	out.Samples = make([]Sample, len(c.Samples))
	perm := rand.New(rand.NewPCG(seed, 0)).Perm(len(c.Samples))
	for i, s := range c.Samples {
		t := c.Samples[perm[i]]
		s.HostMS, s.StepMS, s.OpMS = t.HostMS, t.StepMS, maps.Clone(t.OpMS)
		out.Samples[i] = s
	}
	return out
}
