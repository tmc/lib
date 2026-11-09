package pdcost

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
)

// Fit fits one affine function per op in each decode-row band. Cuts must be
// strictly increasing and cover all training decode rows. Constant input
// dimensions are folded into the intercept; dependent varying dimensions are
// rejected as unidentifiable. Weak negative coefficients within three standard
// errors are dropped and refitted; significantly negative estimates are rejected.
// Piece.DroppedDimensions records every removed feature.
func Fit(c Capture, cuts []int) (*Model, error) {
	if err := validateCapture(c); err != nil {
		return nil, err
	}
	if len(cuts) == 0 {
		return nil, fmt.Errorf("pdcost: decode-row cuts required")
	}
	for i, n := range cuts {
		if n < 0 || (i > 0 && n <= cuts[i-1]) {
			return nil, fmt.Errorf("pdcost: invalid decode-row cuts")
		}
	}
	bands := make([][]Sample, len(cuts))
	m := &Model{Version: 1, Provenance: c.Provenance}
	m.Provenance.Sources = append([]Source(nil), c.Provenance.Sources...)
	sampleBytes, err := json.Marshal(c.Samples)
	if err != nil {
		return nil, fmt.Errorf("pdcost: bind training samples: %w", err)
	}
	digest := sha256.Sum256(sampleBytes)
	m.Provenance.Sources = append(m.Provenance.Sources, Source{Path: "pdcost:training-samples", SHA256: fmt.Sprintf("%x", digest)})

	for _, s := range c.Samples {
		band := sort.SearchInts(cuts, s.DecodeRows)
		if band == len(cuts) {
			return nil, fmt.Errorf("pdcost: step %q exceeds final decode cut", s.ID)
		}
		bands[band] = append(bands[band], s)
		m.TrainingIDs = append(m.TrainingIDs, s.ID)
		m.TrainingHashes = append(m.TrainingHashes, sampleHash(s))
	}
	sort.Strings(m.TrainingIDs)
	sort.Strings(m.TrainingHashes)
	for i, samples := range bands {
		if len(samples) < 2 {
			return nil, fmt.Errorf("pdcost: insufficient steps in decode band %d", cuts[i])
		}
		p := Piece{MaxDecodeRows: cuts[i], Min: samples[0].Composition, Max: samples[0].Composition, Ops: map[string]Coefficients{}, Residuals: map[string]Residual{}}
		for _, s := range samples {
			p.HostMS += s.HostMS / float64(len(samples))
			p.Min.DecodeRows = min(p.Min.DecodeRows, s.DecodeRows)
			p.Max.DecodeRows = max(p.Max.DecodeRows, s.DecodeRows)
			p.Min.PromptRows = min(p.Min.PromptRows, s.PromptRows)
			p.Max.PromptRows = max(p.Max.PromptRows, s.PromptRows)
			p.Min.ContextTokens = min(p.Min.ContextTokens, s.ContextTokens)
			p.Max.ContextTokens = max(p.Max.ContextTokens, s.ContextTokens)
		}
		for _, op := range opNames(samples[0].OpMS) {
			coeff, dropped, err := fitOp(samples, op)
			if err != nil {
				return nil, fmt.Errorf("pdcost: fit %q band %d: %w", op, cuts[i], err)
			}
			p.Ops[op] = coeff
			if len(dropped) > 0 {
				if p.DroppedDimensions == nil {
					p.DroppedDimensions = map[string][]string{}
				}
				p.DroppedDimensions[op] = dropped
			}
			for _, s := range samples {
				r := p.Residuals[op]
				r.add(eval(coeff, vector(s.Composition)), s.OpMS[op])
				p.Residuals[op] = r
			}
			r := p.Residuals[op]
			r.finish()
			p.Residuals[op] = r
		}
		for _, s := range samples {
			pred := p.HostMS
			for _, op := range opNames(p.Ops) {
				pred += eval(p.Ops[op], vector(s.Composition))
			}
			p.StepResidual.add(pred, s.StepMS)
		}
		p.StepResidual.finish()
		m.Pieces = append(m.Pieces, p)
	}
	if err := m.validate(); err != nil {
		return nil, err
	}
	return m, nil
}

func opNames[V any](m map[string]V) []string {
	names := make([]string, 0, len(m))
	for name := range m {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func fitOp(samples []Sample, op string) (Coefficients, []string, error) {
	var scale [4]float64
	scale[0] = 1
	first := vector(samples[0].Composition)
	active := []int{0}
	for j := 1; j < 4; j++ {
		varying := false
		for _, s := range samples {
			x := vector(s.Composition)
			scale[j] = math.Max(scale[j], math.Abs(x[j]))
			if x[j] != first[j] {
				varying = true
			}
		}
		if varying {
			active = append(active, j)
		}
	}
	labels := [4]string{"intercept", "decode_rows", "prompt_rows", "context_tokens"}
	var dropped []string
	for len(active) > 0 {
		coeff, se, err := leastSquares(samples, op, active, scale)
		if err != nil {
			return Coefficients{}, nil, err
		}
		remove := -1
		for i, feature := range active {
			v := coeff[feature]
			if !finite(v) || !finite(se[feature]) {
				return Coefficients{}, nil, fmt.Errorf("non-finite fitted coefficient")
			}
			if v >= 0 {
				continue
			}
			// Treat a weak negative estimate as an unsupported dimension and refit.
			// Three standard errors plus a floating-point allowance is an admission
			// rule, not a claim about a native confidence interval.
			allowance := 3*se[feature] + 1e-12*math.Max(1, math.Abs(v))
			if -v > allowance {
				return Coefficients{}, nil, fmt.Errorf("significantly negative %s coefficient %g (standard error %g)", labels[feature], v, se[feature])
			}
			remove = i
			dropped = append(dropped, labels[feature])
			break
		}
		if remove < 0 {
			return coeff, dropped, nil
		}
		active = append(active[:remove], active[remove+1:]...)
	}
	return Coefficients{}, nil, fmt.Errorf("no identifiable nonnegative model")
}

func leastSquares(samples []Sample, op string, active []int, scale [4]float64) (Coefficients, Coefficients, error) {
	var coeff, se Coefficients
	n := len(active)
	if len(samples) < n {
		return coeff, se, fmt.Errorf("insufficient independent measurements")
	}
	// [X'X | I | X'y] gives the coefficient estimate and covariance factor.
	a := make([][]float64, n)
	for i := range a {
		a[i] = make([]float64, 2*n+1)
		a[i][n+i] = 1
	}
	for _, s := range samples {
		x := vector(s.Composition)
		for i, f := range active {
			xi := x[f] / scale[f]
			a[i][2*n] += xi * s.OpMS[op]
			for j, g := range active {
				a[i][j] += xi * x[g] / scale[g]
			}
		}
	}
	for col := 0; col < n; col++ {
		pivot := col
		for i := col + 1; i < n; i++ {
			if math.Abs(a[i][col]) > math.Abs(a[pivot][col]) {
				pivot = i
			}
		}
		if math.Abs(a[pivot][col]) < 1e-10 {
			return coeff, se, fmt.Errorf("unidentifiable varying composition dimensions")
		}
		a[col], a[pivot] = a[pivot], a[col]
		divisor := a[col][col]
		for j := col; j <= 2*n; j++ {
			a[col][j] /= divisor
		}
		for i := 0; i < n; i++ {
			if i == col {
				continue
			}
			factor := a[i][col]
			for j := col; j <= 2*n; j++ {
				a[i][j] -= factor * a[col][j]
			}
		}
	}
	for i, f := range active {
		coeff[f] = a[i][2*n] / scale[f]
	}
	rss := 0.0
	for _, s := range samples {
		delta := eval(coeff, vector(s.Composition)) - s.OpMS[op]
		rss += delta * delta
	}
	variance := 0.0
	if dof := len(samples) - n; dof > 0 {
		variance = rss / float64(dof)
	}
	for i, f := range active {
		se[f] = math.Sqrt(math.Max(0, variance*a[i][n+i])) / scale[f]
	}
	return coeff, se, nil
}

func (r *Residual) add(pred, observed float64) {
	delta := pred - observed
	r.Samples++
	r.MeanMS += delta
	r.RMSMS += delta * delta
	r.MaxPercent = math.Max(r.MaxPercent, math.Abs(delta)/observed*100)
}
func (r *Residual) finish() {
	if r.Samples > 0 {
		r.MeanMS /= float64(r.Samples)
		r.RMSMS = math.Sqrt(r.RMSMS / float64(r.Samples))
	}
}

// Evaluate reports per-op and whole-step hold-out errors. Training step IDs
// are refused, as are different GPUs, model shapes, or operation coverage.
func (m *Model) Evaluate(c Capture) (Report, error) {
	out := Report{Ops: map[string]Residual{}}
	if err := validateCapture(c); err != nil {
		return out, err
	}
	if err := m.CheckTarget(c.Provenance.GPU, c.Provenance.Shape); err != nil {
		return out, err
	}
	if err := m.VerifySources(); err != nil {
		return out, err
	}
	if err := verifySources(c.Provenance.Sources); err != nil {
		return out, err
	}
	sourceHashes := map[string]bool{}
	for _, source := range m.Provenance.Sources {
		sourceHashes[strings.ToLower(source.SHA256)] = true
	}
	for _, source := range c.Provenance.Sources {
		if sourceHashes[strings.ToLower(source.SHA256)] {
			return Report{}, fmt.Errorf("pdcost: hold-out source digest overlaps training")
		}
	}
	contentHashes := map[string]bool{}
	for _, hash := range m.TrainingHashes {
		contentHashes[hash] = true
	}
	train := map[string]bool{}
	for _, id := range m.TrainingIDs {
		train[id] = true
	}
	for _, s := range c.Samples {
		if contentHashes[sampleHash(s)] {
			return Report{}, fmt.Errorf("pdcost: hold-out content was used for training")
		}
		if train[s.ID] {
			return Report{}, fmt.Errorf("pdcost: hold-out step %q was used for training", s.ID)
		}
		pred, err := m.Predict(s.Composition)
		if err != nil {
			return Report{}, err
		}
		if pred.Extrapolated {
			out.Extrapolated++
		}
		if len(pred.OpMS) != len(s.OpMS) {
			return Report{}, fmt.Errorf("pdcost: hold-out operation coverage mismatch")
		}
		for _, op := range opNames(pred.OpMS) {
			observed, ok := s.OpMS[op]
			if !ok {
				return Report{}, fmt.Errorf("pdcost: hold-out missing operation %q", op)
			}
			r := out.Ops[op]
			r.add(pred.OpMS[op], observed)
			out.Ops[op] = r
		}
		out.Steps.add(pred.StepMS, s.StepMS)
	}
	for op, r := range out.Ops {
		r.finish()
		out.Ops[op] = r
	}
	out.Steps.finish()
	return out, nil
}

// Change records one changed operation and decode band between model files.
// A nil Before or After means the operation/band was added or removed.
type Change struct {
	MaxDecodeRows int           `json:"max_decode_rows"`
	Op            string        `json:"op"`
	Before        *Coefficients `json:"before"`
	After         *Coefficients `json:"after"`
}

// Diff compares per-operation coefficients in compatible models. It does not
// infer whether a changed coefficient is a performance regression.
func Diff(a, b *Model) ([]Change, error) {
	if err := a.validate(); err != nil {
		return nil, err
	}
	if err := b.CheckTarget(a.Provenance.GPU, a.Provenance.Shape); err != nil {
		return nil, err
	}
	type key struct {
		band int
		op   string
	}
	before, after := map[key]Coefficients{}, map[key]Coefficients{}
	for _, p := range a.Pieces {
		for op, c := range p.Ops {
			before[key{p.MaxDecodeRows, op}] = c
		}
	}
	for _, p := range b.Pieces {
		for op, c := range p.Ops {
			after[key{p.MaxDecodeRows, op}] = c
		}
	}
	keys := map[key]bool{}
	for k := range before {
		keys[k] = true
	}
	for k := range after {
		keys[k] = true
	}
	var ordered []key
	for k := range keys {
		ordered = append(ordered, k)
	}
	sort.Slice(ordered, func(i, j int) bool {
		if ordered[i].band != ordered[j].band {
			return ordered[i].band < ordered[j].band
		}
		return ordered[i].op < ordered[j].op
	})
	var changes []Change
	for _, k := range ordered {
		x, xok := before[k]
		y, yok := after[k]
		if xok && yok && x == y {
			continue
		}
		c := Change{MaxDecodeRows: k.band, Op: k.op}
		if xok {
			c.Before = &x
		}
		if yok {
			c.After = &y
		}
		changes = append(changes, c)
	}
	return changes, nil
}
