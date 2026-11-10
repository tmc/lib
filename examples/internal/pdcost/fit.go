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
	m, err := fit(c.Provenance, c.Samples, nil, nil, cuts)
	if err != nil {
		return nil, err
	}
	if err := m.validate(); err != nil {
		return nil, err
	}
	return m, nil
}

// fit fits samples in decode-row bands. With corner names, weights[i] holds
// sample i's multilinear weight at each corner of the interpolated axes, and
// each piece holds one coefficient set per corner instead of Ops.
func fit(provenance Provenance, samples []Sample, corners []string, weights [][]float64, cuts []int) (*Model, error) {
	if len(cuts) == 0 {
		return nil, fmt.Errorf("pdcost: decode-row cuts required")
	}
	for i, n := range cuts {
		if n < 0 || (i > 0 && n <= cuts[i-1]) {
			return nil, fmt.Errorf("pdcost: invalid decode-row cuts")
		}
	}
	if weights == nil {
		weights = make([][]float64, len(samples))
		for i := range weights {
			weights[i] = []float64{1}
		}
	}
	bands := make([][]int, len(cuts))
	m := &Model{Version: 1, Provenance: provenance}
	m.Provenance.Sources = append([]Source(nil), provenance.Sources...)
	sampleBytes, err := json.Marshal(samples)
	if err != nil {
		return nil, fmt.Errorf("pdcost: bind training samples: %w", err)
	}
	digest := sha256.Sum256(sampleBytes)
	m.Provenance.Sources = append(m.Provenance.Sources, Source{Path: "pdcost:training-samples", SHA256: fmt.Sprintf("%x", digest)})

	for i, s := range samples {
		band := sort.SearchInts(cuts, s.DecodeRows)
		if band == len(cuts) {
			return nil, fmt.Errorf("pdcost: step %q exceeds final decode cut", s.ID)
		}
		bands[band] = append(bands[band], i)
		m.TrainingIDs = append(m.TrainingIDs, s.ID)
		m.TrainingHashes = append(m.TrainingHashes, sampleHash(s))
	}
	sort.Strings(m.TrainingIDs)
	sort.Strings(m.TrainingHashes)
	for i, band := range bands {
		if len(band) < 2 {
			return nil, fmt.Errorf("pdcost: insufficient steps in decode band %d", cuts[i])
		}
		in := make([]Sample, len(band))
		w := make([][]float64, len(band))
		for j, k := range band {
			in[j], w[j] = samples[k], weights[k]
		}
		p := Piece{MaxDecodeRows: cuts[i], Min: in[0].Composition, Max: in[0].Composition, Residuals: map[string]Residual{}}
		if corners == nil {
			p.Ops = map[string]Coefficients{}
		} else {
			p.Corners = make([]map[string]Coefficients, len(corners))
			for c := range p.Corners {
				p.Corners[c] = map[string]Coefficients{}
			}
		}
		for _, s := range in {
			p.HostMS += s.HostMS / float64(len(in))
			p.Min.DecodeRows = min(p.Min.DecodeRows, s.DecodeRows)
			p.Max.DecodeRows = max(p.Max.DecodeRows, s.DecodeRows)
			p.Min.PromptRows = min(p.Min.PromptRows, s.PromptRows)
			p.Max.PromptRows = max(p.Max.PromptRows, s.PromptRows)
			p.Min.ContextTokens = min(p.Min.ContextTokens, s.ContextTokens)
			p.Max.ContextTokens = max(p.Max.ContextTokens, s.ContextTokens)
		}
		fitted := map[string][]Coefficients{}
		for _, op := range opNames(in[0].OpMS) {
			coeff, dropped, err := fitOp(in, w, corners, op)
			if err != nil {
				return nil, fmt.Errorf("pdcost: fit %q band %d: %w", op, cuts[i], err)
			}
			fitted[op] = coeff
			if corners == nil {
				p.Ops[op] = coeff[0]
			} else {
				for c := range coeff {
					p.Corners[c][op] = coeff[c]
				}
			}
			if len(dropped) > 0 {
				if p.DroppedDimensions == nil {
					p.DroppedDimensions = map[string][]string{}
				}
				p.DroppedDimensions[op] = dropped
			}
			for j, s := range in {
				r := p.Residuals[op]
				r.add(eval(mix(coeff, w[j]), vector(s.Composition)), s.OpMS[op])
				p.Residuals[op] = r
			}
			r := p.Residuals[op]
			r.finish()
			p.Residuals[op] = r
		}
		for j, s := range in {
			pred := p.HostMS
			for _, op := range opNames(fitted) {
				pred += eval(mix(fitted[op], w[j]), vector(s.Composition))
			}
			p.StepResidual.add(pred, s.StepMS)
		}
		p.StepResidual.finish()
		m.Pieces = append(m.Pieces, p)
	}
	return m, nil
}

// mix returns the weighted sum of per-corner coefficients.
func mix(corners []Coefficients, w []float64) Coefficients {
	var out Coefficients
	for c, coeff := range corners {
		for i, v := range coeff {
			out[i] += w[c] * v
		}
	}
	return out
}

func opNames[V any](m map[string]V) []string {
	names := make([]string, 0, len(m))
	for name := range m {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// fitOp fits op's coefficients at each corner. Column c*4+j of the design is
// corner c's weight times composition dimension j.
func fitOp(samples []Sample, weights [][]float64, corners []string, op string) ([]Coefficients, []string, error) {
	first := vector(samples[0].Composition)
	dims := []int{0}
	for j := 1; j < 4; j++ {
		for _, s := range samples {
			if vector(s.Composition)[j] != first[j] {
				dims = append(dims, j)
				break
			}
		}
	}
	names := [4]string{"intercept", "decode_rows", "prompt_rows", "context_tokens"}
	n := len(weights[0])
	labels := make([]string, 4*n)
	var active []int
	for c := 0; c < n; c++ {
		for _, j := range dims {
			active = append(active, 4*c+j)
		}
		for j, name := range names {
			labels[4*c+j] = name
			if corners != nil {
				labels[4*c+j] = name + "@" + corners[c]
			}
		}
	}
	rows := make([][]float64, len(samples))
	y := make([]float64, len(samples))
	for i, s := range samples {
		x := vector(s.Composition)
		rows[i] = make([]float64, 4*n)
		for c, w := range weights[i] {
			for j := range x {
				rows[i][4*c+j] = w * x[j]
			}
		}
		y[i] = s.OpMS[op]
	}
	beta, dropped, err := fitNonnegative(rows, y, active, labels)
	if err != nil {
		return nil, nil, err
	}
	out := make([]Coefficients, n)
	for c := range out {
		copy(out[c][:], beta[4*c:])
	}
	return out, dropped, nil
}

// fitNonnegative fits y against the active columns of rows. A weak negative
// estimate is treated as an unsupported dimension and removed; a significantly
// negative one is an error.
func fitNonnegative(rows [][]float64, y []float64, active []int, labels []string) ([]float64, []string, error) {
	scale := make([]float64, len(labels))
	for _, f := range active {
		for _, row := range rows {
			scale[f] = math.Max(scale[f], math.Abs(row[f]))
		}
		if scale[f] == 0 {
			return nil, nil, fmt.Errorf("no measurements for %s", labels[f])
		}
	}
	active = append([]int(nil), active...)
	var dropped []string
	for len(active) > 0 {
		coeff, se, err := leastSquares(rows, y, active, scale)
		if err != nil {
			return nil, nil, err
		}
		remove := -1
		for i, feature := range active {
			v := coeff[feature]
			if !finite(v) || !finite(se[feature]) {
				return nil, nil, fmt.Errorf("non-finite fitted coefficient")
			}
			if v >= 0 {
				continue
			}
			// Three standard errors plus a floating-point allowance is an
			// admission rule, not a claim about a native confidence interval.
			allowance := 3*se[feature] + 1e-12*math.Max(1, math.Abs(v))
			if -v > allowance {
				return nil, nil, fmt.Errorf("significantly negative %s coefficient %g (standard error %g)", labels[feature], v, se[feature])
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
	return nil, nil, fmt.Errorf("no identifiable nonnegative model")
}

func leastSquares(rows [][]float64, y []float64, active []int, scale []float64) ([]float64, []float64, error) {
	coeff, se := make([]float64, len(scale)), make([]float64, len(scale))
	n := len(active)
	if len(rows) < n {
		return coeff, se, fmt.Errorf("insufficient independent measurements")
	}
	// [X'X | I | X'y] gives the coefficient estimate and covariance factor.
	a := make([][]float64, n)
	for i := range a {
		a[i] = make([]float64, 2*n+1)
		a[i][n+i] = 1
	}
	for k, x := range rows {
		for i, f := range active {
			xi := x[f] / scale[f]
			a[i][2*n] += xi * y[k]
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
	for k, x := range rows {
		pred := 0.0
		for f, v := range coeff {
			pred += v * x[f]
		}
		delta := pred - y[k]
		rss += delta * delta
	}
	variance := 0.0
	if dof := len(rows) - n; dof > 0 {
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
	r, _, err := m.evaluate(c, "")
	return r, err
}

// evaluate is Evaluate for steps whose training IDs carry prefix. It also
// returns each step's absolute relative error in percent.
func (m *Model) evaluate(c Capture, prefix string) (Report, []float64, error) {
	out := Report{Ops: map[string]Residual{}}
	if err := validateCapture(c); err != nil {
		return out, nil, err
	}
	if err := m.CheckTarget(c.Provenance.GPU, c.Provenance.Shape); err != nil {
		return out, nil, err
	}
	if err := m.VerifySources(); err != nil {
		return out, nil, err
	}
	if err := verifySources(c.Provenance.Sources); err != nil {
		return out, nil, err
	}
	sourceHashes := map[string]bool{}
	for _, source := range m.Provenance.Sources {
		sourceHashes[strings.ToLower(source.SHA256)] = true
	}
	for _, source := range c.Provenance.Sources {
		if sourceHashes[strings.ToLower(source.SHA256)] {
			return Report{}, nil, fmt.Errorf("pdcost: hold-out source digest overlaps training")
		}
	}
	contentHashes := map[string]bool{}
	for _, hash := range m.TrainingHashes {
		contentHashes[hash] = true
	}
	var errs []float64
	train := map[string]bool{}
	for _, id := range m.TrainingIDs {
		train[id] = true
	}
	for _, s := range c.Samples {
		if contentHashes[sampleHash(s)] {
			return Report{}, nil, fmt.Errorf("pdcost: hold-out content was used for training")
		}
		if train[prefix+s.ID] {
			return Report{}, nil, fmt.Errorf("pdcost: hold-out step %q was used for training", s.ID)
		}
		pred, err := m.Predict(s.Composition)
		if err != nil {
			return Report{}, nil, err
		}
		if pred.Extrapolated {
			out.Extrapolated++
		}
		if len(pred.OpMS) != len(s.OpMS) {
			return Report{}, nil, fmt.Errorf("pdcost: hold-out operation coverage mismatch")
		}
		for _, op := range opNames(pred.OpMS) {
			observed, ok := s.OpMS[op]
			if !ok {
				return Report{}, nil, fmt.Errorf("pdcost: hold-out missing operation %q", op)
			}
			r := out.Ops[op]
			r.add(pred.OpMS[op], observed)
			out.Ops[op] = r
		}
		out.Steps.add(pred.StepMS, s.StepMS)
		errs = append(errs, math.Abs(pred.StepMS-s.StepMS)/s.StepMS*100)
	}
	out.StepMedianPercent, out.StepP90Percent = percentile(errs, 50), percentile(errs, 90)
	for op, r := range out.Ops {
		r.finish()
		out.Ops[op] = r
	}
	out.Steps.finish()
	return out, errs, nil
}

// percentile returns the nearest-rank pth percentile of v, or 0 for no values.
func percentile(v []float64, p float64) float64 {
	if len(v) == 0 {
		return 0
	}
	v = append([]float64(nil), v...)
	sort.Float64s(v)
	i := int(math.Ceil(p/100*float64(len(v)))) - 1
	return v[max(0, min(i, len(v)-1))]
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
	if len(a.Axes) > 0 || len(b.Axes) > 0 {
		return nil, errUnbound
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
