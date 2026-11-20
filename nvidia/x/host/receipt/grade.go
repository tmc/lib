package receipt

import (
	"fmt"
	"math"
	"path"
	"slices"
	"strings"
)

// An fsum accumulates an exactly rounded sum of float64 values, by
// Shewchuk's algorithm as in Python's math.fsum. The result does not depend
// on the order of the values. Inputs must be finite and the partial sums
// must not overflow.
type fsum struct {
	partials []float64
}

func (s *fsum) add(x float64) {
	i := 0
	for _, y := range s.partials {
		if math.Abs(x) < math.Abs(y) {
			x, y = y, x
		}
		hi := x + y
		lo := y - (hi - x)
		if lo != 0 {
			s.partials[i] = lo
			i++
		}
		x = hi
	}
	s.partials = append(s.partials[:i], x)
}

// sum returns the correctly rounded sum of the values added so far.
func (s *fsum) sum() float64 {
	p := s.partials
	n := len(p)
	if n == 0 {
		return 0
	}
	n--
	hi := p[n]
	lo := 0.0
	for n > 0 {
		x := hi
		n--
		y := p[n]
		hi = x + y
		yr := hi - x
		lo = y - yr
		if lo != 0 {
			break
		}
	}
	// Round half-even correctly when the remaining partials push lo past
	// a halfway case.
	if n > 0 && (lo < 0 && p[n-1] < 0 || lo > 0 && p[n-1] > 0) {
		y := lo * 2
		x := hi + y
		yr := x - hi
		if y == yr {
			hi = x
		}
	}
	return hi
}

// splitAgainst splits "o@bf16" into the output name and the dtype to round
// it to, which is empty when there is no suffix.
func splitAgainst(s string) (name string, round DType) {
	name, d, _ := strings.Cut(s, "@")
	return name, DType(d)
}

// matchCase reports whether case id matches any of the globs, using
// [path.Match] syntax, so "*" does not cross a "/".
func matchCase(globs []string, id string) bool {
	for _, g := range globs {
		if ok, _ := path.Match(g, id); ok {
			return true
		}
	}
	return false
}

// tolerance returns the atol and rtol for case id: the first matching
// per_case override, else the compare's.
func (p *Parity) tolerance(id string) (atol, rtol float64) {
	if p.Compare.ATol != nil {
		atol = *p.Compare.ATol
	}
	if p.Compare.RTol != nil {
		rtol = *p.Compare.RTol
	}
	for _, pc := range p.PerCase {
		if pc.ATol == nil && pc.RTol == nil {
			continue
		}
		if matchCase(pc.Cases, id) {
			if pc.ATol != nil {
				atol = *pc.ATol
			}
			if pc.RTol != nil {
				rtol = *pc.RTol
			}
			break
		}
	}
	return atol, rtol
}

// carriesVerdict returns the names of the regions that carry the verdict for
// case id: the first matching per_case carries_verdict list, else every
// region marked carries_verdict.
func (p *Parity) carriesVerdict(id string) []string {
	for _, pc := range p.PerCase {
		if len(pc.CarriesVerdict) > 0 && matchCase(pc.Cases, id) {
			return pc.CarriesVerdict
		}
	}
	var names []string
	for _, rg := range p.Regions {
		if rg.CarriesVerdict {
			names = append(names, rg.Name)
		}
	}
	return names
}

// gradedOutput returns the name of the output the compare grades.
func (p *Parity) gradedOutput() string {
	name, _ := splitAgainst(p.Compare.Against)
	return name
}

// A caseGrader grades subject outputs for one case. The region membership
// it holds is built once, from the primary oracle's outputs.
type caseGrader struct {
	p       *Parity
	id      string
	n       int
	atol    float64
	rtol    float64
	in      map[string][]bool // region -> element membership
	frac    map[string]float64
	carries []string
}

// newCaseGrader builds the masks and regions of case id. dims and shape are
// the graded output's; primary holds the primary oracle's outputs for the
// case, decoded, with their shapes.
func newCaseGrader(p *Parity, id string, dims []string, shape []int64, primary map[string]decoded) (*caseGrader, error) {
	n64, err := NumElements(shape)
	if err != nil {
		return nil, err
	}
	n := int(n64)
	masks := make(map[string][]bool)
	for _, m := range p.Masks {
		src, ok := primary[m.From]
		if !ok {
			return nil, fmt.Errorf("case %s: mask %s: primary oracle has no output %q", id, m.Name, m.From)
		}
		strides, err := broadcastStrides(dims, shape, m.Broadcast, src.shape)
		if err != nil {
			return nil, fmt.Errorf("case %s: mask %s: %w", id, m.Name, err)
		}
		if m.Criterion != CriterionLT {
			return nil, fmt.Errorf("case %s: mask %s: unknown criterion %q", id, m.Name, m.Criterion)
		}
		for j, v := range src.v {
			if math.IsNaN(v) {
				return nil, fmt.Errorf("case %s: mask %s: NaN %s at element %d", id, m.Name, m.From, j)
			}
		}
		el := make([]bool, n)
		forEachIndex(shape, func(i int, idx []int64) {
			k := int64(0)
			for d, x := range idx {
				k += x * strides[d]
			}
			el[i] = src.v[k] < m.Threshold
		})
		masks[m.Name] = el
	}
	g := &caseGrader{p: p, id: id, n: n, in: make(map[string][]bool), frac: make(map[string]float64), carries: p.carriesVerdict(id)}
	g.atol, g.rtol = p.tolerance(id)
	for _, rg := range p.Regions {
		in, err := selectRegion(rg, dims, shape, masks)
		if err != nil {
			return nil, fmt.Errorf("case %s: region %s: %w", id, rg.Name, err)
		}
		g.in[rg.Name] = in
		if rg.Excluded {
			k := 0
			for _, b := range in {
				if b {
					k++
				}
			}
			g.frac[rg.Name] = float64(k) / float64(n)
		}
	}
	for _, name := range g.carries {
		if _, ok := g.in[name]; !ok {
			return nil, fmt.Errorf("case %s: verdict region %q is not defined", id, name)
		}
	}
	return g, nil
}

// broadcastStrides returns, per output dim, the stride of that dim in a
// source tensor that lacks the broadcast dims (0 for a broadcast dim).
func broadcastStrides(dims []string, shape []int64, broadcast []string, srcShape []int64) ([]int64, error) {
	if len(dims) != len(shape) {
		return nil, fmt.Errorf("%d dim names for %d dims", len(dims), len(shape))
	}
	var want []int64
	for i, d := range dims {
		if !slices.Contains(broadcast, d) {
			want = append(want, shape[i])
		}
	}
	for _, b := range broadcast {
		if !slices.Contains(dims, b) {
			return nil, fmt.Errorf("broadcast dim %q is not an output dim", b)
		}
	}
	if !slices.Equal(want, srcShape) {
		return nil, fmt.Errorf("source shape %v, want %v", srcShape, want)
	}
	strides := make([]int64, len(dims))
	s := int64(1)
	for i := len(dims) - 1; i >= 0; i-- {
		if slices.Contains(broadcast, dims[i]) {
			continue
		}
		strides[i] = s
		s *= shape[i]
	}
	return strides, nil
}

// forEachIndex calls fn for every element of a dense row-major tensor of the
// given shape, with its flat index and its multi-index. fn must not retain
// idx.
func forEachIndex(shape []int64, fn func(i int, idx []int64)) {
	n, err := NumElements(shape)
	if err != nil || n == 0 {
		return
	}
	idx := make([]int64, len(shape))
	for i := 0; i < int(n); i++ {
		fn(i, idx)
		for d := len(shape) - 1; d >= 0; d-- {
			idx[d]++
			if idx[d] < shape[d] {
				break
			}
			idx[d] = 0
		}
	}
}

// selectRegion returns the element membership of region rg.
func selectRegion(rg Region, dims []string, shape []int64, masks map[string][]bool) ([]bool, error) {
	s := rg.Select
	if !s.All && s.Mask == "" && s.Axis == "" {
		return nil, fmt.Errorf("select sets none of all, mask, axis")
	}
	n, _ := NumElements(shape)
	in := make([]bool, n)
	for i := range in {
		in[i] = true
	}
	if s.Mask != "" {
		m, ok := masks[s.Mask]
		if !ok {
			return nil, fmt.Errorf("unknown mask %q", s.Mask)
		}
		for i := range in {
			in[i] = in[i] && m[i]
		}
	}
	if s.Axis != "" {
		ax := slices.Index(dims, s.Axis)
		if ax < 0 {
			return nil, fmt.Errorf("unknown axis %q", s.Axis)
		}
		forEachIndex(shape, func(i int, idx []int64) {
			if slices.Contains(s.ExcludeIndex, idx[ax]) {
				in[i] = false
			}
		})
	} else if len(s.ExcludeIndex) > 0 {
		return nil, fmt.Errorf("exclude_index without axis")
	}
	for _, name := range s.Exclude {
		m, ok := masks[name]
		if !ok {
			return nil, fmt.Errorf("unknown mask %q", name)
		}
		for i := range in {
			in[i] = in[i] && !m[i]
		}
	}
	return in, nil
}

// A decoded tensor holds float64 values and the tensor's shape.
type decoded struct {
	v     []float64
	shape []int64
}

func decodeTensor(t Tensor) (decoded, error) {
	n, err := NumElements(t.Shape)
	if err != nil {
		return decoded{}, fmt.Errorf("tensor %s: %w", t.Name, err)
	}
	v, err := DecodeF64(t.DType, t.Data, n)
	if err != nil {
		return decoded{}, fmt.Errorf("tensor %s: %w", t.Name, err)
	}
	return decoded{v: v, shape: t.Shape}, nil
}

// An oracleRefs resolves "against" strings to the reference values of one
// oracle on one case, rounding and caching as needed.
type oracleRefs struct {
	out   map[string]decoded
	cache map[string][]float64
}

func newOracleRefs(out map[string]decoded) *oracleRefs {
	return &oracleRefs{out: out, cache: make(map[string][]float64)}
}

func (o *oracleRefs) ref(against string) ([]float64, error) {
	if v, ok := o.cache[against]; ok {
		return v, nil
	}
	name, d := splitAgainst(against)
	src, ok := o.out[name]
	if !ok {
		return nil, fmt.Errorf("oracle has no output %q", name)
	}
	v := src.v
	if d != "" {
		v = make([]float64, len(src.v))
		for i, x := range src.v {
			r, err := RoundTo(d, x)
			if err != nil {
				return nil, err
			}
			v[i] = r
		}
	}
	o.cache[against] = v
	return v, nil
}

// A caseGrade is the grade of one subject's output on one case under one
// oracle.
type caseGrade struct {
	verdict Verdict
	exact   bool
	metrics map[string]RegionMetrics
}

// grade grades candidate values c against oracle o.
func (g *caseGrader) grade(c []float64, o *oracleRefs) (caseGrade, error) {
	if len(c) != g.n {
		return caseGrade{}, fmt.Errorf("case %s: %d candidate elements, want %d", g.id, len(c), g.n)
	}
	cg := caseGrade{verdict: Pass, exact: true, metrics: make(map[string]RegionMetrics)}
	for _, rg := range g.p.Regions {
		if rg.Excluded {
			continue
		}
		against := g.p.Compare.Against
		if rg.Against != "" {
			against = rg.Against
		}
		r, err := o.ref(against)
		if err != nil {
			return caseGrade{}, fmt.Errorf("case %s: region %s: %w", g.id, rg.Name, err)
		}
		if len(r) != g.n {
			return caseGrade{}, fmt.Errorf("case %s: region %s: %d reference elements, want %d", g.id, rg.Name, len(r), g.n)
		}
		m, exact := g.metrics(g.in[rg.Name], c, r)
		cg.metrics[rg.Name] = m
		if slices.Contains(g.carries, rg.Name) {
			if m.Bad > 0 {
				cg.verdict = Fail
			}
			cg.exact = cg.exact && exact
		}
	}
	return cg, nil
}

// metrics computes one region's metrics, and whether every element in it is
// bit-identical to the reference. Arithmetic is f64, with each operation
// rounded before the next (no fused multiply-add), and sums exactly rounded.
func (g *caseGrader) metrics(in []bool, c, r []float64) (RegionMetrics, bool) {
	var m RegionMetrics
	var sum fsum
	exact := true
	bitExact := g.p.Compare.Formula == FormulaBitExact
	refScale := g.p.Compare.Formula == FormulaAllcloseRtolRef
	maxRatio := 0.0
	for i, ok := range in {
		if !ok {
			continue
		}
		m.N++
		if math.Float64bits(c[i]) != math.Float64bits(r[i]) {
			exact = false
		}
		d := math.Abs(r[i] - c[i])
		if math.IsNaN(d) || math.IsInf(d, 0) {
			m.Bad++
			m.Nonfinite++
			continue
		}
		sum.add(d)
		m.MaxAbs = max(m.MaxAbs, d)
		if bitExact {
			if math.Float64bits(c[i]) != math.Float64bits(r[i]) {
				m.Bad++
			}
			continue
		}
		scale := math.Abs(c[i])
		if refScale {
			scale = math.Abs(r[i])
		}
		tol := float64(g.rtol*scale) + g.atol
		if d > tol {
			m.Bad++
		}
		if ratio := d / tol; !math.IsInf(ratio, 0) && !math.IsNaN(ratio) {
			maxRatio = max(maxRatio, ratio)
		}
	}
	if finite := m.N - m.Nonfinite; finite > 0 {
		m.MeanAbs = sum.sum() / float64(finite)
	}
	if !bitExact {
		m.MaxTolRatio = &maxRatio
	}
	return m, exact
}
