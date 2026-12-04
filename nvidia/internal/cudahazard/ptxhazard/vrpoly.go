package ptxhazard

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
)

// vrCap saturates exact values. Anything this large has long since left
// the 32-bit range, so the pass needs no exactness beyond it. The sum of
// two saturated values still fits in an int64.
const vrCap = 1 << 61

func sat(x int64) int64 { return min(max(x, -vrCap), vrCap) }

func satAdd(a, b int64) int64 { return sat(a + b) }

func satMul(a, b int64) int64 {
	if a == 0 || b == 0 {
		return 0
	}
	neg := (a < 0) != (b < 0)
	a, b = abs(a), abs(b)
	if a > vrCap/b {
		if neg {
			return -vrCap
		}
		return vrCap
	}
	if neg {
		return -a * b
	}
	return a * b
}

func abs(x int64) int64 {
	if x < 0 {
		return -x
	}
	return x
}

// A rangePoly is an integer polynomial over contract symbols, a sum of
// coefficients times monomials. A monomial is its symbols sorted and
// joined by "*"; the constant monomial is "". The pass builds polys only
// from non-negative quantities, so each is non-decreasing in every
// symbol over the contract's ranges. Polys are immutable.
type rangePoly map[string]int64

func rangeConst(c int64) rangePoly { return rangePoly{"": c} }

func symPoly(sym string) rangePoly { return rangePoly{sym: 1} }

func (p rangePoly) add(q rangePoly) rangePoly {
	out := maps.Clone(p)
	for m, c := range q {
		out[m] = satAdd(out[m], c)
		if out[m] == 0 {
			delete(out, m)
		}
	}
	return out
}

func (p rangePoly) addConst(c int64) rangePoly { return p.add(rangeConst(c)) }

func (p rangePoly) mul(q rangePoly) rangePoly {
	out := rangePoly{}
	for m1, c1 := range p {
		for m2, c2 := range q {
			m := joinMonomial(m1, m2)
			out[m] = satAdd(out[m], satMul(c1, c2))
			if out[m] == 0 {
				delete(out, m)
			}
		}
	}
	return out
}

// div returns an upper bound on p/d for d > 0. Rounding each
// coefficient up keeps the result an upper bound.
func (p rangePoly) div(d int64) rangePoly {
	out := rangePoly{}
	for m, c := range p {
		q := c / d
		if c%d != 0 && c > 0 {
			q++
		}
		if q != 0 {
			out[m] = q
		}
	}
	return out
}

func joinMonomial(a, b string) string {
	switch {
	case a == "":
		return b
	case b == "":
		return a
	}
	s := append(strings.Split(a, "*"), strings.Split(b, "*")...)
	slices.Sort(s)
	return strings.Join(s, "*")
}

// eval bounds p from above (hi true) or below over the contract's
// inputs. Each term is bounded on its own: a term with a negative
// coefficient takes its monomial's opposite bound. That stays sound when
// c's product bounds tighten one monomial and not another.
//
// A saturating sum depends on the order of its terms, and map order is
// random. The positive and negative terms are therefore summed apart:
// each partial sum saturates the same way in any order.
func (p rangePoly) eval(c *Contract, width map[string]int, hi bool) (int64, bool) {
	var pos, neg int64
	for m, k := range p {
		v := int64(1)
		if m != "" {
			var ok bool
			if v, ok = monomial(c, width, strings.Split(m, "*"), hi == (k > 0)); !ok {
				return 0, false
			}
		}
		if t := satMul(k, v); t >= 0 {
			pos = satAdd(pos, t)
		} else {
			neg = satAdd(neg, t)
		}
	}
	return satAdd(pos, neg), true
}

// monomial bounds a product of symbols. At the upper bound, a product
// constraint whose terms all occur in syms replaces their product.
func monomial(c *Contract, width map[string]int, syms []string, hi bool) (int64, bool) {
	best := int64(-1)
	if hi {
		for _, pr := range c.Products {
			rest, ok := remove(syms, pr.Terms)
			if !ok {
				continue
			}
			v, ok := monomial(c, width, rest, hi)
			if ok && (best < 0 || satMul(pr.Max, v) < best) {
				best = satMul(pr.Max, v)
			}
		}
	}
	v := int64(1)
	for _, s := range syms {
		iv, ok := c.Bounds(s, width[s])
		if !ok {
			return 0, false
		}
		if hi {
			v = satMul(v, iv.Hi)
		} else {
			v = satMul(v, iv.Lo)
		}
	}
	if best >= 0 && best < v {
		v = best
	}
	return v, true
}

// remove returns syms without one occurrence of each of terms.
func remove(syms, terms []string) ([]string, bool) {
	out := slices.Clone(syms)
	for _, t := range terms {
		i := slices.Index(out, t)
		if i < 0 {
			return nil, false
		}
		out = slices.Delete(out, i, i+1)
	}
	return out, true
}

// dominates reports whether p >= q for every input of the contract: the
// difference has non-negative coefficients on every non-constant
// monomial, so it is smallest at the lower bounds, where it is >= 0.
func (p rangePoly) dominates(q rangePoly, c *Contract, width map[string]int) bool {
	// The difference is summed term by term, as eval would sum it.
	var pos, neg int64
	term := func(m string, d int64) bool {
		switch {
		case d == 0:
			return true
		case m == "":
		case d < 0:
			return false
		default:
			v, ok := monomial(c, width, strings.Split(m, "*"), false)
			if !ok {
				return false
			}
			d = satMul(d, v)
		}
		if d >= 0 {
			pos = satAdd(pos, d)
		} else {
			neg = satAdd(neg, d)
		}
		return true
	}
	for m, k := range p {
		if !term(m, satAdd(k, -q[m])) {
			return false
		}
	}
	for m, k := range q {
		if _, ok := p[m]; !ok && !term(m, -k) {
			return false
		}
	}
	return satAdd(pos, neg) >= 0
}

// equal reports whether p and q have the same terms.
func (p rangePoly) equal(q rangePoly) bool { return maps.Equal(p, q) }

func (p rangePoly) key() string {
	ms := slices.Sorted(maps.Keys(p))
	var b []byte
	for _, m := range ms {
		b = strconv.AppendInt(b, p[m], 10)
		b = append(b, ':')
		b = append(b, m...)
		b = append(b, ';')
	}
	return string(b)
}

// String formats p with the highest-degree monomials first, as in
// "p3*p4 + 4*nctaid.x - 4".
func (p rangePoly) String() string {
	ms := slices.SortedFunc(maps.Keys(p), func(a, b string) int {
		if da, db := degree(a), degree(b); da != db {
			return db - da
		}
		return strings.Compare(a, b)
	})
	var b strings.Builder
	for i, m := range ms {
		k := p[m]
		switch {
		case i == 0 && k < 0:
			b.WriteString("-")
		case i > 0 && k < 0:
			b.WriteString(" - ")
		case i > 0:
			b.WriteString(" + ")
		}
		k = abs(k)
		switch {
		case m == "":
			fmt.Fprint(&b, k)
		case k == 1:
			b.WriteString(m)
		default:
			fmt.Fprintf(&b, "%d*%s", k, m)
		}
	}
	if b.Len() == 0 {
		return "0"
	}
	return b.String()
}

func degree(m string) int {
	if m == "" {
		return 0
	}
	return 1 + strings.Count(m, "*")
}
