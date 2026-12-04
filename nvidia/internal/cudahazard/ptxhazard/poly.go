package ptxhazard

import (
	"maps"
	"slices"
	"strconv"
	"strings"
)

// A poly is an integer polynomial over symbolic atoms. Each key is a
// monomial, its atoms sorted and joined by "*"; the empty key is the
// constant term. Zero coefficients are not stored. A nil poly is an
// unknown value. Polys are never modified after construction, so states
// may share them.
type poly map[string]int64

// maxDegree bounds the monomials a product may create. Deeper products
// become unknown.
const maxDegree = 4

func constPoly(k int64) poly {
	if k == 0 {
		return poly{}
	}
	return poly{"": k}
}

func atomPoly(a string) poly { return poly{a: 1} }

func (p poly) constant() (int64, bool) {
	if p == nil || len(p) > 1 {
		return 0, false
	}
	return p[""], len(p) == 0 || p[""] != 0
}

func addPoly(a, b poly, sign int64) poly {
	if a == nil || b == nil {
		return nil
	}
	out := maps.Clone(a)
	for m, k := range b {
		if v := out[m] + sign*k; v == 0 {
			delete(out, m)
		} else {
			out[m] = v
		}
	}
	return out
}

func scalePoly(a poly, k int64) poly {
	if a == nil {
		return nil
	}
	out := poly{}
	if k == 0 {
		return out
	}
	for m, v := range a {
		out[m] = v * k
	}
	return out
}

func mulPoly(a, b poly) poly {
	if a == nil || b == nil {
		return nil
	}
	out := poly{}
	for ma, ka := range a {
		for mb, kb := range b {
			m, ok := mulMonomial(ma, mb)
			if !ok {
				return nil
			}
			if v := out[m] + ka*kb; v == 0 {
				delete(out, m)
			} else {
				out[m] = v
			}
		}
	}
	return out
}

func mulMonomial(a, b string) (string, bool) {
	atoms := append(monomialAtoms(a), monomialAtoms(b)...)
	if len(atoms) > maxDegree {
		return "", false
	}
	slices.Sort(atoms)
	return strings.Join(atoms, "*"), true
}

func monomialAtoms(m string) []string {
	if m == "" {
		return nil
	}
	return strings.Split(m, "*")
}

func equalPoly(a, b poly) bool {
	return a != nil && b != nil && maps.Equal(a, b)
}

// key returns a canonical spelling of p.
func (p poly) key() string {
	if p == nil {
		return "?"
	}
	if len(p) == 0 {
		return "0"
	}
	var b strings.Builder
	for i, m := range slices.Sorted(maps.Keys(p)) {
		if i > 0 {
			b.WriteString(" + ")
		}
		b.WriteString(strconv.FormatInt(p[m], 10))
		if m != "" {
			b.WriteString("*" + m)
		}
	}
	return b.String()
}

// Atom spellings. Special registers keep their PTX names. Parameters are
// keyed by symbol and byte offset, because kernels that take one
// by-value struct load every pointer from the same parameter symbol.
// Values the analysis does not model are named by the instruction that
// produced them, prefixed with u: when uniform across a CTA and v: when
// they may vary between its threads.
const (
	atomWarp = "v:%tid.x>>5"
	atomLane = "v:%tid.x&31"
)

var uniformSpecial = map[string]bool{
	"%ctaid": true, "%nctaid": true, "%ntid": true, "%nclusterid": true,
	"%clusterid": true, "%cluster_ctaid": true, "%cluster_nctaid": true,
	"%cluster_ctarank": true, "%cluster_nctarank": true, "%is_explicit_cluster": true,
	"%smid": true, "%nsmid": true, "%gridid": true,
}

// launchInvariant reports whether atom a has the same value in every CTA
// of a launch.
func launchInvariant(a string) bool {
	switch {
	case strings.HasPrefix(a, "param:"), strings.HasPrefix(a, "sym:"), strings.HasPrefix(a, "k:"),
		strings.HasPrefix(a, "%ntid."), strings.HasPrefix(a, "%nctaid."),
		strings.HasPrefix(a, "%nclusterid."), strings.HasPrefix(a, "%cluster_nctaid."),
		a == "%cluster_nctarank", a == "%nsmid":
		return true
	}
	return false
}

func atomVarying(a string) bool {
	if strings.HasPrefix(a, "v:") || strings.HasPrefix(a, "%tid.") || a == "%laneid" {
		return true
	}
	if strings.HasPrefix(a, "%") {
		base, _, _ := strings.Cut(a, ".")
		return !uniformSpecial[base]
	}
	return false
}

// uniform reports whether p is known and has one value across a CTA.
func (p poly) uniform() bool {
	if p == nil {
		return false
	}
	for m := range p {
		for _, a := range monomialAtoms(m) {
			if atomVarying(a) {
				return false
			}
		}
	}
	return true
}

// warpUniform reports whether p is known and has one value across a warp
// of a one-dimensional CTA.
func (p poly) warpUniform() bool {
	if p == nil {
		return false
	}
	for m := range p {
		for _, a := range monomialAtoms(m) {
			if a != atomWarp && atomVarying(a) {
				return false
			}
		}
	}
	return true
}
