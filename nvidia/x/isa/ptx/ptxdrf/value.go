package ptxdrf

import (
	"sort"
	"strconv"
	"strings"
)

// A term is one CTA-uniform unknown with its coefficient.
type term struct {
	name string
	k    int64
}

// A val is the value of an integer register for the threads of a group:
// a per-thread integer plus a linear combination of CTA-uniform unknowns,
// or unknown. The per-thread part is indexed by thread id; only the
// entries of the group's members are meaningful.
type val struct {
	unknown bool
	c       []int64
	sym     []term // sorted by name, nonzero coefficients
}

var unknownVal = &val{unknown: true}

func (x *val) symKey() string {
	if len(x.sym) == 0 {
		return ""
	}
	var b strings.Builder
	for i, t := range x.sym {
		if i > 0 {
			b.WriteByte('+')
		}
		b.WriteString(strconv.FormatInt(t.k, 10))
		b.WriteByte('*')
		b.WriteString(t.name)
	}
	return b.String()
}

// uniformOver reports whether the per-thread part is the same for every
// thread in ts, and returns it.
func (x *val) uniformOver(ts []int) (int64, bool) {
	if x.unknown || len(ts) == 0 {
		return 0, false
	}
	c := x.c[ts[0]]
	for _, t := range ts[1:] {
		if x.c[t] != c {
			return 0, false
		}
	}
	return c, true
}

func addTerms(a, b []term, kb int64) []term {
	m := make(map[string]int64, len(a)+len(b))
	for _, t := range a {
		m[t.name] += t.k
	}
	for _, t := range b {
		m[t.name] += kb * t.k
	}
	var out []term
	for n, k := range m {
		if k != 0 {
			out = append(out, term{n, k})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].name < out[j].name })
	return out
}

func scaleTerms(a []term, k int64) []term {
	if k == 0 {
		return nil
	}
	out := make([]term, len(a))
	for i, t := range a {
		out[i] = term{t.name, t.k * k}
	}
	return out
}

// A pval is the value of a predicate register for the threads of a group.
// bits holds 0, 1, or -1 (unknown) per thread id. A predicate that is the
// same unknown truth value for every thread carries a condition key cond
// instead; the exploration forks on it.
type pval struct {
	bits []int8
	cond string
}

func condNot(k string) string {
	if strings.HasPrefix(k, "!") {
		return k[1:]
	}
	return "!" + k
}

// A cond is a uniform condition the exploration forks on: a comparison
// of two uniform values in bits-wide arithmetic, or a Boolean operator
// bop applied to the conditions named x and y.
type cond struct {
	op     string
	signed bool
	bits   int
	a, b   []term
	ka, kb int64

	bop  string
	x, y string
}

func (c *cond) String() string {
	if c.bop != "" {
		return "(" + c.x + " " + c.bop + " " + c.y + ")"
	}
	side := func(ts []term, k int64) string {
		s := (&val{sym: ts}).symKey()
		if s == "" {
			return strconv.FormatInt(k, 10)
		}
		if k != 0 {
			s += "+" + strconv.FormatInt(k, 10)
		}
		return s
	}
	sign := "u"
	if c.signed {
		sign = "s"
	}
	return c.op + "." + sign + strconv.Itoa(c.bits) + "(" + side(c.a, c.ka) + ", " + side(c.b, c.kb) + ")"
}
