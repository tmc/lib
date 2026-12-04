package equiv

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// CanonicalNaN32 is the bit pattern a binary32 operation that produces a
// NaN is modeled to write. See the package documentation.
const CanonicalNaN32 = 0x7fffffff

// A Query asks whether Assert is satisfiable. Values names terms whose
// model values are wanted when it is.
type Query struct {
	Assert []*Term
	Values []*Term

	// Forall, if set, is also asserted: its body holds for every value
	// of its variables.
	Forall *Forall
}

// A Forall is a universally quantified formula. Vars are variables
// (made by Builder.Var) that the quantifier binds; elsewhere in the
// query they must not appear.
type Forall struct {
	Vars []*Term
	Body *Term
}

// script renders q as an SMT-LIB 2 script.
func (q *Query) script() string {
	var w bytes.Buffer
	w.WriteString("(set-option :produce-models true)\n(set-logic ALL)\n")
	var order []*Term
	seen := make(map[*Term]bool)
	var walk func(t *Term)
	walk = func(t *Term) {
		if seen[t] {
			return
		}
		seen[t] = true
		for _, a := range t.args {
			walk(a)
		}
		order = append(order, t)
	}
	for _, t := range q.Assert {
		walk(t)
	}
	for _, t := range q.Values {
		walk(t)
	}
	// Terms that mention a bound variable become macros taking the
	// bound variables as parameters.
	bound := make(map[*Term]bool)
	dep := make(map[*Term]bool)
	var params, args string
	if q.Forall != nil {
		walk(q.Forall.Body)
		var ps, as []string
		for _, v := range q.Forall.Vars {
			bound[v] = true
			ps = append(ps, fmt.Sprintf("(%s %s)", symbol(v.name), v.sort.smt()))
			as = append(as, symbol(v.name))
		}
		params, args = strings.Join(ps, " "), strings.Join(as, " ")
		for _, t := range order {
			if bound[t] {
				dep[t] = true
				continue
			}
			for _, a := range t.args {
				if dep[a] {
					dep[t] = true
					break
				}
			}
		}
	}
	use := func(t *Term) string {
		if dep[t] && !bound[t] {
			return fmt.Sprintf("(t%d %s)", t.id, args)
		}
		return ref(t)
	}
	for _, t := range order {
		if dep[t] {
			if bound[t] {
				continue
			}
			e := exprWith(t, use)
			if t.op == OpToBits {
				f := use(t.args[0])
				e = fmt.Sprintf("(ite (fp.isNaN %s) %s (fp.to_ieee_bv %s))", f, bvLit(CanonicalNaN32, t.sort.Width), f)
			}
			fmt.Fprintf(&w, "(define-fun t%d (%s) %s %s)\n", t.id, params, t.sort.smt(), e)
			continue
		}
		switch t.op {
		case OpVar:
			fmt.Fprintf(&w, "(declare-const %s %s)\n", symbol(t.name), t.sort.smt())
		case OpConst:
		case OpToBits:
			// bits of a non-NaN value are unique, so constrain a fresh
			// variable rather than rely on the non-standard fp.to_ieee_bv.
			f := ref(t.args[0])
			fmt.Fprintf(&w, "(declare-const b%d %s)\n", t.id, t.sort.smt())
			e, m := fpFormat(t.sort.Width)
			fmt.Fprintf(&w, "(assert (or (fp.isNaN %s) (= ((_ to_fp %d %d) b%d) %s)))\n", f, e, m, t.id, f)
			fmt.Fprintf(&w, "(define-fun t%d () %s (ite (fp.isNaN %s) %s b%d))\n", t.id, t.sort.smt(), f, bvLit(CanonicalNaN32, t.sort.Width), t.id)
		default:
			fmt.Fprintf(&w, "(define-fun t%d () %s %s)\n", t.id, t.sort.smt(), expr(t))
		}
	}
	for _, t := range q.Assert {
		fmt.Fprintf(&w, "(assert %s)\n", ref(t))
	}
	if q.Forall != nil {
		fmt.Fprintf(&w, "(assert (forall (%s) %s))\n", params, use(q.Forall.Body))
	}
	w.WriteString("(check-sat)\n")
	if len(q.Values) > 0 {
		w.WriteString("(get-value (")
		for i, t := range q.Values {
			if i > 0 {
				w.WriteString(" ")
			}
			w.WriteString(ref(t))
		}
		w.WriteString("))\n")
	}
	return w.String()
}

func symbol(name string) string { return "|" + strings.ReplaceAll(name, "|", "_") + "|" }

func bvLit(v uint64, w int) string {
	if w%4 == 0 && w <= 64 {
		return fmt.Sprintf("#x%0*x", w/4, v)
	}
	return fmt.Sprintf("(_ bv%d %d)", v, w)
}

func ref(t *Term) string {
	switch t.op {
	case OpVar:
		return symbol(t.name)
	case OpConst:
		if t.sort.Kind == KindBool {
			if t.val == 1 {
				return "true"
			}
			return "false"
		}
		return bvLit(t.val, t.sort.Width)
	}
	return "t" + strconv.Itoa(t.id)
}

var opName = map[Op]string{
	OpNot: "not", OpAnd: "and", OpOr: "or", OpIte: "ite", OpEq: "=",
	OpBVAdd: "bvadd", OpBVSub: "bvsub", OpBVMul: "bvmul", OpBVUDiv: "bvudiv", OpBVURem: "bvurem",
	OpBVAnd: "bvand", OpBVOr: "bvor", OpBVXor: "bvxor", OpBVNot: "bvnot", OpBVNeg: "bvneg",
	OpBVShl: "bvshl", OpBVLShr: "bvlshr", OpBVAShr: "bvashr",
	OpBVUlt: "bvult", OpBVUle: "bvule", OpBVSlt: "bvslt", OpBVSle: "bvsle",
	OpConcat: "concat", OpSelect: "select",
	OpFPNeg: "fp.neg", OpFPAbs: "fp.abs", OpFPIsNaN: "fp.isNaN", OpFPIsSubnormal: "fp.isSubnormal",
	OpFPIsNegative: "fp.isNegative", OpFPLt: "fp.lt", OpFPLeq: "fp.leq", OpFPEq: "fp.eq",
	OpFPAdd: "fp.add", OpFPSub: "fp.sub", OpFPMul: "fp.mul", OpFPDiv: "fp.div", OpFPFma: "fp.fma", OpFPSqrt: "fp.sqrt",
}

func expr(t *Term) string { return exprWith(t, ref) }

// exprWith formats t's operation, writing each argument with ref.
func exprWith(t *Term, ref func(*Term) string) string {
	args := make([]string, len(t.args))
	for i, a := range t.args {
		args[i] = ref(a)
	}
	a := strings.Join(args, " ")
	switch t.op {
	case OpExtract:
		return fmt.Sprintf("((_ extract %d %d) %s)", t.aux[0], t.aux[1], a)
	case OpZeroExt:
		return fmt.Sprintf("((_ zero_extend %d) %s)", t.aux[0], a)
	case OpSignExt:
		return fmt.Sprintf("((_ sign_extend %d) %s)", t.aux[0], a)
	case OpFromBits:
		e, m := fpFormat(t.sort.Width)
		return fmt.Sprintf("((_ to_fp %d %d) %s)", e, m, a)
	case OpFPFromSBV, OpFPFromUBV:
		e, m := fpFormat(t.sort.Width)
		conv := "to_fp"
		if t.op == OpFPFromUBV {
			conv = "to_fp_unsigned"
		}
		return fmt.Sprintf("((_ %s %d %d) %s %s)", conv, e, m, rmName[t.aux[0]], a)
	case OpFPAdd, OpFPSub, OpFPMul, OpFPDiv, OpFPFma, OpFPSqrt:
		return fmt.Sprintf("(%s %s %s)", opName[t.op], rmName[t.aux[0]], a)
	}
	name, ok := opName[t.op]
	if !ok {
		panic(fmt.Sprintf("equiv: no SMT-LIB name for op %d", t.op))
	}
	return fmt.Sprintf("(%s %s)", name, a)
}

// A Result is a solver's answer to a Query.
type Result struct {
	Status Status
	Values []uint64 // model values of Query.Values when Status is Sat (Booleans are 0 or 1)
	Detail string   // solver output when Status is Unknown
}

// A Status is a solver answer.
type Status int

const (
	Unknown Status = iota
	Sat
	Unsat
)

func (s Status) String() string {
	switch s {
	case Sat:
		return "sat"
	case Unsat:
		return "unsat"
	}
	return "unknown"
}

// A Solver decides queries.
type Solver interface {
	Solve(ctx context.Context, q *Query) (*Result, error)
}

// Z3 runs the z3 executable on SMT-LIB 2 scripts given on standard input.
type Z3 struct {
	Path    string        // path to z3; "z3" if empty
	Timeout time.Duration // per-query timeout; no limit if zero
}

// Solve implements Solver. Only an exact "unsat" answer is Unsat; a
// timeout, error or other output is Unknown.
func (z *Z3) Solve(ctx context.Context, q *Query) (*Result, error) {
	path := z.Path
	if path == "" {
		path = "z3"
	}
	args := []string{"-in", "-smt2"}
	if z.Timeout > 0 {
		args = append(args, fmt.Sprintf("-T:%d", int((z.Timeout+time.Second-1)/time.Second)))
	}
	cmd := exec.CommandContext(ctx, path, args...)
	cmd.Stdin = strings.NewReader(q.script())
	out, err := cmd.Output()
	if err != nil && len(out) == 0 {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return &Result{Status: Unknown, Detail: strings.TrimSpace(string(ee.Stderr))}, nil
		}
		return nil, fmt.Errorf("run z3: %w", err)
	}
	return parseResult(string(out), len(q.Values))
}

func parseResult(out string, nvals int) (*Result, error) {
	sc := bufio.NewScanner(strings.NewReader(out))
	sc.Buffer(make([]byte, 1<<20), 1<<26)
	if !sc.Scan() {
		return &Result{Status: Unknown, Detail: "no output"}, nil
	}
	first := strings.TrimSpace(sc.Text())
	switch first {
	case "unsat":
		return &Result{Status: Unsat}, nil
	case "sat":
	default:
		return &Result{Status: Unknown, Detail: strings.TrimSpace(out)}, nil
	}
	rest := strings.TrimSpace(out[strings.Index(out, "sat")+3:])
	vals, err := parseValues(rest)
	if err != nil {
		return nil, fmt.Errorf("parse model: %w", err)
	}
	if len(vals) != nvals {
		return nil, fmt.Errorf("parse model: got %d values, want %d", len(vals), nvals)
	}
	return &Result{Status: Sat, Values: vals}, nil
}

// parseValues parses a get-value response ((e1 v1) (e2 v2) ...) whose
// values are bit-vector or Boolean literals.
func parseValues(s string) ([]uint64, error) {
	toks := tokenize(s)
	var vals []uint64
	depth := 0
	for i := 0; i < len(toks); i++ {
		switch toks[i] {
		case "(":
			depth++
			continue
		case ")":
			depth--
			continue
		}
		if depth != 2 {
			continue
		}
		// Each pair is (expr value); expr is a single token for us
		// (a t<id> name, a symbol or a literal).
		if i+1 < len(toks) && toks[i+1] != ")" {
			v, n, err := literal(toks, i+1)
			if err != nil {
				return nil, err
			}
			vals = append(vals, v)
			i += n
			continue
		}
	}
	return vals, nil
}

func tokenize(s string) []string {
	var toks []string
	for i := 0; i < len(s); {
		c := s[i]
		switch {
		case c == '(' || c == ')':
			toks = append(toks, string(c))
			i++
		case c == ' ' || c == '\n' || c == '\t' || c == '\r':
			i++
		case c == '|':
			j := strings.IndexByte(s[i+1:], '|')
			if j < 0 {
				toks = append(toks, s[i:])
				return toks
			}
			toks = append(toks, s[i:i+j+2])
			i += j + 2
		default:
			j := i
			for j < len(s) && !strings.ContainsRune("() \n\t\r", rune(s[j])) {
				j++
			}
			toks = append(toks, s[i:j])
			i = j
		}
	}
	return toks
}

// literal parses the value starting at toks[i] and reports how many
// tokens it used.
func literal(toks []string, i int) (uint64, int, error) {
	t := toks[i]
	switch {
	case t == "true":
		return 1, 1, nil
	case t == "false":
		return 0, 1, nil
	case strings.HasPrefix(t, "#x"):
		v, err := strconv.ParseUint(t[2:], 16, 64)
		return v, 1, err
	case strings.HasPrefix(t, "#b"):
		v, err := strconv.ParseUint(t[2:], 2, 64)
		return v, 1, err
	case t == "(" && i+3 < len(toks) && toks[i+1] == "_" && strings.HasPrefix(toks[i+2], "bv"):
		v, err := strconv.ParseUint(toks[i+2][2:], 10, 64)
		return v, 5, err
	}
	return 0, 0, fmt.Errorf("unsupported value %q", t)
}
