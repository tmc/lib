package hostguard

import (
	"fmt"
	"slices"
	"strings"
)

// A Status is the result of checking one clause at one site.
type Status uint8

const (
	// Missing means no guard that discharges the obligation was found.
	Missing Status = iota + 1
	// Guarded means a guard that discharges the obligation was found.
	Guarded
)

// String implements [fmt.Stringer].
func (s Status) String() string {
	switch s {
	case Missing:
		return "missing"
	case Guarded:
		return "guarded"
	}
	return fmt.Sprintf("Status(%d)", s)
}

// A Verdict is the result of checking one clause in one function, or at
// one launch site of a function.
type Verdict struct {
	Row    int    // the clause's row
	Func   string // the function checked
	Line   int    // the launch site, the guard, or the function
	Status Status
	Note   string // the guard found, or what is missing
}

func (v Verdict) String() string {
	return fmt.Sprintf("row %d %s:%d %s: %s", v.Row, v.Func, v.Line, v.Status, v.Note)
}

// A Clause states one obligation a kernel places on its host launcher,
// and how to recognize a guard that discharges it.
type Clause struct {
	Row        int    // ledger row
	Issue      string // upstream issue or pull request
	Obligation string // what the host must guarantee, in words
	Funcs      []string
	check      func(f *function) ([]Verdict, error)
}

// Check checks each clause against the C++ source src.
// It reports one or more verdicts per function a clause names.
func Check(src []byte, clauses []Clause) ([]Verdict, error) {
	toks, err := lex(string(src))
	if err != nil {
		return nil, fmt.Errorf("lex: %w", err)
	}
	funcs := make(map[string]*function)
	var out []Verdict
	for _, c := range clauses {
		for _, name := range c.Funcs {
			f, ok := funcs[name]
			if !ok {
				f, err = parseFunc(toks, name)
				if err != nil {
					return nil, fmt.Errorf("row %d: %w", c.Row, err)
				}
				funcs[name] = f
			}
			vs, err := c.check(f)
			if err != nil {
				return nil, fmt.Errorf("row %d: %s: %w", c.Row, name, err)
			}
			for i := range vs {
				vs[i].Row, vs[i].Func = c.Row, name
			}
			out = append(out, vs...)
		}
	}
	return out, nil
}

// launchSites returns the calls to launch in f. It is an error for there
// to be none: a clause about launches must not pass vacuously.
func launchSites(f *function, launch string) ([]event, error) {
	var sites []event
	for _, e := range f.events {
		if e.call == launch {
			sites = append(sites, e)
		}
	}
	if len(sites) == 0 {
		return nil, fmt.Errorf("no call to %s", launch)
	}
	return sites, nil
}

// dominating returns the facts that hold at e: its enclosing conditions,
// and the conjuncts of each earlier TORCH_CHECK whose enclosing
// conditions are a prefix of e's.
func dominating(f *function, e event) []string {
	out := facts(e.ctx)
	for _, c := range f.events[:e.order] {
		if c.call != "TORCH_CHECK" || len(c.args) == 0 || !prefix(c.ctx, e.ctx) {
			continue
		}
		out = append(out, conjuncts(c.args[0])...)
	}
	return out
}

func prefix(a, b []cond) bool {
	if len(a) > len(b) {
		return false
	}
	for i := range a {
		if a[i].neg != b[i].neg || text(a[i].toks) != text(b[i].toks) {
			return false
		}
	}
	return true
}

// launchGuard returns a check that every call to launch is dominated by
// a fact that satisfies ok.
func launchGuard(launch, want string, ok func(fact string) bool) func(*function) ([]Verdict, error) {
	return func(f *function) ([]Verdict, error) {
		sites, err := launchSites(f, launch)
		if err != nil {
			return nil, err
		}
		var out []Verdict
		for _, s := range sites {
			v := Verdict{Line: s.line, Status: Missing, Note: "no dominating " + want}
			if i := slices.IndexFunc(dominating(f, s), ok); i >= 0 {
				v.Status, v.Note = Guarded, dominating(f, s)[i]
			}
			out = append(out, v)
		}
		return out, nil
	}
}

// A check is one TORCH_CHECK conjunct or one CHECK_SHAPE call.
type check struct {
	fact string // the conjunct, or CHECK_SHAPE(args)
	args []string
	ev   event
}

// checks returns the checks in f, in source order.
func checks(f *function) []check {
	var out []check
	for _, e := range f.events {
		switch {
		case e.call == "TORCH_CHECK" && len(e.args) > 0:
			for _, c := range conjuncts(e.args[0]) {
				out = append(out, check{fact: c, ev: e})
			}
		case e.call == "CHECK_SHAPE":
			var args []string
			for _, a := range e.args {
				args = append(args, text(a))
			}
			out = append(out, check{fact: "CHECK_SHAPE(" + strings.Join(args, ",") + ")", args: args, ev: e})
		}
	}
	return out
}

// bound returns the names f assigns from a value whose text satisfies ok,
// with the line of the first such assignment.
func bound(f *function, ok func(rhs string) bool) map[string]int {
	out := make(map[string]int)
	for _, e := range f.events {
		if e.lhs == "" || !ok(text(e.rhs)) {
			continue
		}
		if _, seen := out[e.lhs]; !seen {
			out[e.lhs] = e.line
		}
	}
	return out
}
