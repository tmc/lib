package cudaadmit

import (
	"errors"
	"fmt"
	"sync"
)

// A Point is where admission happens.
type Point string

const (
	Load Point = "load" // a module image is about to be loaded
	Bind Point = "bind" // a kernel is bound to launch arguments
	Swap Point = "swap" // a kernel replaces another under existing bindings
)

// A Subject is what a clause checks.
type Subject struct {
	Point  Point
	Kernel string // entry point, or module name when admitting a whole module
	Image  []byte // module image (PTX, CUBIN), or nil if not at hand
	Native []byte // the CUBIN that will run, or nil if not at hand
	Args   []any  // launch arguments, or nil before binding
}

// A Clause is one admission check.
type Clause interface {
	// Kind names the check, such as "alignment" or "alias".
	Kind() string
	// Check returns nil if s satisfies the clause, a *Refusal if it does
	// not, and any other error if the clause cannot decide.
	Check(s Subject) error
}

// A Refusal reports a subject that violates a clause. Param is the launch
// parameter the clause names, or -1.
type Refusal struct {
	Kernel string
	Kind   string
	Param  int
	Reason string
}

func (e *Refusal) Error() string {
	return fmt.Sprintf("%s: %s", e.Kernel, e.Reason)
}

// A Registry holds the clauses every subject must satisfy. The zero value
// is an empty registry ready to use.
type Registry struct {
	mu      sync.Mutex
	clauses []Clause
}

// Register adds c to r. Clauses run in the order they were registered. It
// is an error to register two clauses of one kind.
func (r *Registry) Register(c Clause) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, have := range r.clauses {
		if have.Kind() == c.Kind() {
			return fmt.Errorf("register clause: kind %q already registered", c.Kind())
		}
	}
	r.clauses = append(r.clauses, c)
	return nil
}

// Clauses returns the registered clauses in order.
func (r *Registry) Clauses() []Clause {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]Clause(nil), r.clauses...)
}

// Admit checks s against the registered clauses and then against extra,
// the clauses particular to s. A subject is admitted only if every clause
// returns nil. Admit returns the first [*Refusal]; if no clause refuses s,
// it returns the first error of a clause that could not decide, so an
// undecided clause never hides a refusal.
func (r *Registry) Admit(s Subject, extra ...Clause) error {
	var undecided error
	for _, c := range append(r.Clauses(), extra...) {
		err := c.Check(s)
		if err == nil {
			continue
		}
		if errors.As(err, new(*Refusal)) {
			return err
		}
		if undecided == nil {
			undecided = fmt.Errorf("%s clause: %w", c.Kind(), err)
		}
	}
	return undecided
}

// Uncovered returns the kinds of clauses that refuse none of mutants, in
// order. A clause no mutant can make refuse is a check nothing tests.
func Uncovered(clauses []Clause, mutants []Subject) []string {
	var kinds []string
	for _, c := range clauses {
		refused := false
		for _, m := range mutants {
			if errors.As(c.Check(m), new(*Refusal)) {
				refused = true
				break
			}
		}
		if !refused {
			kinds = append(kinds, c.Kind())
		}
	}
	return kinds
}

// Default is the registry [Register] and [Admit] use.
var Default Registry

// Register adds c to [Default].
func Register(c Clause) error { return Default.Register(c) }

// Admit checks s against [Default] and extra.
func Admit(s Subject, extra ...Clause) error { return Default.Admit(s, extra...) }

// A Func is a clause made from a kind and a function.
type Func struct {
	Name string
	Fn   func(Subject) error
}

func (f Func) Kind() string          { return f.Name }
func (f Func) Check(s Subject) error { return f.Fn(s) }
