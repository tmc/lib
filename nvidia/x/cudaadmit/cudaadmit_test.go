package cudaadmit

import (
	"errors"
	"slices"
	"strings"
	"testing"
)

// clause returns a clause of kind that refuses every subject if refuse
// is set, and cannot decide if broken is set.
func clause(kind string, refuse, broken bool) Clause {
	return Func{Name: kind, Fn: func(s Subject) error {
		switch {
		case refuse:
			return &Refusal{Kernel: s.Kernel, Kind: kind, Param: -1, Reason: kind + " refused"}
		case broken:
			return errors.New("cannot read image")
		}
		return nil
	}}
}

func TestAdmit(t *testing.T) {
	tests := []struct {
		name       string
		registered []Clause
		extra      []Clause
		want       string // "" admits; "refused:<kind>" or an error substring
	}{
		{"nothing to check", nil, nil, ""},
		{"all pass", []Clause{clause("a", false, false)}, []Clause{clause("b", false, false)}, ""},
		{"registered refuses", []Clause{clause("a", true, false)}, []Clause{clause("b", false, false)}, "refused:a"},
		{"extra refuses", []Clause{clause("a", false, false)}, []Clause{clause("b", true, false)}, "refused:b"},
		{"first refusal wins", []Clause{clause("a", true, false)}, []Clause{clause("b", true, false)}, "refused:a"},
		{"undecided does not hide a refusal", []Clause{clause("a", false, true)}, []Clause{clause("b", true, false)}, "refused:b"},
		{"undecided alone", []Clause{clause("a", false, true), clause("c", false, true)}, nil, "a clause: cannot read image"},
		{"wrapped refusal beats undecided", []Clause{clause("a", false, true)}, []Clause{Func{Name: "w", Fn: func(Subject) error {
			return errors.Join(errors.New("context"), &Refusal{Kind: "w"})
		}}}, "refused:w"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var r Registry
			for _, c := range tt.registered {
				if err := r.Register(c); err != nil {
					t.Fatal(err)
				}
			}
			err := r.Admit(Subject{Point: Bind, Kernel: "k"}, tt.extra...)
			var ref *Refusal
			switch {
			case tt.want == "":
				if err != nil {
					t.Errorf("Admit = %v, want nil", err)
				}
			case strings.HasPrefix(tt.want, "refused:"):
				if !errors.As(err, &ref) || ref.Kind != strings.TrimPrefix(tt.want, "refused:") {
					t.Errorf("Admit = %v, want refusal by %s", err, tt.want)
				}
			default:
				if err == nil || errors.As(err, &ref) || !strings.Contains(err.Error(), tt.want) {
					t.Errorf("Admit = %v, want undecided %q", err, tt.want)
				}
			}
		})
	}
}

func TestRegisterDuplicateKind(t *testing.T) {
	var r Registry
	if err := r.Register(clause("a", false, false)); err != nil {
		t.Fatal(err)
	}
	if err := r.Register(clause("a", true, false)); err == nil {
		t.Fatal("registered kind a twice")
	}
	if got := len(r.Clauses()); got != 1 {
		t.Errorf("%d clauses, want 1", got)
	}
}

func TestClausesIsACopy(t *testing.T) {
	var r Registry
	r.Register(clause("a", false, false))
	cs := r.Clauses()
	cs[0] = clause("a", true, false)
	if err := r.Admit(Subject{Kernel: "k"}); err != nil {
		t.Errorf("editing Clauses' result changed the registry: %v", err)
	}
}

func TestUncovered(t *testing.T) {
	needArgs := Func{Name: "args", Fn: func(s Subject) error {
		if s.Args == nil {
			return &Refusal{Kernel: s.Kernel, Kind: "args", Param: -1, Reason: "no arguments"}
		}
		return nil
	}}
	clauses := []Clause{needArgs, clause("never", false, false), clause("broken", false, true)}
	mutants := []Subject{{Kernel: "k", Args: []any{1}}, {Kernel: "k"}}
	if got, want := Uncovered(clauses, mutants), []string{"never", "broken"}; !slices.Equal(got, want) {
		t.Errorf("Uncovered = %q, want %q", got, want)
	}
	if got := Uncovered(clauses[:1], mutants[:1]); !slices.Equal(got, []string{"args"}) {
		t.Errorf("Uncovered without the refused mutant = %q", got)
	}
}

func TestDefault(t *testing.T) {
	kind := "test-default"
	if err := Register(clause(kind, true, false)); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		Default.mu.Lock()
		defer Default.mu.Unlock()
		Default.clauses = slices.DeleteFunc(Default.clauses, func(c Clause) bool { return c.Kind() == kind })
	})
	var ref *Refusal
	if err := Admit(Subject{Kernel: "k"}); !errors.As(err, &ref) || ref.Kind != kind {
		t.Errorf("Admit = %v, want refusal by the registered clause", err)
	}
}
