package continuousbatch

import (
	"errors"
	"maps"
	"sync"
	"testing"
)

// rowsPolicy plans every step with rows prompt rows, or fails with err.
type rowsPolicy struct {
	rows int
	err  error
}

func (p rowsPolicy) Plan(decodeRows, _, pending int) (StepPlan, error) {
	if p.err != nil {
		return StepPlan{}, p.err
	}
	return StepPlan{StepShape: StepShape{DecodeRows: decodeRows, PromptRows: min(p.rows, pending)}, Reason: "rows"}, nil
}

func TestPolicySwitch(t *testing.T) {
	var s PolicySwitch
	if plan, name, err := s.Plan(4, 100, 50); plan != (StepPlan{}) || name != "" || err != nil {
		t.Fatalf("empty switch Plan = %+v, %q, %v; want zero plan, no name, nil error", plan, name, err)
	}
	errPlan := errors.New("no model")
	steps := []struct {
		set      string
		policy   StepPolicy
		wantName string
		wantRows int
		wantErr  error
	}{
		{"a", rowsPolicy{rows: 8}, "a", 8, nil},
		{"", nil, "a", 8, nil},
		{"b", rowsPolicy{rows: 64}, "b", 50, nil},
		{"broken", rowsPolicy{err: errPlan}, "broken", 0, errPlan},
		{"a", rowsPolicy{rows: 2}, "a", 2, nil},
	}
	for i, st := range steps {
		if st.policy != nil {
			s.Set(st.set, st.policy)
		}
		plan, name, err := s.Plan(4, 100, 50)
		if name != st.wantName || plan.PromptRows != st.wantRows || !errors.Is(err, st.wantErr) {
			t.Errorf("step %d: Plan = %d rows by %q, %v; want %d rows by %q, %v", i, plan.PromptRows, name, err, st.wantRows, st.wantName, st.wantErr)
		}
	}
	want := map[string]uint64{"a": 3, "b": 1, "broken": 1}
	if got := s.Steps(); !maps.Equal(got, want) {
		t.Errorf("Steps = %v, want %v", got, want)
	}
	s.Set("", nil)
	if _, name, _ := s.Plan(1, 1, 1); name != "" {
		t.Errorf("cleared switch planned with %q", name)
	}
}

// TestPolicySwitchConcurrent swaps policies while steps plan: every step
// plans with exactly one policy, and the counts add up to the steps.
func TestPolicySwitchConcurrent(t *testing.T) {
	var s PolicySwitch
	s.Set("a", rowsPolicy{rows: 1})
	const n = 2000
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := range n {
			if _, name, _ := s.Plan(1, 1, 1); name != "a" && name != "b" {
				t.Errorf("step %d planned with %q", i, name)
				return
			}
		}
	}()
	go func() {
		defer wg.Done()
		for i := range 100 {
			s.Set([]string{"a", "b"}[i%2], rowsPolicy{rows: 1})
		}
	}()
	wg.Wait()
	var total uint64
	for _, c := range s.Steps() {
		total += c
	}
	if total != n {
		t.Errorf("Steps total %d, want %d", total, n)
	}
}

var _ StepPolicy = (*StepPlanner)(nil)
