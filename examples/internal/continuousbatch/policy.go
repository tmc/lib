package continuousbatch

import (
	"sync"
	"sync/atomic"
)

// A StepPolicy chooses the composition of each serving step: how many
// prompt rows it carries beside its decode rows, and whether they run
// as a separate prefill step. *StepPlanner is a StepPolicy.
//
// Plan is called on the serving step's goroutine before every step and
// must return promptly.
type StepPolicy interface {
	Plan(decodeRows, contextTokens, pendingPrompt int) (StepPlan, error)
}

// A PolicySwitch holds the StepPolicy that serving steps plan with. Set
// replaces it between steps; each step plans with exactly one policy.
// PolicySwitch counts the steps each named policy planned.
//
// The zero value holds no policy. A PolicySwitch is safe for concurrent
// use and must not be copied after first use.
type PolicySwitch struct {
	cur atomic.Pointer[namedPolicy]

	mu  sync.Mutex
	all []*namedPolicy // every policy ever set, for Steps
}

type namedPolicy struct {
	name   string
	policy StepPolicy
	steps  atomic.Uint64
}

// Set makes p, named name, the policy of the steps that start after it
// returns. A nil p clears the switch.
func (s *PolicySwitch) Set(name string, p StepPolicy) {
	if p == nil {
		s.cur.Store(nil)
		return
	}
	n := &namedPolicy{name: name, policy: p}
	s.mu.Lock()
	s.all = append(s.all, n)
	s.mu.Unlock()
	s.cur.Store(n)
}

// Policy returns the current policy and its name, or a nil policy if
// none is set.
func (s *PolicySwitch) Policy() (string, StepPolicy) {
	n := s.cur.Load()
	if n == nil {
		return "", nil
	}
	return n.name, n.policy
}

// Plan plans one step with the current policy and returns the plan and
// the policy's name. With no policy set it returns a zero plan, an empty
// name and a nil error. A step counts toward its policy whether or not
// Plan returns an error.
func (s *PolicySwitch) Plan(decodeRows, contextTokens, pendingPrompt int) (StepPlan, string, error) {
	n := s.cur.Load()
	if n == nil {
		return StepPlan{}, "", nil
	}
	n.steps.Add(1)
	plan, err := n.policy.Plan(decodeRows, contextTokens, pendingPrompt)
	return plan, n.name, err
}

// Steps returns the number of steps each policy name has planned,
// including policies since replaced.
func (s *PolicySwitch) Steps() map[string]uint64 {
	s.mu.Lock()
	all := s.all
	s.mu.Unlock()
	steps := make(map[string]uint64, len(all))
	for _, n := range all {
		steps[n.name] += n.steps.Load()
	}
	return steps
}
