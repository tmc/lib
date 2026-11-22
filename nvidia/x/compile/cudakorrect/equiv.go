package cudakorrect

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func compareSASS(baseline string, candidate Candidate, entry string) Verdict {
	v := Verdict{Stage: StageEquiv, Outcome: "unknown"}
	parse := func(text string) (*sass.Disassembly, error) {
		d, err := sass.ParseString(text)
		if err != nil {
			return nil, err
		}
		if entry == "" && len(d.Functions) == 1 {
			return d, nil
		}
		var selected []*sass.Function
		for _, fn := range d.Functions {
			if fn.Name == entry {
				selected = append(selected, fn)
			}
		}
		if len(selected) != 1 {
			return nil, fmt.Errorf("no unique SASS function for entry %q", entry)
		}
		d.Functions = selected
		return d, nil
	}
	before, err := parse(baseline)
	if err != nil {
		v.Reason = "baseline SASS: " + err.Error()
		return v
	}
	after, err := parse(candidate.SASS)
	if err != nil {
		v.Reason = "candidate SASS: " + err.Error()
		return v
	}
	f, g := before.Functions[0], after.Functions[0]
	if len(f.Instructions) == 0 || len(g.Instructions) == 0 || f.Name != g.Name {
		v.Reason = "equivalence requires two non-empty functions with the same entry"
		return v
	}
	if before.Target != after.Target {
		v.Reason = "SASS targets differ"
		return v
	}
	result := sass.CompareAll(before, after)[0]
	v.Reason = result.String()
	switch result.Verdict {
	case sass.Equal:
		if len(result.Assumes) == 0 {
			v.Outcome = hotswap.OutcomeOK
			v.Pass = true
		}
	case sass.Different:
		v.Outcome = hotswap.OutcomeWrongAnswer
		v.Counterexample = &Counterexample{
			Kind: "sass_equivalence", Index: -1,
			Note: fmt.Sprintf("baseline PC %#x, candidate PC %#x: %s", result.Before, result.After, result.Reason),
		}
	}
	return v
}
