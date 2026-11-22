package rank

import (
	"errors"
	"fmt"
	"slices"
)

// A Space is the set of configurations a [Loop] may visit.
type Space struct {
	Knobs []*Knob

	// Couples names pairs of knobs that also move together: each step of
	// one paired with each step of the other is a neighbor.
	Couples [][2]string

	// Rules are static constraints on a configuration, such as a tile
	// that must divide a block size. A rule returns an error to refuse c.
	Rules []func(c Config) error
}

// A Neighbor is a configuration one step from an incumbent.
type Neighbor struct {
	Config Config
	Moved  []string // knobs whose value differs from the incumbent
}

func (s *Space) knob(name string) *Knob {
	for _, k := range s.Knobs {
		if k.Name == name {
			return k
		}
	}
	return nil
}

// Check returns an error if c does not set every knob of s to one of its
// values, sets a knob s does not have, or fails a rule.
func (s *Space) Check(c Config) error {
	for _, k := range s.Knobs {
		v, ok := c[k.Name]
		if !ok {
			return fmt.Errorf("config %s: knob %s unset", c.Key(), k.Name)
		}
		if !slices.Contains(k.Values, v) {
			return fmt.Errorf("config %s: knob %s has no value %q", c.Key(), k.Name, v)
		}
	}
	for name := range c {
		if s.knob(name) == nil {
			return fmt.Errorf("config %s: unknown knob %s", c.Key(), name)
		}
	}
	for _, r := range s.Rules {
		if err := r(c); err != nil {
			return fmt.Errorf("config %s: %w", c.Key(), err)
		}
	}
	return nil
}

// Sources returns base with every knob's edits for c applied, in the
// order of s.Knobs.
func (s *Space) Sources(base Sources, c Config) (Sources, error) {
	if err := s.Check(c); err != nil {
		return nil, err
	}
	var edits []Edit
	for _, k := range s.Knobs {
		edits = append(edits, k.Edits(c[k.Name])...)
	}
	src, err := base.Apply(edits)
	if err != nil {
		return nil, fmt.Errorf("config %s: %w", c.Key(), err)
	}
	return src, nil
}

// Verify applies the edits of every value of every knob to base alone and
// returns the errors joined. A test that calls it fails when a source
// change leaves an anchor stale.
func (s *Space) Verify(base Sources) error {
	var errs []error
	seen := make(map[string]bool)
	for _, k := range s.Knobs {
		if k.Name == "" || seen[k.Name] {
			errs = append(errs, fmt.Errorf("knob name %q empty or repeated", k.Name))
		}
		seen[k.Name] = true
		if len(k.Values) == 0 || k.Edits == nil {
			errs = append(errs, fmt.Errorf("knob %s: no values or no edits", k.Name))
			continue
		}
		for _, v := range k.Values {
			if _, err := base.Apply(k.Edits(v)); err != nil {
				errs = append(errs, fmt.Errorf("knob %s=%s: %w", k.Name, v, err))
			}
		}
	}
	for _, cp := range s.Couples {
		if s.knob(cp[0]) == nil || s.knob(cp[1]) == nil || cp[0] == cp[1] {
			errs = append(errs, fmt.Errorf("couple %s/%s: unknown or repeated knob", cp[0], cp[1]))
		}
	}
	return errors.Join(errs...)
}

// steps returns the values next to v in k.Values.
func (k *Knob) steps(v string) []string {
	i := slices.Index(k.Values, v)
	if i < 0 {
		return nil
	}
	var out []string
	if i > 0 {
		out = append(out, k.Values[i-1])
	}
	if i+1 < len(k.Values) {
		out = append(out, k.Values[i+1])
	}
	return out
}

// Neighbors returns the configurations one step from inc: each knob moved
// to an adjacent value, then each couple with both knobs moved one step.
// Neighbors that fail [Space.Check] are dropped. The order is
// deterministic: knobs in declaration order, lower values first.
func (s *Space) Neighbors(inc Config) []Neighbor {
	var out []Neighbor
	seen := map[string]bool{inc.Key(): true}
	add := func(c Config, moved ...string) {
		key := c.Key()
		if seen[key] || s.Check(c) != nil {
			return
		}
		seen[key] = true
		out = append(out, Neighbor{Config: c, Moved: moved})
	}
	for _, k := range s.Knobs {
		for _, v := range k.steps(inc[k.Name]) {
			c := inc.Clone()
			c[k.Name] = v
			add(c, k.Name)
		}
	}
	for _, cp := range s.Couples {
		a, b := s.knob(cp[0]), s.knob(cp[1])
		if a == nil || b == nil {
			continue
		}
		for _, va := range a.steps(inc[a.Name]) {
			for _, vb := range b.steps(inc[b.Name]) {
				c := inc.Clone()
				c[a.Name], c[b.Name] = va, vb
				add(c, a.Name, b.Name)
			}
		}
	}
	return out
}

// Configs returns every configuration of s: the full product of the
// knobs' values, in a deterministic order in which the first knob varies
// slowest and each knob's values keep their declared order. It does not
// apply [Space.Check]; a caller that sweeps the result learns of a refused
// configuration from the sweep. It returns an error if the product of the
// knobs' value counts exceeds limit, so a space that is too large to
// sweep is refused instead of enumerated. A space with a knob that has no
// values has no configurations.
func (s *Space) Configs(limit int) ([]Config, error) {
	n := 1
	for _, k := range s.Knobs {
		if len(k.Values) == 0 {
			return nil, nil
		}
		// n*len(k.Values) > limit, without overflow.
		if len(k.Values) > limit/n {
			return nil, fmt.Errorf("configs: space has more than %d configurations", limit)
		}
		n *= len(k.Values)
	}
	if n > limit {
		return nil, fmt.Errorf("configs: space has more than %d configurations", limit)
	}
	out := []Config{{}}
	for _, k := range s.Knobs {
		next := make([]Config, 0, len(out)*len(k.Values))
		for _, c := range out {
			for _, v := range k.Values {
				d := c.Clone()
				d[k.Name] = v
				next = append(next, d)
			}
		}
		out = next
	}
	return out, nil
}

// benches returns the benches a move of the named knobs can affect, in the
// order of all. A knob with nil Benches affects all of them.
func (s *Space) benches(moved, all []string) []string {
	want := make(map[string]bool)
	for _, name := range moved {
		k := s.knob(name)
		if k == nil || k.Benches == nil {
			return all
		}
		for _, b := range k.Benches {
			want[b] = true
		}
	}
	var out []string
	for _, b := range all {
		if want[b] {
			out = append(out, b)
		}
	}
	return out
}
