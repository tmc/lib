package ckpt

import (
	"cmp"
	"errors"
	"fmt"
	"maps"
	"path"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// A Tensor is one tensor of a checkpoint, as its header describes it.
type Tensor struct {
	Name  string
	Dtype safetensors.Dtype
	Shape []int
	// Size is the tensor's length in bytes.
	Size int64
	// Shard is the file that holds the tensor, or "" when unknown.
	Shard string
}

// A Slot is one weight a lowering reads.
type Slot struct {
	Name string
	// Dtypes lists the dtypes the reader accepts. It must not be empty.
	Dtypes []safetensors.Dtype
	// Shape is the exact shape the tensor must have; nil or empty means a
	// scalar.
	Shape []int
}

// An Ignore rule names checkpoint tensors that are deliberately not read.
type Ignore struct {
	// Pattern is a [path.Match] pattern over tensor names. Tensor names
	// hold no slashes, so * matches any run of characters, dots included.
	Pattern string
	// Reason says why the tensors are not read. It must not be empty.
	Reason string
}

// A State is the outcome of binding one tensor name.
type State string

// The binding states. A receipt with only Bound and Ignored entries is
// accepted.
const (
	Bound      State = "bound"      // a slot's tensor, with an accepted dtype and the shape
	Ignored    State = "ignored"    // matched by an Ignore rule
	Missing    State = "missing"    // a slot with no tensor
	Mismatched State = "mismatched" // a slot's tensor with another dtype or shape
	Unbound    State = "unbound"    // a tensor neither bound nor ignored
)

// An Entry accounts for one tensor name.
type Entry struct {
	// Tensor is the checkpoint's tensor. For a Missing entry only Name is set.
	Tensor
	State State
	// Reason is the matching rule's reason for an Ignored entry and the
	// slot's dtype and shape for a Missing or Mismatched one.
	Reason string
}

// A Receipt accounts for every checkpoint tensor and every slot, sorted
// by name.
type Receipt struct {
	Entries []Entry
}

// Count returns the number of entries in state s.
func (r *Receipt) Count(s State) int {
	n := 0
	for _, e := range r.Entries {
		if e.State == s {
			n++
		}
	}
	return n
}

// An Error is a refused binding. Problems holds one line per entry that is
// not Bound or Ignored, in name order.
type Error struct {
	Problems []string
}

// maxProblems bounds the problems Error.Error lists.
const maxProblems = 10

func (e *Error) Error() string {
	p := e.Problems
	more := ""
	if len(p) > maxProblems {
		more = fmt.Sprintf("; and %d more", len(p)-maxProblems)
		p = p[:maxProblems]
	}
	return "ckptbind: " + strings.Join(p, "; ") + more
}

// Bind binds each slot to the tensor of the same name and accounts for
// every tensor. It returns an error, and no receipt, when the slots or
// rules are malformed: a slot without a name or dtypes, a slot declared
// twice or matched by a rule, a rule without a reason or with a malformed
// pattern, or a tensor listed twice. When a tensor is missing, mismatched
// or unbound, Bind returns the receipt together with an [*Error].
func Bind(slots []Slot, ignore []Ignore, tensors []Tensor) (*Receipt, error) {
	for _, rule := range ignore {
		if rule.Reason == "" {
			return nil, fmt.Errorf("ckptbind: ignore %q has no reason", rule.Pattern)
		}
		if _, err := path.Match(rule.Pattern, ""); err != nil {
			return nil, fmt.Errorf("ckptbind: ignore %q: %w", rule.Pattern, err)
		}
	}
	matching := func(name string) *Ignore {
		for i := range ignore {
			if ok, _ := path.Match(ignore[i].Pattern, name); ok {
				return &ignore[i]
			}
		}
		return nil
	}
	want := make(map[string]Slot, len(slots))
	for _, s := range slots {
		switch {
		case s.Name == "":
			return nil, errors.New("ckptbind: slot has no name")
		case len(s.Dtypes) == 0:
			return nil, fmt.Errorf("ckptbind: slot %s accepts no dtype", s.Name)
		}
		if _, ok := want[s.Name]; ok {
			return nil, fmt.Errorf("ckptbind: slot %s declared twice", s.Name)
		}
		if rule := matching(s.Name); rule != nil {
			return nil, fmt.Errorf("ckptbind: slot %s is also ignored by %q", s.Name, rule.Pattern)
		}
		want[s.Name] = s
	}
	have := make(map[string]Tensor, len(tensors))
	for _, t := range tensors {
		if _, ok := have[t.Name]; ok {
			return nil, fmt.Errorf("ckptbind: tensor %s listed twice", t.Name)
		}
		have[t.Name] = t
	}

	r := &Receipt{Entries: make([]Entry, 0, len(have)+len(want))}
	var problems []string
	for _, t := range have {
		e := Entry{Tensor: t}
		s, ok := want[t.Name]
		switch {
		case ok && slices.Contains(s.Dtypes, t.Dtype) && slices.Equal(t.Shape, s.Shape):
			e.State = Bound
		case ok:
			e.State, e.Reason = Mismatched, "want "+s.describe()
		default:
			if rule := matching(t.Name); rule != nil {
				e.State, e.Reason = Ignored, rule.Reason
			} else {
				e.State = Unbound
			}
		}
		r.Entries = append(r.Entries, e)
	}
	for name, s := range want {
		if _, ok := have[name]; !ok {
			r.Entries = append(r.Entries, Entry{Tensor: Tensor{Name: name}, State: Missing, Reason: "want " + s.describe()})
		}
	}
	slices.SortFunc(r.Entries, func(a, b Entry) int { return cmp.Compare(a.Name, b.Name) })
	for _, e := range r.Entries {
		switch e.State {
		case Missing:
			problems = append(problems, "missing "+e.Name)
		case Mismatched:
			problems = append(problems, fmt.Sprintf("%s is %s %v, %s", e.Name, e.Dtype, shape(e.Shape), e.Reason))
		case Unbound:
			problems = append(problems, fmt.Sprintf("unbound tensor %s (%s %v)", e.Name, e.Dtype, shape(e.Shape)))
		}
	}
	if len(problems) > 0 {
		return r, &Error{Problems: problems}
	}
	return r, nil
}

func (s Slot) describe() string {
	d := make([]string, len(s.Dtypes))
	for i, t := range s.Dtypes {
		d[i] = string(t)
	}
	return fmt.Sprintf("%s %v", strings.Join(d, "|"), shape(s.Shape))
}

// shape returns s with nil as empty, so a scalar prints as [].
func shape(s []int) []int {
	if s == nil {
		return []int{}
	}
	return s
}

// Manifest returns the tensors of the safetensors checkpoint in dir,
// sorted by name. It reads the weight map and the shard headers, as
// [safetensors.OpenSharded] does, and no tensor data.
func Manifest(dir string) ([]Tensor, error) {
	st, err := safetensors.OpenSharded(dir)
	if err != nil {
		return nil, fmt.Errorf("ckptbind: %w", err)
	}
	var out []Tensor
	for _, name := range slices.Sorted(maps.Keys(st.Shard)) {
		info, ok := st.Info(name)
		if !ok {
			return nil, errors.Join(fmt.Errorf("ckptbind: tensor %s is not in shard %s", name, st.Shard[name]), st.Close())
		}
		out = append(out, Tensor{Name: name, Dtype: info.Dtype, Shape: info.Shape, Size: info.Size, Shard: st.Shard[name]})
	}
	if err := st.Close(); err != nil {
		return nil, fmt.Errorf("ckptbind: %w", err)
	}
	return out, nil
}
