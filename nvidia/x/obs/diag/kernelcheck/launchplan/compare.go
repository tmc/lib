package launchplan

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"sort"
)

// Compare checks two captures of the same program made at different
// allocation layouts (the second under CUDAPROF_PLAN_SKEW). They must give
// the same plan: the same buffers, every literal parameter byte equal, and
// every pointer slot naming the same buffer and offset. A slot that was a
// pointer in one capture and a scalar in the other changes the plan, so it
// fails here. Compare also fails if the layouts did not in fact differ in
// the distances between buffers, since then the check proves nothing.
func Compare(a, b *Bundle) error {
	if da, db := a.Plan.Digest(), b.Plan.Digest(); da != db {
		return fmt.Errorf("plans differ: %s vs %s: %s", da, db, firstDifference(a.Plan, b.Plan))
	}
	ab, bb := a.Manifest.CaptureBases, b.Manifest.CaptureBases
	names := make([]string, 0, len(ab))
	for n := range ab {
		names = append(names, n)
	}
	if len(names) < 2 {
		return nil
	}
	sort.Strings(names)
	for i := 1; i < len(names); i++ {
		da := int64(ab[names[i]] - ab[names[0]])
		db := int64(bb[names[i]] - bb[names[0]])
		if da != db {
			return nil
		}
	}
	return errors.New("the two captures placed every buffer at the same relative distance; the skew had no effect")
}

func firstDifference(a, b *Plan) string {
	if len(a.Buffers) != len(b.Buffers) {
		return fmt.Sprintf("%d buffers vs %d", len(a.Buffers), len(b.Buffers))
	}
	for i := range a.Buffers {
		if a.Buffers[i] != b.Buffers[i] {
			return fmt.Sprintf("buffer %d: %+v vs %+v", i, a.Buffers[i], b.Buffers[i])
		}
	}
	if len(a.Steps) != len(b.Steps) {
		return fmt.Sprintf("%d steps vs %d", len(a.Steps), len(b.Steps))
	}
	for i := range a.Steps {
		sa, sb := a.Steps[i], b.Steps[i]
		if sa.Params != nil && sb.Params != nil {
			fa, fb := sa.Params.Fields, sb.Params.Fields
			for j := 0; j < len(fa) && j < len(fb); j++ {
				if fa[j] != fb[j] {
					return fmt.Sprintf("step %d (%s) field %d: %+v vs %+v", i, sa.Entry, j, fa[j], fb[j])
				}
			}
			if len(fa) != len(fb) {
				return fmt.Sprintf("step %d (%s): %d fields vs %d", i, sa.Entry, len(fa), len(fb))
			}
		}
	}
	return "replayability or step fields differ"
}

// A Region is the part of an output buffer a check grades: bytes [0,
// Graded) of a buffer of Bytes bytes. The tail [Graded, Bytes) is poisoned
// workspace and never graded.
type Region struct {
	Tensor string
	Graded int64
	Bytes  int64
}

// GradedRegions returns the region of each output buffer that Check
// compares, in plan order.
func GradedRegions(p *Plan) []Region {
	var rs []Region
	for _, b := range p.Buffers {
		if b.Role == RoleOutput {
			rs = append(rs, Region{Tensor: b.Tensor, Graded: b.TensorBytes, Bytes: b.Bytes})
		}
	}
	return rs
}

// A CheckResult is the outcome of replaying a bundle against its recorded
// outputs.
type CheckResult struct {
	Seeds     []uint64
	Mismatch  []string // "<tensor> seed <s>: first differing byte <i>"
	Dependent []string // outputs that differ between seeds
}

// OK reports whether every replay matched the recorded outputs.
func (r *CheckResult) OK() bool { return len(r.Mismatch) == 0 && len(r.Dependent) == 0 }

// Check replays a bundle once per seed and compares every output with the
// bundle's recorded bytes, and the replays with each other. Different seeds
// poison workspace and outputs differently and lay buffers out differently,
// so a plan that reads memory it never wrote, or a pointer the capture
// misclassified, shows up as a mismatch.
func Check(ctx context.Context, bd *Bundle, seeds []uint64) (*CheckResult, error) {
	res := &CheckResult{Seeds: seeds}
	var first map[string][]byte
	for _, seed := range seeds {
		out, err := Replay(ctx, bd.Plan, ReplayOptions{Modules: bd.Modules, Inputs: bd.Inputs, Seed: seed})
		if err != nil {
			return nil, err
		}
		names := make([]string, 0, len(bd.Outputs))
		for n := range bd.Outputs {
			names = append(names, n)
		}
		sort.Strings(names)
		for _, n := range names {
			if i := diff(out[n], bd.Outputs[n]); i >= 0 {
				res.Mismatch = append(res.Mismatch, fmt.Sprintf("%s seed %d: first differing byte %d", n, seed, i))
			}
			if first != nil {
				if i := diff(out[n], first[n]); i >= 0 {
					res.Dependent = append(res.Dependent, fmt.Sprintf("%s seed %d vs seed %d: first differing byte %d", n, seed, seeds[0], i))
				}
			}
		}
		if first == nil {
			first = out
		}
	}
	return res, nil
}

func diff(a, b []byte) int {
	if bytes.Equal(a, b) {
		return -1
	}
	n := min(len(a), len(b))
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}
