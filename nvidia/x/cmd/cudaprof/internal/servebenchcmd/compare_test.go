package servebenchcmd

import "testing"

func TestOutputDivergence(t *testing.T) {
	// rec returns a one-point record with prompt set ps whose request i
	// has output hash hashes[i].
	rec := func(ps string, hashes ...string) *Record {
		pt := Point{PromptSet: ps}
		for i, h := range hashes {
			pt.Requests = append(pt.Requests, Request{Index: i, OutputSHA256: h})
		}
		return &Record{Points: []Point{pt}}
	}
	sides := func(names []string, recs ...*Record) *side { return &side{names: names, recs: recs} }
	tests := []struct {
		name string
		a, b *side
		want string
	}{
		{
			"match",
			sides([]string{"a"}, rec("p", "x", "y")),
			sides([]string{"b"}, rec("p", "x", "y")),
			"outputs: all 2 paired requests match",
		},
		{
			"one differs",
			sides([]string{"a"}, rec("p", "x", "y", "z")),
			sides([]string{"b"}, rec("p", "x", "Y", "z")),
			"outputs: 1 of 3 paired requests differ: a vs b requests 1",
		},
		{
			// Repeats pair by prompt set, not by position.
			"pooled",
			sides([]string{"a0", "a1"}, rec("p0", "x", "y"), rec("p1", "u", "v")),
			sides([]string{"b1", "b0"}, rec("p1", "u", "V"), rec("p0", "X", "y")),
			"outputs: 2 of 4 paired requests differ: a0 vs b0 requests 0; a1 vs b1 requests 1",
		},
		{
			"unhashed skipped",
			sides([]string{"a"}, rec("p", "x", "", "z")),
			sides([]string{"b"}, rec("p", "x", "y", "")),
			"outputs: all 1 paired requests match",
		},
		{
			"none hashed",
			sides([]string{"a"}, rec("p", "", "")),
			sides([]string{"b"}, rec("p", "x", "y")),
			"outputs: not compared: no request has output hashes on both sides",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := outputDivergence(tt.a, tt.b, 0); got != tt.want {
				t.Errorf("got  %q\nwant %q", got, tt.want)
			}
		})
	}
}
