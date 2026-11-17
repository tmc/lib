package servebenchcmd

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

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

// TestOutputDivergenceEmptyVisible measures one request against a server
// that shows text and against one that shows none (outcome
// empty_visible_output): compare must flag the pair, not skip it.
func TestOutputDivergenceEmptyVisible(t *testing.T) {
	serve := func(events ...string) Request {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			for _, e := range events {
				fmt.Fprintf(w, "data: %s\n\n", e)
			}
			fmt.Fprint(w, "data: [DONE]\n\n")
		}))
		defer srv.Close()
		var r Request
		do(context.Background(), srv.Client(), srv.URL, []byte(`{}`), &r)
		if r.Error != "" {
			t.Fatal(r.Error)
		}
		return r
	}
	usage := `{"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2}}`
	text := serve(`{"choices":[{"text":" a"}]}`, `{"choices":[{"text":" b"}]}`, usage)
	empty := serve(`{"choices":[{"text":"","finish_reason":"length"}]}`, usage)
	if empty.Outcome != outcomeEmptyVisible {
		t.Fatalf("outcome %q, want %q", empty.Outcome, outcomeEmptyVisible)
	}
	rec := func(q Request) *Record {
		return &Record{Points: []Point{{PromptSet: "p", Requests: []Request{q}}}}
	}
	tests := []struct {
		name string
		a, b Request
		want string
	}{
		{"text vs empty", text, empty, "outputs: 1 of 1 paired requests differ: a vs b requests 0"},
		{"empty vs empty", empty, empty, "outputs: all 1 paired requests match"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a := &side{names: []string{"a"}, recs: []*Record{rec(tt.a)}}
			b := &side{names: []string{"b"}, recs: []*Record{rec(tt.b)}}
			if got := outputDivergence(a, b, 0); got != tt.want {
				t.Errorf("got  %q\nwant %q", got, tt.want)
			}
		})
	}
}
