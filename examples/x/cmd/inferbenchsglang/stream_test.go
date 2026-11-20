package main

import (
	"context"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

// event returns a stream line of a default (cumulative) SGLang event.
func event(at time.Duration, ids string, prompt, completion int, extra string) Line {
	return Line{At: at, Text: `data: {"text":null,"output_ids":[` + ids + `],"meta_info":{"prompt_tokens":` +
		strconv.Itoa(prompt) + `,"completion_tokens":` + strconv.Itoa(completion) + `,"cached_tokens":0,"finish_reason":null` + extra + "}}\n"}
}

var done = Line{At: 0, Text: "data: [DONE]\n"}

func msec(n int) time.Duration { return time.Duration(n) * time.Millisecond }

func TestParseStream(t *testing.T) {
	tests := []struct {
		name      string
		lines     []Line
		emissions []time.Duration
		tokens    []int
		chunks    int
		logprobs  []float64
		err       string
	}{
		{
			name:      "one token per event",
			lines:     []Line{event(msec(100), "7", 3, 1, ""), {At: msec(101), Text: "\n"}, event(msec(110), "7,8", 3, 2, ""), event(msec(120), "7,8,9", 3, 3, ""), done},
			emissions: []time.Duration{msec(100), msec(110), msec(120)},
			tokens:    []int{7, 8, 9},
			chunks:    3,
		},
		{
			name:      "two tokens in one event share its arrival",
			lines:     []Line{event(msec(100), "7", 3, 1, ""), event(msec(130), "7,8,9", 3, 3, ""), done},
			emissions: []time.Duration{msec(100), msec(130), msec(130)},
			tokens:    []int{7, 8, 9},
			chunks:    2,
		},
		{
			name:      "an event without new tokens times nothing",
			lines:     []Line{event(msec(90), "", 3, 0, ""), event(msec(100), "7", 3, 1, ""), event(msec(110), "7,8", 3, 2, ""), done},
			emissions: []time.Duration{msec(100), msec(110)},
			tokens:    []int{7, 8},
			chunks:    2,
		},
		{
			name: "logprobs",
			lines: []Line{event(msec(100), "7", 3, 1, `,"output_token_logprobs":[[-0.25,7,null]]`),
				event(msec(110), "7,8", 3, 2, `,"output_token_logprobs":[[-0.25,7,null],[-1.5,8,null]]`), done},
			emissions: []time.Duration{msec(100), msec(110)},
			tokens:    []int{7, 8},
			chunks:    2,
			logprobs:  []float64{-0.25, -1.5},
		},
		{
			name:  "logprobs for other tokens",
			lines: []Line{event(msec(100), "7", 3, 1, ""), event(msec(110), "7,8", 3, 2, `,"output_token_logprobs":[[-0.25,7,null],[-1.5,9,null]]`), done},
			err:   "logprobs are for other tokens",
		},
		{
			name:  "server count disagrees",
			lines: []Line{event(msec(100), "7", 3, 1, ""), event(msec(110), "7,8", 3, 3, ""), done},
			err:   "2 tokens streamed, server reports 3",
		},
		{
			name:  "output rewritten",
			lines: []Line{event(msec(100), "7", 3, 1, ""), event(msec(110), "6,8", 3, 2, ""), done},
			err:   "rewrites earlier output",
		},
		{
			name:  "no done",
			lines: []Line{event(msec(100), "7", 3, 1, ""), event(msec(110), "7,8", 3, 2, "")},
			err:   "no [DONE]",
		},
		{
			name:  "server error",
			lines: []Line{{Text: `data: {"error":{"message":"bad input","code":400}}` + "\n"}, done},
			err:   "server error: bad input",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			res, err := ParseStream(tt.lines)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("ParseStream error = %v, want %q", err, tt.err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(res.Run.Emissions, tt.emissions) || !slices.Equal(res.Run.Tokens, tt.tokens) || res.Chunks != tt.chunks {
				t.Errorf("got emissions %v tokens %v chunks %d, want %v %v %d", res.Run.Emissions, res.Run.Tokens, res.Chunks, tt.emissions, tt.tokens, tt.chunks)
			}
			if !slices.Equal(res.Logprobs, tt.logprobs) {
				t.Errorf("logprobs %v, want %v", res.Logprobs, tt.logprobs)
			}
			if res.PromptTokens != 3 {
				t.Errorf("prompt tokens %d, want 3", res.PromptTokens)
			}
		})
	}
}

func TestCheck(t *testing.T) {
	p := Prompt{InputIDs: []int{1, 2, 3}, MaxNewTokens: 3}
	ok := func() *Result {
		r := &Result{PromptTokens: 3}
		r.Run.Tokens = []int{7, 8, 9}
		r.Run.Emissions = []time.Duration{msec(100), msec(110), msec(120)}
		return r
	}
	tests := []struct {
		name string
		edit func(*Result)
		err  string
	}{
		{"complete", func(*Result) {}, ""},
		{"dropped token", func(r *Result) { r.Run.Tokens = r.Run.Tokens[:2]; r.Run.Emissions = r.Run.Emissions[:2] }, "2 tokens, want 3"},
		{"server saw another prompt", func(r *Result) { r.PromptTokens = 2 }, "server saw 2 prompt tokens, sent 3"},
		{"zero first emission", func(r *Result) { r.Run.Emissions[0] = 0 }, "first emission"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := ok()
			tt.edit(r)
			err := r.Check(p)
			if tt.err == "" && err != nil || tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)) {
				t.Errorf("Check = %v, want %q", err, tt.err)
			}
		})
	}
}

// TestGenerateTimesFromSend checks the start of the timing boundary: a
// server that holds its response headers (as a queued server does) must
// show up in TTFT.
func TestGenerateTimesFromSend(t *testing.T) {
	f := &fakeSGLang{headDelay: 80 * time.Millisecond, itl: time.Millisecond}
	srv := f.serve(t)
	c := &Client{URL: srv.URL}
	lines, err := c.Generate(context.Background(), Prompt{InputIDs: []int{1, 2}, MaxNewTokens: 4})
	if err != nil {
		t.Fatal(err)
	}
	res, err := ParseStream(lines)
	if err != nil {
		t.Fatal(err)
	}
	if res.Run.TTFT() < 80*time.Millisecond {
		t.Errorf("TTFT %v, want at least the 80ms the server held its headers", res.Run.TTFT())
	}
	if !slices.Equal(res.Run.Tokens, []int{1002, 1003, 1004, 1005}) || len(res.Logprobs) != 4 {
		t.Errorf("tokens %v logprobs %v", res.Run.Tokens, res.Logprobs)
	}
}
