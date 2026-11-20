package main

import (
	"context"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/llmbench"
)

func prompts(n, maxNew int) []Prompt {
	ps := make([]Prompt, n)
	for i := range ps {
		ids := make([]int, 3+i)
		for j := range ids {
			ids[j] = 128000 + i + j
		}
		ps[i] = Prompt{InputIDs: ids, MaxNewTokens: maxNew}
	}
	return ps
}

func TestRunPoint(t *testing.T) {
	tests := []struct {
		name     string
		conc     int
		measured int
		perChunk int
		eff      int
	}{
		{"c=1", 1, 3, 1, 1},
		{"c=4", 4, 8, 1, 4},
		{"c above n", 8, 3, 1, 3},
		{"multi-token events", 2, 4, 3, 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// The barrier makes the effective concurrency exact; with
			// a warmup it would gate the warmup instead, so there is none.
			f := &fakeSGLang{perChunk: tt.perChunk, barrier: tt.eff}
			srv := f.serve(t)
			c := &Client{URL: srv.URL, TopLogprobs: 2}
			wp := WorkloadPoint{Concurrency: tt.conc, Measured: prompts(tt.measured, 5)}
			p, info, err := c.RunPoint(context.Background(), wp)
			if err != nil {
				t.Fatal(err)
			}
			if p.Effective != tt.eff || info.Effective != tt.eff || int(f.peak.Load()) > tt.conc {
				t.Errorf("effective concurrency %d/%d (server peak %d), want %d", p.Effective, info.Effective, f.peak.Load(), tt.eff)
			}
			if len(p.Requests) != tt.measured || len(info.Requests) != tt.measured {
				t.Fatalf("%d requests, %d infos, want %d", len(p.Requests), len(info.Requests), tt.measured)
			}
			if info.PromptSetSHA256 != p.PromptSet() {
				t.Errorf("prompt set %s, want %s", info.PromptSetSHA256, p.PromptSet())
			}
			for i, r := range p.Requests {
				want := wp.Measured[i]
				if r.PromptSHA256 != llmbench.HashPrompt(want.InputIDs) || !slices.Equal(r.InputIDs, want.InputIDs) {
					t.Errorf("request %d: prompt %s, want prompt %d", i, r.PromptSHA256[:8], i)
				}
				if len(r.Tokens) != 5 || r.Tokens[0] != 1000+len(want.InputIDs) || len(r.Logprobs) != 5 || len(info.Requests[i].TopLogprobs) != 5 {
					t.Errorf("request %d: tokens %v, %d logprobs, %d top", i, r.Tokens, len(r.Logprobs), len(info.Requests[i].TopLogprobs))
				}
				if wantChunks := (5 + tt.perChunk - 1) / tt.perChunk; info.Requests[i].Chunks != wantChunks {
					t.Errorf("request %d: %d chunks, want %d", i, info.Requests[i].Chunks, wantChunks)
				}
			}
			s := info.Summary
			if s.TTFTP50 <= 0 || s.TPOTP50 <= 0 || s.TTFTP99 < s.TTFTP50 || s.TPOTP99 < s.TPOTP50 || s.OutputTokPerS <= 0 {
				t.Errorf("summary %+v", s)
			}
		})
	}
}

func TestRunPointFails(t *testing.T) {
	tests := []struct {
		name string
		fake *fakeSGLang
		err  string
	}{
		{"server stops early", &fakeSGLang{short: 1}, "4 tokens, want 5"},
		{"server drops the first prompt token", &fakeSGLang{trimPrompt: 1}, "prompt tokens, sent"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := tt.fake.serve(t)
			c := &Client{URL: srv.URL, TopLogprobs: -1}
			wp := WorkloadPoint{Concurrency: 2, Measured: prompts(3, 5)}
			if _, _, err := c.RunPoint(context.Background(), wp); err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Errorf("RunPoint = %v, want %q", err, tt.err)
			}
		})
	}
	srv := (&fakeSGLang{}).serve(t)
	c := &Client{URL: srv.URL + "/missing"}
	if _, _, err := c.RunPoint(context.Background(), WorkloadPoint{Concurrency: 1, Measured: prompts(1, 4)}); err == nil {
		t.Error("RunPoint against a failing server = nil error")
	}
}

func TestPercentile(t *testing.T) {
	xs := []time.Duration{msec(4), msec(1), msec(3), msec(2)}
	tests := []struct {
		q    float64
		want float64
	}{{0, 1}, {50, 2.5}, {100, 4}, {99, 3.97}}
	for _, tt := range tests {
		if got := percentile(xs, tt.q); got < tt.want-1e-9 || got > tt.want+1e-9 {
			t.Errorf("percentile(%v) = %v, want %v", tt.q, got, tt.want)
		}
	}
}
