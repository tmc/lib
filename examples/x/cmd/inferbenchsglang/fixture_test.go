package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// A fixture is /generate streams recorded from a real SGLang server, with
// the values the parser must find, computed when the streams were
// recorded by a separate implementation.
type fixture struct {
	Source   string `json:"source"`
	Requests []struct {
		InputIDs         []int  `json:"input_ids"`
		MaxNewTokens     int    `json:"max_new_tokens"`
		WantTokens       []int  `json:"want_tokens"`
		WantTTFT         int64  `json:"want_ttft_ns"`
		WantTPOT         int64  `json:"want_tpot_ns"`
		WantPromptTokens int    `json:"want_prompt_tokens"`
		Lines            []Line `json:"lines"`
	} `json:"requests"`
}

func TestRecordedStreams(t *testing.T) {
	tests := []struct {
		file     string
		requests int
		top      int // top logprobs per position, 0 for none
	}{
		{"sglang-0.5.18-c1-top5.json", 1, 5},
		{"sglang-0.5.18-c4-logprob.json", 4, 0},
	}
	for _, tt := range tests {
		t.Run(tt.file, func(t *testing.T) {
			b, err := os.ReadFile(filepath.Join("testdata", tt.file))
			if err != nil {
				t.Fatal(err)
			}
			var fx fixture
			if err := json.Unmarshal(b, &fx); err != nil {
				t.Fatal(err)
			}
			if len(fx.Requests) != tt.requests {
				t.Fatalf("%d requests, want %d", len(fx.Requests), tt.requests)
			}
			for i, r := range fx.Requests {
				res, err := ParseStream(r.Lines)
				if err != nil {
					t.Fatalf("request %d: %v", i, err)
				}
				if err := res.Check(Prompt{InputIDs: r.InputIDs, MaxNewTokens: r.MaxNewTokens}); err != nil {
					t.Errorf("request %d: %v", i, err)
				}
				if !slices.Equal(res.Run.Tokens, r.WantTokens) || res.PromptTokens != r.WantPromptTokens {
					t.Errorf("request %d: tokens %v prompt %d, want %v %d", i, res.Run.Tokens, res.PromptTokens, r.WantTokens, r.WantPromptTokens)
				}
				if res.Run.TTFT() != time.Duration(r.WantTTFT) || res.Run.TPOT() != time.Duration(r.WantTPOT) {
					t.Errorf("request %d: ttft %v tpot %v, want %v %v", i, res.Run.TTFT(), res.Run.TPOT(), time.Duration(r.WantTTFT), time.Duration(r.WantTPOT))
				}
				if len(res.Logprobs) != len(r.WantTokens) || slices.ContainsFunc(res.Logprobs, func(x float64) bool { return x > 0 }) {
					t.Errorf("request %d: logprobs %v", i, res.Logprobs)
				}
				// Greedy decoding takes a most likely token, which may tie
				// with others, so compare the leading logprob, not its ID.
				for j, top := range res.TopLogprobs {
					if len(top) != tt.top || top[0].Logprob != res.Logprobs[j] {
						t.Errorf("request %d position %d: top %v, want %d led by the greedy token's logprob %v", i, j, top, tt.top, res.Logprobs[j])
						break
					}
				}
				if tt.top > 0 && len(res.TopLogprobs) != len(r.WantTokens) {
					t.Errorf("request %d: top logprobs at %d positions", i, len(res.TopLogprobs))
				}
			}
		})
	}
}
