package agenttrace

import (
	"encoding/json"
	"path/filepath"
	"reflect"
	"testing"
)

// TestScoreDirMatchesScorePy scores the runs in testdata/score, synthetic
// lifecycle logs written by a script outside this repository, and compares
// each result with what the reference score.py printed for the same run
// (want.json), value for value.
func TestScoreDirMatchesScorePy(t *testing.T) {
	dirs, err := filepath.Glob("testdata/score/*")
	if err != nil {
		t.Fatal(err)
	}
	if len(dirs) < 10 {
		t.Fatalf("found %d score cases, want at least 10", len(dirs))
	}
	for _, dir := range dirs {
		t.Run(filepath.Base(dir), func(t *testing.T) {
			var args struct {
				SkipS   float64 `json:"skip_s"`
				WindowS float64 `json:"window_s"`
			}
			readJSON(t, filepath.Join(dir, "args.json"), &args)
			var want map[string]any
			readJSON(t, filepath.Join(dir, "want.json"), &want)
			s, err := ScoreDir(dir, args.SkipS, args.WindowS)
			if err != nil {
				t.Fatal(err)
			}
			b, err := json.Marshal(s)
			if err != nil {
				t.Fatal(err)
			}
			var got map[string]any
			if err := json.Unmarshal(b, &got); err != nil {
				t.Fatal(err)
			}
			for k := range want {
				if !reflect.DeepEqual(got[k], want[k]) {
					t.Errorf("%s = %v, score.py says %v", k, got[k], want[k])
				}
			}
			for k := range got {
				if _, ok := want[k]; !ok {
					t.Errorf("extra field %s = %v", k, got[k])
				}
			}
		})
	}
}

func TestScoreUnreportedCache(t *testing.T) {
	logs := [][]LifecycleEvent{{
		{TsNs: 0, Event: "TASK_START", Request: &LifecycleID{"t"}},
		{TsNs: 2e9, Event: "CLIENT_ADMIT", Request: &LifecycleID{"a"}, Attrs: json.RawMessage(`{"warmup":false}`)},
		{TsNs: 3e9, Event: "CLIENT_COMPLETE", Request: &LifecycleID{"a"}, Attrs: json.RawMessage(`{"prompt_tokens":10,"cached_prompt_tokens":null,"completion_tokens":1}`)},
	}}
	s, err := ScoreLogs(logs, 1, 10)
	if err != nil {
		t.Fatal(err)
	}
	if s.CachedUnreported != 1 || s.CacheHit != nil || s.NewPromptTokS != nil {
		t.Errorf("unreported cache: got CachedUnreported=%d CacheHit=%v NewPromptTokS=%v, want 1, nil, nil", s.CachedUnreported, s.CacheHit, s.NewPromptTokS)
	}
	if s.CompletedModelRequests != 1 {
		t.Errorf("CompletedModelRequests = %d, want 1", s.CompletedModelRequests)
	}
}
