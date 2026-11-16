package agenttrace

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const spec4 = `{"block_size": 4, "seed": 12345, "pool": [100, 101, 102, 103]}`

func row2(events, meta string) string {
	return `{"schema_version": 2, "trace_id": "blocks-1", "start_offset_s": 0, "initial_messages": [], "tools": null, "events": [` + events + `], "metadata": {` + meta + `}}`
}

func gen(prompt, output string, maxTokens int) string {
	b, _ := json.Marshal(maxTokens)
	return `{"type": "generate", "max_tokens": ` + string(b) + `, "recorded_prompt_block_runs": ` + prompt + `, "recorded_output_block_runs": ` + output + `}`
}

func TestParseTaskErrors(t *testing.T) {
	bt := `"block_tokens": ` + spec4
	for _, tt := range []struct {
		name, line, want string
	}{
		{"zero count", row2(gen("[[0, 0]]", "[[3, 1]]", 3), bt), "block_runs"},
		{"negative id", row2(gen("[[-1, 2]]", "[[3, 1]]", 3), bt), "cannot unmarshal"},
		{"triple", row2(gen("[[0, 2, 1]]", "[[3, 1]]", 3), bt), "block_runs"},
		{"empty runs", row2(gen("[]", "[[3, 1]]", 3), bt), "block_runs"},
		{"short output", row2(gen("[[0, 2]]", "[[3, 1]]", 5), bt), "fewer tokens than max_tokens"},
		{"one-id pool", row2(gen("[[0, 2]]", "[[3, 1]]", 3), `"block_tokens": {"block_size": 4, "seed": 1, "pool": [1]}`), "pool"},
		{"no spec", row2(gen("[[0, 2]]", "[[3, 1]]", 3), `"block_tokens": null`), "block_tokens"},
		{"both prompts", row2(`{"type": "generate", "max_tokens": 3, "recorded_prompt_block_runs": [[0, 1]], "recorded_prompt_token_ids": [1]}`, bt), "mutually exclusive"},
		{"zero max_tokens", row2(gen("[[0, 2]]", "[[3, 1]]", 0), bt), "max_tokens"},
		{"no generate", row2(`{"type": "wait", "seconds": 1}`, bt), "at least one generate"},
		{"bad actor", row2(`{"type": "wait", "seconds": 1, "actor": "robot"}, `+gen("[[0, 1]]", "[[3, 1]]", 1), bt), "actor"},
		{"negative wait", row2(`{"type": "wait", "seconds": -1}, `+gen("[[0, 1]]", "[[3, 1]]", 1), bt), "non-negative"},
		{"unknown event", row2(`{"type": "think"}`, bt), "unknown replay event"},
		{"bad schema", `{"schema_version": 4}`, "schema_version"},
		{"bad sha", row2(`{"type": "generate", "max_tokens": 1, "recorded_prompt_token_ids": [1, 2], "recorded_prompt_token_count": 2, "recorded_prompt_token_ids_sha256": "`+strings.Repeat("0", 64)+`"}`, ""), "contract"},
		{"bad count", row2(`{"type": "generate", "max_tokens": 1, "recorded_prompt_token_ids": [1, 2], "recorded_prompt_token_count": 3, "recorded_prompt_token_ids_sha256": "`+TokenIDsSHA256([]int{1, 2})+`"}`, ""), "contract"},
		{"output length", row2(`{"type": "generate", "max_tokens": 2, "recorded_prompt_token_ids": [1], "recorded_output_token_ids": [1]}`, ""), "length must equal"},
		{"cycle", task3(`[{"before": {"trace_id": "a", "event_index": 0}, "after": {"trace_id": "b", "event_index": 0}}, {"before": {"trace_id": "b", "event_index": 0}, "after": {"trace_id": "a", "event_index": 0}}]`), "cycle"},
		{"self cycle", task3(`[{"before": {"trace_id": "a", "event_index": 1}, "after": {"trace_id": "a", "event_index": 0}}]`), "cycle"},
		{"unknown ref", task3(`[{"before": {"trace_id": "a", "event_index": 9}, "after": {"trace_id": "b", "event_index": 0}}]`), "unknown dependency"},
		{"duplicate edge", task3(`[{"before": {"trace_id": "a", "event_index": 0}, "after": {"trace_id": "b", "event_index": 0}}, {"before": {"trace_id": "a", "event_index": 0}, "after": {"trace_id": "b", "event_index": 0}}]`), "duplicate"},
		{"bad when", task3(`[{"before": {"trace_id": "a", "event_index": 0}, "after": {"trace_id": "b", "event_index": 0}, "when": "later"}]`), "complete or start"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ParseTask([]byte(tt.line))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("err = %v, want one containing %q", err, tt.want)
			}
		})
	}
}

// task3 is a task of agents a (two generates) and b (one) with deps.
func task3(deps string) string {
	a := row2(gen("[[0, 1]]", "[[9, 1]]", 1)+", "+gen("[[0, 2]]", "[[10, 1]]", 1), "")
	b := row2(gen("[[0, 1]]", "[[11, 1]]", 1), "")
	a = strings.Replace(a, `"blocks-1"`, `"a"`, 1)
	b = strings.Replace(b, `"blocks-1"`, `"b"`, 1)
	return `{"schema_version": 3, "trace_id": "t", "traces": [` + a + `, ` + b + `], "dependencies": ` + deps + `, "metadata": {"block_tokens": ` + spec4 + `}}`
}

func TestParseTask(t *testing.T) {
	task, err := ParseTask([]byte(task3(`[{"before": {"trace_id": "a", "event_index": 0}, "after": {"trace_id": "b", "event_index": 0}, "when": "start"}]`)))
	if err != nil {
		t.Fatal(err)
	}
	if task.Single || len(task.Agents) != 2 || task.CacheSaltScope != "agent" {
		t.Fatalf("task = %+v", task)
	}
	a := task.Agent("a")
	if a.Block == nil || a.Block.Size != 4 || a.Block.Seed != 12345 || len(a.Block.Pool) != 4 {
		t.Errorf("agent a does not take the task's block spec: %+v", a.Block)
	}
	if got := a.Events[1].PromptRuns; len(got) != 1 || got[0] != (Run{0, 2}) {
		t.Errorf("runs = %v", got)
	}
	if d := task.Deps[0]; d.When != "start" || d.Before != (EventRef{"a", 0}) || d.After != (EventRef{"b", 0}) {
		t.Errorf("dep = %+v", d)
	}
	single, err := ParseTask([]byte(row2(`{"type": "generate", "max_tokens": 1, "recorded_prompt_token_ids": [1, 2], "recorded_prompt_token_count": 2, "recorded_prompt_token_ids_sha256": "`+TokenIDsSHA256([]int{1, 2})+`"}`, "")))
	if err != nil {
		t.Fatal(err)
	}
	if !single.Single || single.Agents[0].Events[0].PromptTokens[1] != 2 {
		t.Errorf("schema-v2 row = %+v", single)
	}
}

func TestTokenIDsSHA256(t *testing.T) {
	// The digest is of the bytes json.dumps(ids, separators=(",", ":")) writes.
	if got, want := TokenIDsSHA256([]int{1, 22, 333}), hexSHA256("[1,22,333]"); got != want {
		t.Errorf("TokenIDsSHA256 = %s, want %s", got, want)
	}
	if got, want := TokenIDsSHA256(nil), hexSHA256("[]"); got != want {
		t.Errorf("TokenIDsSHA256(nil) = %s, want %s", got, want)
	}
}

// TestPublishedTraceCounts reads every published trace and checks its
// totals against the totals the dataset's validation report records.
// The traces are not in this repository: set AGENTTRACE_TRACES.
func TestPublishedTraceCounts(t *testing.T) {
	dir := os.Getenv("AGENTTRACE_TRACES")
	if dir == "" {
		t.Skip("AGENTTRACE_TRACES is not set")
	}
	var v struct {
		Generates    int64 `json:"generates"`
		OutputTokens int64 `json:"output_tokens"`
		PromptTokens int64 `json:"prompt_tokens"`
		Traces       int   `json:"traces"`
	}
	readJSON(t, filepath.Join(dir, "claude-code/cc062126-dsv4-flash.jsonl.validation.json"), &v)
	for _, name := range []string{"cc062126-dsv4-flash.jsonl", "cc062126-stationary-full-v1.jsonl", "cc062126.portable.jsonl"} {
		t.Run(name, func(t *testing.T) {
			f, err := os.Open(filepath.Join(dir, "claude-code", name))
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			tasks, err := ReadAll(f)
			if err != nil {
				t.Fatal(err)
			}
			var gens, out, prompt int64
			for _, task := range tasks {
				for _, a := range task.Agents {
					for _, e := range a.Events {
						if e.Kind == KindGenerate {
							gens++
							out += int64(e.MaxTokens)
							prompt += int64(RunBlocks(e.PromptRuns)) * int64(a.Block.Size)
						}
					}
				}
			}
			if len(tasks) != v.Traces || gens != v.Generates || out != v.OutputTokens || prompt != v.PromptTokens {
				t.Errorf("tasks %d generates %d output %d prompt %d; validation report says %d %d %d %d",
					len(tasks), gens, out, prompt, v.Traces, v.Generates, v.OutputTokens, v.PromptTokens)
			}
		})
	}
	for _, name := range []string{"putnam/decode-heavy-100.stationary.jsonl", "osworld/osworld2-kimi-formal.jsonl"} {
		t.Run(filepath.Base(name), func(t *testing.T) {
			f, err := os.Open(filepath.Join(dir, name))
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			// For OSWorld every generate's prompt ids are checked against
			// their recorded count and SHA-256 as they are parsed.
			tasks, err := ReadAll(f)
			if err != nil {
				t.Fatal(err)
			}
			if len(tasks) == 0 {
				t.Fatal("no tasks")
			}
			t.Logf("%d tasks", len(tasks))
		})
	}
}

func hexSHA256(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}
