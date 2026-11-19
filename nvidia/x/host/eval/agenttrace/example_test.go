package agenttrace_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/eval/agenttrace"
)

func ExampleNewBlocks() {
	spec := &agenttrace.BlockSpec{Size: 4, Seed: 12345, Pool: []int{100, 101, 102, 103, 104, 105, 106, 107}}
	b, err := agenttrace.NewBlocks(spec, 0, nil)
	if err != nil {
		panic(err)
	}
	ids, err := b.Tokens([]agenttrace.Run{{First: 0, Count: 2}}, -1)
	if err != nil {
		panic(err)
	}
	again, _ := b.Tokens([]agenttrace.Run{{First: 1, Count: 1}}, -1)
	fmt.Println(len(ids), fmt.Sprint(ids[4:]) == fmt.Sprint(again))
	// Output: 8 true
}

func ExampleCeiling() {
	// One agent whose second prompt extends the first by two blocks.
	const trace = `{"schema_version": 2, "trace_id": "t", "events": [
		{"type": "generate", "max_tokens": 4, "recorded_prompt_block_runs": [[0, 4]], "recorded_output_block_runs": [[100, 1]], "source_t_s": 0, "source_api_time_s": 1},
		{"type": "wait", "seconds": 5, "actor": "tool"},
		{"type": "generate", "max_tokens": 4, "recorded_prompt_block_runs": [[0, 6]], "recorded_output_block_runs": [[101, 1]], "source_t_s": 6, "source_api_time_s": 1}],
		"metadata": {"block_tokens": {"block_size": 16, "seed": 1, "pool": [7, 8, 9]}}}`
	tasks, err := agenttrace.ReadAll(strings.NewReader(strings.ReplaceAll(trace, "\n", " ")))
	if err != nil {
		panic(err)
	}
	rep, err := agenttrace.Ceiling(tasks, 16, agenttrace.BlockPrompter(0, nil))
	if err != nil {
		panic(err)
	}
	fmt.Printf("%d of %d prompt tokens: h* = %.2f\n", rep.Total.Cached, rep.Total.Prompt, rep.Total.Rate())
	fmt.Printf("lost reuse at h = 0.2: %.2f\n", agenttrace.LostReuse(0.2, rep.Total.Rate()))
	// Output:
	// 64 of 160 prompt tokens: h* = 0.40
	// lost reuse at h = 0.2: 0.50
}

func ExampleGenerate() {
	var b strings.Builder
	if err := agenttrace.Generate(&b, agenttrace.SynthConfig{Shape: agenttrace.Dynamic, Tasks: 2, Seed: 1}); err != nil {
		panic(err)
	}
	tasks, err := agenttrace.ReadAll(strings.NewReader(b.String()))
	if err != nil {
		panic(err)
	}
	for _, t := range tasks {
		fmt.Println(t.ID, len(t.Agents), "agents,", len(t.Deps), "edges")
	}
	// Output:
	// dynamic-0000 3 agents, 4 edges
	// dynamic-0001 3 agents, 4 edges
}

func ExampleDefaultLongSession() {
	c := agenttrace.DefaultLongSession()
	c.MedianTokens = 4096
	var b strings.Builder
	cfg := agenttrace.SynthConfig{Shape: agenttrace.LongSession, Tasks: 32, Seed: 1, LongSession: &c}
	if err := agenttrace.Generate(&b, cfg); err != nil {
		panic(err)
	}
	tasks, err := agenttrace.ReadAll(strings.NewReader(b.String()))
	if err != nil {
		panic(err)
	}
	pool := make([]int, 1000)
	for i := range pool {
		pool[i] = i
	}
	rep, err := agenttrace.Ceiling(tasks, 16, agenttrace.BlockPrompter(0, pool))
	if err != nil {
		panic(err)
	}
	fmt.Printf("%d requests, h* = %.2f\n", rep.Total.Requests, rep.Total.Rate())
	// Output:
	// 1272 requests, h* = 0.96
}
