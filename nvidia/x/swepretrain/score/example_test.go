// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

package score_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/swepretrain/score"
)

func ExampleAssistantSpans() {
	text := "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nhi<|eot_id|>" +
		"<|start_header_id|>assistant<|end_header_id|>\n<think>plan</think>\n" +
		"<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"cmd\": \"ls\"}}\n</tool_call><|eot_id|>"
	asst := score.AssistantSpans(text)
	tcs := score.ToolCallSpans(text, asst)
	args := score.ToolArgsSpans(text, tcs)
	fmt.Println(len(asst), len(tcs), score.SpanBytes(text, args))
	// Output:
	// 1 1 13
}

func ExamplePlan() {
	windows := score.Plan(10, 6, 0, false, 1)
	for _, w := range windows {
		fmt.Printf("[%d:%d] score_from=%d\n", w.Lo, w.Hi, w.ScoreFrom)
	}
	// Output:
	// [0:6] score_from=0
	// [3:9] score_from=6
	// [6:10] score_from=9
}
