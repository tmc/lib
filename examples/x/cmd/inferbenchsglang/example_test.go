package main

import (
	"fmt"
	"time"
)

// ExampleParseStream times an SGLang /generate stream at the llmbench
// boundary: the second event carries two tokens, which share its arrival.
func ExampleParseStream() {
	ev := func(ms int, ids string, n int) Line {
		return Line{At: time.Duration(ms) * time.Millisecond, Text: fmt.Sprintf(
			`data: {"output_ids":[%s],"meta_info":{"prompt_tokens":2,"completion_tokens":%d}}`+"\n", ids, n)}
	}
	res, err := ParseStream([]Line{ev(120, "791", 1), ev(200, "791,4062,374", 3), {Text: "data: [DONE]\n"}})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(res.Run.Tokens, res.Chunks)
	fmt.Println("ttft", res.Run.TTFT(), "tpot", res.Run.TPOT())
	// Output:
	// [791 4062 374] 2
	// ttft 120ms tpot 40ms
}
