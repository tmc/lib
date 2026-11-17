package timing_test

import (
	"fmt"
	"log"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

func Example_loadprofile() {
	const steps = `{"step_id":1,"wall_start_unix_ns":2000000,"wall_end_unix_ns":3000000,"prompt_rows":8,"prompt_parts":[{"req_id":"r1","prompt_len":8,"first_chunk":true,"queued_wait_us":500}],"emitted_tokens":[{"req_id":"r1"}]}
{"step_id":2,"wall_start_unix_ns":3000000,"wall_end_unix_ns":4000000,"decode_rows":1,"decode_req_ids":["r1"],"emitted_tokens":[{"req_id":"r1"}]}
{"step_id":3,"wall_start_unix_ns":4000000,"wall_end_unix_ns":5000000}
`
	p, err := timing.Read(strings.NewReader(steps))
	if err != nil {
		log.Fatal(err)
	}
	for _, q := range p.Requests {
		fmt.Printf("%s: arrived %dus, %d prompt, %d output, complete %v\n", q.ID, q.Arrival.UnixMicro(), q.PromptTokens, q.OutputTokens, q.Complete)
	}
	for _, s := range p.Shapes {
		fmt.Printf("%d decode + %d prompt rows: %d steps\n", s.DecodeRows, s.PromptRows, s.Steps)
	}
	for _, o := range p.Owed {
		fmt.Println("owed:", o.Input)
	}
	// Output:
	// r1: arrived 1500us, 8 prompt, 2 output, complete true
	// 0 decode + 0 prompt rows: 1 steps
	// 0 decode + 8 prompt rows: 1 steps
	// 1 decode + 0 prompt rows: 1 steps
	// owed: prefix_hit_rate
	// owed: contention
	// owed: run_identity
}
