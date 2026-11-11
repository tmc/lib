package regime_test

import (
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/tmc/lib/examples/internal/regime"
	"github.com/tmc/lib/nvidia/x/loadprofile"
)

func Example() {
	cls, err := regime.NewClassifier([]regime.Regime{
		{Name: "chat", PromptTokens: regime.Range{Min: 0, Max: 512}},
		{Name: "long_prompt", PromptTokens: regime.Range{Min: 512, Max: 8192}},
	})
	if err != nil {
		panic(err)
	}
	ctl, err := regime.NewController(cls, "chat", 30*time.Second)
	if err != nil {
		panic(err)
	}
	start := time.Date(2026, 11, 9, 0, 0, 0, 0, time.UTC)
	for s := range 60 {
		f := regime.Features{PromptTokens: 4000}
		if ev := ctl.Observe(start.Add(time.Duration(s)*time.Second), f); ev.Action != regime.None {
			fmt.Printf("%v %s to %s after %v\n", ev.Action, ev.From, ev.To, ev.At.Sub(start))
		}
	}
	// Output:
	// switch chat to long_prompt after 30s
}

func ExampleFromProfile() {
	const steps = `{"step_id":1,"wall_start_unix_ns":0,"wall_end_unix_ns":500000000,"prompt_parts":[{"req_id":"a","prompt_len":300,"first_chunk":true,"queued_wait_us":0},{"req_id":"b","prompt_len":200,"first_chunk":true,"queued_wait_us":0}],"emitted_tokens":[{"req_id":"a"},{"req_id":"b"}]}
{"step_id":2,"wall_start_unix_ns":500000000,"wall_end_unix_ns":1000000000,"decode_rows":1,"decode_req_ids":["a"],"emitted_tokens":[{"req_id":"a"}]}
{"step_id":3,"wall_start_unix_ns":1000000000,"wall_end_unix_ns":1000000001}
`
	p, err := loadprofile.Read(strings.NewReader(steps))
	if err != nil {
		panic(err)
	}
	if _, err := regime.FromProfile("chat", p, time.Second); errors.Is(err, regime.ErrOwed) {
		fmt.Println("owed:", err)
	}
	p.Identify(loadprofile.Run{Commit: "abc", Model: "m", Device: "d"})
	c, err := regime.FromProfile("chat", p, time.Second)
	if err != nil {
		panic(err)
	}
	fmt.Printf("%s: rate <= %g/s, prompt %v, output %v\n", c.Name, c.ArrivalRate.Max, c.PromptTokens, c.OutputTokens)
	// Output:
	// owed: calibrate chat: run_identity: the step log does not record the commit, model or device; take them from the run's own record: regime: threshold owed: no recorded load
	// chat: rate <= 2/s, prompt {200 300}, output {1 2}
}
