package regime_test

import (
	"fmt"
	"time"

	"github.com/tmc/lib/examples/internal/regime"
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
