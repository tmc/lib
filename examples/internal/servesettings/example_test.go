package servesettings

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"time"
)

func ExampleManager_Apply() {
	m, _ := New(Options{Transition: ImmediateTransition})
	r := m.Apply(context.Background(), Update{Layer: "admin", Version: "coalesce-v1", Values: map[string]any{"serve.burst_coalesce_ms": 2}})
	fmt.Println(r.ACK, r.Generation)
	// Output: true 2
}

func ExampleManager_ServeHTTP() {
	m, _ := New(Options{AdminToken: "local-secret", Transition: ImmediateTransition})
	r := httptest.NewRequest(http.MethodPatch, "/debug/settings", strings.NewReader(`{"serve.burst_coalesce_ms":2}`))
	r.Header.Set("X-Llama-Admin-Token", "local-secret")
	w := httptest.NewRecorder()
	m.ServeHTTP(w, r)
	fmt.Println(w.Code, m.Snapshot().Scheduler.BurstCoalesceMS)
	// Output: 200 2
}

func ExampleInProcessSource() {
	m, _ := New(Options{Transition: ImmediateTransition})
	updates := make(chan Update, 1)
	updates <- Update{Layer: "admin", Version: "bench-v1", Values: map[string]any{"serve.burst_coalesce_ms": 2}}
	close(updates)
	m.Run(context.Background(), InProcessSource{Updates: updates})
	fmt.Println(m.Snapshot().Scheduler.Version)
	// Output: bench-v1
}

func ExampleFileSource() {
	m, _ := New(Options{Transition: ImmediateTransition})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	source := FileSource{Path: "settings.json", Interval: time.Second}
	// Run blocks until the context is canceled. Invalid files are NACKed.
	go m.Run(ctx, source)
	fmt.Println(source.Interval)
	// Output: 1s
}

func ExampleSpecs() {
	for _, spec := range Specs() {
		if spec.Key == "serve.burst_prefill_tokens" {
			fmt.Println(spec.Flag, spec.Mutability, spec.GraphImpact)
		}
	}
	// Output: serve-burst-prefill-tokens live_next_step warm_before_activation
}

func ExampleSnapshot_Versions() {
	m, _ := New(Options{})
	fmt.Println(m.Snapshot().Versions()["scheduler"])
	// Output: bootstrap
}

func ExampleManager_ConfigDump() {
	m, _ := New(Options{Transition: ImmediateTransition})
	m.Apply(context.Background(), Update{Layer: "admin", Version: "budget-v1", Values: map[string]any{"serve.burst_coalesce_ms": 2}})
	d := m.ConfigDump()
	fmt.Println(d.Generation, d.Resources["scheduler"].Version)
	// Output: 2 budget-v1
}

func ExampleResourceForKey() {
	fmt.Println(ResourceForKey("serve.burst_prefill_tokens"))
	// Output: prefill
}
