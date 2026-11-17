package otlp_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/otlp"
)

func Example_tracecheck() {
	trace := otlp.DeterministicTraceID("example")
	spans := []otlp.Span{
		{TraceID: trace, SpanID: otlp.DeterministicSpanID("0"), Name: "step 0", Start: 10, End: 20, Attrs: map[string]any{"span_kind": "step", "serve.decode_rows": 4}},
		{TraceID: trace, SpanID: otlp.DeterministicSpanID("1"), Name: "step 1", Start: 20, End: 20, Attrs: map[string]any{"span_kind": "step"}},
	}
	claims, err := otlp.ReadClaims(strings.NewReader(`[
		{"name": "decode steps", "kind": "step", "count": 2, "keys": ["serve.decode_rows"], "timed": true}
	]`))
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(otlp.Check(spans, claims))
	// Output:
	// claim "decode steps": serve.decode_rows missing on 1 of 2 spans
	// claim "decode steps": no timings on 1 of 2 spans
}
