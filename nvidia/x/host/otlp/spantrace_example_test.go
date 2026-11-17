package otlp_test

import (
	"bytes"
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/otlp"
	spantrace "github.com/tmc/lib/nvidia/x/host/otlp"
)

// A loader traces each shard. Past two shards, the rest are folded
// into one span.
func Example() {
	var buf bytes.Buffer
	t, err := spantrace.New(spantrace.Config{Service: "loader", Writer: &buf, MaxChildren: 2})
	if err != nil {
		fmt.Println(err)
		return
	}
	ctx, root := t.Root(context.Background(), "load", "shards", 5)
	for i := range 5 {
		_, s := spantrace.Region(ctx, "shard", "index", i)
		s.End()
	}
	root.End()
	if err := t.Close(ctx); err != nil {
		fmt.Println(err)
		return
	}

	spans, err := otlp.ReadTraces(&buf)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(len(spans), "spans, check:", otlp.CheckTraces(spans))
	for _, s := range otlp.Find(spans, "shard") {
		if n, ok := s.Attrs[spantrace.FoldedCountKey]; ok {
			fmt.Println("folded", n)
		} else {
			fmt.Println("shard", s.Attrs["index"])
		}
	}
	// Output:
	// 4 spans, check: <nil>
	// shard 0
	// shard 1
	// folded 3
}
