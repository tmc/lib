package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"regexp"
	"testing"

	"github.com/tmc/lib/nvidia/x/spantrace"
)

// TestSpantrace summarizes a trace that spantrace wrote, with folding.
func TestSpantrace(t *testing.T) {
	var buf bytes.Buffer
	tr, err := spantrace.New(spantrace.Config{Writer: &buf, MaxChildren: 2})
	if err != nil {
		t.Fatal(err)
	}
	ctx, root := tr.Root(context.Background(), "load")
	for i := range 6 {
		_, s := spantrace.Region(ctx, "shard", "dtype", "bf16", "index", i)
		s.End()
	}
	root.End()
	if err := tr.Close(ctx); err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(t.TempDir(), "trace.json")
	if err := os.WriteFile(file, buf.Bytes(), 0o666); err != nil {
		t.Fatal(err)
	}
	var out, errOut bytes.Buffer
	if err := run([]string{file}, &out, &errOut); err != nil {
		t.Fatalf("run: %v\n%s", err, errOut.Bytes())
	}
	// Two shards exported and four folded: one row of six, and the
	// shared attributes come from the exported two.
	if !regexp.MustCompile(`(?m)^  shard +6 +[0-9.]+ +[0-9.]+ +[0-9.]+ +[0-9.]+ +0 +dtype=bf16$`).Match(out.Bytes()) {
		t.Fatalf("summary:\n%s", out.Bytes())
	}
}
