package main

import (
	"context"
	"testing"
)

func TestCrossPlatformLlamaInfer(t *testing.T) {
	cfg := DefaultTinyLlamaConfig()
	if err := runPlatform(context.Background(), cfg); err != nil {
		t.Fatalf("runPlatform failed: %v", err)
	}
}
