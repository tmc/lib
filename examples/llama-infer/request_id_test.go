package main

import (
	"sync"
	"testing"
)

// TestNewRequestIDUnique checks that concurrent requests never share an
// ID.
func TestNewRequestIDUnique(t *testing.T) {
	const n = 8
	ids := make([][]string, n)
	var wg sync.WaitGroup
	for g := range n {
		wg.Go(func() {
			for range 1000 {
				ids[g] = append(ids[g], newRequestID("chatcmpl"))
			}
		})
	}
	wg.Wait()
	seen := make(map[string]bool)
	for _, l := range ids {
		for _, id := range l {
			if seen[id] {
				t.Fatalf("ID %s returned twice", id)
			}
			seen[id] = true
		}
	}
}
