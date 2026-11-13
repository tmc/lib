package main

import (
	"sort"
	"testing"
)

func TestGeneratedBindingCoverage(t *testing.T) {
	root := "../../.."
	maps, e := frozen(root)
	if e != nil {
		t.Fatal(e)
	}
	bindings, e := symbols(root)
	if e != nil {
		t.Fatal(e)
	}
	var missing []string
	for k, v := range maps {
		if !contains(bindings[k], v) {
			missing = append(missing, k+" "+v)
		}
	}
	sort.Strings(missing)
	n := len(missing)
	if n > 10 {
		missing = missing[:10]
	}
	if len(maps) == 0 || n > 0 {
		t.Fatalf("frozen=%d unresolved=%d first=%v", len(maps), n, missing)
	}
	t.Logf("all %d frozen targets resolve in generated source", len(maps))
}
