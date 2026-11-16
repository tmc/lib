package lower

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// encoderOnly lists the operations the bytecode encoder writes that the
// interpreter does not run yet.
var encoderOnly = map[string]bool{
	"cuda_tile.mmaf_scaled": true,
}

// TestInterpretsEncodableOps checks that the interpreter and the bytecode
// encoder admit the same operations: an operation listed in a category
// file of one and not of the other fails here. The interpreter sees only
// what the encoder wrote, so an operation it alone knows is dead.
func TestInterpretsEncodableOps(t *testing.T) {
	interpreted := make(map[string]bool)
	add := func(name string, ok bool) {
		if interpreted[name] {
			t.Errorf("%s: listed twice", name)
		}
		if !ok {
			t.Errorf("%s: no function", name)
		}
		interpreted[name] = true
	}
	for _, so := range stepOps() {
		add("cuda_tile."+so.name, so.step != nil)
		if got, ok := lookupStep(so.name); !ok || got.name != so.name {
			t.Errorf("lookupStep(%q) = %q, %v", so.name, got.name, ok)
		}
	}
	for _, r := range regionOps() {
		add(r.name, r.run != nil || r.flow != nil)
		if got, ok := lookupRegion(r.name); !ok || got.name != r.name {
			t.Errorf("lookupRegion(%q) = %q, %v", r.name, got.name, ok)
		}
	}
	encodable := tileir.EncodableOps()
	if len(encodable) == 0 {
		t.Fatal("tileir.EncodableOps is empty")
	}
	for _, name := range encodable {
		switch {
		case terminator(name):
			if interpreted[name] {
				t.Errorf("%s: both a terminator and an operation", name)
			}
		case interpreted[name] == encoderOnly[name]:
			t.Errorf("%s: encodable, interpreted = %v, in encoderOnly = %v", name, interpreted[name], encoderOnly[name])
		}
		delete(interpreted, name)
	}
	var extra []string
	for name := range interpreted {
		extra = append(extra, name)
	}
	slices.Sort(extra)
	for _, name := range extra {
		t.Errorf("%s: interpreted but not encodable", name)
	}
	for name := range encoderOnly {
		if !slices.Contains(encodable, name) {
			t.Errorf("%s: in encoderOnly but not encodable", name)
		}
	}
}
