package tileir

import (
	"slices"
	"testing"
)

// TestASTOpsRegistered checks that every operation a category file lists
// is complete: named once, in the operation table with the regions its
// kind of entry encodes, and with every function the encoder calls.
func TestASTOpsRegistered(t *testing.T) {
	seen := make(map[string]bool)
	for _, o := range astBodyOps() {
		name := "cuda_tile." + o.name
		if seen[name] {
			t.Errorf("%s: listed twice", name)
		}
		seen[name] = true
		if spec, ok := opSpecs[name]; !ok || spec.NumRegions != 0 {
			t.Errorf("%s: not a region-free operation of the operation table", name)
		}
		if o.check == nil {
			t.Errorf("%s: no operand check", name)
		}
		if got, ok := lookupBodyOp(o.name); !ok || got.name != o.name {
			t.Errorf("lookupBodyOp(%q) = %q, %v", o.name, got.name, ok)
		}
	}
	for _, r := range astRegionOps() {
		if seen[r.name] {
			t.Errorf("%s: listed twice", r.name)
		}
		seen[r.name] = true
		if spec, ok := opSpecs[r.name]; !ok || spec.NumRegions != 1 {
			t.Errorf("%s: not a one-region operation of the operation table", r.name)
		}
		if _, ok := opSpecs[r.term]; !ok || seen[r.term] && !terminatorOf(r.term) {
			t.Errorf("%s: terminator %q is not in the operation table or is an encoded operation", r.name, r.term)
		}
		if r.encode == nil || r.decode == nil {
			t.Errorf("%s: missing encode or decode", r.name)
		}
		if got, ok := lookupRegionOp(r.name); !ok || got.name != r.name {
			t.Errorf("lookupRegionOp(%q) = %q, %v", r.name, got.name, ok)
		}
	}
	names := EncodableOps()
	if !slices.IsSorted(names) || len(slices.Compact(slices.Clone(names))) != len(names) {
		t.Errorf("EncodableOps is not sorted and distinct: %v", names)
	}
	for name := range seen {
		if !slices.Contains(names, name) {
			t.Errorf("EncodableOps lacks %s", name)
		}
	}
}

// terminatorOf reports whether name is the terminator of a region
// operation.
func terminatorOf(name string) bool {
	for _, r := range astRegionOps() {
		if r.term == name {
			return true
		}
	}
	return false
}
