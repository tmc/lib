package mioprobe

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// The testdata listings are nvdisasm 13.0 -c output of kernels ptxas 13.0
// built for sm_121a; s2ur.clock.k4 is after PatchSelector.

func readListing(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func mustArm(t *testing.T, name string) Arm {
	t.Helper()
	a, ok := LookupArm(name)
	if !ok {
		t.Fatalf("no arm %q", name)
	}
	return a
}

func TestCheckLoops(t *testing.T) {
	smid := readListing(t, "s2r.smid.k4.sass")
	patched := readListing(t, "s2ur.clock.k4.sass")
	fadd := readListing(t, "fadd.k4.sass")
	tests := []struct {
		name    string
		listing string
		arm     string
		reg     string
		k       int
		ok      bool
	}{
		{"s2r smid", smid, "s2r.smid", "SR_VIRTUALSMID", 4, true},
		{"s2r smid as source of patched arm", smid, "s2r.clock", "SR_VIRTUALSMID", 4, true},
		{"s2r smid wrong k", smid, "s2r.smid", "SR_VIRTUALSMID", 8, false},
		{"s2r smid read as clock", smid, "s2r.clock", "SR_CLOCKLO", 4, false},
		{"s2r listing as s2ur", smid, "s2ur.smid", "SR_VIRTUALSMID", 4, false},
		{"patched s2ur", patched, "s2ur.clock", "SR_CLOCKLO", 4, true},
		{"patched s2ur as unpatched", patched, "s2ur.smid", "SR_VIRTUALSMID", 4, false},
		{"fadd", fadd, "fadd", "", 4, true},
		{"fadd wrong k", fadd, "fadd", "", 8, false},
		{"fadd as read arm", fadd, "cs2r.clock", "SR_CLOCKLO", 4, false},
		{"read listing as fadd", smid, "fadd", "", 4, false},
		// One read in the timed loop turned into another register.
		{"one read changed", strings.Replace(patched, "S2UR UR6, SR_CLOCKLO", "S2UR UR6, SR_CLOCKHI", 1), "s2ur.clock", "SR_CLOCKLO", 4, false},
		// One loop removed: the back branch of the tail loop no longer
		// targets a label before it.
		{"one loop", strings.Replace(patched, "BRA.U UP0, `(.L_x_1)", "BRA.U UP0, `(.L_x_9)", 1), "s2ur.clock", "SR_CLOCKLO", 4, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			loops, err := Census(tt.listing)
			if err != nil {
				t.Fatal(err)
			}
			err = CheckLoops(loops, mustArm(t, tt.arm), tt.reg, tt.k)
			if (err == nil) != tt.ok {
				t.Errorf("CheckLoops = %v, want ok=%v", err, tt.ok)
			}
		})
	}
}

func TestSamePatched(t *testing.T) {
	before, err := Census(readListing(t, "s2r.smid.k4.sass"))
	if err != nil {
		t.Fatal(err)
	}
	patched := strings.ReplaceAll(readListing(t, "s2r.smid.k4.sass"), "SR_VIRTUALSMID", "SR_CLOCKLO")
	after, err := Census(patched)
	if err != nil {
		t.Fatal(err)
	}
	if err := samePatched(before[0], after[0], "SR_VIRTUALSMID", "SR_CLOCKLO"); err != nil {
		t.Errorf("patch of every read: %v", err)
	}
	// A patch that also changed a destination register must be refused.
	read := after[0].Reads[0].Text
	wrong := strings.Replace(read, "S2R R", "S2R R1", 1)
	mutated := strings.Replace(patched, read+" ;", wrong+" ;", 1)
	if wrong == read || mutated == patched {
		t.Fatalf("mutation of %q did not apply", read)
	}
	bad, err := Census(mutated)
	if err != nil {
		t.Fatal(err)
	}
	if err := samePatched(before[0], bad[0], "SR_VIRTUALSMID", "SR_CLOCKLO"); err == nil {
		t.Errorf("patch that changed a destination register passed")
	}
}

func TestPTXDeclaresLoops(t *testing.T) {
	for _, a := range Arms() {
		src, err := a.PTX(4)
		if err != nil {
			t.Fatalf("%s: %v", a.Name, err)
		}
		for _, want := range []string{"TIMED:", "TAIL:", "bra TIMED;", "bra TAIL;", ".pragma \"nounroll\";"} {
			if !strings.Contains(src, want) {
				t.Errorf("%s: PTX lacks %q", a.Name, want)
			}
		}
	}
	if _, err := Arms()[0].PTX(0); err == nil {
		t.Errorf("PTX(0) succeeded")
	}
	sm90, err := cuda.ParseSM("sm_90a")
	if err != nil {
		t.Fatal(err)
	}
	src, err := Arms()[0].PTXFor(sm90, 4)
	if err != nil {
		t.Fatalf("PTXFor(sm_90a): %v", err)
	}
	if !strings.Contains(src, ".target sm_90a") || !strings.Contains(src, ".version 8.0") {
		t.Errorf("PTXFor(sm_90a) missing expected header:\n%s", src)
	}
	patchedArm := mustArm(t, "s2r.clock")
	tc := Toolchain{Arch: "sm_90a"}
	if _, err := tc.Build(context.Background(), patchedArm, 4); !errors.Is(err, cuda.ErrUnsupported) {
		t.Errorf("Build(patched, sm_90a) = %v, want cuda.ErrUnsupported", err)
	}
}

func TestCheckTailTimers(t *testing.T) {
	fadd := readListing(t, "fadd.k4.sass")
	patched := readListing(t, "s2ur.clock.k4.sass")
	tailGT := "CS2R R16, SR_GLOBALTIMERLO ;"
	if !strings.Contains(fadd, tailGT) {
		t.Fatalf("fadd.k4.sass lacks %q", tailGT)
	}
	tests := []struct {
		name    string
		listing string
		ok      bool
	}{
		{"fadd", fadd, true},
		{"patched", patched, true},
		{"no tail globaltimer", strings.Replace(fadd, tailGT, "NOP ;", 1), false},
		// A read moved above the tail loop's back branch closes the window early.
		{"globaltimer hoisted", hoist(t, fadd, tailGT), false},
		{"no loop", "        /*0000*/                   EXIT ;\n", false},
	}
	for _, tt := range tests {
		if err := CheckTailTimers(tt.listing); (err == nil) != tt.ok {
			t.Errorf("%s: CheckTailTimers = %v, want ok=%v", tt.name, err, tt.ok)
		}
	}
}

// hoist returns listing with the instruction text inst swapped with the
// instruction before the last backward branch, keeping offsets in place.
func hoist(t *testing.T, listing, inst string) string {
	t.Helper()
	lines := strings.Split(listing, "\n")
	at, bra := -1, -1
	for i, l := range lines {
		if strings.Contains(l, inst) {
			at = i
		}
		if strings.Contains(l, "BRA.U") {
			bra = i
		}
	}
	if at < 0 || bra < 0 || bra > at {
		t.Fatalf("hoist: %q at line %d, last BRA.U at %d", inst, at, bra)
	}
	ins := func(l string) string { _, s, _ := strings.Cut(l, "*/"); return s }
	off := func(l string) string { p, _, _ := strings.Cut(l, "*/"); return p + "*/" }
	lines[at], lines[bra-1] = off(lines[at])+ins(lines[bra-1]), off(lines[bra-1])+ins(lines[at])
	return strings.Join(lines, "\n")
}
