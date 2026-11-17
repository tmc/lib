package mega_test

import (
	"bytes"
	"errors"
	"math/bits"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// The fake device's memory in the repeatability tests:
//
//	[0,16)  out     written by every launch
//	[16,24) guard   written by no correct launch
//	[24,32) scratch read and written, never compared
var (
	outBuf     = mega.Buffer{Name: "out", Ptr: 0, Bytes: 16}
	guardBuf   = mega.Buffer{Name: "guard", Ptr: 16, Bytes: 8}
	scratchBuf = mega.Buffer{Name: "scratch", Ptr: 24, Bytes: 8}
)

// accumulate is a correct launch: it adds to one byte of out in place, so a
// run that does not start from the saved state gives a different answer.
func accumulate(i int) mega.Launch {
	return op("acc", us, func(mem []byte) { mem[i%16] += byte(i + 1) })
}

// racy writes three bytes of out at offset 8 that differ on every run.
func racy(runs *byte) mega.Launch {
	return op("racy", us, func(mem []byte) {
		*runs++
		mem[8], mem[9], mem[10] = *runs, *runs*3, *runs*7
	})
}

// overrun fills out and the four bytes after it, the same way every run.
func overrun() mega.Launch {
	return op("overrun", us, func(mem []byte) {
		for i := 0; i < 20; i++ {
			mem[i] = 0xee
		}
	})
}

func newRepeatPlan(t *testing.T, launches []mega.Launch) (*mega.Sim, *mega.Plan) {
	t.Helper()
	sim := mega.NewSim(32)
	for i := range sim.Mem {
		sim.Mem[i] = byte(100 + i)
	}
	plan, err := mega.NewPlan(sim, mega.LaunchStep{Launches: launches})
	if err != nil {
		t.Fatal(err)
	}
	return sim, plan
}

func steps(n int) []mega.Launch {
	ls := make([]mega.Launch, n)
	for i := range ls {
		ls[i] = accumulate(i)
	}
	return ls
}

func TestRepeatableClean(t *testing.T) {
	for _, exhaustive := range []bool{false, true} {
		sim, plan := newRepeatPlan(t, steps(8))
		before := bytes.Clone(sim.Mem)
		v, err := plan.Repeatable(mega.Check{
			Outputs: []mega.Buffer{outBuf}, Guards: []mega.Buffer{guardBuf}, State: []mega.Buffer{scratchBuf},
			Steps: 2, Trials: 3, Exhaustive: exhaustive,
		})
		if err != nil {
			t.Fatal(err)
		}
		if !v.Repeatable || v.Trials != 3 {
			t.Errorf("exhaustive=%v: verdict %v, want repeatable in 3 trials", exhaustive, v)
		}
		if !bytes.Equal(sim.Mem, before) {
			t.Errorf("exhaustive=%v: device memory not restored after the check", exhaustive)
		}
	}
}

func TestRepeatableFindsFirstLaunch(t *testing.T) {
	const n = 8
	tests := []struct {
		name       string
		at         int // index of the injected launch
		inject     string
		guards     []mega.Buffer
		wantKind   string
		wantBuffer string
		wantOff    int
		wantLen    int
	}{
		{"racy first", 0, "racy", nil, mega.KindDiffers, "out", 8, 3},
		{"racy middle", 5, "racy", nil, mega.KindDiffers, "out", 8, 3},
		{"racy last", 7, "racy", nil, mega.KindDiffers, "out", 8, 3},
		{"overrun first", 0, "overrun", []mega.Buffer{guardBuf}, mega.KindGuard, "guard", 0, 4},
		{"overrun middle", 3, "overrun", []mega.Buffer{guardBuf}, mega.KindGuard, "guard", 0, 4},
		{"overrun last", 7, "overrun", []mega.Buffer{guardBuf}, mega.KindGuard, "guard", 0, 4},
	}
	for _, tt := range tests {
		for _, exhaustive := range []bool{false, true} {
			var runs byte
			ls := steps(n)
			if tt.inject == "racy" {
				ls[tt.at] = racy(&runs)
			} else {
				ls[tt.at] = overrun()
			}
			sim, plan := newRepeatPlan(t, ls)
			before := bytes.Clone(sim.Mem)
			v, err := plan.Repeatable(mega.Check{
				Outputs: []mega.Buffer{outBuf}, Guards: tt.guards, State: []mega.Buffer{scratchBuf}, Exhaustive: exhaustive,
			})
			if err != nil {
				t.Fatalf("%s: %v", tt.name, err)
			}
			if v.Repeatable || v.Kind != tt.wantKind || v.Index != tt.at || v.Step != 0 || v.Launch != tt.at ||
				v.Class != tt.inject || v.Buffer != tt.wantBuffer || v.Offset != tt.wantOff || v.Length != tt.wantLen {
				t.Errorf("%s (exhaustive=%v): verdict %v\n\twant %s after launch %d (class %s): buffer %s, %d bytes at offset %d",
					tt.name, exhaustive, v, tt.wantKind, tt.at, tt.inject, tt.wantBuffer, tt.wantLen, tt.wantOff)
			}
			if !exhaustive {
				if limit := 2*n*(1+bits.Len(n-1)) + n; v.Launches > limit {
					t.Errorf("%s: bisection ran %d launches, more than the documented bound %d", tt.name, v.Launches, limit)
				}
			}
			if !bytes.Equal(sim.Mem, before) {
				t.Errorf("%s: device memory not restored after the check", tt.name)
			}
			if !strings.Contains(v.String(), tt.wantBuffer) {
				t.Errorf("%s: verdict text %q does not name the buffer", tt.name, v.String())
			}
		}
	}
}

// A deterministic overrun writes the same bytes every run, so comparing runs
// cannot see it. Only a declared guard does.
func TestOverrunNeedsAGuard(t *testing.T) {
	ls := steps(8)
	ls[3] = overrun()
	_, plan := newRepeatPlan(t, ls)
	v, err := plan.Repeatable(mega.Check{Outputs: []mega.Buffer{outBuf, guardBuf}})
	if err != nil {
		t.Fatal(err)
	}
	if !v.Repeatable {
		t.Errorf("verdict %v: a deterministic overrun compared only between runs should look repeatable", v)
	}
}

func TestRepeatableLaterStep(t *testing.T) {
	var runs byte
	inner := racy(&runs)
	ls := []mega.Launch{
		op("count", us, func(mem []byte) { mem[0]++ }),
		// Races only once the counter in out[0] has advanced twice past
		// its initial 100, which is the third run of the step.
		op("racy", us, func(mem []byte) {
			if mem[0] >= 103 {
				inner.Args[0].(mega.SimOp).Run(mem)
			}
		}),
		accumulate(5),
	}
	_, plan := newRepeatPlan(t, ls)
	v, err := plan.Repeatable(mega.Check{Outputs: []mega.Buffer{outBuf}, Steps: 4})
	if err != nil {
		t.Fatal(err)
	}
	if v.Repeatable || v.Index != 7 || v.Step != 2 || v.Launch != 1 || v.Class != "racy" {
		t.Errorf("verdict %v, want the racy launch of the third step (index 7)", v)
	}
}

// TestOverwrittenDifference documents what bisection assumes. The racy bytes
// are overwritten two launches later, so the whole sequence is repeatable at
// its end and only the exhaustive search sees the launch.
func TestOverwrittenDifference(t *testing.T) {
	build := func() *mega.Plan {
		var runs byte
		ls := steps(8)
		ls[2] = racy(&runs)
		ls[4] = op("clear", us, func(mem []byte) { mem[8], mem[9], mem[10] = 0, 0, 0 })
		_, plan := newRepeatPlan(t, ls)
		return plan
	}
	check := mega.Check{Outputs: []mega.Buffer{outBuf}}
	v, err := build().Repeatable(check)
	if err != nil {
		t.Fatal(err)
	}
	if !v.Repeatable {
		t.Errorf("bisection: verdict %v; the difference is gone by the end of the sequence", v)
	}
	check.Exhaustive = true
	v, err = build().Repeatable(check)
	if err != nil {
		t.Fatal(err)
	}
	if v.Repeatable || v.Index != 2 {
		t.Errorf("exhaustive: verdict %v, want the racy launch at index 2", v)
	}
}

// An undeclared buffer is not restored. This step copies scratch into out and
// then changes scratch, so its runs differ unless scratch is declared.
func TestStateMustBeDeclared(t *testing.T) {
	build := func() *mega.Plan {
		_, plan := newRepeatPlan(t, []mega.Launch{
			op("copy", us, func(mem []byte) { mem[0] = mem[24] }),
			op("bump", us, func(mem []byte) { mem[24]++ }),
		})
		return plan
	}
	v, err := build().Repeatable(mega.Check{Outputs: []mega.Buffer{outBuf}, State: []mega.Buffer{scratchBuf}})
	if err != nil {
		t.Fatal(err)
	}
	if !v.Repeatable {
		t.Errorf("with scratch declared: verdict %v, want repeatable", v)
	}
	v, err = build().Repeatable(mega.Check{Outputs: []mega.Buffer{outBuf}})
	if err != nil {
		t.Fatal(err)
	}
	// Which launch gets the blame is not meaningful here: the prefixes
	// did not start from one state either.
	if v.Repeatable {
		t.Errorf("with scratch undeclared: verdict %v, want a difference", v)
	}
}

// deafDevice drops writes, so the saved state is never put back.
type deafDevice struct{ *mega.Sim }

func (deafDevice) Write(mega.Buffer, []byte) error { return nil }

// failDevice fails its launches after the first few.
type failDevice struct {
	*mega.Sim
	left *int
}

func (d failDevice) Launch(l mega.Launch) error {
	if *d.left == 0 {
		return errors.New("device lost")
	}
	*d.left--
	return d.Sim.Launch(l)
}

func TestRepeatableErrors(t *testing.T) {
	_, plan := newRepeatPlan(t, steps(4))
	if _, err := plan.Repeatable(mega.Check{}); err == nil {
		t.Error("check with nothing to compare accepted")
	}
	if _, err := plan.Repeatable(mega.Check{Outputs: []mega.Buffer{outBuf}, Trials: 1}); err == nil {
		t.Error("one trial of an output comparison accepted")
	}
	if _, err := plan.Repeatable(mega.Check{Outputs: []mega.Buffer{{Name: "empty"}}}); err == nil {
		t.Error("empty buffer accepted")
	}

	// A restore that does not take effect is an error, not a verdict.
	sim := mega.NewSim(32)
	ls := steps(4)
	plan, err := mega.NewPlan(deafDevice{sim}, mega.LaunchStep{Launches: ls})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := plan.Repeatable(mega.Check{Outputs: []mega.Buffer{outBuf}}); err == nil || !strings.Contains(err.Error(), "does not read back") {
		t.Errorf("device that drops writes: err = %v, want a restore failure", err)
	}

	left := 6
	sim = mega.NewSim(32)
	plan, err = mega.NewPlan(failDevice{sim, &left}, mega.LaunchStep{Launches: steps(4)})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := plan.Repeatable(mega.Check{Outputs: []mega.Buffer{outBuf}}); err == nil || !strings.Contains(err.Error(), "device lost") {
		t.Errorf("failing launch: err = %v", err)
	}
	if got := sim.Mem[:4]; !bytes.Equal(got, make([]byte, 4)) {
		t.Errorf("after a failed check, out = %v; the saved state was not restored", got)
	}
}
