package cudagreen

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

// TestNativeOpenGroups opens one green context per instruction-cache
// class of device 0, as deviceClasses reads the classes, from
// the split groups ClassGroups finds in each, and checks from the device
// that each context runs on exactly its class's SMs: first each alone,
// then again with all four probes launched before any is read. The
// groups are split with IgnoreCoscheduling and a granule of 2, the
// smallest the GB10 makes; with default flags its driver makes 4 groups
// of 8. It skips a device the record does not list,
// and runs only with CUDA_GREEN_NATIVE=1 and an inherited GPU lock.
func TestNativeOpenGroups(t *testing.T) {
	dev, _, total, _ := nativeDevice(t)
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	classes, src := deviceClasses(t, name, total)
	t.Logf("classes from %s: %v", src, classes)
	g := Granularity{Min: 2, Alignment: 2, IgnoreCoscheduling: true}
	groupSMs, err := GroupSMs(dev, g)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%s: %d groups of %d SMs: %v", name, len(groupSMs), g.Granule(), groupSMs)
	sets, err := ClassGroups(groupSMs, classes)
	if err != nil {
		t.Fatal(err)
	}
	p, err := OpenGroups(dev, g, sets)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	want := make([][]uint32, len(classes))
	for c, sms := range classes {
		for _, sm := range sms {
			want[c] = append(want[c], uint32(sm))
		}
		slices.Sort(want[c])
	}

	for c := range sets {
		s, err := p.Verify(c)
		if err != nil {
			t.Fatalf("class %d alone: %v", c, err)
		}
		t.Logf("class %d alone, groups %v: SMs %v", c, sets[c], s.SMs)
		if !slices.Equal(s.SMs, want[c]) {
			t.Errorf("class %d alone ran on SMs %v, want %v", c, s.SMs, want[c])
		}
	}

	probes := make([]*SMProbe, len(sets))
	for c := range sets {
		ctx, err := driver.CtxFromGreenCtx(p.GreenCtx(c))
		if err != nil {
			t.Fatal(err)
		}
		if probes[c], err = NewSMProbe(ctx, probeGridPerSM*total); err != nil {
			t.Fatal(err)
		}
		defer probes[c].Close()
	}
	for c, probe := range probes {
		if err := probe.Launch(p.Stream(c)); err != nil {
			t.Fatal(err)
		}
	}
	for c, probe := range probes {
		smids, err := probe.Read()
		if err != nil {
			t.Fatal(err)
		}
		s, err := CheckSMSpread(smids, len(want[c]))
		t.Logf("class %d launched with the others: SMs %v", c, s.SMs)
		if err != nil || !slices.Equal(s.SMs, want[c]) {
			t.Errorf("class %d launched with the others ran on SMs %v (%v), want %v", c, s.SMs, err, want[c])
		}
	}
}
