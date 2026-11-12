package cudagreen

import (
	"fmt"
	"slices"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudaprobe/icacheprobe"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// TestNativeOpenGroupsPair checks by behaviour that partitions opened per
// instruction-cache class keep two kernels out of each other's cache. It
// opens one partition per class, as TestNativeOpenGroups does, and checks
// their SMs before and after. For the timing it opens three partitions of
// 6 SMs from the same groups: half of class 0 for kernel A, the other
// half of class 0, and half of class 1. It times icacheprobe's pair kernel
// A, of about 100 KB of code, alone, beside kernel B (as large, other
// code) on the other half of its class, and beside B on half of class 1.
// B never shares an SM with A, so the two arms differ only in the class.
// A beside B in its own class must take at least 1.5 times as long per
// pass as A alone, or the kernels do not contend for the cache and the
// test proves nothing; beside B in another class it must be within 5% of
// alone. The arms run in ABBA order, 5 rounds, and each arm's figure is
// the median of its rounds. Each block's %smid is checked against its
// partition's class.
// It runs only with CUDA_GREEN_NATIVE=1 and an inherited GPU lock.
func TestNativeOpenGroupsPair(t *testing.T) {
	dev, _, total, _ := nativeDevice(t)
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	classes, src := deviceClasses(t, name, total)
	t.Logf("classes from %s", src)
	class := make(map[int]int)
	for c, sms := range classes {
		for _, sm := range sms {
			class[sm] = c
		}
	}
	g := Granularity{Min: 2, Alignment: 2, IgnoreCoscheduling: true}
	groupSMs, err := GroupSMs(dev, g)
	if err != nil {
		t.Fatal(err)
	}
	sets, err := ClassGroups(groupSMs, classes)
	if err != nil {
		t.Fatal(err)
	}
	p, err := OpenGroups(dev, g, sets)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	checkSMs := func(when string) {
		t.Helper()
		for c := range sets {
			s, err := p.Verify(c)
			if err != nil {
				t.Fatalf("%s: class %d: %v", when, c, err)
			}
			want := slices.Clone(classes[c])
			slices.Sort(want)
			got := make([]int, len(s.SMs))
			for i, sm := range s.SMs {
				got[i] = int(sm)
			}
			if !slices.Equal(got, want) {
				t.Fatalf("%s: class %d ran on SMs %v, want %v", when, c, got, want)
			}
		}
	}
	checkSMs("start")

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	compile := func(src string) ([]byte, int) {
		t.Helper()
		c, err := nvrtcx.Compile(src, nvrtcx.WithPhysicalArch(major, minor), nvrtcx.WithNoCache())
		if err != nil {
			t.Fatal(err)
		}
		n, err := icacheprobe.CodeBytes(c.CUBIN(), icacheprobe.PairKernel)
		if err != nil {
			t.Fatal(err)
		}
		return c.CUBIN(), n
	}
	none := icacheprobe.NewBlock(1, 0)
	_, skeleton := compile(icacheprobe.PairSource(none, none))
	_, cal := compile(icacheprobe.PairSource(icacheprobe.NewBlock(1, 1000), none))
	perStmt := float64(cal-skeleton) / 1000
	n := int(100 * 1024 / perStmt)
	cubinA, bytesA := compile(icacheprobe.PairSource(icacheprobe.NewBlock(901, n), none))
	cubinB, bytesB := compile(icacheprobe.PairSource(icacheprobe.NewBlock(902, n), none))
	t.Logf("%.2f code bytes per statement; A and B of %d statements: %d and %d code bytes", perStmt, n, bytesA, bytesB)

	// A part is a pair partition's context and stream, with A and B
	// loaded in it and an output for each.
	type part struct {
		ctx    driver.Context
		stream driver.Stream
		fn     map[string]driver.Function
		out    map[string]driver.DevicePtr
		blocks int
	}
	pairSets := [][]int{sets[0][:len(sets[0])/2], sets[0][len(sets[0])/2:], sets[1][:len(sets[1])/2]}
	pairClass := []int{0, 0, 1}
	pp, err := OpenGroups(dev, g, pairSets)
	if err != nil {
		t.Fatal(err)
	}
	defer pp.Close()
	parts := make([]*part, len(pairSets))
	for c := range parts {
		ctx, err := driver.CtxFromGreenCtx(pp.GreenCtx(c))
		if err != nil {
			t.Fatal(err)
		}
		if err := ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		q := &part{ctx: ctx, stream: pp.Stream(c), fn: map[string]driver.Function{}, out: map[string]driver.DevicePtr{}, blocks: pp.Plan.Partitions[c].SMs}
		for kernel, cubin := range map[string][]byte{"A": cubinA, "B": cubinB} {
			mod, err := driver.ModuleLoadData(cubin)
			if err != nil {
				t.Fatal(err)
			}
			defer mod.Close()
			if q.fn[kernel], err = mod.Function(icacheprobe.PairKernel); err != nil {
				t.Fatal(err)
			}
			if q.out[kernel], err = driver.MemAllocBytes(uint(8 * icacheprobe.OutWords * q.blocks)); err != nil {
				t.Fatal(err)
			}
			defer q.out[kernel].Free()
		}
		parts[c] = q
	}

	const warm = 2
	passes := max(16, 4_000_000/n)
	launch := func(q *part, kernel string, s driver.Stream, passes int) {
		t.Helper()
		if err := q.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		out, seed, mode, w, np, zero := q.out[kernel], uint32(7), int32(icacheprobe.ModeA), int32(warm), int32(passes), int32(0)
		args := []unsafe.Pointer{unsafe.Pointer(&out), unsafe.Pointer(&seed), unsafe.Pointer(&mode), unsafe.Pointer(&w),
			unsafe.Pointer(&np), unsafe.Pointer(&zero), unsafe.Pointer(&zero), unsafe.Pointer(&zero)}
		if err := q.fn[kernel].LaunchKernel(driver.Dim3{X: uint32(q.blocks), Y: 1, Z: 1}, driver.Dim3{X: 128, Y: 1, Z: 1}, 0, s, args); err != nil {
			t.Fatal(err)
		}
	}
	// read waits for q's kernel and returns its blocks' output words,
	// failing if a block ran outside the class c.
	read := func(q *part, kernel string, s driver.Stream, c int) []uint64 {
		t.Helper()
		if err := q.ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		if err := s.Synchronize(); err != nil {
			t.Fatal(err)
		}
		w := make([]uint64, icacheprobe.OutWords*q.blocks)
		if err := q.out[kernel].CopyToHost(w); err != nil {
			t.Fatal(err)
		}
		for blk := range q.blocks {
			if sm := int(w[icacheprobe.OutWords*blk+2]) - 1; class[sm] != c || sm < 0 {
				t.Fatalf("kernel %s: block %d ran on SM %d, outside class %d", kernel, blk, sm, c)
			}
		}
		return w
	}
	// arm times A on pair partition 0, with B on partition bPart when
	// bPart is not negative, and returns A's median
	// nanoseconds per pass over its blocks and the share of A's timed span
	// during which B's was running.
	arm := func(bPart int) (float64, float64) {
		t.Helper()
		a := parts[0]
		if bPart >= 0 {
			launch(parts[bPart], "B", parts[bPart].stream, 3*passes)
		}
		launch(a, "A", a.stream, passes)
		wa := read(a, "A", a.stream, pairClass[0])
		var ns []float64
		var t0, t1 uint64
		for blk := range a.blocks {
			v := wa[icacheprobe.OutWords*blk:]
			ns = append(ns, float64(v[0])/float64(passes))
			if blk == 0 || v[4] > t0 {
				t0 = v[4]
			}
			if blk == 0 || v[5] < t1 {
				t1 = v[5]
			}
		}
		slices.Sort(ns)
		overlap := 0.0
		if bPart >= 0 {
			wb := read(parts[bPart], "B", parts[bPart].stream, pairClass[bPart])
			var u0, u1 uint64
			for blk := range parts[bPart].blocks {
				v := wb[icacheprobe.OutWords*blk:]
				if blk == 0 || v[4] > u0 {
					u0 = v[4]
				}
				if blk == 0 || v[5] < u1 {
					u1 = v[5]
				}
			}
			if lo, hi := max(t0, u0), min(t1, u1); hi > lo && t1 > t0 {
				overlap = float64(hi-lo) / float64(t1-t0)
			}
		}
		return ns[len(ns)/2], overlap
	}

	arms := []struct {
		name  string
		bPart int
	}{{"alone", -1}, {"other class", 2}, {"same class", 1}}
	got := make([][]float64, len(arms))
	for round := range 5 {
		order := []int{0, 1, 2}
		if round%2 == 1 {
			slices.Reverse(order)
		}
		for _, i := range order {
			ns, overlap := arm(arms[i].bPart)
			if arms[i].bPart >= 0 && overlap < 0.8 {
				t.Fatalf("round %d, %s: B ran during %.0f%% of A's timed span, want 80%%", round, arms[i].name, 100*overlap)
			}
			got[i] = append(got[i], ns)
		}
	}
	med := func(x []float64) float64 {
		s := slices.Sorted(slices.Values(x))
		return s[len(s)/2]
	}
	alone := med(got[0])
	for i, a := range arms {
		t.Logf("%-12s A %.0f ns per pass (rounds %v), %.4f of alone", a.name, med(got[i]), fmtNs(got[i]), med(got[i])/alone)
	}
	if r := med(got[2]) / alone; r < 1.5 {
		t.Errorf("A beside B in its own class ran at %.3f of alone, want at least 1.5: the kernels do not contend for the cache, and the other-class arm proves nothing", r)
	}
	if r := med(got[1]) / alone; r < 0.95 || r > 1.05 {
		t.Errorf("A beside B in another class ran at %.3f of alone, want within 5%%", r)
	}
	checkSMs("end")
}

func fmtNs(x []float64) []string {
	s := make([]string, len(x))
	for i, v := range x {
		s[i] = fmt.Sprintf("%.0f", v)
	}
	return s
}
