package icacheprobe_test

import (
	"flag"
	"fmt"
	"slices"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/icacheprobe"
)

var (
	greenClass = flag.String("icache.green", "", "`SHIFT,MOD`: SMs s with equal (s>>SHIFT)%MOD share instruction-cache capacity, as TestSharingMap found; empty skips TestGreenClasses")
	greenSizes = flag.String("icache.green.sizes", "100+100,20+20", "block size pairs A+B for TestGreenClasses, in KB")
)

// whereSource is a kernel whose blocks record the SM they are on when they
// start and again after spinning for spin_ns of %globaltimer, which keeps
// the blocks of one launch resident together so that they spread over
// every SM the launch may use. Block x writes out[2x] and out[2x+1], each
// the SM number plus one.
const whereSource = `
extern "C" __global__ void icache_where(unsigned* out, unsigned long long spin_ns) {
    if (threadIdx.x != 0) return;
    unsigned a, b;
    unsigned long long t0, t;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(a));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < spin_ns);
    asm volatile("mov.u32 %0, %%smid;" : "=r"(b));
    out[2 * blockIdx.x] = a + 1;
    out[2 * blockIdx.x + 1] = b + 1;
}`

// A greenPart is a green context with two streams.
type greenPart struct {
	ctx     driver.GreenCtx
	streams [2]driver.Stream
	sms     []int // SMs its blocks were seen on
}

func (r *rig) openGreen(res []driver.DevResource) (*greenPart, error) {
	desc, err := driver.DevResourceGenerateDesc(&res[0], uint32(len(res)))
	if err != nil {
		return nil, fmt.Errorf("cuDevResourceGenerateDesc of %d resources: %w", len(res), err)
	}
	g := new(greenPart)
	if g.ctx, err = driver.NewGreenCtx(desc, r.dev.Raw(), driver.GreenCtxDefaultStream); err != nil {
		return nil, fmt.Errorf("cuGreenCtxCreate: %w", err)
	}
	for i := range g.streams {
		if g.streams[i], err = g.ctx.StreamCreate(driver.StreamNonBlocking, 0); err != nil {
			g.close()
			return nil, fmt.Errorf("cuGreenCtxStreamCreate: %w", err)
		}
	}
	return g, nil
}

func (g *greenPart) close() {
	for i := range g.streams {
		g.streams[i].Close()
	}
	g.ctx.Close()
}

// where launches the where kernel on s and returns the sorted distinct SMs
// its blocks started and ended on.
func (r *rig) where(fn driver.Function, s driver.Stream, out cudamem.Slice[uint32]) (start, end []int) {
	r.t.Helper()
	grid := out.Len() / 2
	ptr, spin := out.Ptr(), uint64(2_000_000)
	w := make([]uint32, out.Len())
	err := r.dev.WithContext(func() error {
		if err := out.CopyFromHost(w); err != nil {
			return err
		}
		args := []unsafe.Pointer{unsafe.Pointer(&ptr), unsafe.Pointer(&spin)}
		if err := fn.LaunchKernel(driver.Dim3{X: uint32(grid), Y: 1, Z: 1}, driver.Dim3{X: 32, Y: 1, Z: 1}, 0, s, args); err != nil {
			return err
		}
		if err := s.Synchronize(); err != nil {
			return err
		}
		return out.CopyToHost(w)
	})
	if err != nil {
		r.t.Fatal(err)
	}
	for b := range grid {
		if w[2*b] == 0 || w[2*b+1] == 0 {
			r.t.Fatalf("block %d did not report its SM", b)
		}
		start, end = append(start, int(w[2*b])-1), append(end, int(w[2*b+1])-1)
	}
	slices.Sort(start)
	slices.Sort(end)
	return slices.Compact(start), slices.Compact(end)
}

// pairOn launches the pair kernel fn in mode on one block per SM of g, on
// g's stream si, without waiting.
func (r *rig) pairOn(fn driver.Function, g *greenPart, si int, out cudamem.Slice[uint64], mode, passes int) error {
	ptr := out.Ptr()
	sd, m, warm, n, zero := uint32(seed), int32(mode), int32(warmPasses), int32(passes), int32(0)
	args := []unsafe.Pointer{unsafe.Pointer(&ptr), unsafe.Pointer(&sd), unsafe.Pointer(&m), unsafe.Pointer(&warm),
		unsafe.Pointer(&n), unsafe.Pointer(&zero), unsafe.Pointer(&zero), unsafe.Pointer(&zero)}
	return fn.LaunchKernel(driver.Dim3{X: uint32(len(g.sms)), Y: 1, Z: 1}, driver.Dim3{X: uint32(32 * *warpsFlag), Y: 1, Z: 1}, 0, g.streams[si], args)
}

// TestGreenClasses asks whether green contexts can keep two kernels out
// of each other's instruction cache. It splits the device's SMs into the
// smallest groups the driver makes, finds each group's SMs by running a
// kernel in a green context of that group alone, and builds one green
// context per sharing class from the groups whose SMs are in it. Then it
// times a kernel of block A while a kernel of block B runs in a different
// class's context, in the same context, and not at all.
func TestGreenClasses(t *testing.T) {
	if *greenClass == "" {
		t.Skip("no -icache.green SHIFT,MOD")
	}
	var shift, mod int
	if _, err := fmt.Sscanf(*greenClass, "%d,%d", &shift, &mod); err != nil || mod < 2 {
		t.Fatalf("-icache.green %q: want SHIFT,MOD", *greenClass)
	}
	class := func(sm int) int { return (sm >> shift) % mod }
	r := newRig(t)
	_, perStmt := r.perStatement()
	log := openLog(t)

	wc, _, _ := r.build(whereSource, "icache_where")
	whereFn := r.function(wc, "icache_where")
	wout, err := cudamem.Alloc[uint32](r.dev, 2*maxBlocksPerSM*r.sms)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.dev.WithContext(wout.Free) })
	out2, err := cudamem.Alloc[uint64](r.dev, r.sms*icacheprobe.OutWords)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.dev.WithContext(out2.Free) })

	// The driver's groups, and the SMs of each.
	var groups []driver.DevResource
	err = r.dev.WithContext(func() error {
		root, err := r.dev.Raw().DevResource(driver.DevResourceTypeSm)
		if err != nil {
			return fmt.Errorf("cuDeviceGetDevResource: %w", err)
		}
		sm := root.Sm()
		granule := max(sm.MinSmPartitionSize, sm.SmCoscheduledAlignment, 1)
		n := sm.SmCount / granule
		groups = make([]driver.DevResource, n)
		if err := driver.DevSmResourceSplitByCount(&groups[0], &n, &root, nil, 0, granule); err != nil {
			return fmt.Errorf("cuDevSmResourceSplitByCount into groups of %d: %w", granule, err)
		}
		groups = groups[:n]
		t.Logf("driver reports %d SMs, minimum partition %d, alignment %d; it makes %d groups of %d", sm.SmCount, sm.MinSmPartitionSize, sm.SmCoscheduledAlignment, n, granule)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	byClass := make([][]driver.DevResource, mod)
	var layout []string
	for i := range groups {
		var g *greenPart
		if err := r.dev.WithContext(func() (err error) { g, err = r.openGreen(groups[i : i+1]); return }); err != nil {
			t.Fatalf("group %d alone: %v", i, err)
		}
		start, end := r.where(whereFn, g.streams[0], wout)
		r.dev.WithContext(func() error { g.close(); return nil })
		layout = append(layout, fmt.Sprint(start))
		if !slices.Equal(start, end) {
			t.Errorf("group %d: blocks started on SMs %v and ended on %v", i, start, end)
		}
		c := class(start[0])
		for _, sm := range start {
			if class(sm) != c {
				t.Fatalf("group %d holds SMs %v, of more than one sharing class: no union of groups is a class", i, start)
			}
		}
		byClass[c] = append(byClass[c], groups[i])
	}
	t.Logf("SMs of the driver's groups, in the order it returns them: %s", strings.Join(layout, " "))

	// One green context per sharing class.
	parts := make([]*greenPart, mod)
	for c := range parts {
		if len(byClass[c]) == 0 {
			t.Fatalf("no group in class %d", c)
		}
		var g *greenPart
		if err := r.dev.WithContext(func() (err error) { g, err = r.openGreen(byClass[c]); return }); err != nil {
			t.Fatalf("class %d, %d groups that are not adjacent: %v", c, len(byClass[c]), err)
		}
		t.Cleanup(func() { r.dev.WithContext(func() error { g.close(); return nil }) })
		parts[c] = g
		for si, s := range g.streams {
			start, end := r.where(whereFn, s, wout)
			if !slices.Equal(start, end) {
				t.Errorf("class %d stream %d: blocks started on SMs %v and ended on %v", c, si, start, end)
			}
			for _, sm := range start {
				if class(sm) != c {
					t.Errorf("class %d stream %d: a block ran on SM %d, of class %d", c, si, sm, class(sm))
				}
			}
			if si > 0 && !slices.Equal(start, g.sms) {
				t.Errorf("class %d: stream %d ran on SMs %v, stream 0 on %v", c, si, start, g.sms)
			}
			g.sms = start
		}
		var want []int
		for sm := range r.sms {
			if class(sm) == c {
				want = append(want, sm)
			}
		}
		t.Logf("class %d: green context of %d groups ran %d blocks on SMs %v", c, len(byClass[c]), wout.Len()/2, g.sms)
		if !slices.Equal(g.sms, want) {
			t.Errorf("class %d: green context ran on SMs %v, the class is %v", c, g.sms, want)
		}
	}
	if t.Failed() {
		t.FailNow()
	}

	none := icacheprobe.NewBlock(1, 0)
	var all []icacheprobe.Sample
	var cmps []icacheprobe.Comparison
	for i, kb := range parsePairs(t, *greenSizes) {
		na, nb := int(float64(kb[0])*1024/perStmt), int(float64(kb[1])*1024/perStmt)
		a, b := icacheprobe.NewBlock(uint64(2*i+901), na), icacheprobe.NewBlock(uint64(2*i+902), nb)
		pc, pbytes, psha := r.build(icacheprobe.PairSource(a, none), icacheprobe.PairKernel)
		cc, cbytes, _ := r.build(icacheprobe.PairSource(b, none), icacheprobe.PairKernel)
		oc, obytes, osha := r.build(icacheprobe.PairSource(a, b), icacheprobe.PairKernel)
		p, c, o := r.function(pc, icacheprobe.PairKernel), r.function(cc, icacheprobe.PairKernel), r.function(oc, icacheprobe.PairKernel)
		passes := max(16, *workFlag/2/(na+nb))
		name := fmt.Sprintf("%d+%d", kb[0], kb[1])

		// run launches fn in mode on class 0's context and, if other is
		// not negative, kernel C on class other's (on a second stream
		// when other is 0). It returns fn's per-pass median over its
		// blocks, with aux the percentage of fn's timed span during which
		// C's was also running.
		run := func(fn driver.Function, mode, other int) pass {
			t.Helper()
			g := parts[0]
			wp, wo := make([]uint64, r.out.Len()), make([]uint64, out2.Len())
			err := r.dev.WithContext(func() error {
				if err := r.pairOn(fn, g, 0, r.out, mode, passes); err != nil {
					return err
				}
				if other >= 0 {
					h, si := parts[other], 0
					if other == 0 {
						si = 1
					}
					if err := r.pairOn(c, h, si, out2, icacheprobe.ModeA, passes); err != nil {
						return err
					}
					if err := h.streams[si].Synchronize(); err != nil {
						return err
					}
				}
				if err := g.streams[0].Synchronize(); err != nil {
					return err
				}
				if err := r.out.CopyToHost(wp); err != nil {
					return err
				}
				return out2.CopyToHost(wo)
			})
			if err != nil {
				t.Fatal(err)
			}
			var x pass
			var ns []float64
			seen := make(map[uint64]bool)
			var t0, t1 uint64
			for blk := range g.sms {
				v := wp[icacheprobe.OutWords*blk:]
				ns = append(ns, float64(v[0])/float64(passes))
				seen[v[2]] = true
				x.states = append(x.states, v[3])
				if sm := int(v[2]) - 1; class(sm) != 0 {
					t.Fatalf("%s: a block of the class 0 context ran on SM %d", name, sm)
				}
				if blk == 0 || v[4] > t0 {
					t0 = v[4]
				}
				if blk == 0 || v[5] < t1 {
					t1 = v[5]
				}
			}
			x.ns, x.lo, x.hi, x.sms = median(ns), slices.Min(ns), slices.Max(ns), len(seen)
			if other >= 0 {
				// The span every block of fn was timing, against the
				// span every block of C was.
				var u0, u1 uint64
				for blk := range parts[other].sms {
					v := wo[icacheprobe.OutWords*blk:]
					if sm := int(v[2]) - 1; class(sm) != other {
						t.Fatalf("%s: a block of the class %d context ran on SM %d", name, other, sm)
					}
					if blk == 0 || v[4] > u0 {
						u0 = v[4]
					}
					if blk == 0 || v[5] < u1 {
						u1 = v[5]
					}
				}
				if lo, hi := max(t0, u0), min(t1, u1); hi > lo && t1 > t0 {
					x.aux = 100 * float64(hi-lo) / float64(t1-t0)
				}
			}
			return x
		}
		note := fmt.Sprintf("warps=%d passes=%d stmts=%d+%d class=(sm>>%d)%%%d partition_sms=%d aux_is_overlap_percent", *warpsFlag, passes, na, nb, shift, mod, len(parts[0].sms))
		mk := func(suffix string, bytes int, sha string, null bool, run func() pass) arm {
			return arm{name: name + suffix, null: null, bytes: bytes, sha: sha, note: note, run: run}
		}
		arms := []arm{
			mk("/A-alone", pbytes, psha, false, func() pass { return run(p, icacheprobe.ModeA, -1) }),
			mk("/A-with-B-same-class", pbytes, psha, false, func() pass { return run(p, icacheprobe.ModeA, 0) }),
		}
		null := icacheprobe.Comparison{Null: name + "/null", NullOf: name + "/A-alone", Controls: []string{name + "/A-alone"}}
		null.Arm = name + "/A-with-B-same-class"
		cmps = append(cmps, null)
		for other := 1; other < mod; other++ {
			suffix := fmt.Sprintf("/A-with-B-class-%d", other)
			arms = append(arms, mk(suffix, pbytes, psha, false, func() pass { return run(p, icacheprobe.ModeA, other) }))
			null.Arm = name + suffix
			cmps = append(cmps, null)
		}
		arms = append(arms,
			mk("/one-kernel-alt", obytes, osha, false, func() pass { return run(o, icacheprobe.ModeBoth, -1) }),
			mk("/one-kernel-A", obytes, osha, false, func() pass { return run(o, icacheprobe.ModeA, -1) }),
			mk("/one-kernel-B", obytes, osha, false, func() pass { return run(o, icacheprobe.ModeB, -1) }),
			mk("/null", pbytes, psha, true, func() pass { return run(p, icacheprobe.ModeA, -1) }),
		)
		samples := r.abba("P1g", log, arms, *samplesFlag)
		all = append(all, samples...)
		overlap := make(map[string][]float64)
		for _, s := range samples {
			var v float64
			if i := strings.Index(s.Note, " aux="); i >= 0 {
				fmt.Sscanf(s.Note[i:], " aux=%f", &v)
			}
			overlap[s.Arm] = append(overlap[s.Arm], v)
		}
		for _, a := range arms {
			if strings.Contains(a.name, "-with-B-") {
				v := overlap[a.name]
				t.Logf("%s: kernel B was running during %.0f%% (least %.0f%%) of kernel A's timed span", a.name, median(v), slices.Min(v))
				if median(v) < 80 {
					t.Errorf("%s: the two kernels did not run together", a.name)
				}
			}
		}
		t.Logf("%s: kernels of %d and %d code bytes, one of %d", name, pbytes, cbytes, obytes)
		null.Arm, null.Controls = name+"/one-kernel-alt", []string{name + "/one-kernel-A", name + "/one-kernel-B"}
		cmps = append(cmps, null)
	}
	var b strings.Builder
	if err := icacheprobe.Report(&b, all, cmps); err != nil {
		t.Fatal(err)
	}
	t.Logf("P1g, device ns per pass:\n%s", b.String())
}
