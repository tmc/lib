package icacheprobe_test

import (
	"flag"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/icacheprobe"
)

var (
	launchSizes = flag.String("icache.launch", "1,2,4,8,16,32,64", "kernel sizes for the launch probe, in KB")
	coSizes     = flag.String("icache.co", "20+20,48+48,80+80", "block size pairs for two co-resident kernels, in KB")
)

// stampSource writes the time one thread ran at.
const stampSource = `
extern "C" __global__ void icache_stamp(unsigned long long* out) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = t;
}`

// A launched is one launch of a pair kernel after a stamp kernel on the
// same stream, in device nanoseconds.
type launched struct {
	gap    float64 // stamp to the first block's first pass
	first  float64 // median over the blocks of the timed passes
	span   float64 // stamp to the last block's end
	states []uint64
}

// TestLaunchFetch is the launch-level arm of probe P2: what one launch of
// a small kernel costs when its code is no longer where the last launch
// left it. A one-thread kernel stamps the time, and the kernel under test,
// launched right behind it on the same stream, stamps the start and end of
// its single pass on every SM. Three numbers come out: the gap from the
// stamp to the first pass, the pass itself, and their sum over all SMs,
// the span. The states are warm (the kernel ran just before), SM-cold
// (a 256 KB kernel ran on every SM in between), and L2-cold (that, then a
// sweep of 256 MB of data). The known answer is the warm pass, which
// must equal a steady pass of the same launch.
func TestLaunchFetch(t *testing.T) {
	r := newRig(t)
	_, perStmt := r.perStatement()
	log := openLog(t)
	const sweepBytes = 256 << 20
	buf, err := cudamem.Alloc[uint32](r.dev, sweepBytes/4)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.dev.WithContext(buf.Free) })
	mark, err := cudamem.Alloc[uint64](r.dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.dev.WithContext(mark.Free) })
	sc, _, _ := r.build(sweepSource, "icache_sweep")
	sweep := r.function(sc, "icache_sweep")
	mc, _, _ := r.build(stampSource, "icache_stamp")
	stamp := r.function(mc, "icache_stamp")
	none := icacheprobe.NewBlock(1, 0)
	bc, _, _ := r.build(icacheprobe.PairSource(icacheprobe.NewBlock(702, int(256*1024/perStmt)), none), icacheprobe.PairKernel)
	big := r.function(bc, icacheprobe.PairKernel)

	// one stamps, launches fn for one pass after warm untimed ones, and
	// reads both back.
	one := func(fn driver.Function, warm int) launched {
		t.Helper()
		if err := cudalaunch.Kernel(stamp).Grid(1, 1, 1).Block(32, 1, 1).On(r.stream).Launch(mark); err != nil {
			t.Fatal(err)
		}
		w := r.launch(fn, r.sms, 32**warpsFlag, uint32(seed), int32(icacheprobe.ModeA), int32(warm), int32(1), int32(0), int32(0), int32(0))
		m := make([]uint64, 1)
		if err := mark.CopyToHost(m); err != nil {
			t.Fatal(err)
		}
		var l launched
		var first []float64
		var start, end uint64
		for blk := range r.sms {
			o := w[icacheprobe.OutWords*blk:]
			first = append(first, float64(o[0]))
			if blk == 0 || o[4] < start {
				start = o[4]
			}
			end = max(end, o[5])
			l.states = append(l.states, o[3])
		}
		l.gap, l.first, l.span = float64(start-m[0]), median(first), float64(end-m[0])
		return l
	}

	states := []struct {
		name string
		prep func(fn driver.Function)
	}{
		{"warm", func(fn driver.Function) {}},
		{"sm-cold", func(fn driver.Function) { r.pair(big, icacheprobe.ModeA, 1) }},
		{"l2-cold", func(fn driver.Function) {
			r.pair(big, icacheprobe.ModeA, 1)
			r.launch(sweep, r.sms, 128, buf, uint64(sweepBytes/4))
		}},
		{"sweep-only", func(fn driver.Function) { r.launch(sweep, r.sms, 128, buf, uint64(sweepBytes/4)) }},
		{"null", func(fn driver.Function) {}},
	}
	metrics := []string{"gap", "first", "span"}
	var all []icacheprobe.Sample
	var kbs []float64
	added := make(map[string][]float64) // state/metric -> added ns over warm, by size
	for i, f := range strings.Split(*launchSizes, ",") {
		kb, err := strconv.Atoi(f)
		if err != nil {
			t.Fatal(err)
		}
		x := icacheprobe.NewBlock(uint64(710+i), int(float64(kb)*1024/perStmt))
		compiled, total, sha := r.build(icacheprobe.PairSource(x, none), icacheprobe.PairKernel)
		fn := r.function(compiled, icacheprobe.PairKernel)
		want := make([]uint64, r.sms)
		for blk := range want {
			want[blk] = icacheprobe.State(x, none, seed, blk, icacheprobe.ModeA, 1)
		}
		// The steady pass: the third of one launch, and the average of many.
		steady := r.pair(fn, icacheprobe.ModeA, 2000).ns
		var third []float64
		for range 2 * *samplesFlag {
			third = append(third, one(fn, warmPasses).first)
		}
		run := func(prep func(driver.Function)) launched {
			one(fn, 0) // every state starts from the kernel having just run
			prep(fn)
			l := one(fn, 0)
			if !slices.Equal(l.states, want) {
				t.Fatalf("x%d: wrong result", kb)
			}
			return l
		}
		for _, s := range states {
			for range warmLaunches {
				run(s.prep)
			}
		}
		by := make(map[string][]float64)
		order := make([]int, len(states))
		for j := range order {
			order[j] = j
		}
		for round := range *samplesFlag {
			if round > 0 {
				slices.Reverse(order)
			}
			for _, j := range order {
				s := states[j]
				l := run(s.prep)
				for k, v := range []float64{l.gap, l.first, l.span} {
					arm := fmt.Sprintf("x%d/%s/%s", kb, s.name, metrics[k])
					by[s.name+"/"+metrics[k]] = append(by[s.name+"/"+metrics[k]], v)
					smp := icacheprobe.Sample{
						Probe: "P2L", Arm: arm, Null: s.name == "null", Sample: round, NS: v,
						Unit: "device ns of one launch", SMs: r.sms, CodeBytes: total,
						CubinSHA256: sha, Driver: r.driver, Toolkit: r.toolkit,
						Note: fmt.Sprintf("warps=%d stmts=%d steady_ns=%.1f", *warpsFlag, x.Len(), steady),
					}
					all = append(all, smp)
					if log != nil {
						if err := log.Write(smp); err != nil {
							t.Fatal(err)
						}
					}
				}
			}
		}
		kbs = append(kbs, float64(total)/1024)
		var b strings.Builder
		fmt.Fprintf(&b, "x%d, kernel %d code bytes: steady pass %.1f ns averaged over 2000, %.1f as the third pass of a launch (median of %d)\n", kb, total, steady, median(third), len(third))
		fmt.Fprintf(&b, "  %-11s %21s %21s %21s\n", "state", "gap (min..max)", "first pass", "span")
		for _, s := range states {
			fmt.Fprintf(&b, "  %-11s", s.name)
			for _, m := range metrics {
				v := by[s.name+"/"+m]
				fmt.Fprintf(&b, " %7.0f (%5.0f..%5.0f)", median(v), slices.Min(v), slices.Max(v))
				added[s.name+"/"+m] = append(added[s.name+"/"+m], median(v)-median(by["warm/"+m]))
			}
			b.WriteString("\n")
		}
		t.Log(b.String())
	}
	var b strings.Builder
	fmt.Fprintf(&b, "added ns per launch over warm, against kernel KB (%v), fitted as intercept + slope*KB:\n", kbs)
	for _, s := range states[1:] {
		for _, m := range metrics {
			v := added[s.name+"/"+m]
			a, slope, rms := icacheprobe.Fit(kbs, v)
			fmt.Fprintf(&b, "  %-11s %-6s %8.0f ns + %7.1f ns/KB, residual rms %6.0f ns; by size %.0f\n", s.name, m, a, slope, rms, v)
		}
	}
	t.Log(b.String())
}

// TestCoResident asks whether two kernels resident on an SM together add
// their code. Kernel P runs block A and releases its dependents at entry;
// kernel C, launched behind it as a programmatic dependent, runs block B.
// Each is timed with the other resident and alone, and both are compared
// with one kernel that alternates A and B. Run it with -icache.warps 2 so
// that the two together fill no more of an SM than the other probes do.
func TestCoResident(t *testing.T) {
	r := newRig(t)
	_, perStmt := r.perStatement()
	log := openLog(t)
	out2, err := cudamem.Alloc[uint64](r.dev, r.sms*icacheprobe.OutWords)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.dev.WithContext(out2.Free) })
	var pdl driver.LaunchAttribute
	pdl.Id = driver.LaunchAttributeProgrammaticStreamSerialization
	*pdl.Value.ProgrammaticStreamSerializationAllowed() = 1
	none := icacheprobe.NewBlock(1, 0)

	var all []icacheprobe.Sample
	var cmps []icacheprobe.Comparison
	for i, kb := range parsePairs(t, *coSizes) {
		na, nb := int(float64(kb[0])*1024/perStmt), int(float64(kb[1])*1024/perStmt)
		a, b := icacheprobe.NewBlock(uint64(2*i+801), na), icacheprobe.NewBlock(uint64(2*i+802), nb)
		pc, pbytes, psha := r.build(icacheprobe.PairSource(a, none), icacheprobe.PairKernel)
		cc, cbytes, csha := r.build(icacheprobe.PairSource(b, none), icacheprobe.PairKernel)
		oc, obytes, osha := r.build(icacheprobe.PairSource(a, b), icacheprobe.PairKernel)
		p, c, o := r.function(pc, icacheprobe.PairKernel), r.function(cc, icacheprobe.PairKernel), r.function(oc, icacheprobe.PairKernel)
		passes := max(16, *workFlag/2/(na+nb))
		name := fmt.Sprintf("%d+%d", kb[0], kb[1])

		// both launches P then C, C as a dependent if dependent is set,
		// and returns P's and C's per-pass medians and the fraction of
		// SMs on which C started before P ended.
		overlap := make(map[bool]float64)
		both := func(dependent bool) (pass, pass) {
			t.Helper()
			mode := icacheprobe.ModeA
			l := cudalaunch.Kernel(c).Grid(uint32(r.sms), 1, 1).Block(uint32(32**warpsFlag), 1, 1).On(r.stream)
			if dependent {
				mode |= icacheprobe.ModePDL
				l = l.WithAttrs(pdl)
			}
			err := cudalaunch.Kernel(p).Grid(uint32(r.sms), 1, 1).Block(uint32(32**warpsFlag), 1, 1).On(r.stream).
				Launch(r.out, uint32(seed), int32(mode), int32(warmPasses), int32(passes), int32(0), int32(0), int32(0))
			if err != nil {
				t.Fatal(err)
			}
			if err := l.Launch(out2, uint32(seed), int32(icacheprobe.ModeA), int32(warmPasses), int32(passes), int32(0), int32(0), int32(0)); err != nil {
				t.Fatal(err)
			}
			if err := r.stream.Synchronize(nil); err != nil {
				t.Fatal(err)
			}
			wp, wc := make([]uint64, r.out.Len()), make([]uint64, out2.Len())
			if err := r.out.CopyToHost(wp); err != nil {
				t.Fatal(err)
			}
			if err := out2.CopyToHost(wc); err != nil {
				t.Fatal(err)
			}
			// When did P end and C start on each SM?
			pEnd, cStart := make(map[uint64]uint64), make(map[uint64]uint64)
			var pp, cp pass
			var pns, cns []float64
			for blk := range r.sms {
				x, y := wp[icacheprobe.OutWords*blk:], wc[icacheprobe.OutWords*blk:]
				pEnd[x[2]], cStart[y[2]] = x[5], y[4]
				pns, cns = append(pns, float64(x[0])/float64(passes)), append(cns, float64(y[0])/float64(passes))
				pp.states, cp.states = append(pp.states, x[3]), append(cp.states, y[3])
			}
			n := 0
			for sm, end := range pEnd {
				if start, ok := cStart[sm]; ok && start < end {
					n++
				}
			}
			overlap[dependent] = float64(n) / float64(r.sms)
			pp.ns, pp.lo, pp.hi, pp.sms = median(pns), slices.Min(pns), slices.Max(pns), len(pEnd)
			cp.ns, cp.lo, cp.hi, cp.sms = median(cns), slices.Min(cns), slices.Max(cns), len(cStart)
			return pp, cp
		}
		note := fmt.Sprintf("warps=%d passes=%d stmts=%d+%d", *warpsFlag, passes, na, nb)
		mk := func(suffix string, bytes int, sha string, null bool, run func() pass) arm {
			return arm{name: name + suffix, null: null, bytes: bytes, sha: sha, note: note, run: run}
		}
		all = append(all, r.abba("P1c", log, []arm{
			mk("/P-alone", pbytes, psha, false, func() pass { x, _ := both(false); return x }),
			mk("/C-alone", cbytes, csha, false, func() pass { _, y := both(false); return y }),
			mk("/P-coresident", pbytes, psha, false, func() pass { x, _ := both(true); return x }),
			mk("/C-coresident", cbytes, csha, false, func() pass { _, y := both(true); return y }),
			mk("/one-kernel-alt", obytes, osha, false, func() pass { return r.pair(o, icacheprobe.ModeBoth, passes) }),
			mk("/one-kernel-A", obytes, osha, false, func() pass { return r.pair(o, icacheprobe.ModeA, passes) }),
			mk("/one-kernel-B", obytes, osha, false, func() pass { return r.pair(o, icacheprobe.ModeB, passes) }),
			mk("/null", pbytes, psha, true, func() pass { x, _ := both(false); return x }),
		}, *samplesFlag)...)
		t.Logf("%s: kernels of %d and %d code bytes, one of %d; C started before P ended on %.0f%% of SMs as a dependent, %.0f%% launched ordinarily",
			name, pbytes, cbytes, obytes, 100*overlap[true], 100*overlap[false])
		if overlap[true] < 0.9 {
			t.Errorf("%s: the dependent kernel was not resident with its producer", name)
		}
		null := icacheprobe.Comparison{Null: name + "/null", NullOf: name + "/P-alone"}
		for _, c := range [][2]string{{"/P-coresident", "/P-alone"}, {"/C-coresident", "/C-alone"}} {
			null.Arm, null.Controls = name+c[0], []string{name + c[1]}
			cmps = append(cmps, null)
		}
		null.Arm, null.Controls = name+"/one-kernel-alt", []string{name + "/one-kernel-A", name + "/one-kernel-B"}
		cmps = append(cmps, null)
	}
	var b strings.Builder
	if err := icacheprobe.Report(&b, all, cmps); err != nil {
		t.Fatal(err)
	}
	t.Logf("P1c, device ns per pass:\n%s", b.String())
}
