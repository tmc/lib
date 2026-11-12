package icacheprobe_test

import (
	"crypto/sha256"
	"flag"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/icacheprobe"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

var (
	outFlag     = flag.String("icache.out", "", "write samples to this new JSONL `file`")
	pairsFlag   = flag.String("icache.pairs", "16+32,8+8,16+16,32+32,48+48,64+64,96+96,100+100,128+128,192+192,256+256,20+100", "block size pairs A+B, in KB of machine code")
	samplesFlag = flag.Int("icache.samples", 12, "timed samples per arm (even)")
	workFlag    = flag.Int("icache.work", 4_000_000, "statements per launch of the alternating arm")
	warpsFlag   = flag.Int("icache.warps", 4, "warps per block")
)

const (
	maxBlocksPerSM = 4
	warmPasses     = 2
	warmLaunches   = 2
	seed           = 0x1234567
)

// timerSource measures the step of %globaltimer: thread 0 reads it n times
// and reports the smallest change it saw, how many changes, and the span.
const timerSource = `
extern "C" __global__ void icache_timer_step(unsigned long long* out, int n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned long long first, prev, t, step = ~0ull, changes = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(first));
    prev = t = first;
    for (int i = 0; i < n; ++i) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t != prev) {
            if (t - prev < step) step = t - prev;
            ++changes;
            prev = t;
        }
    }
    out[0] = step; out[1] = changes; out[2] = t - first;
}`

// A rig holds what every launch needs.
type rig struct {
	t       *testing.T
	dev     *cuda.Device
	stream  *cuda.Stream
	sms     int
	out     cudamem.Slice[uint64]
	driver  string
	toolkit string
}

func newRig(t *testing.T) *rig {
	dev := cudatest.Require(t)
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	sms, err := dev.MultiprocessorCount()
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(stream.Close) })
	out, err := cudamem.Alloc[uint64](dev, maxBlocksPerSM*sms*icacheprobe.OutWords)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(out.Free) })
	r := &rig{t: t, dev: dev, stream: stream, sms: sms, out: out}
	if v, err := driver.DriverGetVersion(); err == nil {
		r.driver = fmt.Sprintf("cuda %d", v)
	}
	if b, err := os.ReadFile("/proc/driver/nvidia/version"); err == nil {
		line, _, _ := strings.Cut(string(b), "\n")
		r.driver += "; " + strings.Join(strings.Fields(line), " ")
	}
	if major, minor, err := nvrtc.Version(); err == nil {
		r.toolkit = fmt.Sprintf("nvrtc %d.%d", major, minor)
	}
	t.Logf("device %s, %d SMs, driver %q, toolkit %q", name, sms, r.driver, r.toolkit)
	return r
}

// launch runs fn on grid blocks of threads threads and returns the output
// words.
func (r *rig) launch(fn driver.Function, grid, threads int, args ...any) []uint64 {
	r.t.Helper()
	err := cudalaunch.Kernel(fn).Grid(uint32(grid), 1, 1).Block(uint32(threads), 1, 1).On(r.stream).
		Launch(append([]any{r.out}, args...)...)
	if err != nil {
		r.t.Fatal(err)
	}
	if err := r.stream.Synchronize(nil); err != nil {
		r.t.Fatal(err)
	}
	got := make([]uint64, r.out.Len())
	if err := r.out.CopyToHost(got); err != nil {
		r.t.Fatal(err)
	}
	return got
}

// A pass is one launch's result: medians over the SMs, per pass.
type pass struct {
	ns, lo, hi float64 // median, least and greatest ns per pass over the blocks
	aux        float64 // median of the second output word per pass
	sms        int     // distinct SMs the blocks ran on
	states     []uint64
}

// timed launches fn on one block per SM and divides its times by passes.
func (r *rig) timed(fn driver.Function, threads, passes int, args ...any) pass {
	r.t.Helper()
	w := r.launch(fn, r.sms, threads, args...)
	var ns, aux []float64
	var p pass
	seen := make(map[uint64]bool)
	for b := range r.sms {
		ns = append(ns, float64(w[icacheprobe.OutWords*b])/float64(passes))
		aux = append(aux, float64(w[icacheprobe.OutWords*b+1])/float64(passes))
		seen[w[icacheprobe.OutWords*b+2]] = true
		p.states = append(p.states, w[icacheprobe.OutWords*b+3])
	}
	slices.Sort(ns)
	slices.Sort(aux)
	p.ns, p.lo, p.hi, p.aux, p.sms = ns[len(ns)/2], ns[0], ns[len(ns)-1], aux[len(aux)/2], len(seen)
	return p
}

func (r *rig) pair(fn driver.Function, mode, passes int) pass {
	r.t.Helper()
	return r.timed(fn, 32**warpsFlag, passes, uint32(seed), int32(mode), int32(warmPasses), int32(passes), int32(0), int32(0), int32(0))
}

// split runs the pair kernel in a split mode and returns, as ns, the sum
// of the per-pass medians of the SMs that ran A and of those that ran B:
// what one pass of each costs when no SM executes both. lo and hi are
// the two medians. It checks each block's state against Go.
func (r *rig) split(fn driver.Function, a, b icacheprobe.Block, mode, passes int) pass {
	r.t.Helper()
	w := r.launch(fn, r.sms, 32**warpsFlag, uint32(seed), int32(mode), int32(warmPasses), int32(passes), int32(0), int32(0), int32(0))
	var half [2][]float64
	var p pass
	seen := make(map[uint64]bool)
	for blk := range r.sms {
		m := icacheprobe.SplitMode(mode, int(w[icacheprobe.OutWords*blk+2])-1, r.sms)
		half[m-icacheprobe.ModeA] = append(half[m-icacheprobe.ModeA], float64(w[icacheprobe.OutWords*blk])/float64(passes))
		seen[w[icacheprobe.OutWords*blk+2]] = true
		if want := icacheprobe.State(a, b, seed, blk, m, warmPasses+passes); w[icacheprobe.OutWords*blk+3] != want {
			r.t.Fatalf("split mode %d: block %d on SM %d state %#x, want %#x", mode, blk, w[icacheprobe.OutWords*blk+2]-1, w[icacheprobe.OutWords*blk+3], want)
		}
	}
	if len(seen) != r.sms || len(half[0]) != len(half[1]) {
		r.t.Fatalf("split mode %d: %d blocks ran A and %d ran B on %d distinct SMs", mode, len(half[0]), len(half[1]), len(seen))
	}
	slices.Sort(half[0])
	slices.Sort(half[1])
	p.lo, p.hi = half[0][len(half[0])/2], half[1][len(half[1])/2]
	p.ns, p.sms = p.lo+p.hi, len(seen)
	return p
}

// An arm is one thing to time.
type arm struct {
	name  string
	null  bool
	bytes int    // code bytes the arm runs through each pass
	sha   string // of its CUBIN
	note  string
	run   func() pass
	check func(p pass) // called on the last warmup launch
}

// abba warms each arm up, then takes samples of each in an order that
// reverses every round, writing them to log if it is not nil. An arm's
// result must not change between launches.
func (r *rig) abba(probe string, log *icacheprobe.Log, arms []arm, samples int) []icacheprobe.Sample {
	r.t.Helper()
	states := make([][]uint64, len(arms))
	for j, a := range arms {
		var p pass
		for range warmLaunches {
			p = a.run()
		}
		if a.check != nil {
			a.check(p)
		}
		states[j] = p.states
	}
	var out []icacheprobe.Sample
	order := make([]int, len(arms))
	for j := range order {
		order[j] = j
	}
	for round := range samples {
		if round > 0 {
			slices.Reverse(order)
		}
		for _, j := range order {
			a := arms[j]
			p := a.run()
			if !slices.Equal(p.states, states[j]) {
				r.t.Fatalf("%s: result changed between launches", a.name)
			}
			s := icacheprobe.Sample{
				Probe: probe, Arm: a.name, Null: a.null, Sample: round, NS: p.ns,
				Unit: "device ns per pass", SMs: r.sms, CodeBytes: a.bytes,
				CubinSHA256: a.sha, Driver: r.driver, Toolkit: r.toolkit,
				Note: fmt.Sprintf("%s distinct_sms=%d sm_min_ns=%.1f sm_max_ns=%.1f aux=%.1f", a.note, p.sms, p.lo, p.hi, p.aux),
			}
			out = append(out, s)
			if log != nil {
				if err := log.Write(s); err != nil {
					r.t.Fatal(err)
				}
			}
		}
	}
	return out
}

// openLog creates the file -icache.out names, if any.
func openLog(t *testing.T) *icacheprobe.Log {
	if *outFlag == "" {
		return nil
	}
	log, err := icacheprobe.Create(*outFlag)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { log.Close() })
	return log
}

// build compiles src and returns it with the kernel's code bytes and the
// CUBIN's hash.
func (r *rig) build(src, kernel string) (*nvrtcx.CompiledModule, int, string) {
	r.t.Helper()
	c, err := nvrtcx.Compile(src, nvrtcx.WithDeviceArch(r.dev), nvrtcx.WithNoCache(), nvrtcx.WithNoLineInfo())
	if err != nil {
		r.t.Fatal(err)
	}
	n, err := icacheprobe.CodeBytes(c.CUBIN(), kernel)
	if err != nil {
		r.t.Fatal(err)
	}
	return c, n, fmt.Sprintf("%x", sha256.Sum256(c.CUBIN()))
}

// function loads c and returns its kernel.
func (r *rig) function(c *nvrtcx.CompiledModule, kernel string) driver.Function {
	r.t.Helper()
	mod, err := c.Load(r.dev)
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(mod.Close) })
	fn, err := mod.Function(kernel)
	if err != nil {
		r.t.Fatal(err)
	}
	return fn
}

// perStatement calibrates the machine-code bytes of one block statement
// and of the pair kernel around its blocks.
func (r *rig) perStatement() (skeleton int, perStmt float64) {
	r.t.Helper()
	_, skeleton, _ = r.build(icacheprobe.PairSource(icacheprobe.NewBlock(1, 0), icacheprobe.NewBlock(2, 0)), icacheprobe.PairKernel)
	_, cal, _ := r.build(icacheprobe.PairSource(icacheprobe.NewBlock(1, 1000), icacheprobe.NewBlock(2, 1000)), icacheprobe.PairKernel)
	perStmt = float64(cal-skeleton) / 2000
	r.t.Logf("code bytes from the .text.%s section: %d with empty blocks, %d with 2x1000 statements: %.2f bytes per statement", icacheprobe.PairKernel, skeleton, cal, perStmt)
	return skeleton, perStmt
}

func parsePairs(t *testing.T, s string) [][2]int {
	var out [][2]int
	for _, f := range strings.Split(s, ",") {
		a, b, ok := strings.Cut(f, "+")
		x, err1 := strconv.Atoi(a)
		y, err2 := strconv.Atoi(b)
		if !ok || err1 != nil || err2 != nil || x <= 0 || y <= 0 {
			t.Fatalf("bad pair %q", f)
		}
		out = append(out, [2]int{x, y})
	}
	return out
}

// TestSizeKnee is probe P1. For each pair of block sizes it times block A
// alone, block B alone, and A and B alternating, all from one CUBIN, and
// reports whether alternating costs more than the two alone. The pair
// whose B is twice its A is the instrument's control: B alone must take
// twice as long as A alone.
func TestSizeKnee(t *testing.T) {
	r := newRig(t)
	tc, _, _ := r.build(timerSource, "icache_timer_step")
	tfn := r.function(tc, "icache_timer_step")
	w := r.launch(tfn, 1, 32, int32(100000))
	t.Logf("%%globaltimer: smallest step %d ns, %d steps in %d ns of 100000 reads", w[0], w[1], w[2])
	skeleton, perStmt := r.perStatement()
	log := openLog(t)

	var all []icacheprobe.Sample
	var cmps []icacheprobe.Comparison
	type row struct {
		name           string
		bytesA, bytesB int
		stmts          [2]int
	}
	var rows []row
	for i, kb := range parsePairs(t, *pairsFlag) {
		na, nb := int(float64(kb[0])*1024/perStmt), int(float64(kb[1])*1024/perStmt)
		a, b := icacheprobe.NewBlock(uint64(2*i+1), na), icacheprobe.NewBlock(uint64(2*i+2), nb)
		start := time.Now()
		compiled, total, sha := r.build(icacheprobe.PairSource(a, b), icacheprobe.PairKernel)
		got := float64(total-skeleton) / float64(na+nb)
		if got < 0.95*perStmt || got > 1.05*perStmt {
			t.Fatalf("pair %d+%d: %.2f code bytes per statement, calibration said %.2f: the blocks were merged or copied", kb[0], kb[1], got, perStmt)
		}
		bytesA := int(float64(total-skeleton) * float64(na) / float64(na+nb))
		bytesB := total - skeleton - bytesA
		fn := r.function(compiled, icacheprobe.PairKernel)
		passes := max(16, *workFlag/(na+nb))
		name := fmt.Sprintf("%d+%d", kb[0], kb[1])
		t.Logf("pair %s: %d+%d statements, kernel %d code bytes (A %d, B %d), %d passes, compiled in %v", name, na, nb, total, bytesA, bytesB, passes, time.Since(start).Round(time.Millisecond))

		note := fmt.Sprintf("warps=%d passes=%d stmts=%d+%d kernel_bytes=%d aux=cycles", *warpsFlag, passes, na, nb, total)
		mk := func(suffix string, mode, bytes int, null bool) arm {
			return arm{
				name: name + suffix, null: null, bytes: bytes, sha: sha, note: note,
				run: func() pass { return r.pair(fn, mode, passes) },
				check: func(p pass) {
					for blk, s := range p.states {
						if want := icacheprobe.State(a, b, seed, blk, mode, warmPasses+passes); s != want {
							t.Fatalf("%s%s: block %d state %#x, want %#x", name, suffix, blk, s, want)
						}
					}
				},
			}
		}
		// The split arms have the alternating arm's kernel and code
		// bytes, but each SM executes only A or only B. Their sm_min_ns
		// and sm_max_ns are the A SMs' and the B SMs' medians.
		split := func(suffix string, mode int) arm {
			return arm{
				name: name + suffix, bytes: bytesA + bytesB, sha: sha, note: note,
				run: func() pass { return r.split(fn, a, b, mode, passes) },
			}
		}
		all = append(all, r.abba("P1", log, []arm{
			mk("/soloA", icacheprobe.ModeA, bytesA, false),
			mk("/soloB", icacheprobe.ModeB, bytesB, false),
			mk("/alt", icacheprobe.ModeBoth, bytesA+bytesB, false),
			split("/split-odd", icacheprobe.ModeSplitOdd),
			split("/split-bit1", icacheprobe.ModeSplitBit1),
			split("/split-half", icacheprobe.ModeSplitHalf),
			mk("/null", icacheprobe.ModeA, bytesA, true),
		}, *samplesFlag)...)
		solos := []string{name + "/soloA", name + "/soloB"}
		for _, arm := range []string{"/alt", "/split-odd", "/split-bit1", "/split-half"} {
			cmps = append(cmps, icacheprobe.Comparison{Arm: name + arm, Controls: solos, Null: name + "/null", NullOf: name + "/soloA"})
		}
		rows = append(rows, row{name, bytesA, bytesB, [2]int{na, nb}})
	}

	var b strings.Builder
	if err := icacheprobe.Report(&b, all, cmps); err != nil {
		t.Fatal(err)
	}
	t.Logf("P1, device ns per pass:\n%s", b.String())

	st := icacheprobe.Summarize(all)
	b.Reset()
	fmt.Fprintf(&b, "%-10s %10s %10s %12s %12s %10s\n", "pair", "A bytes", "B bytes", "A ns/KB", "B ns/KB", "B/A time")
	for _, row := range rows {
		sa, sb := st[row.name+"/soloA"].Median, st[row.name+"/soloB"].Median
		fmt.Fprintf(&b, "%-10s %10d %10d %12.2f %12.2f %10.3f\n", row.name, row.bytesA, row.bytesB, sa/float64(row.bytesA)*1024, sb/float64(row.bytesB)*1024, sb/sa)
		// The instrument's control: twice the statements, twice the time.
		if ratio := float64(row.stmts[1]) / float64(row.stmts[0]); ratio > 1.9 && ratio < 2.1 {
			if got := sb / sa; got < 0.9*ratio || got > 1.1*ratio {
				t.Logf("control %s off by more than 10%%: B has %.2fx the statements of A but takes %.2fx the time", row.name, ratio, got)
			}
		}
	}
	t.Logf("solo time per KB of code:\n%s", b.String())
}
