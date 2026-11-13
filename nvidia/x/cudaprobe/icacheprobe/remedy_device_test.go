package icacheprobe_test

import (
	"bytes"
	"flag"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/icacheprobe"
	"github.com/tmc/lib/nvidia/x/elfinspect"
)

var (
	dryFlag     = flag.String("icache.dry", "4,16,64", "sizes of the block to dry-run, in KB")
	disturbFlag = flag.Int("icache.disturb", 192, "size of the block that evicts it, in KB")
	loopAFlag   = flag.Int("icache.loopA", 112, "size of the block the loop is placed after, in KB")
)

// TestDryPass is probe P2(b). A block x runs once per repetition, after a
// block large enough to push it out of the instruction cache. It times
// that real pass cold, and after a dry pass of the same instructions.
// The known answer is the arm without the evicting block, where x stays
// cached: the cold pass must be slower than that one.
func TestDryPass(t *testing.T) {
	r := newRig(t)
	skeleton, perStmt := r.perStatement()
	_, drySkeleton, _ := r.build(icacheprobe.DrySource(icacheprobe.NewBlock(1, 0), icacheprobe.NewBlock(2, 0)), icacheprobe.DryKernel)
	log := openLog(t)
	nd := int(float64(*disturbFlag) * 1024 / perStmt)
	d := icacheprobe.NewBlock(101, nd)
	const reps = 400

	var all []icacheprobe.Sample
	var cmps []icacheprobe.Comparison
	for i, f := range strings.Split(*dryFlag, ",") {
		kb, err := strconv.Atoi(f)
		if err != nil {
			t.Fatal(err)
		}
		nx := int(float64(kb) * 1024 / perStmt)
		x := icacheprobe.NewBlock(uint64(200+i), nx)
		compiled, total, sha := r.build(icacheprobe.DrySource(d, x), icacheprobe.DryKernel)
		// One copy of x: an unrolled two-pass loop would hold two.
		if got := float64(total-drySkeleton) / float64(nd+nx); got < 0.95*perStmt || got > 1.05*perStmt {
			t.Fatalf("x=%dKB: %.2f code bytes per statement, calibration said %.2f: x was copied", kb, got, perStmt)
		}
		fn := r.function(compiled, icacheprobe.DryKernel)
		name := fmt.Sprintf("x%d", kb)
		t.Logf("%s: %d statements after %d, kernel %d code bytes (empty %d, pair skeleton %d)", name, nx, nd, total, drySkeleton, skeleton)
		whole := make(map[string]float64)
		mk := func(suffix string, disturb, first int, null bool) arm {
			mode := icacheprobe.ModeB
			if disturb != 0 {
				mode = icacheprobe.ModeBoth
			}
			return arm{
				name: name + suffix, null: null, bytes: int(float64(nx) * perStmt), sha: sha,
				note: fmt.Sprintf("reps=%d stmts=%d+%d kernel_bytes=%d disturb=%d first=%d aux=whole_kernel_ns_per_rep", reps, nd, nx, total, disturb, first),
				run: func() pass {
					return r.timed(fn, 32**warpsFlag, reps, uint32(seed), int32(disturb), int32(first), int32(1), int32(reps))
				},
				check: func(p pass) {
					whole[suffix] = p.aux
					for blk, s := range p.states {
						if want := icacheprobe.State(d, x, seed, blk, mode, reps); s != want {
							t.Fatalf("%s%s: block %d state %#x, want %#x", name, suffix, blk, s, want)
						}
					}
				},
			}
		}
		all = append(all, r.abba("P2b", log, []arm{
			mk("/cold", 1, 1, false),
			mk("/dry", 1, 0, false),
			mk("/hot", 0, 1, false),
			mk("/hot-dry", 0, 0, false),
			mk("/null", 1, 1, true),
		}, *samplesFlag)...)
		t.Logf("%s: whole kernel ns per repetition: cold %.0f, dry %.0f (the dry pass costs %.0f), hot %.0f, hot-dry %.0f",
			name, whole["/cold"], whole["/dry"], whole["/dry"]-whole["/cold"], whole["/hot"], whole["/hot-dry"])
		if whole["/hot-dry"] < 1.5*whole["/hot"] {
			t.Errorf("%s: the dry pass added %.0f ns to a %.0f ns repetition: it did not run", name, whole["/hot-dry"]-whole["/hot"], whole["/hot"])
		}
		null := name + "/null"
		cmps = append(cmps,
			icacheprobe.Comparison{Arm: name + "/cold", Controls: []string{name + "/hot"}, Null: null, NullOf: name + "/cold"},
			icacheprobe.Comparison{Arm: name + "/dry", Controls: []string{name + "/cold"}, Null: null, NullOf: name + "/cold"},
			icacheprobe.Comparison{Arm: name + "/dry", Controls: []string{name + "/hot"}, Null: null, NullOf: name + "/cold"},
			icacheprobe.Comparison{Arm: name + "/hot-dry", Controls: []string{name + "/hot"}, Null: null, NullOf: name + "/cold"},
		)
	}
	var b strings.Builder
	if err := icacheprobe.Report(&b, all, cmps); err != nil {
		t.Fatal(err)
	}
	t.Logf("P2b, device ns per real pass of x:\n%s", b.String())
}

// TestRolledLoop is probe P3. A loop that carries nothing between its
// iterations is compiled rolled and fully unrolled, and timed alone and
// after a block that leaves the rolled kernel under the instruction cache
// knee of TestSizeKnee. The two must leave identical data.
func TestRolledLoop(t *testing.T) {
	r := newRig(t)
	_, perStmt := r.perStatement()
	log := openLog(t)
	na := int(float64(*loopAFlag) * 1024 / perStmt)
	a, none := icacheprobe.NewBlock(301, na), icacheprobe.NewBlock(301, 0)
	loop := icacheprobe.Loop{Iters: 64, Body: icacheprobe.NewBlock(302, 6)}
	data, err := cudamem.Alloc[uint32](r.dev, r.sms*loop.Iters*icacheprobe.LoopThreads)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.dev.WithContext(data.Free) })

	const alonePasses, kneePasses = 4000, 400
	dumps := make(map[string][]uint32)
	var arms []arm
	bytes := make(map[string]int)
	for _, v := range []struct {
		name     string
		unrolled bool
	}{{"rolled", false}, {"unrolled", true}} {
		loop.Unrolled = v.unrolled
		for _, k := range []struct {
			name   string
			a      icacheprobe.Block
			mode   int
			passes int
			null   bool
		}{
			{"alone/", none, icacheprobe.ModeB, alonePasses, false},
			{"blockA/", a, icacheprobe.ModeA, kneePasses, false},
			{"after-A/", a, icacheprobe.ModeBoth, kneePasses, false},
			{"alone-null/", none, icacheprobe.ModeB, alonePasses, true},
			{"after-A-null/", a, icacheprobe.ModeBoth, kneePasses, true},
		} {
			if k.null && v.unrolled {
				continue
			}
			compiled, total, sha := r.build(icacheprobe.LoopSource(k.a, loop), icacheprobe.LoopKernel)
			fn := r.function(compiled, icacheprobe.LoopKernel)
			name := k.name + v.name
			bytes[name] = total
			n := 0
			if k.mode&icacheprobe.ModeB != 0 {
				n = warmPasses + k.passes
			}
			arms = append(arms, arm{
				name: name, null: k.null, bytes: total, sha: sha,
				note: fmt.Sprintf("passes=%d iters=%d body_stmts=%d stmtsA=%d kernel_bytes=%d mode=%d aux=cycles", k.passes, loop.Iters, loop.Body.Len(), k.a.Len(), total, k.mode),
				run: func() pass {
					return r.timed(fn, icacheprobe.LoopThreads, k.passes, data, uint32(seed), int32(k.mode), int32(warmPasses), int32(k.passes))
				},
				check: func(p pass) {
					got := make([]uint32, data.Len())
					if err := data.CopyToHost(got); err != nil {
						t.Fatal(err)
					}
					dumps[name] = got
					if want := icacheprobe.LoopData(loop, seed, 0, n); !slices.Equal(got[:len(want)], want) {
						t.Errorf("%s: block 0 data differs from Go after %d loop passes", name, n)
					}
				},
			})
		}
	}
	all := r.abba("P3", log, arms, *samplesFlag)
	for _, k := range []string{"alone/", "blockA/", "after-A/"} {
		t.Logf("%-9s code bytes rolled %d, unrolled %d; data identical: %v", k, bytes[k+"rolled"], bytes[k+"unrolled"], slices.Equal(dumps[k+"rolled"], dumps[k+"unrolled"]))
		if !slices.Equal(dumps[k+"rolled"], dumps[k+"unrolled"]) {
			t.Errorf("%s: rolled and unrolled kernels left different data", k)
		}
	}
	var b strings.Builder
	err = icacheprobe.Report(&b, all, []icacheprobe.Comparison{
		{Arm: "alone/unrolled", Controls: []string{"alone/rolled"}, Null: "alone-null/rolled", NullOf: "alone/rolled"},
		{Arm: "blockA/unrolled", Controls: []string{"blockA/rolled"}, Null: "after-A-null/rolled", NullOf: "after-A/rolled"},
		{Arm: "after-A/unrolled", Controls: []string{"after-A/rolled"}, Null: "after-A-null/rolled", NullOf: "after-A/rolled"},
		{Arm: "after-A/rolled", Controls: []string{"blockA/rolled", "alone/rolled"}, Null: "after-A-null/rolled", NullOf: "after-A/rolled"},
		{Arm: "after-A/unrolled", Controls: []string{"blockA/unrolled", "alone/unrolled"}, Null: "after-A-null/rolled", NullOf: "after-A/rolled"},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("P3, device ns per pass:\n%s", b.String())
}

// sweepSource reads one word of every 64 bytes of a buffer, to push
// whatever else was there out of the L2 cache.
const sweepSource = `
extern "C" __global__ void icache_sweep(unsigned long long* out, const unsigned* buf, unsigned long long words) {
    unsigned long long n = gridDim.x * blockDim.x, sum = 0;
    for (unsigned long long i = (blockIdx.x * blockDim.x + threadIdx.x) * 16ull; i < words; i += n * 16)
        sum += buf[i];
    if (threadIdx.x == 0) out[blockIdx.x * 4] = sum;
}`

// TestFirstPass measures what probe P2(a)'s code warming would have to
// remove: the time of a kernel's first pass through a block, in a fresh
// launch, after launches of other things: itself, a kernel with enough
// code to replace it in every SM's instruction cache, a sweep of enough
// data to replace it in L2, and both. The steady arm is a later pass of
// the same launch.
func TestFirstPass(t *testing.T) {
	r := newRig(t)
	_, perStmt := r.perStatement()
	log := openLog(t)
	const sweepBytes = 256 << 20
	buf, err := cudamem.Alloc[uint32](r.dev, sweepBytes/4)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.dev.WithContext(buf.Free) })
	sc, _, _ := r.build(sweepSource, "icache_sweep")
	sweep := r.function(sc, "icache_sweep")
	none := icacheprobe.NewBlock(1, 0)
	bc, _, _ := r.build(icacheprobe.PairSource(icacheprobe.NewBlock(402, int(256*1024/perStmt)), none), icacheprobe.PairKernel)
	big := r.function(bc, icacheprobe.PairKernel)

	var all []icacheprobe.Sample
	var cmps []icacheprobe.Comparison
	for i, f := range strings.Split(*dryFlag, ",") {
		kb, err := strconv.Atoi(f)
		if err != nil {
			t.Fatal(err)
		}
		x := icacheprobe.NewBlock(uint64(410+i), int(float64(kb)*1024/perStmt))
		compiled, total, sha := r.build(icacheprobe.PairSource(x, none), icacheprobe.PairKernel)
		fn := r.function(compiled, icacheprobe.PairKernel)
		name := fmt.Sprintf("x%d", kb)
		mk := func(suffix string, warm int, null bool, prep func()) arm {
			return arm{
				name: name + suffix, null: null, bytes: total, sha: sha,
				note: fmt.Sprintf("passes=1 warm=%d stmts=%d kernel_bytes=%d aux=cycles", warm, x.Len(), total),
				run: func() pass {
					prep()
					return r.timed(fn, 32**warpsFlag, 1, uint32(seed), int32(icacheprobe.ModeA), int32(warm), int32(1), int32(0), int32(0), int32(0))
				},
				check: func(p pass) {
					for blk, s := range p.states {
						if want := icacheprobe.State(x, none, seed, blk, icacheprobe.ModeA, warm+1); s != want {
							t.Fatalf("%s%s: block %d state %#x, want %#x", name, suffix, blk, s, want)
						}
					}
				},
			}
		}
		self := func() { r.pair(fn, icacheprobe.ModeA, 1) }
		all = append(all, r.abba("P2a", log, []arm{
			mk("/steady", warmPasses, false, self),
			mk("/first-after-self", 0, false, self),
			mk("/first-after-big-code", 0, false, func() { r.pair(big, icacheprobe.ModeA, 1) }),
			mk("/first-after-sweep-1MB", 0, false, func() { r.launch(sweep, r.sms, 128, buf, uint64(1<<20/4)) }),
			mk("/first-after-sweep-256MB", 0, false, func() { r.launch(sweep, r.sms, 128, buf, uint64(sweepBytes/4)) }),
			mk("/first-after-big-code-sweep-1MB", 0, false, func() {
				r.pair(big, icacheprobe.ModeA, 1)
				r.launch(sweep, r.sms, 128, buf, uint64(1<<20/4))
			}),
			mk("/first-after-big-code-sweep-256MB", 0, false, func() {
				r.pair(big, icacheprobe.ModeA, 1)
				r.launch(sweep, r.sms, 128, buf, uint64(sweepBytes/4))
			}),
			mk("/null", 0, true, self),
		}, *samplesFlag)...)
		cmps = append(cmps, icacheprobe.Comparison{Arm: name + "/first-after-big-code-sweep-256MB", Controls: []string{name + "/first-after-big-code-sweep-1MB"}, Null: name + "/null", NullOf: name + "/first-after-self"})
		for _, a := range []string{"/first-after-self", "/first-after-big-code", "/first-after-sweep-1MB", "/first-after-sweep-256MB", "/first-after-big-code-sweep-1MB", "/first-after-big-code-sweep-256MB"} {
			cmps = append(cmps, icacheprobe.Comparison{Arm: name + a, Controls: []string{name + "/steady"}, Null: name + "/null", NullOf: name + "/first-after-self"})
		}
		cmps = append(cmps, icacheprobe.Comparison{Arm: name + "/first-after-sweep-256MB", Controls: []string{name + "/first-after-self"}, Null: name + "/null", NullOf: name + "/first-after-self"})
	}
	var b strings.Builder
	if err := icacheprobe.Report(&b, all, cmps); err != nil {
		t.Fatal(err)
	}
	t.Logf("P2a without warming, device ns of one pass:\n%s", b.String())
}

// addressSource reports the value of a pointer to a device function.
const addressSource = `
__device__ __noinline__ unsigned icache_callee(unsigned x) { return (x ^ (x >> 7)) * 2654435761u; }
typedef unsigned (*fn_t)(unsigned);
extern "C" __global__ void icache_address(unsigned long long* out, unsigned seed) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    volatile fn_t f = icache_callee;
    out[0] = (unsigned long long)(void*)f;
    out[1] = f(seed);
    out[2] = (unsigned long long)out;
}`

// TestCodeAddress is the first step of probe P2(a): it reports what a
// kernel can learn about where its code is, as the value of a pointer to
// one of its functions next to the address of a data buffer.
func TestCodeAddress(t *testing.T) {
	r := newRig(t)
	c, n, _ := r.build(addressSource, "icache_address")
	fn := r.function(c, "icache_address")
	w := r.launch(fn, 1, 32, uint32(seed))
	t.Logf("pointer to a device function: %#x; its result %#x; a data buffer is at %#x; kernel code bytes %d", w[0], w[1], w[2], n)
	for _, line := range strings.Split(c.PTX(), "\n") {
		if strings.Contains(line, "icache_callee") {
			t.Logf("ptx: %s", strings.TrimSpace(line))
		}
	}
	// What the CUBIN itself says about where code goes.
	f, err := elfinspect.OpenCubin(bytes.NewReader(c.CUBIN()))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("cubin: type %v, entry %#x, %d program headers", f.Type, f.Entry, len(f.Progs))
	for _, p := range f.Progs {
		t.Logf("  segment %v vaddr %#x paddr %#x filesz %d memsz %d flags %v", p.Type, p.Vaddr, p.Paddr, p.Filesz, p.Memsz, p.Flags)
	}
	for i, s := range f.Sections {
		t.Logf("  section %d %-40s type %v addr %#x size %d flags %v", i, s.Name, s.Type, s.Addr, s.Size, s.Flags)
	}
	syms, err := f.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range syms {
		t.Logf("  symbol %-28s value %#x size %d section %d info %#x", s.Name, s.Value, s.Size, s.Section, s.Info)
	}
}
