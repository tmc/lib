//go:build racedet_physical

package racedet

// The device tests: trace the litmus kernels on the GPU, replay the
// traces, and check the races. Run under the host's GPU lease:
//
//	go test -tags racedet_physical -run Physical -count=1 ./x/obs/racedet
//
// RACEDET_ARCH sets the target (default sm_121a, the GB10). Without a
// device the tests skip.

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func physicalArch() string {
	if a := os.Getenv("RACEDET_ARCH"); a != "" {
		return a
	}
	return "sm_121a"
}

// withDevice makes the primary context of device 0 current for the
// test, or skips it. It returns a function that makes the context current
// for a subtest, which runs on another goroutine.
func withDevice(t *testing.T) func(*testing.T) {
	t.Helper()
	runtime.LockOSThread()
	t.Cleanup(runtime.UnlockOSThread)
	if err := driver.Init(0); err != nil {
		t.Skipf("no CUDA driver: %v", err)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	ctx, err := dev.PrimaryCtxRetain()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.PrimaryCtxRelease() })
	if err := ctx.SetCurrent(); err != nil {
		t.Fatal(err)
	}
	name, _ := dev.Name()
	drv, _ := driver.DriverGetVersion()
	t.Logf("device %q, driver API %d, arch %s", name, drv, physicalArch())
	return func(t *testing.T) {
		runtime.LockOSThread()
		t.Cleanup(runtime.UnlockOSThread)
		if err := ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
	}
}

// litmusPTX returns the litmus module and, for each kernel, the PTX lines
// of its shared memory accesses in order.
func litmusPTX(t *testing.T) (string, map[string][]int) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "litmus.sm_121a.ptx"))
	if err != nil {
		t.Fatal(err)
	}
	lines := make(map[string][]int)
	fn := ""
	sc := bufio.NewScanner(strings.NewReader(string(b)))
	for n := 1; sc.Scan(); n++ {
		f := strings.Fields(sc.Text())
		if len(f) >= 2 && f[0] == ".visible" && f[1] == ".entry" {
			fn = strings.TrimSuffix(f[2], "(")
		}
		if len(f) > 0 && (strings.HasPrefix(f[0], "ld.") || strings.HasPrefix(f[0], "st.")) && strings.Contains(f[0], ".shared") {
			lines[fn] = append(lines[fn], n)
		}
	}
	return string(b), lines
}

// deviceBuf allocates n zeroed bytes on the device.
func deviceBuf(t *testing.T, n int) driver.DevicePtr {
	t.Helper()
	p, err := driver.MemAllocBytes(uint(n))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { p.Free() })
	zero := make([]byte, n)
	if err := p.CopyFromHostPtr(unsafe.Pointer(&zero[0]), uint(n)); err != nil {
		t.Fatal(err)
	}
	return p
}

type litmusKernel struct {
	name  string
	grid  int
	pairs [][2]int // unordered pairs of access indices that race; nil for a fixed twin
	ctas  []int    // the CTAs the races are in
}

var litmusKernels = []litmusKernel{
	{name: "waw", grid: 1, pairs: [][2]int{{0, 1}}, ctas: []int{0}},
	{name: "waw_fixed", grid: 1},
	{name: "raw", grid: 1, pairs: [][2]int{{0, 1}}, ctas: []int{0}},
	{name: "raw_fixed", grid: 1},
	{name: "neighbour", grid: 1, pairs: [][2]int{{0, 1}}, ctas: []int{0}},
	{name: "neighbour_fixed", grid: 1},
	{name: "vec4", grid: 1, pairs: [][2]int{{0, 1}}, ctas: []int{0}},
	{name: "vec4_fixed", grid: 1},
	{name: "waw_cta1", grid: 2, pairs: [][2]int{{0, 1}}, ctas: []int{1}},
	{name: "waw_cta1_fixed", grid: 2},
	{name: "warp", grid: 1, pairs: [][2]int{{0, 0}}, ctas: []int{0}},
	{name: "warp_fixed", grid: 1},
}

func (k litmusKernel) launch(t *testing.T) (Launch, driver.DevicePtr) {
	out := deviceBuf(t, 4*64*k.grid)
	return Launch{
		Kernel: k.name,
		Grid:   Dim3{k.grid, 1, 1},
		Block:  Dim3{64, 1, 1},
		Args:   []unsafe.Pointer{unsafe.Pointer(&out)},
		Arch:   physicalArch(),
	}, out
}

// weakPTX returns src with .volatile dropped from its shared memory loads
// and stores, keeping every line where it is, and how many it changed.
func weakPTX(src string) (string, int) {
	n := 0
	for _, op := range []string{"ld", "st"} {
		vol := op + ".volatile.shared"
		n += strings.Count(src, vol)
		src = strings.ReplaceAll(src, vol, op+".shared")
	}
	return src, n
}

// TestPhysicalLitmus traces each litmus kernel on the device and checks
// its races: each seeded kernel races at its PTX line pair, and each
// fixed twin is clean with a barrier return from every thread. Most
// litmus accesses are .volatile, which the PTX memory model treats as
// relaxed at system scope: two of them conflicting are morally strong,
// so not a data race there. The "weak" subtests rerun every kernel with
// .volatile dropped, so each seeded race is between weak accesses, a
// data race in the PTX model too, and require the same results.
func TestPhysicalLitmus(t *testing.T) {
	current := withDevice(t)
	volatileSrc, lines := litmusPTX(t)
	weakSrc, nweak := weakPTX(volatileSrc)
	if nweak == 0 || strings.Contains(weakSrc, ".volatile.shared") {
		t.Fatalf("weak litmus: dropped .volatile from %d accesses, want all of them", nweak)
	}
	t.Logf("weak litmus: dropped .volatile from %d accesses", nweak)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	r, err := NewReplayer(ctx, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	replay := func(t *testing.T, tr *Trace) []Race {
		t.Helper()
		got, err := r.Replay(ctx, tr)
		if err != nil {
			t.Fatal(err)
		}
		sortRaces(got)
		return got
	}

	for _, v := range []struct{ name, src string }{{"volatile", volatileSrc}, {"weak", weakSrc}} {
		for _, k := range litmusKernels {
			t.Run(v.name+"/"+k.name, func(t *testing.T) {
				current(t)
				l, _ := k.launch(t)
				tr, err := traceLaunch(ctx, v.src, l)
				if err != nil {
					t.Fatal(err)
				}
				if tr.Dropped != 0 {
					t.Fatalf("dropped %d events", tr.Dropped)
				}
				bars := 0
				for _, e := range tr.Events {
					if e.Kind == Bar {
						bars++
					}
				}
				races := replay(t, tr)
				t.Logf("%d events (%d bar), %d races", len(tr.Events), bars, len(races))
				if k.pairs == nil {
					if bars != 64*k.grid {
						t.Errorf("traced %d barrier returns, want %d", bars, 64*k.grid)
					}
					for _, rc := range races {
						t.Errorf("fixed twin races:\n%s", rc)
					}
					return
				}
				if len(races) == 0 {
					t.Fatal("seeded race not found")
				}
				acc := lines[k.name]
				base := -1
				for _, rc := range races {
					ia, ib := slices.Index(acc, rc.SiteA.PTXLine), slices.Index(acc, rc.SiteB.PTXLine)
					if ia < 0 || ib < 0 || !slices.Contains(k.pairs, [2]int{min(ia, ib), max(ia, ib)}) {
						t.Errorf("race at PTX lines %d and %d; want a pair of %v from lines %v:\n%s",
							rc.SiteA.PTXLine, rc.SiteB.PTXLine, k.pairs, acc, rc)
					}
					if !slices.Contains(k.ctas, rc.CTA) {
						t.Errorf("race in CTA %d, want %v", rc.CTA, k.ctas)
					}
					if k.name == "neighbour" {
						// Thread w writes word w; a race's offset is the
						// writer's word, so offset - 4*writer is the array's
						// shared address in every race.
						w := rc.Thread
						if rc.Conflict == RAW {
							w = rc.Peer
						}
						if b := rc.Offset - 4*w; base < 0 {
							base = b
						} else if b != base {
							t.Errorf("race offset %d, writer %d: base %d, other races give %d", rc.Offset, w, b, base)
						}
					}
				}
				t.Logf("first race:\n%s", races[0])
				if k.name == "neighbour" {
					t.Logf("shared array base %d over %d races", base, len(races))
				}
			})
		}
	}
}

// TestPhysicalOffRuntime checks that the off runtime's hooks change
// nothing: each kernel whose output no race decides gives bit-identical
// output instrumented and not.
func TestPhysicalOffRuntime(t *testing.T) {
	withDevice(t)
	src, _ := litmusPTX(t)
	m, err := ptxast.ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := (&Instrument{Runtime: RuntimeOff}).Run(m); err != nil {
		t.Fatal(err)
	}
	off := m.String()
	for _, k := range litmusKernels {
		if k.pairs != nil && k.name != "waw" && k.name != "waw_cta1" && k.name != "warp" {
			continue // the race decides the output
		}
		out := func(src string) []byte {
			l, p := k.launch(t)
			mod, err := load(src, l.Arch)
			if err != nil {
				t.Fatal(err)
			}
			defer mod.Close()
			if err := launch(mod, l); err != nil {
				t.Fatal(err)
			}
			b := make([]byte, 4*64*k.grid)
			if err := p.CopyToHostPtr(unsafe.Pointer(&b[0]), uint(len(b))); err != nil {
				t.Fatal(err)
			}
			return b
		}
		if a, b := out(src), out(off); !slices.Equal(a, b) {
			t.Errorf("%s: off-runtime output differs", k.name)
		}
	}
}

// TestPhysicalMutants checks the device path against mutants: a trace
// runtime whose __racedet_bar records nothing (the off runtime's body)
// must turn every fixed twin racy; and a buffer too small for the trace
// must make Run refuse.
func TestPhysicalMutants(t *testing.T) {
	withDevice(t)
	src, _ := litmusPTX(t)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	r, err := NewReplayer(ctx, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	off, err := ptxast.ParseString(runtimeOffSrc)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range litmusKernels {
		if k.pairs != nil {
			continue
		}
		m, err := ptxast.ParseString(src)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := (&Instrument{Runtime: RuntimeTrace}).Run(m); err != nil {
			t.Fatal(err)
		}
		m.Func(hookBar).Body = off.Func(hookBar).Body
		l, _ := k.launch(t)
		tr, err := traceModule(m.String(), l)
		if err != nil {
			t.Fatal(err)
		}
		races, err := r.Replay(ctx, tr)
		if err != nil {
			t.Fatal(err)
		}
		if len(races) == 0 {
			t.Errorf("%s: still clean when the runtime drops Bar events", k.name)
		}
	}

	l, _ := litmusKernels[4].launch(t) // neighbour: 128 events
	l.Capacity = 16
	res, err := Run(ctx, src, l)
	if !errors.Is(err, ErrVoid) {
		t.Fatalf("Run with a 16-event buffer: %v, want ErrVoid", err)
	}
	if res.Trace == nil || res.Trace.Dropped != 128-16 {
		t.Errorf("trace %+v, want %d dropped", res.Trace, 128-16)
	}
}

// TestPhysicalRun runs the public entry point end to end on one seeded
// race and its twin.
func TestPhysicalRun(t *testing.T) {
	withDevice(t)
	src, _ := litmusPTX(t)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()
	for _, k := range []litmusKernel{litmusKernels[0], litmusKernels[1]} {
		l, _ := k.launch(t)
		res, err := Run(ctx, src, l)
		if err != nil {
			t.Fatal(err)
		}
		if (len(res.Races) > 0) != (k.pairs != nil) {
			t.Errorf("%s: %d races", k.name, len(res.Races))
		}
		for _, rc := range res.Races {
			if rc.Engine != EngineDevice {
				t.Errorf("%s: engine %q", k.name, rc.Engine)
			}
		}
	}
}

// corpusPTX returns testdata/corpus/name.sm_121a.ptx.
func corpusPTX(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "corpus", name+".sm_121a.ptx"))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func corpusLaunch(t *testing.T, c corpusCase, fixed *int32) Launch {
	out := deviceBuf(t, 4*corpusBlock)
	return Launch{
		Kernel:      c.name,
		Grid:        Dim3{1, 1, 1},
		Block:       Dim3{corpusBlock, 1, 1},
		SharedBytes: c.smem,
		Args:        []unsafe.Pointer{unsafe.Pointer(&out), unsafe.Pointer(fixed)},
		Arch:        physicalArch(),
	}
}

// TestPhysicalCorpus runs each corpus pair on the device and requires its
// verdict to equal CheckHazards' on the same paired source: the seeded
// kernel races and its fixed twin does not. Divergences are listed per
// case with each engine's verdict. So that an empty trace cannot pass as
// clean, the fixed twin must trace the seeded kernel's accesses and at
// least one more barrier return from every thread.
func TestPhysicalCorpus(t *testing.T) {
	current := withDevice(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	r, err := NewReplayer(ctx, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	for _, c := range corpusCases {
		t.Run(c.name, func(t *testing.T) {
			current(t)
			src := corpusPTX(t, c.name)
			host := corpusSrc(t, c.name, "")
			var seeded *Trace
			for _, fixed := range []int32{0, 1} {
				tr, err := traceLaunch(ctx, src, corpusLaunch(t, c, &fixed))
				if err != nil {
					t.Fatal(err)
				}
				if tr.Dropped != 0 {
					t.Fatalf("fixed=%d: dropped %d events", fixed, tr.Dropped)
				}
				if fixed == 0 {
					seeded = tr
				} else if err := checkTwinTrace(seeded, tr); err != nil {
					t.Fatal(err)
				}
				_, bars := traceCounts(tr)
				races, err := r.Replay(ctx, tr)
				if err != nil {
					t.Fatal(err)
				}
				dev := verdictOf(races)
				hz := verdictOf(corpusHazard(t, host, c.smem, nil,
					hostemu.ZeroBufferArg("out", "float", 4*corpusBlock), hostemu.IntArg(int(fixed))))
				t.Logf("fixed=%d: %d events (%d bar), device %v (%d races), CheckHazards %v", fixed, len(tr.Events), bars, dev, len(races), hz)
				if !dev.equal(hz) {
					t.Errorf("fixed=%d: engines diverge: device %v, CheckHazards %v", fixed, dev, hz)
				}
				if dev.racy != (fixed == 0) {
					t.Errorf("fixed=%d: device %v", fixed, dev)
				}
				if len(races) > 0 {
					t.Logf("first device race:\n%s", races[0])
				}
			}
		})
	}
}

// TestPhysicalCorpusPlain launches the uninstrumented corpus kernels, both
// seeded and fixed, for an external checker such as
//
//	compute-sanitizer --tool racecheck ./racedet.test -test.run CorpusPlain
//
// It runs only with RACEDET_PLAIN set: to 1 for every launch, or to
// name/fixed, as in reduce/1, for one. It checks nothing itself.
func TestPhysicalCorpusPlain(t *testing.T) {
	only := os.Getenv("RACEDET_PLAIN")
	if only == "" {
		t.Skip("RACEDET_PLAIN not set")
	}
	withDevice(t)
	for _, c := range corpusCases {
		for _, fixed := range []int32{0, 1} {
			if only != "1" && only != fmt.Sprintf("%s/%d", c.name, fixed) {
				continue
			}
			l := corpusLaunch(t, c, &fixed)
			mod, err := load(corpusPTX(t, c.name), l.Arch)
			if err != nil {
				t.Fatal(err)
			}
			if err := launch(mod, l); err != nil {
				t.Fatal(err)
			}
			mod.Close()
			t.Logf("launched %s fixed=%d", c.name, fixed)
		}
	}
}

// stBulkPTX is ptxhazard's smemrace row 54 shape on the device: thread
// 0 clears the 2048-byte tile with st.bulk, then each of the 128 threads
// writes its 16 bytes of it. %s is the barrier between the two, or
// nothing.
const stBulkPTX = `.version 8.8
.target %s
.address_size 64

.extern .shared .align 16 .b8 smem[];

.visible .entry stbulk(.param .u64 x)
{
	.reg .pred %%p<2>;
	.reg .b32 %%r<8>;
	mov.u32 %%r1, %%tid.x;
	mov.u32 %%r2, smem;
	setp.ne.u32 %%p1, %%r1, 0;
	@%%p1 bra $L_fill;
	st.bulk.weak.shared::cta [%%r2], 2048, 0;
$L_fill:
	%s
	shl.b32 %%r3, %%r1, 4;
	add.u32 %%r4, %%r2, %%r3;
	st.shared.v4.u32 [%%r4], {%%r1, %%r1, %%r1, %%r1};
	ret;
}
`

// TestPhysicalStBulk traces st.bulk on the device: the bulk hook must
// log thread 0's 2048 bytes as 16-byte Stores, the unordered fill must
// race with them, and a bar.sync 0 between the two must remove the race.
func TestPhysicalStBulk(t *testing.T) {
	withDevice(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	for _, bar := range []string{"", "bar.sync 0;"} {
		src := fmt.Sprintf(stBulkPTX, physicalArch(), bar)
		x := deviceBuf(t, 16)
		res, err := Run(ctx, src, Launch{
			Kernel:      "stbulk",
			Grid:        Dim3{1, 1, 1},
			Block:       Dim3{128, 1, 1},
			SharedBytes: 2048,
			Args:        []unsafe.Pointer{unsafe.Pointer(&x)},
			Arch:        physicalArch(),
		})
		if err != nil {
			t.Fatalf("%q: %v", bar, err)
		}
		// Offsets are shared-window addresses, so the tile starts at the
		// lowest offset any thread stores to.
		line := 1 + strings.Count(src[:strings.Index(src, "st.bulk")], "\n")
		base := -1
		var bulk []Event
		for _, e := range res.Trace.Events {
			if e.Kind != Store {
				continue
			}
			if base < 0 || e.Offset < base {
				base = e.Offset
			}
			if e.Thread == 0 && e.PTXLine == line {
				bulk = append(bulk, e)
			}
		}
		covered := make([]bool, 2048)
		for _, e := range bulk {
			if e.Size != 16 {
				t.Errorf("%q: bulk Store of %d bytes at offset %d, want 16", bar, e.Size, e.Offset)
			}
			for i := range e.Size {
				if o := e.Offset - base + i; o >= 0 && o < len(covered) {
					covered[o] = true
				}
			}
		}
		if n := slices.Index(covered, false); n >= 0 || len(bulk) != 2048/16 {
			t.Errorf("%q: %d bulk Stores from base %#x; byte %d of the tile not covered", bar, len(bulk), base, n)
		}
		if racy := len(res.Races) > 0; racy != (bar == "") {
			t.Errorf("%q: %d races, want races only without the barrier", bar, len(res.Races))
		}
	}
}
