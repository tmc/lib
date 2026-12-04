//go:build racedet_physical

package racedet

// The global engine's device tests: trace the cross-CTA litmus kernels in
// testdata/global, check the races, and time the instrumentation.
//
//	go test -tags racedet_physical -run PhysicalGlobal -count=1 -v ./x/obs/racedet

import (
	"bufio"
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// globalLitmus returns the global litmus module and the PTX lines of each
// kernel's global loads and stores.
func globalLitmus(t *testing.T) (string, map[string][]int) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "global", "litmus.sm_121a.ptx"))
	if err != nil {
		t.Fatal(err)
	}
	lines := make(map[string][]int)
	fn := ""
	sc := bufio.NewScanner(strings.NewReader(string(b)))
	for n := 1; sc.Scan(); n++ {
		f := strings.Fields(sc.Text())
		if len(f) >= 3 && f[0] == ".visible" && f[1] == ".entry" {
			fn = strings.TrimSuffix(f[2], "(")
		}
		if len(f) > 0 && (strings.HasPrefix(f[0], "ld.global") || strings.HasPrefix(f[0], "st.global")) {
			lines[fn] = append(lines[fn], n)
		}
	}
	return string(b), lines
}

type globalKernel struct {
	name        string
	grid        Dim3
	params      int // device buffers, then an int if the kernel takes k
	takesK      bool
	cooperative bool
	racy        bool
}

var globalKernels = []globalKernel{
	{name: "shift_racy", grid: Dim3{4, 1, 1}, params: 1, racy: true},
	{name: "shift_gridsync", grid: Dim3{4, 1, 1}, params: 1, cooperative: true},
	{name: "shift_sync_after", grid: Dim3{4, 1, 1}, params: 1, cooperative: true, racy: true},
	{name: "tile_overlap", grid: Dim3{4, 1, 1}, params: 1, racy: true},
	{name: "tile_disjoint", grid: Dim3{4, 1, 1}, params: 1},
	{name: "tile_blockdim", grid: Dim3{4, 1, 1}, params: 1},
	{name: "splitk_racy", grid: Dim3{4, 1, 2}, params: 2, takesK: true, racy: true},
	{name: "splitk_fixed", grid: Dim3{4, 1, 2}, params: 2, takesK: true},
	{name: "cta0_only", grid: Dim3{4, 1, 1}, params: 2},
	{name: "all_ctas", grid: Dim3{4, 1, 1}, params: 2, racy: true},
}

func (k globalKernel) launch(t *testing.T) GlobalLaunch {
	n := 4 * 128 * (k.grid.Size() + 2)
	var args []unsafe.Pointer
	for range k.params {
		p := deviceBuf(t, n)
		args = append(args, unsafe.Pointer(&p))
	}
	if k.takesK {
		kk := int32(1)
		args = append(args, unsafe.Pointer(&kk))
	}
	return GlobalLaunch{
		Launch: Launch{
			Kernel: k.name,
			Grid:   k.grid,
			Block:  Dim3{128, 1, 1},
			Args:   args,
			Arch:   physicalArch(),
		},
		Cooperative: k.cooperative,
	}
}

// TestPhysicalGlobalLitmus traces each global litmus kernel: each racy
// kernel races between two of its own global accesses in distinct CTAs,
// and each fixed twin is clean.
func TestPhysicalGlobalLitmus(t *testing.T) {
	current := withDevice(t)
	src, lines := globalLitmus(t)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	for _, k := range globalKernels {
		t.Run(k.name, func(t *testing.T) {
			current(t)
			res, err := RunGlobal(ctx, src, k.launch(t))
			if err != nil {
				t.Fatal(err)
			}
			syncs := 0
			for _, e := range res.Trace.Events {
				if e.Kind != GLoad && e.Kind != GStore {
					syncs++
				}
			}
			t.Logf("%d events (%d ordering), %d races", len(res.Trace.Events), syncs, len(res.Races))
			if !k.racy {
				for _, r := range res.Races {
					t.Errorf("fixed twin races: %s", r)
				}
				return
			}
			if len(res.Races) == 0 {
				t.Fatal("seeded race not found")
			}
			for _, r := range res.Races {
				if !slices.Contains(lines[k.name], r.PTXLine) || !slices.Contains(lines[k.name], r.PeerLine) || r.CTA == r.PeerCTA {
					t.Errorf("race %s: want two CTAs at global access lines %v", r, lines[k.name])
				}
			}
			t.Logf("first race: %s", res.Races[0])
		})
	}
}

// TestPhysicalGlobalOverhead times tile_disjoint over a large grid three
// ways: the original module, instrumented with the off runtime, and
// instrumented with the trace runtime. It reports the median launch time
// device time of each, between CUDA events around the launch, and the
// host time CheckGlobal takes on the trace.
func TestPhysicalGlobalOverhead(t *testing.T) {
	current := withDevice(t)
	current(t)
	src, _ := globalLitmus(t)
	const ctas, runs = 4096, 21
	k := globalKernel{name: "tile_disjoint", grid: Dim3{ctas, 1, 1}, params: 1}
	l := k.launch(t)
	events := ctas * 128

	instrument := func(rt Runtime) string {
		m, err := ptxast.ParseString(src)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := (&GlobalInstrument{Runtime: rt}).Run(m); err != nil {
			t.Fatal(err)
		}
		return m.String()
	}
	median := func(name, src string, reset func(*driver.Module)) time.Duration {
		mod, err := load(src, l.Arch)
		if err != nil {
			t.Fatal(err)
		}
		defer mod.Close()
		fn, err := mod.Function(l.Kernel)
		if err != nil {
			t.Fatal(err)
		}
		start, err := driver.NewEvent(0)
		if err != nil {
			t.Fatal(err)
		}
		end, err := driver.NewEvent(0)
		if err != nil {
			t.Fatal(err)
		}
		d := func(x Dim3) driver.Dim3 { return driver.Dim3{X: uint32(x.X), Y: uint32(x.Y), Z: uint32(x.Z)} }
		var stream driver.Stream
		var ds []time.Duration
		for range runs {
			if reset != nil {
				reset(mod)
			}
			if err := start.Record(stream); err != nil {
				t.Fatal(err)
			}
			if err := fn.LaunchKernel(d(l.Grid), d(l.Block), 0, stream, l.Args); err != nil {
				t.Fatal(err)
			}
			if err := end.Record(stream); err != nil {
				t.Fatal(err)
			}
			if err := end.Synchronize(); err != nil {
				t.Fatal(err)
			}
			ms, err := start.ElapsedTime(end)
			if err != nil {
				t.Fatal(err)
			}
			ds = append(ds, time.Duration(float64(ms)*float64(time.Millisecond)))
		}
		slices.Sort(ds)
		t.Logf("%s: median %v over %d launches (min %v, max %v)", name, ds[runs/2], runs, ds[0], ds[runs-1])
		return ds[runs/2]
	}

	base := median("original", src, nil)
	off := median("off runtime", instrument(RuntimeOff), nil)

	buf, err := driver.MemAllocBytes(uint(events * GEventSize))
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Free()
	set := func(mod *driver.Module, name string, v unsafe.Pointer, n uint) {
		g, _, err := mod.Global(name)
		if err != nil {
			t.Fatal(err)
		}
		if err := g.CopyFromHostPtr(v, n); err != nil {
			t.Fatal(err)
		}
	}
	addr, capU, zero := uint64(buf), uint32(events), uint32(0)
	trace := median("trace runtime", instrument(RuntimeTrace), func(mod *driver.Module) {
		set(mod, symGBuf, unsafe.Pointer(&addr), 8)
		set(mod, symGCap, unsafe.Pointer(&capU), 4)
		set(mod, symGCursor, unsafe.Pointer(&zero), 4)
		set(mod, symGDropped, unsafe.Pointer(&zero), 4)
	})
	t.Logf("overhead: off runtime %.2fx, trace runtime %.2fx, for %d events", float64(off)/float64(base), float64(trace)/float64(base), events)

	res, err := RunGlobal(context.Background(), src, GlobalLaunch{Launch: Launch{
		Kernel: l.Kernel, Grid: l.Grid, Block: l.Block, Args: l.Args, Arch: l.Arch, Capacity: events,
	}})
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	races := CheckGlobal(res.Trace)
	t.Logf("CheckGlobal: %d events, %d races, %v", len(res.Trace.Events), len(races), time.Since(start))
	if len(res.Trace.Events) != events || len(races) != 0 {
		t.Errorf("traced %d events with %d races, want %d and none", len(res.Trace.Events), len(races), events)
	}
}
