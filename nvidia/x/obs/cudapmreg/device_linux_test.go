//go:build linux

package cudapmreg

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

// Device tests run only with CUDAPMREG_DEVICE_TEST=1 under an inherited
// gpu-lock. CUDAPMREG_OUT names a directory for per-arm JSON records.

// A geometry is a launch shape.
type geometry struct{ Blocks, Threads int }

var (
	// wide spreads 16 warps over 4 blocks; deep puts 8 warps in one block,
	// so two warps share each SM sub-partition.
	wide = geometry{4, 128}
	deep = geometry{1, 256}
)

const (
	maxThreads = 512
	repeats    = 5
	// sentinel fills the buffers before each launch, so a value the kernel
	// did not store is distinguishable from a stored zero.
	sentinel = 0xdeadbeefdeadbeef
)

var itersArms = []uint32{64, 4096}

func admitDevice(t *testing.T) *cuda.Device {
	t.Helper()
	if os.Getenv("CUDAPMREG_DEVICE_TEST") != "1" {
		t.Skip("CUDAPMREG_DEVICE_TEST=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("device test needs an inherited gpu-lock: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.Close(); err != nil {
			t.Error(err)
		}
	})
	return dev
}

// probe is a loaded probe kernel and its buffers.
type probe struct {
	t    *testing.T
	g    geometry
	fn   *cuda.Kernel
	out  cuda.Slice[uint64]
	out2 cuda.Slice[uint32]
}

func loadProbe(t *testing.T, dev *cuda.Device, image []byte) *probe {
	t.Helper()
	m, err := cuda.LoadModule(dev, image)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := m.Close(); err != nil {
			t.Error(err)
		}
	})
	fn, err := m.Function(Kernel)
	if err != nil {
		t.Fatal(err)
	}
	n := maxThreads
	out, err := cuda.Alloc[uint64](dev, n*Sets*Values)
	if err != nil {
		t.Fatal(err)
	}
	out2, err := cuda.Alloc[uint32](dev, n)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := errors.Join(out.Close(), out2.Close()); err != nil {
			t.Error(err)
		}
	})
	return &probe{t: t, g: wide, fn: fn, out: out, out2: out2}
}

// fill writes the sentinel into both buffers.
func (p *probe) fill() error {
	n := maxThreads
	a := make([]uint64, n*Sets*Values)
	for i := range a {
		a[i] = sentinel
	}
	b := make([]uint32, n)
	for i := range b {
		b[i] = uint32(sentinel & 0xffffffff)
	}
	return errors.Join(p.out.CopyFromHost(a), p.out2.CopyFromHost(b))
}

func (p *probe) launch(iters uint32) error {
	return cuda.OwnedKernel(p.fn).Grid(uint32(p.g.Blocks), 1, 1).Block(uint32(p.g.Threads), 1, 1).
		Launch(p.out, p.out2, iters, float32(1.0/1024))
}

// read copies the buffers back and decodes them. It fails if any value
// still holds the sentinel.
func (p *probe) read() ([]Reading, error) {
	n := p.g.Blocks * p.g.Threads
	a := make([]uint64, maxThreads*Sets*Values)
	b := make([]uint32, maxThreads)
	if err := errors.Join(p.out.CopyToHost(a), p.out2.CopyToHost(b)); err != nil {
		return nil, err
	}
	a, b = a[:n*Sets*Values], b[:n]
	if i := slices.Index(a, sentinel); i >= 0 {
		return nil, fmt.Errorf("out[%d] was not stored", i)
	}
	if i := slices.Index(b, uint32(sentinel&0xffffffff)); i >= 0 {
		return nil, fmt.Errorf("out2[%d] was not stored", i)
	}
	return Decode(a)
}

// A Summary describes one launch's readings over all threads.
type Summary struct {
	Arm   string
	Iters uint32
	Pass  int // profiling pass, or -1 without a session
	// Nonzero[s][i] counts threads whose set s counter i is nonzero, and
	// Max[s][i] is its largest value.
	Nonzero [Sets][8]int
	Max     [Sets][8]uint64
	// LoopClock and BarClock are the median over threads of the clock
	// advance across the loop (set 1 - set 0) and the barrier (set 2 - set 1).
	LoopClock, BarClock uint64
	Threads             int
	Geometry            geometry
	// BarrierChanged counts threads with any counter that differs between
	// set 1 and set 2.
	BarrierChanged int
	// LaneSplit counts warps whose 32 lanes do not all read the same
	// counters in every set.
	LaneSplit int
	// Warps holds lane 0 of each warp.
	Warps []Reading
}

func summarize(arm string, g geometry, iters uint32, pass int, r []Reading) Summary {
	s := Summary{Arm: arm, Iters: iters, Pass: pass, Threads: len(r), Geometry: g}
	var loop, bar []uint64
	for w := 0; w < len(r); w += 32 {
		s.Warps = append(s.Warps, r[w])
		if slices.ContainsFunc(r[w:min(w+32, len(r))], func(th Reading) bool {
			return th[0].PM != r[w][0].PM || th[1].PM != r[w][1].PM || th[2].PM != r[w][2].PM
		}) {
			s.LaneSplit++
		}
	}
	for _, th := range r {
		if th[1].PM != th[2].PM {
			s.BarrierChanged++
		}
		for k := range Sets {
			for i, v := range th[k].PM {
				if v != 0 {
					s.Nonzero[k][i]++
				}
				s.Max[k][i] = max(s.Max[k][i], v)
			}
		}
		loop = append(loop, th[1].Clock-th[0].Clock)
		bar = append(bar, th[2].Clock-th[1].Clock)
	}
	slices.Sort(loop)
	slices.Sort(bar)
	s.LoopClock, s.BarClock = loop[len(loop)/2], bar[len(bar)/2]
	return s
}

func (s Summary) anyNonzero() bool {
	for k := range Sets {
		for i := range 8 {
			if s.Nonzero[k][i] > 0 {
				return true
			}
		}
	}
	return false
}

func record(t *testing.T, v any) {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("record %s", b)
	if dir := os.Getenv("CUDAPMREG_OUT"); dir != "" {
		f, err := os.OpenFile(filepath.Join(dir, "summaries.jsonl"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if _, err := f.Write(append(b, '\n')); err != nil {
			t.Fatal(err)
		}
	}
}

// checkClock is the read-path control: the clock stored beside the
// counters must advance across the loop, and more for more iterations.
func checkClock(t *testing.T, by map[uint32][]Summary) {
	t.Helper()
	med := func(ss []Summary) uint64 {
		var v []uint64
		for _, s := range ss {
			v = append(v, s.LoopClock)
		}
		slices.Sort(v)
		return v[len(v)/2]
	}
	lo, hi := med(by[itersArms[0]]), med(by[itersArms[1]])
	if lo == 0 || hi < 16*lo {
		t.Fatalf("clock control failed: loop clock %d at %d iters, %d at %d iters; want both nonzero and a ratio of at least 16",
			lo, itersArms[0], hi, itersArms[1])
	}
	t.Logf("clock control: loop clock %d at %d iters, %d at %d iters (ratio %.1f)", lo, itersArms[0], hi, itersArms[1], float64(hi)/float64(lo))
}

// runPlain launches image without a profiling session.
func runPlain(t *testing.T, dev *cuda.Device, arm string, image []byte) map[uint32][]Summary {
	p := loadProbe(t, dev, image)
	by := map[uint32][]Summary{}
	for range repeats {
		for _, iters := range itersArms {
			if err := p.fill(); err != nil {
				t.Fatal(err)
			}
			if err := p.launch(iters); err != nil {
				t.Fatal(err)
			}
			r, err := p.read()
			if err != nil {
				t.Fatal(err)
			}
			s := summarize(arm, p.g, iters, -1, r)
			record(t, s)
			by[iters] = append(by[iters], s)
		}
	}
	checkClock(t, by)
	return by
}

// TestDevicePlain reads SR_PM0..7 with no profiling session.
func TestDevicePlain(t *testing.T) {
	dev := admitDevice(t)
	cubin, err := Cubin()
	if err != nil {
		t.Fatal(err)
	}
	by := runPlain(t, dev, "plain", cubin)
	for _, ss := range by {
		for _, s := range ss {
			if s.anyNonzero() {
				t.Logf("plain: nonzero counter read: %+v", s)
			}
		}
	}
}

// candidateMetrics are the CUPTI metrics compared against the PM reads.
// Each is kept only if its base name is in the chip's catalog.
var candidateMetrics = []string{
	"smsp__inst_executed.sum",
	"smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
	"smsp__inst_executed_op_branch.sum",
	"smsp__cycles_active.sum",
	"sm__cycles_elapsed.max",
	"smsp__warps_launched.sum",
	"smsp__inst_executed_op_barrier.sum",
	"smsp__inst_executed_pipe_fma.sum",
	"smsp__inst_executed_pipe_uniform.sum",
}

// TestDeviceSession reads SR_PM0..7 inside a CUPTI range-profiler session,
// recording every replay pass, and evaluates CUPTI's own counters for the
// same launches.
func TestDeviceSession(t *testing.T) {
	dev := admitDevice(t)
	var chip string
	if err := dev.WithContext(func() error {
		var err error
		chip, err = cuptix.ChipName(0)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	cubin, err := Cubin()
	if err != nil {
		t.Fatal(err)
	}
	metrics := availableMetrics(t, chip)
	t.Logf("chip %s metrics %v", chip, metrics)
	for _, g := range []geometry{wide, deep} {
		t.Run(fmt.Sprintf("%dx%d", g.Blocks, g.Threads), func(t *testing.T) {
			runSession(t, dev, chip, "session", g, cubin, metrics)
		})
	}
}

func availableMetrics(t *testing.T, chip string) []string {
	t.Helper()
	c, err := cuptix.NewCatalog(chip, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := c.Close(); err != nil {
			t.Error(err)
		}
	}()
	base := map[string]bool{}
	for _, kind := range []cupti.MetricType{cupti.MetricTypeCounter, cupti.MetricTypeRatio, cupti.MetricTypeThroughput} {
		names, err := c.BaseMetrics(kind, 100000, 1024)
		if err != nil {
			t.Fatal(err)
		}
		for _, n := range names {
			base[n] = true
		}
	}
	var out, missing []string
	for _, m := range candidateMetrics {
		if base[m[:strings.IndexByte(m, '.')]] {
			out = append(out, m)
		} else {
			missing = append(missing, m)
		}
	}
	t.Logf("catalog: %d base metrics; not offered: %v", len(base), missing)
	if len(out) == 0 {
		t.Fatal("no candidate metric is in the catalog")
	}
	return out
}

// A SessionRecord is one capture: the PM reads of every pass and CUPTI's
// metric values for the range.
type SessionRecord struct {
	Arm      string
	Geometry geometry
	Iters    uint32
	Repeat   int
	Passes   int
	Metrics  map[string]float64
}

func runSession(t *testing.T, dev *cuda.Device, chip, arm string, g geometry, image []byte, metrics []string) map[uint32][]Summary {
	p := loadProbe(t, dev, image)
	p.g = g
	plan, err := cuptix.NewPlan(chip, nil, metrics, 64<<20)
	if plan != nil {
		defer func() {
			if err := plan.Close(); err != nil {
				t.Error(err)
			}
		}()
	}
	if err != nil {
		t.Fatal(err)
	}
	_, passes := plan.Configuration()
	t.Logf("configuration passes %d", passes)
	by := map[uint32][]Summary{}
	inst := map[uint32][]float64{}
	for rep := range 3 {
		for _, iters := range itersArms {
			var sums []Summary
			capture, err := plan.Capture(dev, cuptix.Limits{MaxRanges: 4, MaxRangeTreeNodes: 8, MaxCounterBytes: 64 << 20, MaxPasses: 256}, func(pass uint) error {
				if err := p.fill(); err != nil {
					return err
				}
				if err := p.launch(iters); err != nil {
					return err
				}
				r, err := p.read()
				if err != nil {
					return err
				}
				sums = append(sums, summarize(arm, p.g, iters, int(pass), r))
				return nil
			})
			if capture != nil {
				defer func() {
					if err := capture.Close(); err != nil {
						t.Error(err)
					}
				}()
			}
			if err != nil {
				t.Fatal(err)
			}
			if capture.Ranges != 1 {
				t.Fatalf("ranges = %d, want 1", capture.Ranges)
			}
			values, err := plan.Evaluate(capture.Image, 0)
			if err != nil {
				t.Fatal(err)
			}
			rec := SessionRecord{Arm: arm, Geometry: g, Iters: iters, Repeat: rep, Passes: len(sums), Metrics: map[string]float64{}}
			for i, m := range metrics {
				rec.Metrics[m] = values[i]
			}
			record(t, rec)
			for _, s := range sums {
				record(t, s)
				by[iters] = append(by[iters], s)
			}
			if v, ok := rec.Metrics["smsp__inst_executed.sum"]; ok {
				inst[iters] = append(inst[iters], v)
			}
		}
	}
	checkClock(t, by)
	// CUPTI-side control: the session counted this kernel if its executed
	// instruction count grows with the loop.
	if lo, hi := inst[itersArms[0]], inst[itersArms[1]]; len(lo) > 0 && len(hi) > 0 {
		if math.IsNaN(lo[0]) || hi[0] < 16*lo[0] {
			t.Fatalf("CUPTI control failed: smsp__inst_executed.sum %v at %d iters, %v at %d iters", lo, itersArms[0], hi, itersArms[1])
		}
	} else {
		t.Fatal("CUPTI control unavailable: smsp__inst_executed.sum not collected")
	}
	return by
}

// loadPatched applies the load gate to a retargeted image.
func loadPatched(t *testing.T, p sass.PatchedImage) []byte {
	t.Helper()
	if err := sass.AuthorizeLoad(p, os.Getenv); err != nil {
		t.Fatal(err)
	}
	return p.Bytes
}

// TestDevicePatchControls checks the patch path itself. Stripping the
// capmerc mirror alone must leave the probe's behavior unchanged, and a
// set 1 read retargeted to SR_CLOCKLO must store a clock between the set 0
// and set 2 clocks, which no unpatched read would.
func TestDevicePatchControls(t *testing.T) {
	dev := admitDevice(t)
	cubin, err := Cubin()
	if err != nil {
		t.Fatal(err)
	}
	stripped, secs, err := elfinspect.StripCapmerc(cubin, Kernel)
	if err != nil {
		t.Fatal(err)
	}
	if len(secs) == 0 {
		t.Fatal("embedded cubin has no capmerc mirror; the stripped arm controls nothing")
	}
	runPlain(t, dev, "stripped", stripped)

	pc, err := Retarget(cubin, []int{1}, func(old uint8) (uint8, bool) { return SelectorClockLo, old == PM(0) })
	if err != nil {
		t.Fatal(err)
	}
	p := loadProbe(t, dev, loadPatched(t, pc))
	if err := p.fill(); err != nil {
		t.Fatal(err)
	}
	if err := p.launch(itersArms[1]); err != nil {
		t.Fatal(err)
	}
	r, err := p.read()
	if err != nil {
		t.Fatal(err)
	}
	bad := 0
	for _, th := range r {
		if c := th[1].PM[0]; c == 0 || c < th[0].Clock || c > th[2].Clock {
			bad++
		}
	}
	record(t, summarize("patch-clock-control", p.g, itersArms[1], -1, r))
	if bad > 0 {
		t.Fatalf("patch control failed: %d of %d threads stored a set 1 PM0 slot outside [set 0 clock, set 2 clock]", bad, len(r))
	}
	t.Logf("patch control: %d of %d threads read SR_CLOCKLO through the retargeted slot", len(r), len(r))
}

func snapshotImage(t *testing.T) []byte {
	t.Helper()
	cubin, err := Cubin()
	if err != nil {
		t.Fatal(err)
	}
	p, err := Retarget(cubin, []int{0, 1, 2}, func(old uint8) (uint8, bool) { return old + 0x10, true })
	if err != nil {
		t.Fatal(err)
	}
	return loadPatched(t, p)
}

// TestDeviceSnapshot reads SR_SNAP_PM0..7 in place of SR_PM0..7, before
// and after the barrier, with no profiling session.
func TestDeviceSnapshot(t *testing.T) {
	dev := admitDevice(t)
	runPlain(t, dev, "snapshot", snapshotImage(t))
}

// TestDeviceSnapshotSession reads SR_SNAP_PM0..7 inside a range-profiler
// session.
func TestDeviceSnapshotSession(t *testing.T) {
	dev := admitDevice(t)
	var chip string
	if err := dev.WithContext(func() error {
		var err error
		chip, err = cuptix.ChipName(0)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	image, metrics := snapshotImage(t), availableMetrics(t, chip)
	for _, g := range []geometry{wide, deep} {
		t.Run(fmt.Sprintf("%dx%d", g.Blocks, g.Threads), func(t *testing.T) {
			runSession(t, dev, chip, "snapshot-session", g, image, metrics)
		})
	}
}
