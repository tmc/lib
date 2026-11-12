package syncprobe_test

import (
	"cmp"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprobe/syncprobe"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

var (
	outDir  = flag.String("syncprobe.out", "", "directory for the device tests' JSONL; files must not exist")
	cubins  = flag.String("syncprobe.cubins", "", "directory to write each kernel's cubin to")
	pass    = flag.Int("syncprobe.pass", 0, "index of this process among the run's processes")
	opsFlag = flag.String("syncprobe.ops", "", "comma-separated P4 ops to run; all when empty")
)

const (
	warmups  = 2
	maxSpin  = 1 << 18
	inflight = 4 // bulk copies in flight
	srcBytes = 128 << 20
	threads  = 320
)

// A load is what streams on the timed thread's SM: warps that each keep
// inflight bulk copies of chunk bytes in flight.
type load struct{ warps, chunk int }

func (l load) shared() int { return max(l.warps*l.chunk*inflight, 16) }

// gbps returns the rate of rounds rounds of the load's copies in ns.
func (l load) gbps(rounds, ns uint64) float64 {
	if ns == 0 {
		return 0
	}
	return float64(rounds) * float64(l.chunk*inflight) / float64(ns)
}

// loads maps the load part of an arm's name to its load.
var loads = map[string]load{
	"idle": {}, "bulk2k": {1, 2048}, "bulk": {1, 8192}, "bulk12k": {1, 12288},
	"w1x2k": {1, 2048}, "w2x2k": {2, 2048}, "w4x2k": {4, 2048}, "w8x2k": {8, 2048},
	"w1x4k": {1, 4096}, "w2x4k": {2, 4096}, "w4x4k": {4, 4096}, "w6x4k": {6, 4096}, "w8x3k": {8, 3072},
	"w1x8k": {1, 8192}, "w2x8k": {2, 8192}, "w3x8k": {3, 8192},
}

// streamLoads lists the loads of the stream sweep, lightest first.
var streamLoads = []string{
	"w1x2k", "w2x2k", "w4x2k", "w8x2k", "w1x4k", "w2x4k", "w4x4k", "w6x4k", "w8x3k", "w1x8k", "w2x8k", "w3x8k",
}

// A rig is a device with what every launch of a probe needs.
type rig struct {
	t      *testing.T
	dev    *cuda.Device
	stream *cuda.Stream
	src    cudamem.Slice[byte]
	sms    int
	driver string
	nvrtc  string
	out    *os.File
	order  int
	block  int // threads per block
}

func newRig(t *testing.T, probe string) *rig {
	dev := cudatest.Require(t)
	r := &rig{t: t, dev: dev, block: threads}
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	if r.sms, err = dev.MultiprocessorCount(); err != nil {
		t.Fatal(err)
	}
	v, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := nvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	r.driver, r.nvrtc = fmt.Sprintf("cuda driver api %d", v), fmt.Sprintf("nvrtc %d.%d", major, minor)
	t.Logf("device: %s, %d SMs, %s, %s", name, r.sms, r.driver, r.nvrtc)
	if r.stream, err = dev.NewStream(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(r.stream.Close) })
	// The source of the bulk loads is written once, so that its pages exist.
	if r.src, err = cudamem.Alloc[byte](dev, srcBytes); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(r.src.Free) })
	host := make([]byte, srcBytes)
	for i := range host {
		host[i] = byte(i*7 + i>>12)
	}
	if err := r.src.CopyFromHost(host); err != nil {
		t.Fatal(err)
	}
	if *outDir != "" {
		name := filepath.Join(*outDir, fmt.Sprintf("%s-%02d.jsonl", probe, *pass))
		if r.out, err = os.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := r.out.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	return r
}

// A kernel is a compiled and loaded probe kernel.
type kernel struct {
	fn    driver.Function
	bytes int
	sha   string
}

// compile compiles src and returns its kernel fn. It reports a compile
// error instead of failing, since some spellings are expected not to
// assemble.
func (r *rig) compile(name, src, fn string) (kernel, error) {
	compiled, err := nvrtcx.Compile(src, nvrtcx.WithDeviceArch(r.dev), nvrtcx.WithNoCache())
	if err != nil {
		return kernel{}, err
	}
	cubin := compiled.CUBIN()
	if *cubins != "" {
		file := filepath.Join(*cubins, strings.NewReplacer("/", "_", "+", "_").Replace(name)+".cubin")
		if err := os.WriteFile(file, cubin, 0o644); err != nil {
			r.t.Fatal(err)
		}
	}
	mod, err := compiled.Load(r.dev)
	if err != nil {
		return kernel{}, fmt.Errorf("load: %w", err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(mod.Close) })
	f, err := mod.Function(fn)
	if err != nil {
		r.t.Fatal(err)
	}
	return kernel{fn: f, bytes: len(cubin), sha: fmt.Sprintf("%x", sha256.Sum256(cubin))}, nil
}

func (r *rig) launcher(k kernel, grid, shared int) *cudalaunch.Launcher {
	return cudalaunch.Kernel(k.fn).Grid(uint32(grid), 1, 1).Block(uint32(r.block), 1, 1).SharedMem(uint32(shared)).On(r.stream)
}

// launch runs k on grid blocks with shared bytes of dynamic shared memory
// and waits for it.
func (r *rig) launch(k kernel, grid, shared int, args ...any) {
	r.t.Helper()
	l := r.launcher(k, grid, shared)
	if err := l.PrepareSharedMem(r.dev); err != nil {
		r.t.Fatal(err)
	}
	if err := l.Launch(args...); err != nil {
		r.t.Fatal(err)
	}
	if err := r.stream.Synchronize(nil); err != nil {
		r.t.Fatal(err)
	}
}

func (r *rig) write(k kernel, s syncprobe.Sample) {
	r.t.Helper()
	s.SMs, s.CodeBytes, s.CubinSHA256, s.Driver, s.Toolkit = r.sms, k.bytes, k.sha, r.driver, r.nvrtc
	s.Order = r.order
	r.order++
	r.t.Logf("%-34s null=%-5v sample=%d  %10.1f %s  %s", s.Arm, s.Null, s.Sample, s.NS, s.Unit, s.Note)
	if r.out == nil {
		return
	}
	b, err := json.Marshal(s)
	if err != nil {
		r.t.Fatal(err)
	}
	if _, err := r.out.Write(append(b, '\n')); err != nil {
		r.t.Fatal(err)
	}
}

func alloc[T any](r *rig, n int) cudamem.Slice[T] {
	r.t.Helper()
	s, err := cudamem.Alloc[T](r.dev, n)
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { r.dev.WithContext(s.Free) })
	return s
}

func fill[T any](r *rig, s cudamem.Slice[T], v T) {
	r.t.Helper()
	if err := s.CopyFromHost(slices.Repeat([]T{v}, s.Len())); err != nil {
		r.t.Fatal(err)
	}
}

func read[T any](r *rig, s cudamem.Slice[T]) []T {
	r.t.Helper()
	got := make([]T, s.Len())
	if err := s.CopyToHost(got); err != nil {
		r.t.Fatal(err)
	}
	return got
}

// abba returns arms followed by arms reversed.
func abba[T any](arms []T) []T {
	back := slices.Clone(arms)
	slices.Reverse(back)
	return append(slices.Clone(arms), back...)
}

type p4Arm struct {
	op   string
	load string
	reps int
	null bool
}

// TestP4Device times each primitive of [syncprobe.Ops] in one thread of a
// one-block grid while a second warp of the block is idle or streams bulk
// loads, in ABBA order. Each sample follows two untimed launches of the
// same arm. It skips without a device.
func TestP4Device(t *testing.T) {
	r := newRig(t, "p4")
	kernels := make(map[string]kernel)
	var arms []p4Arm
	// doubled lists the ops also run at twice the repetitions: twice the
	// work must take twice the time.
	doubled := []string{"empty", "ld.acquire.gpu", "threadfence", "st+threadfence", "mbarrier.pingpong"}
	// swept lists the ops also run under smaller and larger bulk copies.
	swept := []string{"poll.relaxed.gpu", "poll.acquire.gpu", "threadfence", "st+threadfence"}
	for _, op := range syncprobe.Ops {
		if *opsFlag != "" && !slices.Contains(strings.Split(*opsFlag, ","), op.Name) {
			continue
		}
		k, err := r.compile("p4-"+op.Name, syncprobe.P4Source(op), "p4")
		if err != nil {
			t.Logf("%s: does not build: %v", op.Name, firstLine(err))
			continue
		}
		kernels[op.Name] = k
		if slices.Contains(swept, op.Name) {
			arms = append(arms,
				p4Arm{op: op.Name, load: "bulk2k", reps: 4096},
				p4Arm{op: op.Name, load: "bulk12k", reps: 4096})
		}
		for _, load := range []string{"idle", "bulk"} {
			arms = append(arms, p4Arm{op: op.Name, load: load, reps: 4096})
			if slices.Contains(doubled, op.Name) {
				arms = append(arms, p4Arm{op: op.Name, load: load, reps: 8192})
			}
			if slices.Contains(doubled, op.Name) {
				arms = append(arms, p4Arm{op: op.Name, load: load, reps: 4096, null: true})
			}
		}
	}
	out := alloc[uint64](r, 8)
	word := alloc[uint32](r, 16)
	fill(r, word, 1)
	for i, a := range abba(arms) {
		r.p4("P4", kernels[a.op], a, out, word, 2*(*pass)+i/len(arms))
	}
}

// p4 launches the P4 kernel k for arm a twice untimed and once timed,
// checks the run and writes the sample.
func (r *rig) p4(probe string, k kernel, a p4Arm, out cudamem.Slice[uint64], word cudamem.Slice[uint32], sample int) {
	t := r.t
	t.Helper()
	l := loads[a.load]
	var got []uint64
	for range warmups + 1 {
		fill(r, out, 0)
		r.launch(k, 1, l.shared(), out, word, r.src, uint64(srcBytes), uint32(a.reps), uint32(l.warps),
			uint32(l.chunk), uint32(inflight), uint32(maxSpin))
		got = read(r, out)
	}
	note := fmt.Sprintf("total_ns=%d failed_waits=%d stream_rounds=%d stream_gbps=%.1f sm=%d",
		got[0], got[2], got[3], l.gbps(got[3], got[0]), got[6])
	arm := fmt.Sprintf("%s/%s/%d", a.op, a.load, a.reps)
	switch {
	case got[2] != 0:
		t.Errorf("%s: %d waits timed out", arm, got[2])
	case got[4] != 0 || got[5] != 0:
		t.Errorf("%s: bulk stream did not start (%d) or timed out (%d)", arm, got[4], got[5])
	case a.load != "idle" && got[3] == 0 && got[0] > 100_000:
		t.Errorf("%s: no bulk copy completed in the timed window", arm)
	case a.load == "idle" && got[3] != 0:
		t.Errorf("%s: %d bulk rounds in an idle arm", arm, got[3])
	}
	r.write(k, syncprobe.Sample{
		Probe: probe, Arm: arm, Null: a.null, Sample: sample,
		NS: float64(got[0]) / float64(a.reps), Unit: "device ns per repetition", Note: note,
	})
}

const p5Rounds = 256 // hand-offs per launch of the P5 kernel

type p5Arm struct {
	name       string // protocol, as the arm spells it
	proto      int
	slot       string
	k          int
	load       string
	place      string // names the SMs in the arm, in place of the load
	delay      int
	noBarrier  bool // the producer's lane 0 sets the flag without waiting for the other lanes
	resetFence bool
	null       bool
}

func (a p5Arm) arm(part string) string {
	return fmt.Sprintf("%s%s/%s/%d/%s", a.name, part, a.slot, a.k, cmp.Or(a.place, a.load))
}

// TestP5Device times a hand-off of k values from a producer block to a
// consumer block on another SM, 256 rounds per launch, for the fenced
// protocol A and the fence-free protocol B, in ABBA order. The consumer
// checks every value of every round. It skips without a device.
func TestP5Device(t *testing.T) {
	const rounds = p5Rounds
	r := newRig(t, "p5")
	kernels := make(map[string]kernel)
	for _, slot := range syncprobe.Slots {
		k, err := r.compile("p5-"+slot.Name, syncprobe.P5Source(slot), "p5")
		if err != nil {
			t.Fatalf("%s: %v", slot.Name, err)
		}
		kernels[slot.Name] = k
	}
	var arms []p5Arm
	for _, load := range []string{"idle", "bulk"} {
		for _, k := range []int{1, 32, 256, 1024} {
			arms = append(arms,
				p5Arm{name: "A", proto: syncprobe.ProtoFence, slot: "bf16", k: k, load: load},
				p5Arm{name: "Arelaxed", proto: syncprobe.ProtoRelaxed, slot: "bf16", k: k, load: load},
				p5Arm{name: "B", proto: syncprobe.ProtoData, slot: "bf16", k: k, load: load, resetFence: true},
				p5Arm{name: "Bseq", proto: syncprobe.ProtoDataSeq, slot: "bf16", k: k, load: load, resetFence: true},
			)
		}
		arms = append(arms,
			p5Arm{name: "A", proto: syncprobe.ProtoFence, slot: "bf16", k: 32, load: load, null: true},
			p5Arm{name: "Asys", proto: syncprobe.ProtoFenceSys, slot: "bf16", k: 32, load: load},
			p5Arm{name: "Anofence", proto: syncprobe.ProtoNoFence, slot: "bf16", k: 32, load: load},
			p5Arm{name: "Aonelane", proto: syncprobe.ProtoOneLane, slot: "bf16", k: 32, load: load},
			p5Arm{name: "Anobarrier", proto: syncprobe.ProtoFence, slot: "bf16", k: 32, load: load, noBarrier: true},
			p5Arm{name: "Bnoresetfence", proto: syncprobe.ProtoData, slot: "bf16", k: 32, load: load},
			p5Arm{name: "A", proto: syncprobe.ProtoFence, slot: "f32sum", k: 256, load: load},
			p5Arm{name: "B", proto: syncprobe.ProtoData, slot: "f32sum", k: 256, load: load, resetFence: true},
		)
	}
	// The positive control: a producer that reads the clock 256 or 512
	// times between starting the clock and its first store.
	for _, d := range []int{256, 512} {
		arms = append(arms,
			p5Arm{name: fmt.Sprintf("A+d%d", d), proto: syncprobe.ProtoFence, slot: "bf16", k: 32, load: "idle", delay: d},
			p5Arm{name: fmt.Sprintf("B+d%d", d), proto: syncprobe.ProtoData, slot: "bf16", k: 32, load: "idle", delay: d, resetFence: true},
		)
	}
	b := newP5Bench(r, kernels)
	for i, a := range abba(arms) {
		b.sample("P5", a, 2, syncprobe.AnySM, syncprobe.AnySM, 2*(*pass)+i/len(arms), true)
	}
}

// A p5Bench holds what launches of the P5 kernels share.
type p5Bench struct {
	r                *rig
	kernels          map[string]kernel // by slot name
	out              cudamem.Slice[uint64]
	ctl              cudamem.Slice[uint32]
	t0s, t1s, resets cudamem.Slice[uint64]
	bufs             map[string]any
}

func newP5Bench(r *rig, kernels map[string]kernel) *p5Bench {
	return &p5Bench{
		r: r, kernels: kernels,
		out: alloc[uint64](r, 16), ctl: alloc[uint32](r, 64),
		t0s: alloc[uint64](r, p5Rounds), t1s: alloc[uint64](r, p5Rounds), resets: alloc[uint64](r, p5Rounds),
		bufs: map[string]any{"bf16": alloc[uint16](r, 1024), "f32sum": alloc[uint32](r, 1024)},
	}
}

// sample launches arm a twice untimed and once timed, on grid blocks with
// the producer on SM psm and the consumer on SM csm, checks the run, and
// writes its hand-off latency and, if resets is set, its reset time.
func (b *p5Bench) sample(probe string, a p5Arm, grid int, psm, csm uint32, sample int, resets bool) {
	r, t := b.r, b.r.t
	t.Helper()
	k := b.kernels[a.slot]
	var got []uint64
	for range warmups + 1 {
		got = r.p5(k, a, grid, psm, csm, b.out, b.bufs[a.slot], b.ctl, b.t0s, b.t1s, b.resets)
	}
	arm := a.arm("")
	switch {
	case got[4] != 0:
		t.Errorf("%s: %d waits timed out", arm, got[4])
	case got[3] != 0 && a.proto != syncprobe.ProtoNoFence && a.proto != syncprobe.ProtoOneLane && !a.noBarrier:
		t.Errorf("%s: %d slots held the wrong value", arm, got[3])
	case got[0] == got[1]:
		t.Errorf("%s: producer and consumer both ran on SM %d", arm, got[0])
	case psm != syncprobe.AnySM && (got[0] != uint64(psm) || got[1] != uint64(csm)):
		t.Errorf("%s: ran on SMs %d and %d", arm, got[0], got[1])
	case got[5] != 0 || got[6] != 0:
		t.Errorf("%s: bulk stream did not start (%d) or timed out (%d)", arm, got[5], got[6])
	case loads[a.load].warps != 0 && got[2] == 0:
		t.Errorf("%s: no bulk copy completed", arm)
	}
	if got[4] != 0 {
		return // the stamps of a round that timed out mean nothing
	}
	start, end := read(r, b.t0s), read(r, b.t1s)
	lat := make([]float64, p5Rounds)
	for j := range lat {
		lat[j] = float64(int64(end[j] - start[j]))
	}
	slices.Sort(lat)
	note := fmt.Sprintf("rounds=%d round_p50=%.0f round_min=%.0f round_max=%.0f mismatches=%d stale=%d lanes=%#x timeouts=%d producer_sm=%d consumer_sm=%d stream_rounds=%d stream_gbps=%.1f",
		p5Rounds, lat[p5Rounds/2], lat[0], lat[p5Rounds-1], got[3], got[8], got[9], got[4], got[0], got[1], got[2],
		loads[a.load].gbps(got[2], got[10]))
	r.write(k, syncprobe.Sample{
		Probe: probe, Arm: arm, Null: a.null, Sample: sample,
		NS: mean(lat), Unit: "device ns per hand-off, mean of rounds", Note: note,
	})
	if !resets {
		return
	}
	var reset []float64
	for _, v := range read(r, b.resets) {
		reset = append(reset, float64(v))
	}
	r.write(k, syncprobe.Sample{
		Probe: probe, Arm: a.arm(".reset"), Null: a.null, Sample: sample,
		NS: mean(reset), Unit: "device ns per reset, mean of rounds", Note: note,
	})
}

// p5Kernels compiles the P5 kernel for each of the named slots.
func p5Kernels(r *rig, slots ...string) map[string]kernel {
	kernels := make(map[string]kernel)
	for _, slot := range syncprobe.Slots {
		if !slices.Contains(slots, slot.Name) {
			continue
		}
		k, err := r.compile("p5-"+slot.Name, syncprobe.P5Source(slot), "p5")
		if err != nil {
			r.t.Fatalf("%s: %v", slot.Name, err)
		}
		kernels[slot.Name] = k
	}
	return kernels
}

// TestPairsDevice repeats the idle hand-off of 32 and of 256 values with
// the producer and the consumer on chosen SMs, near and far apart in SM
// id, by launching a block per SM and letting the blocks that find
// themselves on the chosen two take the roles. It skips without a device.
func TestPairsDevice(t *testing.T) {
	r := newRig(t, "pairs")
	c, err := r.compile("census", syncprobe.CensusSource(), "census")
	if err != nil {
		t.Fatal(err)
	}
	seen := alloc[uint32](r, r.sms)
	fill(r, seen, syncprobe.AnySM)
	r.launch(c, r.sms, 16, seen)
	blockSM := read(r, seen)
	sm := slices.Compact(slices.Sorted(slices.Values(blockSM)))
	t.Logf("SM of each of %d blocks: %v", r.sms, blockSM)
	if len(sm) < 8 {
		t.Fatalf("blocks landed on %d SMs, want at least 8", len(sm))
	}
	n := len(sm)
	pairs := [][2]uint32{
		{sm[0], sm[1]}, {sm[1], sm[0]}, {sm[0], sm[2]}, {sm[0], sm[n/4]}, {sm[0], sm[n/2]}, {sm[0], sm[n-1]},
		{sm[n-1], sm[0]}, {sm[n/2-1], sm[n/2]}, {sm[n/4], sm[3*n/4]}, {sm[n-2], sm[n-1]}, {sm[n/8], sm[7*n/8]},
		{sm[n/2], sm[n/2+2]},
	}
	type placed struct {
		p5Arm
		pair [2]uint32
		grid int
	}
	var arms []placed
	for _, k := range []int{32, 256} {
		protos := []p5Arm{
			{name: "A", proto: syncprobe.ProtoFence, slot: "bf16", k: k, load: "idle"},
			{name: "B", proto: syncprobe.ProtoData, slot: "bf16", k: k, load: "idle", resetFence: true},
		}
		for _, a := range protos {
			// The two-block launch of TestP5Device, for reference.
			a.place = "blocks01"
			arms = append(arms, placed{a, [2]uint32{syncprobe.AnySM, syncprobe.AnySM}, 2})
			for i, pair := range pairs {
				a.place = fmt.Sprintf("sm%d-%d", pair[0], pair[1])
				arms = append(arms, placed{a, pair, r.sms})
				if i == 0 {
					a.null = true
					arms = append(arms, placed{a, pair, r.sms})
					a.null = false
				}
			}
		}
	}
	b := newP5Bench(r, p5Kernels(r, "bf16"))
	for i, a := range abba(arms) {
		b.sample("P5P", a.p5Arm, a.grid, a.pair[0], a.pair[1], 2*(*pass)+i/len(arms), false)
	}
}

// TestStreamDevice repeats the fence and poll of P4 and the 256-value
// hand-off of P5 under heavier streams: one to eight warps of the SM each
// keeping four bulk copies in flight. Each sample's note carries the GB/s
// the stream reached while it was timed. It skips without a device.
func TestStreamDevice(t *testing.T) {
	r := newRig(t, "stream")
	var arms4 []p4Arm
	kernels4 := make(map[string]kernel)
	var names []string
	for _, op := range syncprobe.Ops {
		if !slices.Contains([]string{"threadfence", "st+threadfence", "poll.acquire.gpu", "poll.relaxed.gpu"}, op.Name) {
			continue
		}
		k, err := r.compile("p4-"+op.Name, syncprobe.P4Source(op), "p4")
		if err != nil {
			t.Fatalf("%s: %v", op.Name, err)
		}
		kernels4[op.Name] = k
		if names == nil {
			names = []string{"idle"}
			for _, name := range streamLoads {
				if err := r.launcher(k, 1, loads[name].shared()).PrepareSharedMem(r.dev); err != nil {
					t.Logf("%s: no room for %d bytes of shared memory: %v", name, loads[name].shared(), err)
					continue
				}
				names = append(names, name)
			}
		}
		for _, name := range names {
			arms4 = append(arms4, p4Arm{op: op.Name, load: name, reps: 4096})
		}
		arms4 = append(arms4, p4Arm{op: op.Name, load: "idle", reps: 4096, null: true})
	}
	out := alloc[uint64](r, 8)
	word := alloc[uint32](r, 16)
	fill(r, word, 1)
	for i, a := range abba(arms4) {
		r.p4("P4S", kernels4[a.op], a, out, word, 2*(*pass)+i/len(arms4))
	}

	var arms5 []p5Arm
	for _, name := range names {
		arms5 = append(arms5,
			p5Arm{name: "A", proto: syncprobe.ProtoFence, slot: "bf16", k: 256, load: name},
			p5Arm{name: "B", proto: syncprobe.ProtoData, slot: "bf16", k: 256, load: name, resetFence: true})
	}
	arms5 = append(arms5, p5Arm{name: "A", proto: syncprobe.ProtoFence, slot: "bf16", k: 256, load: "idle", null: true})
	b := newP5Bench(r, p5Kernels(r, "bf16"))
	for i, a := range abba(arms5) {
		b.sample("P5S", a, 2, syncprobe.AnySM, syncprobe.AnySM, 2*(*pass)+i/len(arms5), false)
	}
}

type nbArm struct {
	work, poll, where string
	n                 int
	null              bool
}

// TestNeighbourDevice times fixed work in one warp, alone or beside seven
// more warps doing the same, while 0, 1, 2, 4 or 8 other warps poll a
// word that does not change, on the workers' SM and, as the control, on
// another SM. It skips without a device.
func TestNeighbourDevice(t *testing.T) {
	r := newRig(t, "neighbour")
	r.block = 512
	k, err := r.compile("neighbour", syncprobe.NeighbourSource(), "neighbour")
	if err != nil {
		t.Fatal(err)
	}
	type work struct {
		name  string
		kind  int
		warps int
		iters int
	}
	works := []work{
		{"arith", syncprobe.WorkArith, 1, 1 << 19},
		{"arith8w", syncprobe.WorkArith, 8, 1 << 19},
		{"shared", syncprobe.WorkShared, 1, 1 << 18},
		{"shared8w", syncprobe.WorkShared, 8, 1 << 18},
		{"global", syncprobe.WorkGlobal, 1, 1 << 14},
		{"global8w", syncprobe.WorkGlobal, 8, 1 << 14},
		{"bulk", syncprobe.WorkBulk, 1, 1 << 10},
	}
	polls := map[string]int{
		"none": 0, "acquire": syncprobe.PollAcquire, "relaxed": syncprobe.PollRelaxed, "backoff": syncprobe.PollBackoff,
	}
	var arms []nbArm
	for _, w := range works {
		arms = append(arms,
			nbArm{work: w.name, poll: "none", where: "none"},
			nbArm{work: w.name, poll: "none", where: "none", null: true})
		for _, poll := range []string{"acquire", "relaxed", "backoff"} {
			for _, where := range []string{"same", "other"} {
				for _, n := range []int{1, 2, 4, 8} {
					arms = append(arms, nbArm{work: w.name, poll: poll, where: where, n: n})
				}
			}
		}
	}
	out := alloc[uint64](r, 8)
	ctl := alloc[uint32](r, 64)
	words, err := cudamem.Reinterpret[uint32](r.src)
	if err != nil {
		t.Fatal(err)
	}
	for i, a := range abba(arms) {
		w := works[slices.IndexFunc(works, func(w work) bool { return w.name == a.work })]
		var got []uint64
		var c []uint32
		for range warmups + 1 {
			fill(r, out, 0)
			fill(r, ctl, 0)
			r.launch(k, 2, loads["bulk"].shared(), out, ctl, words, uint64(words.Len()),
				uint32(w.kind), uint32(w.warps), uint32(w.iters), uint32(polls[a.poll]), uint32(a.n), b2u(a.where == "other"), uint32(maxSpin))
			got, c = read(r, out), read(r, ctl)
		}
		arm := fmt.Sprintf("nb/%s/%s/%s/%d", a.work, a.poll, a.where, a.n)
		switch {
		case got[2] != 0:
			t.Errorf("%s: the pollers did not start", arm)
		case c[48] != 0:
			t.Errorf("%s: %d pollers stopped before the work did", arm, c[48])
		case a.n != 0 && (int(c[16]) != a.n || c[32] == 0):
			t.Errorf("%s: %d pollers made %d polls", arm, c[16], c[32])
		case got[3] == got[4]:
			t.Errorf("%s: both blocks ran on SM %d", arm, got[3])
		case got[5] != 0:
			t.Errorf("%s: a bulk copy timed out", arm)
		}
		r.write(k, syncprobe.Sample{
			Probe: "P7", Arm: arm, Null: a.null, Sample: 2*(*pass) + i/len(arms),
			NS: float64(got[0]) / float64(w.iters), Unit: "device ns per repetition of the work",
			Note: fmt.Sprintf("total_ns=%d pollers=%d polls=%d worker_sm=%d other_sm=%d", got[0], c[16], c[32], got[3], got[4]),
		})
	}
}

// p5 launches the P5 kernel k for arm a on grid blocks, with the producer
// on SM psm and the consumer on SM csm, and returns its out words.
func (r *rig) p5(k kernel, a p5Arm, grid int, psm, csm uint32, out cudamem.Slice[uint64], buf any,
	ctl cudamem.Slice[uint32], t0s, t1s, resets cudamem.Slice[uint64]) []uint64 {
	r.t.Helper()
	fill(r, out, 0)
	fill(r, ctl, 0)
	fill(r, t0s, 0)
	fill(r, t1s, 0)
	l := loads[a.load]
	r.launch(k, grid, l.shared(), out, buf, ctl, t0s, t1s, resets, r.src, uint64(srcBytes),
		uint32(a.k), uint32(p5Rounds), uint32(a.proto), b2u(a.noBarrier), uint32(a.delay), b2u(a.resetFence),
		uint32(l.warps), uint32(l.chunk), uint32(inflight), uint32(maxSpin), psm, csm)
	return read(r, out)
}

func mean(v []float64) float64 {
	var sum float64
	for _, x := range v {
		sum += x
	}
	return sum / float64(len(v))
}

func b2u(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}

// firstLine returns the first line of err that names an error.
func firstLine(err error) string {
	for line := range strings.Lines(err.Error()) {
		if strings.Contains(line, "error") {
			return strings.TrimSpace(line)
		}
	}
	return err.Error()
}
