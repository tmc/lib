package syncprobe_test

import (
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
	threads  = 96
)

// loads maps the load part of an arm's name to the bytes of each bulk
// copy in flight on the timed thread's SM.
var loads = map[string]int{"idle": 0, "bulk2k": 2048, "bulk": 8192, "bulk12k": 12288}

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
}

func newRig(t *testing.T, probe string) *rig {
	dev := cudatest.Require(t)
	r := &rig{t: t, dev: dev}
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

func (r *rig) launch(k kernel, grid int, args ...any) {
	r.t.Helper()
	err := cudalaunch.Kernel(k.fn).Grid(uint32(grid), 1, 1).Block(threads, 1, 1).
		SharedMem(uint32(loads["bulk12k"] * inflight)).On(r.stream).Launch(args...)
	if err != nil {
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
		k := kernels[a.op]
		var got []uint64
		for range warmups + 1 {
			fill(r, out, 0)
			r.launch(k, 1, out, word, r.src, uint64(srcBytes), uint32(a.reps), b2u(a.load != "idle"),
				uint32(loads[a.load]), uint32(inflight), uint32(maxSpin))
			got = read(r, out)
		}
		note := fmt.Sprintf("total_ns=%d failed_waits=%d stream_rounds=%d stream_bytes=%d sm=%d",
			got[0], got[2], got[3], got[3]*uint64(loads[a.load]*inflight), got[6])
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
			Probe: "P4", Arm: arm, Null: a.null, Sample: 2*(*pass) + i/len(arms),
			NS: float64(got[0]) / float64(a.reps), Unit: "device ns per repetition", Note: note,
		})
	}
}

type p5Arm struct {
	name       string // protocol, as the arm spells it
	proto      int
	slot       string
	k          int
	load       string
	delay      int
	noBarrier  bool // the producer's lane 0 sets the flag without waiting for the other lanes
	resetFence bool
	null       bool
}

func (a p5Arm) arm(part string) string {
	return fmt.Sprintf("%s%s/%s/%d/%s", a.name, part, a.slot, a.k, a.load)
}

// TestP5Device times a hand-off of k values from a producer block to a
// consumer block on another SM, 256 rounds per launch, for the fenced
// protocol A and the fence-free protocol B, in ABBA order. The consumer
// checks every value of every round. It skips without a device.
func TestP5Device(t *testing.T) {
	const rounds = 256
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
	out := alloc[uint64](r, 16)
	ctl := alloc[uint32](r, 32)
	t0s, t1s, resets := alloc[uint64](r, rounds), alloc[uint64](r, rounds), alloc[uint64](r, rounds)
	bufs := map[string]any{"bf16": alloc[uint16](r, 1024), "f32sum": alloc[uint32](r, 1024)}
	for i, a := range abba(arms) {
		k := kernels[a.slot]
		var got []uint64
		for range warmups + 1 {
			fill(r, out, 0)
			fill(r, ctl, 0)
			fill(r, t0s, 0)
			fill(r, t1s, 0)
			r.launch(k, 2, out, bufs[a.slot], ctl, t0s, t1s, resets, r.src, uint64(srcBytes),
				uint32(a.k), uint32(rounds), uint32(a.proto), b2u(a.noBarrier), uint32(a.delay), b2u(a.resetFence),
				b2u(a.load != "idle"), uint32(loads[a.load]), uint32(inflight), uint32(maxSpin))
			got = read(r, out)
		}
		arm := a.arm("")
		switch {
		case got[4] != 0:
			t.Errorf("%s: %d waits timed out", arm, got[4])
		case got[3] != 0 && a.proto != syncprobe.ProtoNoFence && a.proto != syncprobe.ProtoOneLane && !a.noBarrier:
			t.Errorf("%s: %d slots held the wrong value", arm, got[3])
		case got[0] == got[1]:
			t.Errorf("%s: producer and consumer both ran on SM %d", arm, got[0])
		case got[5] != 0 || got[6] != 0:
			t.Errorf("%s: bulk stream did not start (%d) or timed out (%d)", arm, got[5], got[6])
		case a.load == "bulk" && got[2] == 0:
			t.Errorf("%s: no bulk copy completed", arm)
		}
		if got[4] != 0 {
			continue // the stamps of a round that timed out mean nothing
		}
		start, end := read(r, t0s), read(r, t1s)
		lat := make([]float64, rounds)
		for j := range lat {
			lat[j] = float64(int64(end[j] - start[j]))
		}
		slices.Sort(lat)
		note := fmt.Sprintf("rounds=%d round_p50=%.0f round_min=%.0f round_max=%.0f mismatches=%d stale=%d lanes=%#x timeouts=%d producer_sm=%d consumer_sm=%d stream_rounds=%d",
			rounds, lat[rounds/2], lat[0], lat[rounds-1], got[3], got[8], got[9], got[4], got[0], got[1], got[2])
		sample := 2*(*pass) + i/len(arms)
		r.write(k, syncprobe.Sample{
			Probe: "P5", Arm: arm, Null: a.null, Sample: sample,
			NS: mean(lat), Unit: "device ns per hand-off, mean of rounds", Note: note,
		})
		var reset []float64
		for _, v := range read(r, resets) {
			reset = append(reset, float64(v))
		}
		r.write(k, syncprobe.Sample{
			Probe: "P5", Arm: a.arm(".reset"), Null: a.null, Sample: sample,
			NS: mean(reset), Unit: "device ns per reset, mean of rounds", Note: note,
		})
	}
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
