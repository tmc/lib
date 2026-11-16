package sfuprobe_test

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/nvrtc"
	nvrtcx "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	cudalaunch "github.com/tmc/lib/nvidia/x/cuda"
	cudamem "github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/sfuprobe"
)

var (
	outFile  = flag.String("sfuprobe.out", "", "file for the device test's JSONL; it must not exist")
	samples  = flag.Int("sfuprobe.n", 20, "timed launches per arm")
	iters    = flag.Int("sfuprobe.iters", 256, "loop trips per launch of a throughput arm")
	nvdisasm = flag.String("sfuprobe.nvdisasm", "", "nvdisasm to run; the CUDA toolkit's or PATH's when empty")
)

const (
	warmups = 2
	chains  = 8    // accumulators per thread in the throughput arms
	block   = 1024 // threads per block in the throughput arms: 32 warps per SM
	lean    = 128  // threads per block in the control: one warp per SM sub-partition
)

// An arm is one kernel and launch shape.
type arm struct {
	name    string // "throughput" or "control"
	op      sfuprobe.Op
	chains  int
	threads int
	iters   int

	fn   driver.Function
	sass int // op.Opcode instructions per loop trip
	mix  map[string]int
	sha  string
}

// TestSFUThroughput times each operation's kernel with 8 chains and 32
// warps on every SM, after checking in its machine code that the timed
// loop executes the operation's opcode, and logs the medians of
// instructions per SM per clock and their ratios to FFMA. As a control
// that can fail, it times ex2 with one warp per SM sub-partition at 1 and
// 8 chains and fails unless 8 chains run at least twice as fast: a kernel
// that is not limited by the unit's throughput at 8 chains, or an
// instrument that cannot see latency, would not. It skips without a
// device.
func TestSFUThroughput(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	dev, owner := cudatest.RequireOwned(ctx, t)

	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	sms, err := dev.MultiprocessorCount()
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	v, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}
	nmajor, nminor, err := nvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	tool, err := cudatool.LookTool(cudasass.ToolName, *nvdisasm)
	if err != nil {
		t.Fatalf("the SASS check needs nvdisasm: %v", err)
	}
	base := sfuprobe.Result{
		Probe: "sfu", SMs: sms, Device: name, Arch: fmt.Sprintf("sm_%d%d", major, minor),
		Driver: fmt.Sprintf("cuda driver api %d", v), Toolkit: fmt.Sprintf("nvrtc %d.%d", nmajor, nminor),
	}
	t.Logf("device: %s, %s, %d SMs, %s, %s, %s", name, base.Arch, sms, base.Driver, base.Toolkit, tool)

	stream, err := dev.NewStream()
	owner.DeferStream(stream)
	if err != nil {
		t.Fatal(err)
	}
	sink, err := cudamem.Alloc[float32](dev, sms*block)
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(func() error { return dev.WithContext(sink.Close) })
	stamps, err := cudamem.Alloc[uint64](dev, sms*sfuprobe.Words)
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(func() error { return dev.WithContext(stamps.Close) })

	var arms []*arm
	for _, op := range sfuprobe.Ops {
		if 10*major+minor < op.MinArch {
			t.Logf("%s: needs compute capability %d, device has %d%d; not run", op.Name, op.MinArch, major, minor)
			continue
		}
		arms = append(arms, &arm{name: "throughput", op: op, chains: chains, threads: block, iters: *iters})
	}
	ex2, err := sfuprobe.Lookup("ex2")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []int{1, chains} {
		arms = append(arms, &arm{name: "control", op: ex2, chains: c, threads: lean, iters: 4 * *iters})
	}

	dis := cudasass.Disassembler{Path: tool}
	for _, a := range arms {
		src, err := sfuprobe.Source(a.op.Name, a.chains, a.iters)
		if err != nil {
			t.Fatal(err)
		}
		compiled, err := nvrtcx.Compile(src, nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache())
		if err != nil {
			t.Fatalf("%s: compile: %v", a.op.Name, err)
		}
		cubin := compiled.CUBIN()
		a.sha = fmt.Sprintf("%x", sha256.Sum256(cubin))
		out, err := dis.Disassemble(ctx, cubin, cudasass.Options{})
		if err != nil {
			t.Fatalf("%s: disassemble: %v\n%s", a.op.Name, err, out.Stderr)
		}
		loop, err := sfuprobe.Loop(string(out.Stdout), sfuprobe.Kernel(a.op.Name))
		if err != nil {
			t.Fatalf("%s: %v", a.op.Name, err)
		}
		a.mix = sfuprobe.CountOps(loop)
		ptx := sfuprobe.Unroll * a.chains
		if a.sass, err = sfuprobe.Check(a.op, a.mix, ptx); err != nil {
			t.Fatalf("%s chains=%d: SASS check: %v", a.op.Name, a.chains, err)
		}
		if a.sass != ptx {
			t.Logf("%s chains=%d: loop executes %d %s for %d PTX %s; rate is per %s executed",
				a.op.Name, a.chains, a.sass, a.op.Opcode, ptx, a.op.PTX, a.op.Opcode)
		}
		mod, err := compiled.Load(dev)
		if err != nil {
			t.Fatalf("%s: load: %v", a.op.Name, err)
		}
		owner.Defer(func() error { return dev.WithContext(mod.Close) })
		if a.fn, err = mod.Function(sfuprobe.Kernel(a.op.Name)); err != nil {
			t.Fatal(err)
		}
	}

	var out *os.File
	if *outFile != "" {
		if out, err = os.OpenFile(*outFile, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644); err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := out.Close(); err != nil {
				t.Error(err)
			}
		}()
	}

	zero, host := make([]uint64, sms*sfuprobe.Words), make([]uint64, sms*sfuprobe.Words)
	run := func(a *arm) (sfuprobe.Launch, error) {
		if err := stamps.CopyFromHost(zero); err != nil {
			return sfuprobe.Launch{}, err
		}
		l := cudalaunch.RawKernel(a.fn).Grid(uint32(sms), 1, 1).Block(uint32(a.threads), 1, 1).On(stream)
		if err := l.Launch(sink, stamps, float32(1e-3)); err != nil {
			return sfuprobe.Launch{}, fmt.Errorf("launch: %w", err)
		}
		if err := stream.Synchronize(nil); err != nil {
			return sfuprobe.Launch{}, fmt.Errorf("synchronize: %w", err)
		}
		if err := stamps.CopyToHost(host); err != nil {
			return sfuprobe.Launch{}, err
		}
		return sfuprobe.Analyze(host, a.threads, float64(a.iters*a.sass))
	}
	for _, a := range arms {
		for range warmups {
			if _, err := run(a); err != nil {
				t.Fatalf("%s %s chains=%d: warmup: %v", a.name, a.op.Name, a.chains, err)
			}
		}
	}

	var results []sfuprobe.Result
	order := slices.Clone(arms)
	for s := range *samples {
		slices.Reverse(order) // ABBA over samples
		for _, a := range order {
			l, err := run(a)
			if err != nil {
				t.Fatalf("%s %s chains=%d sample %d: %v", a.name, a.op.Name, a.chains, s, err)
			}
			r := base
			r.Arm, r.Op, r.Opcode, r.Sample = a.name, a.op.Name, a.op.Opcode, s
			r.Chains, r.Iters, r.Threads, r.Blocks, r.Shared = a.chains, a.iters, a.threads, l.Blocks, l.Shared
			r.PTX, r.SASS, r.Mix, r.CubinSHA256 = sfuprobe.Unroll*a.chains, a.sass, a.mix, a.sha
			r.PerSMCycle, r.MinSM, r.MaxSM, r.PerSecond, r.SpanNS, r.MHz = l.PerSMCycle, l.MinSM, l.MaxSM, l.PerSecond, l.SpanNS, l.MHz
			results = append(results, r)
			if out != nil {
				b, err := json.Marshal(r)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := out.Write(append(b, '\n')); err != nil {
					t.Fatal(err)
				}
			}
		}
	}

	var throughput, control []sfuprobe.Result
	for _, r := range results {
		if r.Shared > 0 {
			t.Logf("%s %s sample %d: %d blocks shared an SM", r.Arm, r.Op, r.Sample, r.Shared)
		}
		if r.Arm == "throughput" {
			throughput = append(throughput, r)
		} else {
			control = append(control, r)
		}
	}
	var w strings.Builder
	if err := sfuprobe.Fprint(&w, sfuprobe.Summarize(results)); err != nil {
		t.Fatal(err)
	}
	t.Logf("instructions (lanes) per SM per clock, medians over %d launches:\n%s", *samples, w.String())
	for _, op := range sfuprobe.Ops[1:] {
		r, err := sfuprobe.Ratio(throughput, op.Name, "fma")
		if err != nil {
			t.Logf("%s:fma: %v", op.Name, err)
			continue
		}
		t.Logf("%s:FFMA per SM per clock on %s = %.4f", op.Opcode, base.Arch, r)
	}

	var one, eight []float64
	for _, r := range control {
		if r.Chains == 1 {
			one = append(one, r.PerSMCycle)
		} else {
			eight = append(eight, r.PerSMCycle)
		}
	}
	m1, m8 := sfuprobe.Median(one), sfuprobe.Median(eight)
	// At one chain each warp waits out the latency of every instruction:
	// lean lanes per SM per latency.
	t.Logf("control: ex2 with %d threads per block: %.3f per SM per clock at 1 chain (about %.1f clocks latency), %.3f at %d chains, ratio %.2f",
		lean, m1, float64(lean)/m1, m8, chains, m8/m1)
	if m8 < 2*m1 {
		t.Errorf("control: ex2 at %d chains runs %.3f per SM per clock, less than twice the %.3f at 1 chain: the kernel is not throughput-bound", chains, m8, m1)
	}
}
