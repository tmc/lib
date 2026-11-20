//go:build linux

package limiter_test

import (
	_ "embed"
	"encoding/json"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

//go:embed testdata/planted.cu
var plantedSource string

// nativeOutEnv names the directory TestNativePlanted records into. The test
// runs only when it is set, and must run under gpu-lock.
const nativeOutEnv = "LIMITER_NATIVE_OUT"

// A planted case is a kernel launch built so one resource limits it.
type planted struct {
	name   string
	want   limiter.Limiter
	kernel limiter.Kernel
}

// record is one line of planted.jsonl.
type record struct {
	Case    string           `json:"case"`
	Want    limiter.Limiter  `json:"want"`
	Repeat  int              `json:"repeat"`
	Input   *limiter.Input   `json:"input"`
	Verdict *limiter.Verdict `json:"verdict"`
}

// TestNativePlanted collects each planted kernel three times (an A/A set),
// diagnoses it, and records inputs and verdicts as JSON lines. It fails only
// on a collection error: whether verdicts match is scored on the host from
// the recording.
func TestNativePlanted(t *testing.T) {
	out := os.Getenv(nativeOutEnv)
	if out == "" {
		t.Skipf("set %s to a directory to run on a GPU", nativeOutEnv)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	cm, err := nvrtc.Compile(plantedSource, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache(), nvrtc.WithLineInfo())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(out, "planted.cubin"), cm.CUBIN(), 0o644); err != nil {
		t.Fatal(err)
	}
	mod, err := cm.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(mod.Close)
	fn := func(name string) driver.Function {
		var f driver.Function
		if err := dev.WithContext(func() (err error) { f, err = mod.Function(name); return err }); err != nil {
			t.Fatal(err)
		}
		return f
	}
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}

	alloc := func(n int) cuda.Slice[float32] {
		s, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { s.Close() })
		return s
	}
	const streamN = 16 << 20 // float4 elements: 256 MiB per array
	a, b, c := alloc(4*streamN), alloc(4*streamN), alloc(4*streamN)
	const windowN4 = 256 << 10 // float4 elements: a 4 MiB window
	window := alloc(4 * windowN4)
	sink := alloc(1 << 22)

	const chaseN = 1 << 24
	next := make([]int32, chaseN)
	perm := rand.New(rand.NewPCG(1, 2)).Perm(chaseN)
	for i := range chaseN { // a single cycle through perm
		next[perm[i]] = int32(perm[(i+1)%chaseN])
	}
	chain, err := cuda.Alloc[int32](dev, chaseN)
	if err != nil {
		t.Fatal(err)
	}
	defer chain.Close()
	if err := dev.WithContext(func() error { return chain.CopyFromHost(next) }); err != nil {
		t.Fatal(err)
	}
	isink, err := cuda.Alloc[int32](dev, 1<<22)
	if err != nil {
		t.Fatal(err)
	}
	defer isink.Close()

	launch := func(name string, grid, block int, args ...any) limiter.Kernel {
		f := fn(name)
		return limiter.Kernel{
			Name:   name,
			Launch: limiter.Launch{Grid: [3]int{grid, 1, 1}, Block: [3]int{block, 1, 1}},
			Run: func() error {
				return cuda.RawKernel(f).Grid(uint32(grid), 1, 1).Block(uint32(block), 1, 1).Launch(args...)
			},
		}
	}
	cases := []planted{
		{"stream_triad", limiter.MemoryBandwidth, launch("stream_triad", sms*8, 256, b, c, a, int32(streamN))},
		{"l2_reread", limiter.L2, launch("l2_reread", sms*8, 256, window, sink, int32(windowN4), int32(64))},
		{"fma_ilp", limiter.Issue, launch("fma_ilp", sms*12, 256, sink, int32(4096))},
		{"chase", limiter.Latency, launch("chase", sms*6, 256, chain, isink, int32(512))},
		{"fma_chain_small_grid", limiter.Occupancy, launch("fma_chain", sms/3, 128, sink, int32(1<<16))},
		{"barrier_skew", limiter.Barrier, launch("barrier_skew", sms*2, 1024, sink, int32(2048))},
		{"mma_loop", limiter.TensorPipe, launch("mma_loop", sms*8, 256, sink, int32(2048))},
	}

	f, err := os.Create(filepath.Join(out, "planted.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	for _, pc := range cases {
		for rep := range 3 {
			in, err := limiter.Collect(dev, pc.kernel, limiter.Options{KeepPCs: rep == 0})
			if err != nil {
				t.Fatalf("%s: %v", pc.name, err)
			}
			v, err := limiter.Diagnose(*in)
			if err != nil {
				t.Fatalf("%s: %v", pc.name, err)
			}
			t.Logf("%s rep %d: want %s got %s (%.2f) kernel %.1f us overhead %.0fx passes %d skipped %d",
				pc.name, rep, pc.want, v.Limiter, v.Confidence, in.Cost.KernelNs/1e3, in.Cost.Overhead(), in.Cost.Passes, len(in.Cost.Skipped))
			if err := enc.Encode(record{pc.name, pc.want, rep, in, v}); err != nil {
				t.Fatal(err)
			}
		}
	}
}
