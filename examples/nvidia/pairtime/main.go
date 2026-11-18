// Pairtime times a candidate Triton vector-add cubin against a baseline on
// the same device, interleaved, and reports whether the candidate is faster.
//
// Usage:
//
//	gpu-lock pairtime -base base.cubin.hex -cand cand.cubin.hex [flags]
//
// Both cubins must implement the Triton vector-add ABI
// (x, y, out *float32, n int32, plus Triton's two scratch pointers).
// Each side has its own launch shape: -base-elems and -base-threads,
// -cand-elems and -cand-threads.
//
// Pairtime first checks that both kernels produce bit-identical sums over
// n elements. It then runs warm-up launches and -rounds rounds; each round
// times one launch of each kernel with CUDA events, in a random order, so
// drift affects both alike. The per-round speedup is base time divided by
// candidate time. Pairtime reports the median speedup and a 95% bootstrap
// interval for it.
//
// The candidate passes when the interval's lower bound is at least
// -min-speedup. Pairtime exits 0 on pass, 1 when the candidate is wrong or
// not faster by that margin, and 2 on any setup or measurement error.
// Timings come from CUDA events, so time spent waiting for gpu-lock is not
// counted.
package main

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
)

// A Report is the JSON output of pairtime.
type Report struct {
	Device        string     `json:"device"`
	N             int        `json:"n"`
	Rounds        int        `json:"rounds"`
	Base          Side       `json:"base"`
	Cand          Side       `json:"cand"`
	MedianSpeedup float64    `json:"median_speedup"`
	CI95          [2]float64 `json:"ci95"`
	MinSpeedup    float64    `json:"min_speedup"`
	Pass          bool       `json:"pass"`
	Reason        string     `json:"reason,omitempty"`
}

// A Side is one kernel's launch shape and timings.
type Side struct {
	File            string  `json:"file"`
	ElemsPerProgram int     `json:"elems_per_program"`
	Threads         int     `json:"threads"`
	MedianUs        float64 `json:"median_us"`
	GBps            float64 `json:"gbps"` // effective, 12 bytes moved per element
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("pairtime", flag.ContinueOnError)
	fs.SetOutput(stderr)
	base := fs.String("base", "", "baseline `cubin` (.cubin or .cubin.hex)")
	cand := fs.String("cand", "", "candidate `cubin` (.cubin or .cubin.hex)")
	kernel := fs.String("kernel", "add_kernel", "kernel name in both cubins")
	baseElems := fs.Int("base-elems", 512, "baseline elements per program")
	baseThreads := fs.Int("base-threads", 128, "baseline threads per block")
	candElems := fs.Int("cand-elems", 512, "candidate elements per program")
	candThreads := fs.Int("cand-threads", 128, "candidate threads per block")
	n := fs.Int("n", 1<<26, "elements per launch")
	rounds := fs.Int("rounds", 200, "timed rounds")
	warmup := fs.Int("warmup", 20, "untimed launches of each kernel first")
	minSpeedup := fs.Float64("min-speedup", 1.02, "required lower bound of the 95% interval")
	seed := fs.Uint64("seed", 1, "seed for round order and bootstrap")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *base == "" || *cand == "" || *n <= 0 || *rounds < 10 || *baseElems <= 0 || *baseThreads <= 0 || *candElems <= 0 || *candThreads <= 0 {
		fmt.Fprintln(stderr, "pairtime: need -base, -cand, positive shapes and n, and -rounds >= 10")
		return 2
	}
	r := &Report{
		N: *n, Rounds: *rounds, MinSpeedup: *minSpeedup,
		Base: Side{File: *base, ElemsPerProgram: *baseElems, Threads: *baseThreads},
		Cand: Side{File: *cand, ElemsPerProgram: *candElems, Threads: *candThreads},
	}
	verdict, err := measure(r, *kernel, *warmup, *seed)
	if err != nil {
		fmt.Fprintf(stderr, "pairtime: %v\n", err)
		return 2
	}
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		fmt.Fprintf(stderr, "pairtime: %v\n", err)
		return 2
	}
	if !verdict {
		return 1
	}
	return 0
}

type kernelSide struct {
	fn   driver.Function
	elem int
	thr  int
}

func measure(r *Report, kernel string, warmup int, seed uint64) (bool, error) {
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		return false, fmt.Errorf("requires an inherited gpu-lock lease: %w", err)
	}
	if err := driver.Load(""); err != nil {
		return false, fmt.Errorf("load CUDA driver: %w", err)
	}
	if err := driver.Init(0); err != nil {
		return false, fmt.Errorf("cuInit: %w", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return false, err
	}
	defer func() { _ = dev.Close() }()
	r.Device, _ = dev.Name()

	n := r.N
	hostA := make([]float32, n)
	hostB := make([]float32, n)
	for i := range n {
		hostA[i] = float32(i%4096)*0.25 + 1.0
		hostB[i] = float32(i%8192)*0.5 - 3.0
	}
	a, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		return false, err
	}
	b, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		return false, err
	}
	out, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		return false, err
	}
	scratch, err := cuda.Alloc[uint8](dev, 64)
	if err != nil {
		return false, err
	}
	if err := a.CopyFromHost(hostA); err != nil {
		return false, err
	}
	if err := b.CopyFromHost(hostB); err != nil {
		return false, err
	}

	load := func(path string, elems, threads int) (kernelSide, error) {
		bin, err := readCubin(path)
		if err != nil {
			return kernelSide{}, err
		}
		mod, err := cuda.LoadModule(dev, bin)
		if err != nil {
			return kernelSide{}, fmt.Errorf("load %s: %w", path, err)
		}
		fn, err := mod.Function(kernel)
		if err != nil {
			return kernelSide{}, fmt.Errorf("%s: %w", path, err)
		}
		return kernelSide{fn: fn.Raw(), elem: elems, thr: threads}, nil
	}
	bs, err := load(r.Base.File, r.Base.ElemsPerProgram, r.Base.Threads)
	if err != nil {
		return false, err
	}
	cs, err := load(r.Cand.File, r.Cand.ElemsPerProgram, r.Cand.Threads)
	if err != nil {
		return false, err
	}

	stream, err := dev.NewStream()
	if err != nil {
		return false, err
	}
	launch := func(k kernelSide) error {
		grid := (n + k.elem - 1) / k.elem
		return dev.WithContext(func() error {
			return cuda.RawKernel(k.fn).Grid(uint32(grid), 1, 1).Block(uint32(k.thr), 1, 1).On(stream).
				Launch(a, b, out, int32(n), scratch, scratch)
		})
	}

	// Correctness first: each kernel must produce the exact float32 sums.
	nan := make([]float32, n)
	for i := range nan {
		nan[i] = float32(math.NaN())
	}
	got := make([]float32, n)
	for _, side := range []struct {
		name string
		k    kernelSide
	}{{"base", bs}, {"cand", cs}} {
		if err := out.CopyFromHost(nan); err != nil {
			return false, err
		}
		if err := launch(side.k); err != nil {
			return false, fmt.Errorf("launch %s: %w", side.name, err)
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			return false, err
		}
		if err := out.CopyToHost(got); err != nil {
			return false, err
		}
		for i := range n {
			if math.Float32bits(got[i]) != math.Float32bits(hostA[i]+hostB[i]) {
				r.Reason = fmt.Sprintf("%s: wrong result at [%d]: got %v, want %v", side.name, i, got[i], hostA[i]+hostB[i])
				return false, nil
			}
		}
	}

	for range warmup {
		if err := launch(bs); err != nil {
			return false, err
		}
		if err := launch(cs); err != nil {
			return false, err
		}
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		return false, err
	}

	start, err := dev.NewEvent()
	if err != nil {
		return false, err
	}
	end, err := dev.NewEvent()
	if err != nil {
		return false, err
	}
	timeOne := func(k kernelSide) (time.Duration, error) {
		if err := start.Record(stream); err != nil {
			return 0, err
		}
		if err := launch(k); err != nil {
			return 0, err
		}
		if err := end.Record(stream); err != nil {
			return 0, err
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			return 0, err
		}
		return end.ElapsedSince(start)
	}

	rng := rand.New(rand.NewPCG(seed, 0x9e3779b97f4a7c15))
	tb := make([]float64, r.Rounds)
	tc := make([]float64, r.Rounds)
	ratios := make([]float64, r.Rounds)
	for i := range r.Rounds {
		var db, dc time.Duration
		if rng.IntN(2) == 0 {
			if db, err = timeOne(bs); err == nil {
				dc, err = timeOne(cs)
			}
		} else {
			if dc, err = timeOne(cs); err == nil {
				db, err = timeOne(bs)
			}
		}
		if err != nil {
			return false, fmt.Errorf("round %d: %w", i, err)
		}
		if db <= 0 || dc <= 0 {
			return false, fmt.Errorf("round %d: non-positive timing (base %v, cand %v)", i, db, dc)
		}
		tb[i] = float64(db) / 1e3
		tc[i] = float64(dc) / 1e3
		ratios[i] = float64(db) / float64(dc)
	}

	bytesMoved := float64(12 * n)
	r.Base.MedianUs = median(tb)
	r.Cand.MedianUs = median(tc)
	r.Base.GBps = bytesMoved / (r.Base.MedianUs * 1e3)
	r.Cand.GBps = bytesMoved / (r.Cand.MedianUs * 1e3)
	r.MedianSpeedup = median(ratios)
	r.CI95 = bootstrapMedianCI(ratios, 2000, rng)
	r.Pass = r.CI95[0] >= r.MinSpeedup
	if !r.Pass {
		r.Reason = fmt.Sprintf("95%% interval lower bound %.4f below %.4f", r.CI95[0], r.MinSpeedup)
	}
	return r.Pass, nil
}

func readCubin(path string) ([]byte, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if strings.HasSuffix(strings.ToLower(path), ".hex") {
		out, err := hex.DecodeString(strings.TrimSpace(string(data)))
		if err != nil {
			return nil, fmt.Errorf("decode %s: %w", path, err)
		}
		return out, nil
	}
	return data, nil
}

func median(x []float64) float64 {
	s := slices.Clone(x)
	slices.Sort(s)
	m := len(s) / 2
	if len(s)%2 == 1 {
		return s[m]
	}
	return (s[m-1] + s[m]) / 2
}

func bootstrapMedianCI(x []float64, resamples int, rng *rand.Rand) [2]float64 {
	meds := make([]float64, resamples)
	buf := make([]float64, len(x))
	for i := range meds {
		for j := range buf {
			buf[j] = x[rng.IntN(len(x))]
		}
		meds[i] = median(buf)
	}
	slices.Sort(meds)
	return [2]float64{meds[int(0.025*float64(resamples))], meds[int(0.975*float64(resamples))-1]}
}
