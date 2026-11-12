package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// Sizes of the device buffers every arm draws on, in float32 elements.
const (
	mib  = 1 << 20
	lenA = 24 * mib // inputs, all 1
	lenB = 16 * mib // inputs, all 2
	lenC = 16 * mib // outputs

	maxLaunches = 16 // most launches one sample of an arm makes
)

// buffers are the device memory the suite's kernels read and write.
type buffers struct {
	a, b, c cudamem.Slice[float32]
	stamps  cudamem.Slice[uint64] // an {entry, exit} pair per launch
}

// An arm is one candidate of an experiment: a kernel, how it is launched
// and the work one sample of it does.
type arm struct {
	name        string
	unroll      int // unroll factor the kernel source is compiled with
	kernel      string
	grid, block uint32
	count       int // launches per sample

	// args returns the arguments of launch i, without the stamps.
	args func(b *buffers, i int) []any

	// out returns the elements a sample writes; each must equal want.
	out  func(b *buffers) cudamem.Slice[float32]
	want float32

	work kernelrank.Work
}

// launchWork returns the work of k of a's count launches. The launches
// of an arm do equal shares of its work over disjoint slices, so the
// shares of all of them sum to the arm's work.
func (a arm) launchWork(k int) kernelrank.Work {
	w, n := a.work, int64(a.count)
	w.ReadBytes = w.ReadBytes / n * int64(k)
	w.WriteBytes = w.WriteBytes / n * int64(k)
	w.WorkingSetBytes = w.WorkingSetBytes / n * int64(k)
	w.TensorFLOPs = w.TensorFLOPs / float64(n) * float64(k)
	w.ScalarFLOPs = w.ScalarFLOPs / float64(n) * float64(k)
	w.Derivation = fmt.Sprintf("%s; %d of the sample's %d launches, each over an equal slice of the elements", w.Derivation, k, a.count)
	return w
}

// An experiment is a set of arms that compute the same thing. It becomes
// one decision timed by its kernels' own spans, summed over a sample's
// launches, and, with span set, a second timed from the first launch's
// entry to the last one's exit, submission gaps included.
type experiment struct {
	id, label  string
	span       bool
	shapes     map[string]int64
	unmodelled []string
	arms       []arm
}

// suite returns the experiments for a device with sms SMs. Launch
// geometry is stated in SMs so that the same table fills any device;
// byte counts are fixed.
//
// To add a decision, append an experiment: each arm names a kernel of
// kernels.cu, its launch and its arithmetic. A kernel must take the
// stamps pair last and write a checkable output.
func suite(sms int) []experiment {
	threads := int64(sms) * 1024
	grid := uint32(4 * sms) // with 256 threads a block, threads in all
	var es []experiment

	e := experiment{id: "stream-mix", label: "sweeps over three 32 MiB arrays with dependent multiply-adds per element",
		shapes: map[string]int64{"elements": 8 * mib, "element_bytes": 12}}
	for _, v := range [][2]int{{1024, 1}, {256, 2}, {0, 2}, {64, 3}, {0, 4}} {
		e.arms = append(e.arms, streamArm(fmt.Sprintf("reps=%d,passes=%d", v[0], v[1]), 8*mib, grid, 256, v[1], v[0], 1))
	}
	es = append(es, e)

	const iters = 4096
	e = experiment{id: "working-set", label: "warp loads of 128-byte lines at hashed indexes within a working set",
		shapes: map[string]int64{"iters": iters, "warps": threads / 32}}
	for _, ws := range []int64{6, 12, 24, 48, 96} {
		lines := ws * mib / 128
		e.arms = append(e.arms, arm{name: fmt.Sprintf("working-set-mib=%d", ws), kernel: "gather", grid: grid, block: 256, count: 1,
			args: func(b *buffers, _ int) []any {
				return []any{b.a, b.c.Slice(0, int(threads)), uint32(lines), int32(iters), float32(1)}
			},
			out: func(b *buffers) cudamem.Slice[float32] { return b.c.Slice(0, int(threads)) }, want: iters,
			work: kernelrank.Work{ReadBytes: threads / 32 * iters * 128, WriteBytes: 4 * threads, WorkingSetBytes: ws*mib + 4*threads,
				ScalarFLOPs: float64(threads * iters * 2), Access: kernelrank.Random,
				Derivation: "kernels.cu gather: threads/32 warps x iters loads of one 128 B line at a hashed index below working set/128; one multiply-add per lane per load; one 4 B store per thread"}})
	}
	es = append(es, e)

	const reps, chunkThreads = 256, 128
	chunks := int64(2 * sms * 60)
	e = experiment{id: "grid-shape", label: "a fixed number of chunks spread over grids of different sizes",
		shapes: map[string]int64{"chunks": chunks, "chunk_threads": chunkThreads, "reps": reps}}
	for _, g := range []int{sms / 8, sms / 4, sms / 2, sms, 2 * sms} {
		if g == 0 || chunks%int64(g) != 0 {
			continue
		}
		e.arms = append(e.arms, arm{name: fmt.Sprintf("grid=%d", g), kernel: "spread", grid: uint32(g), block: chunkThreads, count: 1,
			args: func(b *buffers, _ int) []any {
				return []any{b.a, b.c.Slice(0, g*chunkThreads), int32(chunks), int32(reps), float32(1), float32(0)}
			},
			out: func(b *buffers) cudamem.Slice[float32] { return b.c.Slice(0, g*chunkThreads) }, want: float32(chunks / int64(g)),
			work: kernelrank.Work{ReadBytes: chunks * chunkThreads * 4, WorkingSetBytes: chunks * chunkThreads * 4,
				ScalarFLOPs: float64(chunks * chunkThreads * (reps*4*2 + 1)), Access: kernelrank.Sweep,
				Derivation: "kernels.cu spread: chunks x 128 threads, each one 4 B load, 4*reps multiply-adds and an add, whatever the grid; the output store of grid x 128 x 4 B is not counted"}})
	}
	es = append(es, e)

	e = experiment{id: "block-size", label: "the same sweep by the same number of threads in blocks of different sizes",
		shapes: map[string]int64{"elements": 8 * mib, "threads": threads}}
	for _, block := range []int64{64, 128, 256, 512, 1024} {
		e.arms = append(e.arms, streamArm(fmt.Sprintf("block=%d", block), 8*mib, uint32(threads/block), uint32(block), 2, 4, 1))
	}
	es = append(es, e)

	rows := threads
	k := min(512, lenA/rows)
	e = experiment{id: "unroll", label: "matrix-vector product, one row per thread, inner loop unrolled by a factor",
		shapes: map[string]int64{"rows": rows, "columns": k}, unmodelled: []string{"unroll factor of the inner loop", "the vector is re-read by every thread and stays in cache"}}
	for _, u := range []int{1, 2, 4, 8} {
		e.arms = append(e.arms, arm{name: fmt.Sprintf("unroll=%d", u), unroll: u, kernel: "gemv", grid: grid, block: 256, count: 1,
			args: func(b *buffers, _ int) []any {
				return []any{b.a.Slice(0, int(rows*k)), b.a.Slice(0, int(k)), b.c.Slice(0, int(rows)), int32(rows), int32(k)}
			},
			out: func(b *buffers) cudamem.Slice[float32] { return b.c.Slice(0, int(rows)) }, want: float32(k),
			work: kernelrank.Work{ReadBytes: 2 * rows * k * 4, WriteBytes: 4 * rows, WorkingSetBytes: rows*k*4 + 4*rows,
				ScalarFLOPs: float64(2 * rows * k), Access: kernelrank.Sweep,
				Derivation: "kernels.cu gemv: rows x columns loads of 4 B from the matrix and as many from the vector, which lies inside the matrix buffer; one multiply-add each; one 4 B store per row"}})
	}
	es = append(es, e)

	e = experiment{id: "launch-split", label: "one sweep over three 64 MiB arrays, in one launch or split into several over equal slices",
		span: true, shapes: map[string]int64{"elements": 16 * mib, "element_bytes": 12}}
	for _, n := range []int{1, 2, 4, 8, maxLaunches} {
		e.arms = append(e.arms, streamArm(fmt.Sprintf("launches=%d", n), 16*mib, grid, 256, 1, 0, n))
	}
	return append(es, e)
}

// streamArm returns an arm that sweeps n elements passes times with reps
// multiply-adds per element, in count launches over equal slices.
func streamArm(name string, n int64, grid, block uint32, passes, reps, count int) arm {
	per := int(n) / count
	p := int64(passes)
	return arm{name: name, kernel: "stream", grid: grid, block: block, count: count,
		args: func(b *buffers, i int) []any {
			lo, hi := per*i, per*(i+1)
			return []any{b.a.Slice(lo, hi), b.b.Slice(lo, hi), b.c.Slice(lo, hi), uint64(per), int32(passes), int32(reps), float32(3), float32(1), float32(0)}
		},
		out: func(b *buffers) cudamem.Slice[float32] { return b.c.Slice(0, int(n)) }, want: float32(5 + passes - 1),
		work: kernelrank.Work{ReadBytes: 8 * n * p, WriteBytes: 4 * n * p, WorkingSetBytes: 12 * n,
			ScalarFLOPs: float64(n * p * int64(3+2*reps)), Access: kernelrank.Sweep,
			Derivation: "kernels.cu stream: per pass reads a and b (2 x 4 B) and writes c (4 B) per element; FLOPs = elements x passes x (3 + 2*reps), a multiply-add counted as two"}}
}
