package cudasample_test

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudasample"
	"github.com/tmc/lib/nvidia/x/cudatest"
)

// argmaxCase is one ArgmaxLogits input and the token it must produce.
type argmaxCase struct {
	name   string
	logits []float32
	want   int32
}

var (
	nan    = float32(math.NaN())
	negInf = float32(math.Inf(-1))
	posInf = float32(math.Inf(1))
	negZ   = float32(math.Copysign(0, -1))
)

// filled returns n logits drawn uniformly from [-10, 10) with a fixed seed,
// then sets logits[i] = v for each pair in set.
func filled(n int, set ...any) []float32 {
	r := rand.New(rand.NewPCG(uint64(n), 1))
	l := make([]float32, n)
	for i := range l {
		l[i] = 20*r.Float32() - 10
	}
	for k := 0; k < len(set); k += 2 {
		l[set[k].(int)] = set[k+1].(float32)
	}
	return l
}

// constant returns n copies of v, then sets logits[i] = v' for each pair.
func constant(n int, v float32, set ...any) []float32 {
	l := make([]float32, n)
	for i := range l {
		l[i] = v
	}
	for k := 0; k < len(set); k += 2 {
		l[set[k].(int)] = set[k+1].(float32)
	}
	return l
}

// argmaxCases covers block boundaries (a tile is 2048 logits), ties, NaN,
// infinities, signed zero, both ends, and sizes that are not a multiple of
// the tile, the block or 4.
func argmaxCases() []argmaxCase {
	const vocab = 128256
	return []argmaxCase{
		{"single", []float32{3}, 0},
		{"leading NaN", []float32{nan, 4, 3}, 1},
		{"large negative", []float32{-2e20, -3e20}, 0},
		{"all NaN", constant(5000, nan), -1},
		{"all -inf", constant(vocab, negInf), -1},
		{"NaN and -inf", constant(6149, negInf, 17, nan, 6148, nan), -1},
		{"NaN beside max", filled(vocab, 5000, nan, 5001, float32(50), 5002, nan), 5001},
		{"NaN everywhere but one", constant(4099, nan, 4098, float32(-1)), 4098},
		{"adjacent tie", []float32{5, 5, 3}, 0},
		{"cross-warp tie", constant(259, 0, 1, float32(5), 258, float32(5)), 1},
		{"tie across tile boundary", filled(4100, 2047, float32(50), 2048, float32(50)), 2047},
		{"tie across float4 in a tile", filled(4100, 2051, float32(50), 2050, float32(50)), 2050},
		{"tie first and last block", filled(vocab, 100, float32(50), vocab-1, float32(50)), 100},
		{"tie in every block", tieEveryTile(vocab), 3},
		{"all equal", constant(vocab, 1), 0},
		{"signed zero tie", constant(6000, -1, 0, negZ, 3000, float32(0)), 0},
		{"signed zero tie reversed", constant(6000, -1, 0, float32(0), 3000, negZ), 0},
		{"positive infinity", []float32{1, posInf, 2}, 1},
		{"two +inf", filled(vocab, 90000, posInf, 7, posInf), 7},
		{"max at 0", filled(vocab, 0, float32(50)), 0},
		{"max at last", filled(vocab, vocab-1, float32(50)), vocab - 1},
		{"max at last of partial tile", filled(2049, 2048, float32(50)), 2048},
		{"max at last, size 6149", filled(6149, 6148, float32(50)), 6148},
		{"max in tail of 3", filled(4099, 4097, float32(50)), 4097},
		{"size 257", filled(257, 256, float32(50)), 256},
		{"random vocab", filled(vocab), -2},
		{"random 32000", filled(32000), -2},
		{"random 151936", filled(151936), -2},
	}
}

// tieEveryTile returns logits holding the maximum at index 3 and at one index
// of every later tile.
func tieEveryTile(n int) []float32 {
	l := filled(n)
	for i := 3; i < n; i += 2048 + 5 {
		l[i] = 50
	}
	return l
}

// launches is the grids each case runs under: the tuned grid, one block, and
// a grid smaller than the tile count.
func launches(n int) []uint32 {
	return []uint32{cudasample.ArgmaxBlocks(n), 1, 7}
}

func loadArgmax(t *testing.T, dev *cuda.Device, src string) driver.Function {
	t.Helper()
	return loadKernel(t, dev, src, "ArgmaxLogits")
}

func loadKernel(t *testing.T, dev *cuda.Device, src, name string) driver.Function {
	t.Helper()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := cudatest.CompileSource(src, major, minor)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := dev.WithContext(mod.Close); err != nil {
			t.Error(err)
		}
	})
	fn, err := mod.Function(name)
	if err != nil {
		t.Fatal(err)
	}
	return fn
}

// runArgmax launches fn on each case under each grid, twice, and on a copy
// offset by one float so that the load path is unaligned. It returns a line
// for each result that differs from the case's want.
func runArgmax(dev *cuda.Device, fn driver.Function, cases []argmaxCase) ([]string, error) {
	return runArgmaxFault(dev, fn, cases, false)
}

// nonFinite reports whether any logit is NaN or ±Inf.
func nonFinite(logits []float32) bool {
	for _, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return true
		}
	}
	return false
}

// runArgmaxFault is runArgmax, and if fault is set it passes fn a fault word,
// cleared before each launch, and also reports each launch whose word is not
// cudakernel.FaultNonFinite for input with a NaN or ±Inf and 0 otherwise.
func runArgmaxFault(dev *cuda.Device, fn driver.Function, cases []argmaxCase, fault bool) ([]string, error) {
	var bad []string
	stream, err := dev.NewStream()
	if err != nil {
		return nil, err
	}
	defer stream.Close()
	err = dev.WithContext(func() error {
		out, err := cudamem.Alloc[int32](dev, 1)
		if err != nil {
			return err
		}
		defer out.Free()
		word, err := cudamem.Alloc[int32](dev, 1)
		if err != nil {
			return err
		}
		defer word.Free()
		for _, tt := range cases {
			var wantFault cudakernel.Fault
			if nonFinite(tt.logits) {
				wantFault = cudakernel.FaultNonFinite
			}
			n := len(tt.logits)
			in, err := cudamem.Alloc[float32](dev, n+1)
			if err != nil {
				return err
			}
			for _, off := range []int{0, 1} {
				host := make([]float32, n+1)
				copy(host[off:], tt.logits)
				if err := in.CopyFromHost(host); err != nil {
					in.Free()
					return err
				}
				ptr := in.Ptr() + driver.DevicePtr(4*off)
				for _, grid := range launches(n) {
					for rep := range 2 {
						if err := out.CopyFromHost([]int32{-7}); err != nil {
							in.Free()
							return err
						}
						args := []any{ptr, out, int32(n)}
						if fault {
							if err := word.CopyFromHost([]int32{0}); err != nil {
								in.Free()
								return err
							}
							args = append(args, word)
						}
						if err := cudalaunch.Kernel(fn).On(stream).Grid(grid, 1, 1).Block(cudasample.ArgmaxBlockDim, 1, 1).Launch(args...); err != nil {
							in.Free()
							return err
						}
						if err := stream.Synchronize(context.Background()); err != nil {
							in.Free()
							return err
						}
						got := []int32{0}
						if err := out.CopyToHost(got); err != nil {
							in.Free()
							return err
						}
						if got[0] != tt.want {
							bad = append(bad, fmt.Sprintf("%s (n=%d off=%d grid=%d rep=%d): got %d want %d", tt.name, n, off, grid, rep, got[0], tt.want))
						}
						if !fault {
							continue
						}
						w := []int32{0}
						if err := word.CopyToHost(w); err != nil {
							in.Free()
							return err
						}
						if f := cudakernel.Fault(w[0]); f != wantFault {
							bad = append(bad, fmt.Sprintf("%s (n=%d off=%d grid=%d rep=%d): fault %v want %v", tt.name, n, off, grid, rep, f, wantFault))
						}
					}
				}
			}
			in.Free()
		}
		return nil
	})
	return bad, err
}

// resolved returns cases with each want of -2 replaced by the Go reference,
// and checks that the reference agrees with every explicit want.
func resolved(t *testing.T) []argmaxCase {
	cases := argmaxCases()
	for i, tt := range cases {
		ref := cudasample.SampleArgmaxCPU(tt.logits)
		if tt.want == -2 {
			cases[i].want = ref
		} else if ref != tt.want {
			t.Fatalf("%s: Go reference %d, table %d", tt.name, ref, tt.want)
		}
	}
	return cases
}

func TestArgmaxCUDAEdgeParity(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() }) // after the modules loadArgmax closes
	cases := resolved(t)
	fn := loadArgmax(t, dev, cudasample.ArgmaxKernelTemplate)
	bad, err := runArgmax(dev, fn, cases)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range bad {
		t.Error(b)
	}
}

// argmaxMutants are faults TestArgmaxCUDAEdgeParity must reject. Each edit
// must apply exactly once.
var argmaxMutants = []struct {
	name  string
	edits [][2]string
}{
	{"highest index wins a tie across threads", [][2]string{
		{"(0xffffffffu - (unsigned)i)", "((unsigned)i)"},
		{"(int)(0xffffffffu - (unsigned)k)", "(int)(unsigned)k"},
	}},
	{"highest index wins a tie within a thread", [][2]string{
		{"if (v > *best)", "if (v >= *best)"},
	}},
	{"last partial tile dropped", [][2]string{
		{"int ntiles = (vocab_size + ARGMAX_TILE - 1) / ARGMAX_TILE;", "int ntiles = vocab_size / ARGMAX_TILE;"},
	}},
	{"no cross-block reduction", [][2]string{
		{"unsigned long long k = atomicExch(&argmax_best, 0ull);", "atomicExch(&argmax_best, 0ull); unsigned long long k = key;"},
	}},
}

func TestArgmaxCUDAMutants(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() }) // after the modules loadArgmax closes
	cases := resolved(t)
	for _, m := range argmaxMutants {
		t.Run(m.name, func(t *testing.T) {
			src := cudasample.ArgmaxKernelTemplate
			for _, e := range m.edits {
				if n := strings.Count(src, e[0]); n != 1 {
					t.Fatalf("edit %q applies %d times, want 1", e[0], n)
				}
				src = strings.Replace(src, e[0], e[1], 1)
			}
			bad, err := runArgmax(dev, loadArgmax(t, dev, src), cases)
			if err != nil {
				t.Fatal(err)
			}
			if len(bad) == 0 {
				t.Fatal("mutant passed every case")
			}
			t.Logf("rejected: %d results wrong, first: %s", len(bad), bad[0])
		})
	}
}

// TestArgmaxCUDAFault runs the Fault variant on every edge case: it must
// write the tokens the plain kernel writes, set FaultNonFinite exactly when
// a logit is NaN or ±Inf, and leave the word 0 otherwise.
func TestArgmaxCUDAFault(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() }) // after the modules loadArgmax closes
	cases := resolved(t)
	var clean, faulted int
	for _, tt := range cases {
		if nonFinite(tt.logits) {
			faulted++
		} else {
			clean++
		}
	}
	if clean == 0 || faulted == 0 {
		t.Fatalf("cases: %d clean, %d non-finite; want both", clean, faulted)
	}
	fn := loadArgmax(t, dev, argmaxSource(t, cudasample.ArgmaxConfig{Fault: true}))
	bad, err := runArgmaxFault(dev, fn, cases, true)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range bad {
		t.Error(b)
	}
	t.Logf("%d clean cases, %d non-finite cases", clean, faulted)
}

// argmaxFaultMutants are faults TestArgmaxCUDAFault must reject. Each edit
// must apply exactly once to the Fault variant.
var argmaxFaultMutants = []struct {
	name  string
	edits [][2]string
}{
	{"check removed", [][2]string{
		{"cudakernel_fault(fault, CUDAKERNEL_FAULT_NON_FINITE);", ";"},
	}},
	{"wrong code", [][2]string{
		{"cudakernel_fault(fault, CUDAKERNEL_FAULT_NON_FINITE);", "cudakernel_fault(fault, CUDAKERNEL_FAULT_INVALID_ARGUMENT);"},
	}},
	{"fault set on finite input", [][2]string{
		{"__any_sync(0xffffffffu, bad)", "__any_sync(0xffffffffu, true)"},
	}},
	{"-inf not a fault", [][2]string{
		{"*bad |= !isfinite(v);", "*bad |= isnan(v) || v == __int_as_float(0x7f800000);"},
	}},
}

func TestArgmaxCUDAFaultMutants(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() }) // after the modules loadArgmax closes
	cases := resolved(t)
	for _, m := range argmaxFaultMutants {
		t.Run(m.name, func(t *testing.T) {
			src := argmaxSource(t, cudasample.ArgmaxConfig{Fault: true})
			for _, e := range m.edits {
				if n := strings.Count(src, e[0]); n != 1 {
					t.Fatalf("edit %q applies %d times, want 1", e[0], n)
				}
				src = strings.Replace(src, e[0], e[1], 1)
			}
			bad, err := runArgmaxFault(dev, loadArgmax(t, dev, src), cases, true)
			if err != nil {
				t.Fatal(err)
			}
			if len(bad) == 0 {
				t.Fatal("mutant passed every case")
			}
			t.Logf("rejected: %d results wrong, first: %s", len(bad), bad[0])
		})
	}
}

// argmaxBatch is a batch of rows of one length for ArgmaxLogitsRows.
type argmaxBatch struct {
	name string
	rows [][]float32
}

// argmaxBatches makes, from each edge case, a batch of three rows: the case,
// its reverse, and the case rotated by one, so that each row's token differs
// from its neighbours' unless the case is symmetric.
func argmaxBatches() []argmaxBatch {
	var bs []argmaxBatch
	for _, tt := range argmaxCases() {
		n := len(tt.logits)
		rev := make([]float32, n)
		rot := make([]float32, n)
		for i, v := range tt.logits {
			rev[n-1-i] = v
			rot[(i+1)%n] = v
		}
		bs = append(bs, argmaxBatch{tt.name, [][]float32{tt.logits, rev, rot}})
	}
	return bs
}

// runArgmaxRows launches fn, an ArgmaxLogitsRows for maxRows rows, on each
// batch with gridDim.y = len(rows)+extra, under each grid, twice, and returns
// a line for each wrong token, each token written for a row at or past
// maxRows, and, with fault set, each wrong fault word. extra rows read
// zeros.
func runArgmaxRows(dev *cuda.Device, fn driver.Function, maxRows int, batches []argmaxBatch, fault bool, extra int) ([]string, error) {
	var bad []string
	stream, err := dev.NewStream()
	if err != nil {
		return nil, err
	}
	defer stream.Close()
	err = dev.WithContext(func() error {
		word, err := cudamem.Alloc[int32](dev, 1)
		if err != nil {
			return err
		}
		defer word.Free()
		for _, b := range batches {
			n, rows := len(b.rows[0]), len(b.rows)+extra
			host := make([]float32, n*rows)
			var wantFault cudakernel.Fault
			want := make([]int32, rows)
			for r := range rows {
				want[r] = -7 // untouched
				if r < len(b.rows) {
					copy(host[r*n:], b.rows[r])
					if nonFinite(b.rows[r]) {
						wantFault |= cudakernel.FaultNonFinite
					}
				}
				if r < maxRows {
					want[r] = cudasample.SampleArgmaxCPU(host[r*n : (r+1)*n])
				}
			}
			if rows > maxRows {
				wantFault |= cudakernel.FaultInvalidArgument
			}
			in, err := cudamem.Alloc[float32](dev, len(host))
			if err != nil {
				return err
			}
			out, err := cudamem.Alloc[int32](dev, rows)
			if err != nil {
				in.Free()
				return err
			}
			free := func() { in.Free(); out.Free() }
			if err := in.CopyFromHost(host); err != nil {
				free()
				return err
			}
			for _, grid := range launches(n) {
				for rep := range 2 {
					init := make([]int32, rows)
					for i := range init {
						init[i] = -7
					}
					if err := out.CopyFromHost(init); err != nil {
						free()
						return err
					}
					args := []any{in, out, int32(n)}
					if fault {
						if err := word.CopyFromHost([]int32{0}); err != nil {
							free()
							return err
						}
						args = append(args, word)
					}
					if err := cudalaunch.Kernel(fn).On(stream).Grid(grid, uint32(rows), 1).Block(cudasample.ArgmaxBlockDim, 1, 1).Launch(args...); err != nil {
						free()
						return err
					}
					if err := stream.Synchronize(context.Background()); err != nil {
						free()
						return err
					}
					got := make([]int32, rows)
					if err := out.CopyToHost(got); err != nil {
						free()
						return err
					}
					for r := range rows {
						if got[r] != want[r] {
							bad = append(bad, fmt.Sprintf("%s (n=%d rows=%d grid=%d rep=%d): row %d token %d want %d", b.name, n, rows, grid, rep, r, got[r], want[r]))
						}
					}
					if !fault {
						continue
					}
					w := []int32{0}
					if err := word.CopyToHost(w); err != nil {
						free()
						return err
					}
					if f := cudakernel.Fault(w[0]); f != wantFault {
						bad = append(bad, fmt.Sprintf("%s (n=%d rows=%d grid=%d rep=%d): fault %v want %v", b.name, n, rows, grid, rep, f, wantFault))
					}
				}
			}
			free()
		}
		return nil
	})
	return bad, err
}

// TestArgmaxCUDARows runs ArgmaxLogitsRows for 4 rows on 3-row batches of
// every edge case, with and without Fault, and with 2 rows past the limit,
// which must write nothing and, with Fault, set FaultInvalidArgument.
func TestArgmaxCUDARows(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() }) // after the modules loadKernel closes
	batches := argmaxBatches()
	for _, fault := range []bool{false, true} {
		for _, extra := range []int{0, 2} {
			t.Run(fmt.Sprintf("fault=%v extra=%d", fault, extra), func(t *testing.T) {
				src := argmaxSource(t, cudasample.ArgmaxConfig{Rows: 4, Fault: fault})
				bad, err := runArgmaxRows(dev, loadKernel(t, dev, src, "ArgmaxLogitsRows"), 4, batches, fault, extra)
				if err != nil {
					t.Fatal(err)
				}
				for _, b := range bad {
					t.Error(b)
				}
			})
		}
	}
}

// argmaxRowMutants are faults TestArgmaxCUDARowMutants must reject.
var argmaxRowMutants = []struct {
	name, old, new string
}{
	{"rows share the logits", "    logits += (size_t)row * vocab_size;\n", ""},
	{"rows share the output", "    out_token += row;\n", ""},
	{"rows share the scratch", "atomicExch(&argmax_best[row], 0ull)", "atomicExch(&argmax_best[0], 0ull)"},
	{"no fault for a row past the limit", "if (threadIdx.x == 0) cudakernel_fault(fault, CUDAKERNEL_FAULT_INVALID_ARGUMENT);", ";"},
}

func TestArgmaxCUDARowMutants(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() }) // after the modules loadKernel closes
	batches := argmaxBatches()
	for _, m := range argmaxRowMutants {
		t.Run(m.name, func(t *testing.T) {
			src := argmaxSource(t, cudasample.ArgmaxConfig{Rows: 4, Fault: true})
			if n := strings.Count(src, m.old); n != 1 {
				t.Fatalf("edit %q applies %d times, want 1", m.old, n)
			}
			src = strings.Replace(src, m.old, m.new, 1)
			bad, err := runArgmaxRows(dev, loadKernel(t, dev, src, "ArgmaxLogitsRows"), 4, batches, true, 2)
			if err != nil {
				t.Fatal(err)
			}
			if len(bad) == 0 {
				t.Fatal("mutant passed every batch")
			}
			t.Logf("rejected: %d results wrong, first: %s", len(bad), bad[0])
		})
	}
}

// runArgmaxSite launches each fn in turn, without clearing the two-int
// fault word between them, on logits, and returns the word.
func runArgmaxSite(dev *cuda.Device, fns []driver.Function, logits []float32) ([2]int32, error) {
	var w [2]int32
	stream, err := dev.NewStream()
	if err != nil {
		return w, err
	}
	defer stream.Close()
	err = dev.WithContext(func() error {
		in, err := cudamem.Alloc[float32](dev, len(logits))
		if err != nil {
			return err
		}
		defer in.Free()
		out, err := cudamem.Alloc[int32](dev, 1)
		if err != nil {
			return err
		}
		defer out.Free()
		word, err := cudamem.Alloc[int32](dev, 2)
		if err != nil {
			return err
		}
		defer word.Free()
		if err := in.CopyFromHost(logits); err != nil {
			return err
		}
		if err := word.CopyFromHost([]int32{0, 0}); err != nil {
			return err
		}
		n := len(logits)
		for _, fn := range fns {
			if err := cudalaunch.Kernel(fn).On(stream).Grid(cudasample.ArgmaxBlocks(n), 1, 1).Block(cudasample.ArgmaxBlockDim, 1, 1).Launch(in, out, int32(n), word); err != nil {
				return err
			}
		}
		if err := stream.Synchronize(context.Background()); err != nil {
			return err
		}
		got := make([]int32, 2)
		if err := word.CopyToHost(got); err != nil {
			return err
		}
		w = [2]int32{got[0], got[1]}
		return nil
	})
	return w, err
}

// siteCheck runs a site-3 kernel then a site-5 kernel (src3, src5) on
// finite and on non-finite logits and returns the first wrong word: the
// second launch must not replace the first fault's record, and a kernel
// without the site option (plainSrc) must leave word[1] zero.
func siteCheck(t *testing.T, dev *cuda.Device, src3, src5, plainSrc string) error {
	t.Helper()
	k3, k5 := loadArgmax(t, dev, src3), loadArgmax(t, dev, src5)
	plain := loadArgmax(t, dev, plainSrc)
	finite := filled(5000)
	bad := filled(5000, 4321, nan)
	nf := int32(cudakernel.FaultNonFinite)
	for _, c := range []struct {
		name   string
		fns    []driver.Function
		logits []float32
		want   [2]int32
	}{
		{"finite", []driver.Function{k3, k5}, finite, [2]int32{0, 0}},
		{"site 3 then 5", []driver.Function{k3, k5}, bad, [2]int32{nf, 3<<8 | nf}},
		{"site 5 then 3", []driver.Function{k5, k3}, bad, [2]int32{nf, 5<<8 | nf}},
		{"no site option", []driver.Function{plain}, bad, [2]int32{nf, 0}},
	} {
		got, err := runArgmaxSite(dev, c.fns, c.logits)
		if err != nil {
			t.Fatal(err)
		}
		if got != c.want {
			return fmt.Errorf("%s: word %#x, want %#x", c.name, got, c.want)
		}
	}
	return nil
}

// TestArgmaxCUDAFaultSite checks that word[1] records the first fault's
// site and bit across launches of two kernels, and that a kernel without
// the site option leaves word[1] alone.
func TestArgmaxCUDAFaultSite(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() }) // after the modules loadArgmax closes
	src3 := argmaxSource(t, cudasample.ArgmaxConfig{Fault: true, FaultSite: 3})
	src5 := argmaxSource(t, cudasample.ArgmaxConfig{Fault: true, FaultSite: 5})
	plain := argmaxSource(t, cudasample.ArgmaxConfig{Fault: true})
	if err := siteCheck(t, dev, src3, src5, plain); err != nil {
		t.Fatal(err)
	}
}

// TestArgmaxCUDAFaultSiteMutants checks that siteCheck rejects a last-wins
// record, a wrong site id, and word[1] written without the site option.
func TestArgmaxCUDAFaultSiteMutants(t *testing.T) {
	dev := cudatest.Require(t)
	t.Cleanup(func() { dev.Close() }) // after the modules loadArgmax closes
	src3 := argmaxSource(t, cudasample.ArgmaxConfig{Fault: true, FaultSite: 3})
	src5 := argmaxSource(t, cudasample.ArgmaxConfig{Fault: true, FaultSite: 5})
	plain := argmaxSource(t, cudasample.ArgmaxConfig{Fault: true})
	edit := func(t *testing.T, src, old, new string) string {
		t.Helper()
		if n := strings.Count(src, old); n != 1 {
			t.Fatalf("edit %q applies %d times, want 1", old, n)
		}
		return strings.Replace(src, old, new, 1)
	}
	for _, m := range []struct {
		name   string
		mutate func(t *testing.T) (s3, s5, p string)
	}{
		{"plain store, last wins", func(t *testing.T) (string, string, string) {
			old, new := "atomicCAS(fault + 1, 0, (site << 8) | bits);", "fault[1] = (site << 8) | bits;"
			return edit(t, src3, old, new), edit(t, src5, old, new), plain
		}},
		{"wrong site id", func(t *testing.T) (string, string, string) {
			return edit(t, src3, "#define ARGMAX_FAULT_SITE 3\n", "#define ARGMAX_FAULT_SITE 4\n"), src5, plain
		}},
		{"word[1] written without the option", func(t *testing.T) (string, string, string) {
			return src3, src5, edit(t, plain, "    if (fault != nullptr) atomicOr(fault, bits);\n", "    if (fault != nullptr) { atomicOr(fault, bits); atomicCAS(fault + 1, 0, bits); }\n")
		}},
	} {
		t.Run(m.name, func(t *testing.T) {
			s3, s5, p := m.mutate(t)
			err := siteCheck(t, dev, s3, s5, p)
			if err == nil {
				t.Fatal("mutant passed")
			}
			t.Logf("rejected: %v", err)
		})
	}
}
