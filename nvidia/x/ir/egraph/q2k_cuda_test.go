package egraph_test

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

// Q2_K super-block geometry, matching the block_q2_k structure GenerateCUDA
// emits: 16 packed scale/min nibble pairs, 256 two-bit quants, a half scale for
// the quants and a half scale for the minimums.
const (
	q2kSuperBlock = 256
	q2kBlockBytes = 84
)

// halfToFloat32 decodes an IEEE 754 binary16 value. The generated kernel
// decodes the same bits with PTX cvt.f32.f16, which is exact, so the reference
// and the device agree on the block scales by construction.
func halfToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := int32(h >> 10 & 0x1f)
	frac := uint32(h & 0x3ff)
	switch {
	case exp == 0 && frac == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		// Subnormal: normalise into a float32 normal.
		e := int32(-1)
		for frac&0x400 == 0 {
			frac <<= 1
			e--
		}
		frac &= 0x3ff
		return math.Float32frombits(sign | uint32(127+e-14)<<23 | frac<<13)
	case exp == 0x1f:
		return math.Float32frombits(sign | 0xff<<23 | frac<<13)
	default:
		return math.Float32frombits(sign | uint32(127-15+exp)<<23 | frac<<13)
	}
}

// dequantizeQ2K unpacks one Q2_K super-block into 256 float32 weights.
//
// The element-to-quant mapping is group-interleaved, not sequential: element i
// belongs to group i/16, whose two-bit field lives in byte
// 32*(group/8) + 16*(group&1) + i%16 at shift ((group/2)&3)*2. Each scale byte
// packs two nibbles, the low one scaling the quant and the high one scaling the
// minimum that is subtracted. This mirrors ggml's Q2_K dequantization
// and quant.DequantizeQ2_K (lm/quant/kquant.go:49); a kernel that
// reads the quants sequentially, or that multiplies by the whole scale byte,
// produces finite plausible numbers that are wrong for every element.
func dequantizeQ2K(block []byte) []float32 {
	scales := block[:16]
	quants := block[16:80]
	d := float64(halfToFloat32(uint16(block[80]) | uint16(block[81])<<8))
	dmin := float64(halfToFloat32(uint16(block[82]) | uint16(block[83])<<8))

	out := make([]float32, q2kSuperBlock)
	for i := range out {
		group := i / 16
		l := i - group*16
		base := 32*(group/8) + 16*(group&1)
		shift := (group / 2 & 3) * 2
		q := quants[base+l] >> shift & 0x03
		sc := scales[group]
		out[i] = float32(d*float64(sc&0x0f)*float64(q) - dmin*float64(sc>>4))
	}
	return out
}

// q2kMatvecReference computes y = W*x in float64 from the packed blocks, which
// is what a "q2_k_matvec" kernel promises its callers.
func q2kMatvecReference(blocks []byte, x []float32, rows, cols int) []float32 {
	blocksPerRow := cols / q2kSuperBlock
	y := make([]float32, rows)
	for row := 0; row < rows; row++ {
		var acc float64
		for b := 0; b < blocksPerRow; b++ {
			off := (row*blocksPerRow + b) * q2kBlockBytes
			w := dequantizeQ2K(blocks[off : off+q2kBlockBytes])
			for i, wv := range w {
				acc += float64(wv) * float64(x[b*q2kSuperBlock+i])
			}
		}
		y[row] = float32(acc)
	}
	return y
}

// q2kTestBlocks builds deterministic Q2_K blocks. Both nibbles of every scale
// byte are non-zero so that dropping either one changes every row, and the
// quant bytes differ across the interleaved byte groups so that a sequential
// element mapping reads different values rather than a permutation of the same
// ones.
func q2kTestBlocks(nblocks int) []byte {
	// Exactly representable half values, used as the (d, dmin) pair per block.
	scaleBits := []uint16{0x3800, 0x3400, 0x3c00, 0x3000} // 0.5, 0.25, 1, 0.125
	minBits := []uint16{0x3000, 0x2c00, 0x3400, 0x2800}   // 0.125, 0.0625, 0.25, 0.03125

	blocks := make([]byte, nblocks*q2kBlockBytes)
	for b := 0; b < nblocks; b++ {
		blk := blocks[b*q2kBlockBytes : (b+1)*q2kBlockBytes]
		for g := 0; g < 16; g++ {
			lo := byte(1 + (g*3+b)%15)
			hi := byte(1 + (g*5+b)%15)
			blk[g] = hi<<4 | lo
		}
		for i := 0; i < 64; i++ {
			blk[16+i] = byte((i*37 + b*11) & 0xff)
		}
		d := scaleBits[b%len(scaleBits)]
		m := minBits[b%len(minBits)]
		blk[80], blk[81] = byte(d), byte(d>>8)
		blk[82], blk[83] = byte(m), byte(m>>8)
	}
	return blocks
}

// TestGeneratedQ2KMatvecMatchesReference runs the generated q2_k_matvec kernel
// on the device and compares every row against q2kMatvecReference.
//
// The compile gate cannot distinguish a correct unpacking from a wrong one, and
// a gate that recomputes the reference formula twice in Go cannot either: both
// stay green when the kernel changes. Only running the generated kernel does.
func TestGeneratedQ2KMatvecMatchesReference(t *testing.T) {
	for _, threads := range []uint32{32, 64} {
		t.Run(fmt.Sprintf("block%d", threads), func(t *testing.T) {
			testQ2KMatvec(t, threads)
		})
	}
}

func testQ2KMatvec(t *testing.T, threads uint32) {
	dev, owners := requireNativeDevice(t)
	src, err := egraph.GenerateCUDA(
		&egraph.Expr{Op: "q2_k_matvec", Children: []*egraph.Expr{{Op: "w"}, {Op: "x"}}},
		egraph.CodegenOptions{KernelName: "Q2KMatvec", Precision: "q2_k"},
	)
	if err != nil {
		t.Fatalf("GenerateCUDA: %v", err)
	}
	compiled, err := nvrtc.Compile(src,
		nvrtc.WithName("q2k.cu"),
		nvrtc.WithDeviceArch(dev),
		nvrtc.WithNoCache(),
	)
	owners.addError(err)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	mod, err := compiled.Load(dev)
	owners.addError(err)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	owners.add(func() error { return dev.WithContext(mod.Close) })
	fn, err := mod.Function("Q2KMatvec")
	if err != nil {
		t.Fatal(err)
	}

	const (
		rows = 4
		cols = 2 * q2kSuperBlock
	)
	blocks := q2kTestBlocks(rows * cols / q2kSuperBlock)
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32((i*13)%17-8) / 4
	}

	dw := deviceSlice(t, owners, dev, blocks)
	dx := deviceSlice(t, owners, dev, x)
	dy := deviceSlice(t, owners, dev, make([]float32, rows))
	stream, err := dev.NewStream()
	if stream != nil {
		owners.add(stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}

	// One warp per row: the kernel derives its row from the global warp index.
	grid := (rows*32 + threads - 1) / threads
	if err := cuda.RawKernel(fn).Grid(grid, 1, 1).Block(threads, 1, 1).On(stream).Launch(
		dw, dx, dy, int32(rows), int32(cols),
	); err != nil {
		t.Fatalf("launch: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("synchronize: %v", err)
	}
	got := make([]float32, rows)
	if err := dev.WithContext(func() error { return dy.CopyToHost(got) }); err != nil {
		t.Fatal(err)
	}

	want := q2kMatvecReference(blocks, x, rows, cols)
	for i := range want {
		tol := 1e-4 * math.Max(1, math.Abs(float64(want[i])))
		if diff := math.Abs(float64(got[i] - want[i])); diff > tol {
			t.Errorf("y[%d] = %v, want %v (diff %v)", i, got[i], want[i], diff)
		}
	}
}

func TestGeneratedQ2KMatvecRaggedColsReturnsNaN(t *testing.T) {
	dev, owners := requireNativeDevice(t)
	src, err := egraph.GenerateCUDA(
		&egraph.Expr{Op: "q2_k_matvec", Children: []*egraph.Expr{{Op: "w"}, {Op: "x"}}},
		egraph.CodegenOptions{KernelName: "Q2KMatvec", Precision: "q2_k"},
	)
	if err != nil {
		t.Fatalf("GenerateCUDA: %v", err)
	}
	compiled, err := nvrtc.Compile(src,
		nvrtc.WithName("q2k.cu"),
		nvrtc.WithDeviceArch(dev),
		nvrtc.WithNoCache(),
	)
	owners.addError(err)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	mod, err := compiled.Load(dev)
	owners.addError(err)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	owners.add(func() error { return dev.WithContext(mod.Close) })
	fn, err := mod.Function("Q2KMatvec")
	if err != nil {
		t.Fatal(err)
	}

	const (
		rows = 2
		cols = 250 // ragged column count (not a multiple of 256)
	)
	blocks := q2kTestBlocks(2)
	x := make([]float32, cols)
	yInit := []float32{123.456, 789.012} // pre-populate with known values

	dw := deviceSlice(t, owners, dev, blocks)
	dx := deviceSlice(t, owners, dev, x)
	dy := deviceSlice(t, owners, dev, yInit)
	stream, err := dev.NewStream()
	if stream != nil {
		owners.add(stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}

	if err := cuda.RawKernel(fn).Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(
		dw, dx, dy, int32(rows), int32(cols),
	); err != nil {
		t.Fatalf("launch: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("synchronize: %v", err)
	}
	got := make([]float32, rows)
	if err := dev.WithContext(func() error { return dy.CopyToHost(got) }); err != nil {
		t.Fatal(err)
	}

	for i, v := range got {
		if !math.IsNaN(float64(v)) {
			t.Errorf("got y[%d] = %v, want NaN for ragged cols=%d", i, v, cols)
		}
	}
}

func TestGeneratedSelectedQ2KQ81UsesSlotRows(t *testing.T) {
	dev, owners := requireNativeDevice(t)
	const kernel = "SelectedQ2KQ81"
	src, err := egraph.GenerateCUDA(&egraph.Expr{Op: "q2_k_selected_matvec_q8_1"},
		egraph.CodegenOptions{KernelName: kernel, Precision: "q8_1"})
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := nvrtc.Compile(src, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache())
	owners.addError(err)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := compiled.Load(dev)
	owners.addError(err)
	if err != nil {
		t.Fatal(err)
	}
	owners.add(func() error { return dev.WithContext(mod.Close) })
	fn, err := mod.Function(kernel)
	if err != nil {
		t.Fatal(err)
	}

	const rows, cols, experts = 2, 256, 1
	weights := q2kTestBlocks(rows)
	dw := deviceSlice(t, owners, dev, weights)
	first := make([]q81Block, cols/32)
	second := make([]q81Block, cols/32)
	for i := range first {
		first[i].d = 0x3800
		second[i].d = 0x3800
		for j := range first[i].qs {
			first[i].qs[j] = int8((i+j)%11 - 5)
			second[i].qs[j] = -first[i].qs[j]
		}
	}
	want := selectedQ2KQ81Reference(weights, append(first, second...), []int{0, 0}, experts, rows, cols)
	if want[0] == want[rows] && want[1] == want[rows+1] {
		t.Fatal("fixture cannot detect reuse of the first activation slot")
	}

	dx := deviceSlice(t, owners, dev, make([]byte, 2*(cols/32)*36))
	dids := deviceSlice(t, owners, dev, make([]int32, 2))
	got := make([]float32, 2*rows)
	dy := deviceSlice(t, owners, dev, got)
	stream, err := dev.NewStream()
	if stream != nil {
		owners.add(stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}

	for _, test := range []struct {
		name string
		x    []q81Block
		id   int32
	}{
		{"original", append(first, second...), 0},
		{"swapped", append(second, first...), 0},
		{"negative ID", append(first, second...), -1},
		{"out-of-range ID", append(first, second...), experts},
	} {
		t.Run(test.name, func(t *testing.T) {
			packed, err := binary.Append(nil, binary.LittleEndian, test.x)
			if err != nil {
				t.Fatal(err)
			}
			if err := dev.WithContext(func() error {
				if err := dx.CopyFromHost(packed); err != nil {
					return err
				}
				return dids.CopyFromHost([]int32{0, test.id})
			}); err != nil {
				t.Fatal(err)
			}
			if err := cuda.RawKernel(fn).Grid(1, 2, 1).Block(64, 1, 1).On(stream).Launch(
				dw, dids, dx, dy, int32(rows), int32(cols), int32(experts),
			); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			if err := stream.Synchronize(ctx); err != nil {
				t.Fatal(err)
			}
			if err := dev.WithContext(func() error { return dy.CopyToHost(got) }); err != nil {
				t.Fatal(err)
			}
			want := selectedQ2KQ81Reference(weights, test.x, []int{0, int(test.id)}, experts, rows, cols)
			for i, ref := range want {
				value := float64(got[i])
				ok := math.Abs(value-ref) <= 1e-4+1e-4*math.Abs(ref)
				if math.IsNaN(ref) {
					ok = math.IsNaN(value)
				}
				if !ok {
					t.Errorf("slot %d row %d = %v, want %v", i/rows, i%rows, value, ref)
				}
			}
		})
	}
}

// TestCapturedRoutedDown replays a sealed, compact raw Q2_K operand capture.
// The source arm's paired-run verdict is independent of this leaf comparison.
func TestCapturedRoutedDown(t *testing.T) {
	dir := os.Getenv("DS4_ROUTED_DOWN_REPLAY")
	if dir == "" {
		t.Skip("set DS4_ROUTED_DOWN_REPLAY to a retained operands directory")
	}
	const rows, cols, slots, experts = 4096, 2048, 6, 256
	raw, err := os.ReadFile(filepath.Join(dir, "operands.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Schema, Caller, Kernel                      string
		Position, Layer, Rows, Cols, Slots, Experts int
		Aligned                                     bool
		IDs                                         []int32
		SHA256                                      map[string]string
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	if meta.Schema != "ds4-routed-down-capture/v1" || meta.Caller != "evalPositionMode/indexerRouteDecode" ||
		meta.Kernel != "ds4_q2_k_selected_q8_1" || meta.Aligned || meta.Position != 128 || meta.Layer != 20 ||
		meta.Rows != rows || meta.Cols != cols || meta.Slots != slots || meta.Experts != experts || len(meta.IDs) != slots {
		t.Fatal("unexpected routed-down capture contract")
	}
	read := func(name string, size int) []byte {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		if len(data) != size || fmt.Sprintf("%x", sha256.Sum256(data)) != meta.SHA256[name] {
			t.Fatalf("%s: extent or SHA-256 mismatch", name)
		}
		return data
	}
	var ids [slots]int32
	if _, err := binary.Decode(read("ids.i32le", slots*4), binary.LittleEndian, &ids); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids[:], meta.IDs) {
		t.Fatal("expert IDs disagree with manifest")
	}
	for slot, id := range ids {
		if id < 0 || id >= experts {
			t.Fatalf("slot %d: invalid expert ID %d", slot, id)
		}
		// The capture stores one full weight plane per slot, even when IDs repeat.
		ids[slot] = int32(slot)
	}
	weights := read("q2k.raw.bin", slots*rows*(cols/256)*84)
	x := read("x.q81", slots*(cols/32)*36)
	want := make([]float32, slots*rows)
	if _, err := binary.Decode(read("y.f32le", len(want)*4), binary.LittleEndian, want); err != nil {
		t.Fatal(err)
	}

	dev, owners := requireNativeDevice(t)
	const kernel = "CapturedRoutedDown"
	graph := egraph.New()
	w := graph.Add(egraph.NewLeaf("packed_weights"))
	a := graph.Add(egraph.NewLeaf("slot_activations"))
	i := graph.Add(egraph.NewLeaf("selected_ids"))
	root := graph.Add(egraph.NewNode("q2_k_selected_matvec_q8_1", w, a, i))
	expr, _, err := egraph.ExtractBest(graph, root, egraph.AstSizeCost{})
	if err != nil {
		t.Fatal(err)
	}
	src, err := egraph.GenerateCUDA(expr, egraph.CodegenOptions{KernelName: kernel, Precision: "q8_1"})
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := nvrtc.Compile(src, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache())
	owners.addError(err)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := compiled.Load(dev)
	owners.addError(err)
	if err != nil {
		t.Fatal(err)
	}
	owners.add(func() error { return dev.WithContext(mod.Close) })
	fn, err := mod.Function(kernel)
	if err != nil {
		t.Fatal(err)
	}
	dw := deviceSlice(t, owners, dev, weights)
	dids := deviceSlice(t, owners, dev, ids[:])
	dx := deviceSlice(t, owners, dev, x)
	got := make([]float32, len(want))
	dy := deviceSlice(t, owners, dev, got)
	stream, err := dev.NewStream()
	if stream != nil {
		owners.add(stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	const threads = 64
	if err := cuda.RawKernel(fn).Grid(rows/(threads/32), slots, 1).Block(threads, 1, 1).On(stream).Launch(
		dw, dids, dx, dy, int32(rows), int32(cols), int32(slots),
	); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	if err := dev.WithContext(func() error { return dy.CopyToHost(got) }); err != nil {
		t.Fatal(err)
	}
	t.Logf("candidate source sha256=%x grid=(%d,%d,1) block=(%d,1,1)", sha256.Sum256([]byte(src)), rows/(threads/32), slots, threads)
	var failures int
	for i, ref := range want {
		diff := math.Abs(float64(got[i]) - float64(ref))
		if math.IsInf(float64(ref), 0) || !(diff <= 1e-4+1e-4*math.Abs(float64(ref))) {
			if failures == 0 {
				t.Errorf("first mismatch at slot %d row %d: generated %g production %g", i/rows, i%rows, got[i], ref)
			}
			failures++
		}
	}
	t.Logf("compared %d routed-down values, failures=%d", len(want), failures)
}
