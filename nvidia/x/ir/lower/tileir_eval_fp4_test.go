package lower

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

func TestFP4Encoding(t *testing.T) {
	wantVals := [16]float64{
		0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
		0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
	}
	for code := range uint64(16) {
		got := floatOf(tileir.KindFloat4E2M1, code)
		if math.IsNaN(got) || math.IsInf(got, 0) {
			t.Fatalf("E2M1 floatOf(%#x) = %v, want finite %v", code, got, wantVals[code])
		}
		if got != wantVals[code] || math.Signbit(got) != (code >= 8) {
			t.Errorf("E2M1 floatOf(%#x) = %v (sign %v), want %v (sign %v)", code, got, math.Signbit(got), wantVals[code], code >= 8)
		}
		if back := floatBits(tileir.KindFloat4E2M1, got); back != code {
			t.Errorf("E2M1 floatBits(%v) = %#x, want %#x", got, back, code)
		}
	}

	// Exhaustive 16-code value.setBits / value.bits roundtrip, plus high-nibble masking.
	v := newValue(tileir.NewTile([]int64{2}, tileir.Float4E2M1))
	for b := range uint64(256) {
		v.setBits(0, b)
		if got := v.bits(0); got != b&0x0f {
			t.Fatalf("setBits(%#02x) -> bits() = %#02x, want %#02x", b, got, b&0x0f)
		}
	}

	for _, tt := range []struct {
		f    float64
		want uint64
	}{
		{0.0, 0x0},
		{math.Copysign(0, -1), 0x8},
		{0.25, 0x0}, // tie 0..0.5 -> even 0 (m=0)
		{math.Nextafter(0.25, 1), 0x1},
		{-0.25, 0x8}, // tie -0..-0.5 -> even -0
		{math.Nextafter(-0.25, -1), 0x9},
		{0.5, 0x1},
		{0.75, 0x2},  // tie 0.5..1.0 -> even 1.0 (0x2, m=0)
		{-0.75, 0xa}, // tie -0.5..-1.0 -> even -1.0 (0xa)
		{1.25, 0x2},  // tie 1.0..1.5 -> even 1.0 (0x2, m=0)
		{1.75, 0x4},  // tie 1.5..2.0 -> even 2.0 (0x4, m=0)
		{2.5, 0x4},   // tie 2.0..3.0 -> even 2.0 (0x4, m=0)
		{3.5, 0x6},   // tie 3.0..4.0 -> even 4.0 (0x6, m=0)
		{5.0, 0x6},   // tie 4.0..6.0 -> even 4.0 (0x6, m=0)
		{math.Nextafter(5.0, 6.0), 0x7},
		{math.Nextafter(5.0, 4.0), 0x6},
		{5.0001, 0x7},
		{-5.0, 0xe},
		{math.Nextafter(-5.0, -6.0), 0xf},
		{math.Nextafter(-5.0, -4.0), 0xe},
		{-5.0001, 0xf},
		{6.0, 0x7},
		{-6.0, 0xf},
		{7.0, 0x7}, // satfinite +6.0
		{-7.0, 0xf},
		{1000.0, 0x7},
		{-1000.0, 0xf},
		{math.Inf(1), 0x7},
		{math.Inf(-1), 0xf},
		{math.NaN(), 0x7},
		{math.Copysign(math.NaN(), -1), 0x7},
		{math.Float64frombits(0x7ff0000000000001), 0x7},
		{math.Float64frombits(0xfff0000000000001), 0x7},
	} {
		if got := floatBits(tileir.KindFloat4E2M1, tt.f); got != tt.want {
			t.Errorf("floatBits(E2M1, %v) = %#x, want %#x", tt.f, got, tt.want)
		}
	}
}

func fp4ViewUnaryModule(n int64, inElem, outElem tileir.Type, body func(b *tilebuild.Builder, x string) string) *tileir.Module {
	var b tilebuild.Builder
	pIn := tileir.NewTile(nil, tileir.NewPointer(inElem))
	pOut := tileir.NewTile(nil, tileir.NewPointer(outElem))
	params := []*tileir.Param{tilebuild.Param("%z", pOut), tilebuild.Param("%x", pIn)}
	tok := b.MakeToken()
	zero := b.ConstI64("i", 0, nil)
	tn := tensor{shape: []int64{n}, strides: []int64{1}, tile: []int64{n}, static: true}
	from, fromType := tn.emit(&b, inElem, "%x", &params, nil)
	to, _ := tn.emit(&b, outElem, "%z", &params, nil)
	valTile, tok := b.LoadView(from, fromType, []string{zero}, tok)
	resTile := body(&b, valTile)
	b.StoreView(to, resTile, []string{zero}, tok)
	return viewModule(params, &b)
}

func TestFP4ConversionsAndViews(t *testing.T) {
	t.Run("decode all 16 codes to f32", func(t *testing.T) {
		const n = 16
		lanes := []int64{n}
		mod := fp4ViewUnaryModule(n, tileir.Float4E2M1, tileir.Float32, func(b *tilebuild.Builder, x string) string {
			return b.FToF(x, tileir.NewTile(lanes, tileir.Float32))
		})
		in := make([]uint8, n)
		for i := range n {
			in[i] = uint8(i)
		}
		out := make([]float32, n)
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": in, "z": out}); err != nil {
			t.Fatal(err)
		}
		for i := range n {
			want := cuda.E2M1frombits(uint8(i))
			if math.Float32bits(out[i]) != math.Float32bits(want) {
				t.Errorf("code %#x: got %v (%#08x), want %v (%#08x)", i, out[i], math.Float32bits(out[i]), want, math.Float32bits(want))
			}
		}
	})

	t.Run("encode f32 midpoints and NaN to f4", func(t *testing.T) {
		const n = 32
		lanes := []int64{n}
		mod := fp4ViewUnaryModule(n, tileir.Float32, tileir.Float4E2M1, func(b *tilebuild.Builder, x string) string {
			return b.FToF(x, tileir.NewTile(lanes, tileir.Float4E2M1))
		})
		in := []float32{
			0, float32(math.Copysign(0, -1)),
			0.25, -0.25, 0.5, -0.5, 0.75, -0.75,
			1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5,
			4.0, 5.0, 5.01, 6.0, 7.0, -5.0, -5.01, -6.0,
			float32(math.Inf(1)), float32(math.Inf(-1)),
			math.Float32frombits(0x7fc00000), math.Float32frombits(0xffc00000),
			math.Float32frombits(0x7f800001), math.Float32frombits(0xff800001),
			100, -100,
		}
		out := make([]uint8, n)
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": in, "z": out}); err != nil {
			t.Fatal(err)
		}
		for i, x := range in {
			want := cuda.E2M1bits(x)
			if out[i] != want {
				t.Errorf("[%d] in=%v (%#08x): got %#x, want %#x", i, x, math.Float32bits(x), out[i], want)
			}
		}
	})

	t.Run("ftoi and itof with f4", func(t *testing.T) {
		const n = 16
		lanes := []int64{n}
		toInt := fp4ViewUnaryModule(n, tileir.Float4E2M1, tileir.Int32, func(b *tilebuild.Builder, x string) string {
			return b.FToI(x, true, tileir.NewTile(lanes, tileir.Int32))
		})
		inF4 := make([]uint8, n)
		for i := range n {
			inF4[i] = uint8(i)
		}
		outI32 := make([]int32, n)
		if err := EvalBuffers(toInt, [3]int{1, 1, 1}, map[string]any{"x": inF4, "z": outI32}); err != nil {
			t.Fatal(err)
		}
		wantI32 := [16]int32{0, 0, 1, 1, 2, 3, 4, 6, 0, 0, -1, -1, -2, -3, -4, -6}
		for i := range n {
			if outI32[i] != wantI32[i] {
				t.Errorf("ftoi(%#x) = %d, want %d", i, outI32[i], wantI32[i])
			}
		}

		fromInt := fp4ViewUnaryModule(n, tileir.Int32, tileir.Float4E2M1, func(b *tilebuild.Builder, x string) string {
			return b.IToF(x, true, tileir.NewTile(lanes, tileir.Float4E2M1))
		})
		inI32 := []int32{0, 1, 2, 3, 4, 5, 6, 7, -1, -2, -3, -4, -5, -6, -7, 100}
		outF4 := make([]uint8, n)
		if err := EvalBuffers(fromInt, [3]int{1, 1, 1}, map[string]any{"x": inI32, "z": outF4}); err != nil {
			t.Fatal(err)
		}
		for i, x := range inI32 {
			want := cuda.E2M1bits(float32(x))
			if outF4[i] != want {
				t.Errorf("itof(%d) = %#x, want %#x", x, outF4[i], want)
			}
		}
	})

	t.Run("encode f64 round-to-odd midpoints to f4", func(t *testing.T) {
		const n = 8
		lanes := []int64{n}
		mod := fp4ViewUnaryModule(n, tileir.Float64, tileir.Float4E2M1, func(b *tilebuild.Builder, x string) string {
			return b.FToF(x, tileir.NewTile(lanes, tileir.Float4E2M1))
		})
		in := []float64{
			0.25,
			math.Nextafter(0.25, 1),
			-0.25,
			math.Nextafter(-0.25, -1),
			5.0,
			math.Nextafter(5.0, 6.0),
			math.Nextafter(5.0, 4.0),
			math.Nextafter(-5.0, -6.0),
		}
		want := []uint8{0x0, 0x1, 0x8, 0x9, 0x6, 0x7, 0x6, 0xf}
		out := make([]uint8, n)
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": in, "z": out}); err != nil {
			t.Fatal(err)
		}
		for i, x := range in {
			if out[i] != want[i] {
				t.Errorf("[%d] f64=%g (%#016x): got %#x, want %#x", i, x, math.Float64bits(x), out[i], want[i])
			}
		}
	})

	t.Run("dynamic view odd stride and odd packing extent checks", func(t *testing.T) {
		var b tilebuild.Builder
		pF4 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float4E2M1))
		i64 := tileir.NewTile(nil, tileir.Int64)
		params := []*tileir.Param{
			tilebuild.Param("%z", pF4),
			tilebuild.Param("%x", pF4),
			tilebuild.Param("%m", i64),
			tilebuild.Param("%n", i64),
			tilebuild.Param("%s0", i64),
		}
		tv := &tileir.TensorViewType{
			Shape:       []int64{tileir.DynamicDim, tileir.DynamicDim},
			Strides:     []int64{tileir.DynamicDim, 1},
			ElementType: tileir.Float4E2M1,
		}
		pv := &tileir.PartitionViewType{TileShape: []int64{2, 2}, View: tv, Padding: tileir.PadZero}
		tok := b.MakeToken()
		zero := b.ConstI64("i", 0, nil)
		tx := b.MakeTensorView("%x", tv, []string{"%m", "%n", "%s0"})
		px := b.MakePartitionView(tx, pv)
		tz := b.MakeTensorView("%z", tv, []string{"%m", "%n", "%s0"})
		pz := b.MakePartitionView(tz, pv)
		tile, tok := b.LoadView(px, pv, []string{zero, zero}, tok)
		b.StoreView(pz, tile, []string{zero, zero}, tok)
		mod := viewModule(params, &b)

		x := make([]uint8, 16)
		z := make([]uint8, 16)
		// Valid even stride/extent [4, 4] with s0=4 succeeds.
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": x, "z": z, "m": []int64{4}, "n": []int64{4}, "s0": []int64{4}}); err != nil {
			t.Fatalf("even [4,4] s0=4 failed: %v", err)
		}
		// Odd non-unit stride (s0=3) with even packing extent (n=4) fails on the stride check alone.
		err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": x, "z": z, "m": []int64{4}, "n": []int64{4}, "s0": []int64{3}})
		if err == nil || !strings.Contains(err.Error(), "odd stride") {
			t.Fatalf("even n=4 odd s0=3 err = %v, want odd stride error", err)
		}

		// Rank-1 dynamic odd packing extent before 13.5 fails.
		var b1 tilebuild.Builder
		params1 := []*tileir.Param{
			tilebuild.Param("%z", pF4),
			tilebuild.Param("%x", pF4),
			tilebuild.Param("%n", i64),
		}
		tv1 := &tileir.TensorViewType{Shape: []int64{tileir.DynamicDim}, Strides: []int64{1}, ElementType: tileir.Float4E2M1}
		pv1 := &tileir.PartitionViewType{TileShape: []int64{2}, View: tv1, Padding: tileir.PadZero}
		tok1 := b1.MakeToken()
		z1 := b1.ConstI64("i", 0, nil)
		px1 := b1.MakePartitionView(b1.MakeTensorView("%x", tv1, []string{"%n"}), pv1)
		pz1 := b1.MakePartitionView(b1.MakeTensorView("%z", tv1, []string{"%n"}), pv1)
		t1, tok1 := b1.LoadView(px1, pv1, []string{z1}, tok1)
		b1.StoreView(pz1, t1, []string{z1}, tok1)
		mod1 := viewModule(params1, &b1)
		err = EvalBuffers(mod1, [3]int{1, 1, 1}, map[string]any{"x": x, "z": z, "n": []int64{3}})
		if err == nil || !strings.Contains(err.Error(), "odd packing extent") {
			t.Fatalf("rank-1 odd n=3 err = %v, want odd packing extent error", err)
		}

		// Static 13.5 odd packing extent [4, 3] with strides=[4, 1]: tile (0,0) is paired and succeeds,
		// while tile (0,1) touches unpaired final column 2 and fails per Types.td:633-635.
		tvOdd := &tileir.TensorViewType{Shape: []int64{4, 3}, Strides: []int64{4, 1}, ElementType: tileir.Float4E2M1}
		pvOdd := &tileir.PartitionViewType{TileShape: []int64{2, 2}, View: tvOdd, Padding: tileir.PadZero}
		tvEven := &tileir.TensorViewType{Shape: []int64{2, 2}, Strides: []int64{2, 1}, ElementType: tileir.Float4E2M1}
		pvEven := &tileir.PartitionViewType{TileShape: []int64{2, 2}, View: tvEven}
		buildOdd := func(colIdx int64) *tileir.Module {
			var bo tilebuild.Builder
			po := []*tileir.Param{tilebuild.Param("%z", pF4), tilebuild.Param("%x", pF4)}
			toko := bo.MakeToken()
			r0 := bo.ConstI64("r", 0, nil)
			cIdx := bo.ConstI64("c", colIdx, nil)
			pxo := bo.MakePartitionView(bo.MakeTensorView("%x", tvOdd, nil), pvOdd)
			pzo := bo.MakePartitionView(bo.MakeTensorView("%z", tvEven, nil), pvEven)
			to, toko := bo.LoadView(pxo, pvOdd, []string{r0, cIdx}, toko)
			bo.StoreView(pzo, to, []string{r0, r0}, toko)
			return viewModule(po, &bo)
		}
		if err := EvalBuffers(buildOdd(0), [3]int{1, 1, 1}, map[string]any{"x": x, "z": z}); err != nil {
			t.Fatalf("13.5 odd packing extent paired tile (0,0) failed: %v", err)
		}
		err = EvalBuffers(buildOdd(1), [3]int{1, 1, 1}, map[string]any{"x": x, "z": z})
		if err == nil || !strings.Contains(err.Error(), "unpaired final element") {
			t.Fatalf("13.5 odd packing extent unpaired tile (0,1) err = %v, want unpaired final element error", err)
		}
	})
}
