package lower

import (
	"fmt"
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

func TestFP8Encoding(t *testing.T) {
	// E4M3 codes 0x78..0x7e and 0xf8..0xfe have all exponent bits set but
	// represent finite values (240..448 and -240..-448), not NaN.
	for _, b := range []uint64{0x78, 0x79, 0x7a, 0x7b, 0x7c, 0x7d, 0x7e, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe} {
		got := floatOf(tileir.KindFloat8E4M3, b)
		want := float64(cuda.E4M3frombits(uint8(b)))
		if math.IsNaN(got) || got != want {
			t.Errorf("E4M3 floatOf(%#02x) = %v, want finite %v", b, got, want)
		}
	}
	for _, b := range []uint64{0x7f, 0xff} {
		got := floatOf(tileir.KindFloat8E4M3, b)
		if !math.IsNaN(got) || math.Signbit(got) != (b&0x80 != 0) {
			t.Errorf("E4M3 floatOf(%#02x) = %v (sign %v), want NaN sign %v", b, got, math.Signbit(got), b&0x80 != 0)
		}
	}

	// E8M0 codes 0x00..0xfe are finite 2^(b-127); only 0xff is NaN.
	for b := range uint64(0xff) {
		got := floatOf(tileir.KindFloat8E8M0, b)
		want := math.Ldexp(1, int(b)-127)
		if math.IsNaN(got) || got != want {
			t.Fatalf("E8M0 floatOf(%#02x) = %v, want %v", b, got, want)
		}
	}
	if got := floatOf(tileir.KindFloat8E8M0, 0xff); !math.IsNaN(got) {
		t.Errorf("E8M0 floatOf(0xff) = %v, want NaN", got)
	}

	// Exhaustive 256-code value.setBits / value.bits roundtrip for all three
	// 8-bit float kinds (data movement preserves raw bytes).
	for _, prim := range []tileir.PrimitiveType{tileir.Float8E4M3, tileir.Float8E5M2, tileir.Float8E8M0} {
		v := newValue(tileir.NewTile([]int64{1}, prim))
		for b := range uint64(256) {
			v.setBits(0, b)
			if got := v.bits(0); got != b {
				t.Fatalf("%v: encoding %#02x comes back %#02x", prim, b, got)
			}
		}
	}

	for _, tt := range []struct {
		k    tileir.TypeKind
		f    float64
		want uint64
	}{
		{tileir.KindFloat8E4M3, math.NaN(), 0x7f},
		{tileir.KindFloat8E4M3, math.Copysign(math.NaN(), -1), 0x7f},
		{tileir.KindFloat8E4M3, math.Float64frombits(0x7ff0000000000001), 0x7f},
		{tileir.KindFloat8E4M3, math.Float64frombits(0xfff0000000000001), 0x7f},
		{tileir.KindFloat8E4M3, math.Copysign(0, -1), 0x80},
		{tileir.KindFloat8E4M3, 448, 0x7e},
		{tileir.KindFloat8E5M2, math.NaN(), 0x7f},
		{tileir.KindFloat8E5M2, math.Copysign(math.NaN(), -1), 0x7f},
		{tileir.KindFloat8E5M2, math.Float64frombits(0x7ff0000000000001), 0x7f},
		{tileir.KindFloat8E5M2, math.Float64frombits(0xfff0000000000001), 0x7f},
		{tileir.KindFloat8E5M2, math.Float64frombits(0x7ff4000000000000), 0x7f},
		{tileir.KindFloat8E5M2, math.Inf(1), 0x7b},
		{tileir.KindFloat8E5M2, math.Inf(-1), 0xfb},
		{tileir.KindFloat8E5M2, 61440, 0x7b},
		{tileir.KindFloat8E5M2, -61440, 0xfb},
		{tileir.KindFloat8E8M0, math.NaN(), 0xff},
		{tileir.KindFloat8E8M0, math.Copysign(math.NaN(), -1), 0xff},
		{tileir.KindFloat8E8M0, 1.0, 0x7f},
		{tileir.KindFloat8E8M0, -1.0, 0x7f},
		{tileir.KindFloat8E8M0, math.Inf(-1), 0xfe},
		{tileir.KindFloat8E8M0, math.Ldexp(1, -127), 0x00},
		{tileir.KindFloat8E8M0, math.Ldexp(1, 127), 0xfe},
	} {
		if got := floatBits(tt.k, tt.f); got != tt.want {
			t.Errorf("floatBits(%v, %v) = %#02x, want %#02x", tt.k, tt.f, got, tt.want)
		}
	}
}

func emitFP8Const(b *tilebuild.Builder, prefix string, elem tileir.Type, code uint8, shape []int64) string {
	res := b.Name(prefix)
	tileAttr := fmt.Sprintf(`{value = dense<"0x%02x">}`, code)
	b.Emit([]string{res}, "constant", nil, tileAttr, tileir.NewTile(shape, elem))
	return res
}

func TestFP8KeepsNaNAndFiniteCodes(t *testing.T) {
	const n = 8
	lanes := []int64{n}
	inputs := []struct {
		name string
		elem tileir.Type
		twin tileir.Type
		x    []uint8
		val  uint8
	}{
		{"f8E4M3FN", tileir.Float8E4M3, tileir.Float8E5M2, []uint8{0x78, 0x79, 0x7e, 0x7f, 0xf8, 0xfe, 0xff, 0x80}, 0x7e},
		{"f8E5M2", tileir.Float8E5M2, tileir.Float8E8M0, []uint8{0x7c, 0x7d, 0x7e, 0x7f, 0xfc, 0xfd, 0xff, 0x80}, 0x7d},
		{"f8E8M0FNU", tileir.Float8E8M0, tileir.Float8E4M3, []uint8{0x00, 0x01, 0x7e, 0x7f, 0x80, 0xfe, 0xff, 0x40}, 0xff},
	}
	ops := []struct {
		name string
		mod  func(elem, twin tileir.Type, val uint8) *tileir.Module
	}{
		{"load and store", func(elem, twin tileir.Type, val uint8) *tileir.Module {
			return typedKernel(n, elem, elem, func(b *tilebuild.Builder, x, y string) string { return x })
		}},
		{"view load and store", func(elem, twin tileir.Type, val uint8) *tileir.Module {
			tn := tensor{shape: []int64{n}, strides: []int64{1}, tile: []int64{n}, static: true}
			var b tilebuild.Builder
			ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
			params := []*tileir.Param{tilebuild.Param("%z", ptr), tilebuild.Param("%x", ptr), tilebuild.Param("%y", ptr)}
			tok := b.MakeToken()
			zero := b.ConstI64("i", 0, nil)
			from, fromType := tn.emit(&b, elem, "%x", &params, nil)
			to, _ := tn.emit(&b, elem, "%z", &params, nil)
			valTile, tok := b.LoadView(from, fromType, []string{zero}, tok)
			b.StoreView(to, valTile, []string{zero}, tok)
			return viewModule(params, &b)
		}},
		{"select", func(elem, twin tileir.Type, val uint8) *tileir.Module {
			return typedKernel(n, elem, elem, func(b *tilebuild.Builder, x, y string) string {
				cond := b.Const("c", tileir.Int1, 1, lanes)
				b.Ops()[b.Len()-1].Attributes = `{value = dense<"0x55">}`
				return b.Select(cond, x, y, tileir.NewTile(lanes, elem))
			})
		}},
		{"bitcast to i8 and back", func(elem, twin tileir.Type, val uint8) *tileir.Module {
			return typedKernel(n, elem, elem, func(b *tilebuild.Builder, x, y string) string {
				return b.Bitcast(b.Bitcast(x, tileir.NewTile(lanes, tileir.Int8)), tileir.NewTile(lanes, elem))
			})
		}},
		{"bitcast to twin f8 and back", func(elem, twin tileir.Type, val uint8) *tileir.Module {
			return typedKernel(n, elem, elem, func(b *tilebuild.Builder, x, y string) string {
				return b.Bitcast(b.Bitcast(x, tileir.NewTile(lanes, twin)), tileir.NewTile(lanes, elem))
			})
		}},
		{"reshape and broadcast", func(elem, twin tileir.Type, val uint8) *tileir.Module {
			return typedKernel(n, elem, elem, func(b *tilebuild.Builder, x, y string) string {
				row := tileir.NewTile([]int64{1, n}, elem)
				return b.Reshape(b.Broadcast(b.Reshape(x, row), row), tileir.NewTile(lanes, elem))
			})
		}},
	}
	for _, in := range inputs {
		for _, op := range ops {
			t.Run(in.name+"/"+op.name, func(t *testing.T) {
				mod := op.mod(in.elem, in.twin, in.val)
				if err := mod.CheckOpTable(); err != nil {
					t.Fatal(err)
				}
				z := make([]uint8, n)
				if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": in.x, "y": in.x, "z": z}); err != nil {
					t.Fatal(err)
				}
				for i, got := range z {
					if got != in.x[i] {
						t.Errorf("element %d: stored %#02x, want %#02x", i, got, in.x[i])
					}
				}
			})
		}
		t.Run(in.name+"/constant splat", func(t *testing.T) {
			var b tilebuild.Builder
			tok := b.MakeToken()
			c := emitFP8Const(&b, "c", in.elem, in.val, lanes)
			b.Store(b.OffsetPtrOf(in.elem, "%z", b.Iota(n), lanes), c, tok)
			b.Return()
			mod := &tileir.Module{Name: "m", Functions: []*tileir.Function{{
				Name:       "k",
				Entry:      true,
				Params:     []*tileir.Param{tilebuild.Param("%z", tileir.NewTile(nil, tileir.NewPointer(in.elem)))},
				Operations: b.Ops(),
			}}}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatal(err)
			}
			z := make([]uint8, n)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"z": z}); err != nil {
				t.Fatal(err)
			}
			for i, got := range z {
				if got != in.val {
					t.Errorf("element %d: stored %#02x, want %#02x", i, got, in.val)
				}
			}
		})
	}
}

func emitFToFMode(b *tilebuild.Builder, x string, ty tileir.Type, mode string) string {
	res := b.Name("ftof")
	b.Emit([]string{res}, "ftof", []string{x}, fmt.Sprintf("{rounding_mode = %s}", mode), ty)
	return res
}

func TestFP8ConversionsAndViews(t *testing.T) {
	t.Run("all E4M3 codes ftof to f32", func(t *testing.T) {
		const n = 256
		lanes := []int64{n}
		mod := typedKernel(n, tileir.Float8E4M3, tileir.Float32, func(b *tilebuild.Builder, x, _ string) string {
			return b.FToF(x, tileir.NewTile(lanes, tileir.Float32))
		})
		if err := mod.CheckOpTable(); err != nil {
			t.Fatal(err)
		}
		in := make([]uint8, n)
		for i := range n {
			in[i] = uint8(i)
		}
		out := make([]float32, n)
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": in, "y": in, "z": out}); err != nil {
			t.Fatal(err)
		}
		for i := range n {
			want := cuda.E4M3frombits(uint8(i))
			if i == 0x7f || i == 0xff {
				// Measured on NVIDIA GB10 (sm_121, driver 580.173.02, CUDA 13.5 V13.5.37):
				// hardware ftof maps both 0x7f and 0xff to positive canonical NaN (0x7fffffff).
				if !math.IsNaN(float64(out[i])) || math.Signbit(float64(out[i])) {
					t.Errorf("code %#02x: got %v (%#08x), want positive NaN", i, out[i], math.Float32bits(out[i]))
				}
				continue
			}
			if math.Float32bits(out[i]) != math.Float32bits(want) {
				t.Errorf("code %#02x: got %v (%#08x), want %v (%#08x)", i, out[i], math.Float32bits(out[i]), want, math.Float32bits(want))
			}
		}
	})

	t.Run("all E5M2 codes ftof to f32", func(t *testing.T) {
		const n = 256
		lanes := []int64{n}
		mod := typedKernel(n, tileir.Float8E5M2, tileir.Float32, func(b *tilebuild.Builder, x, _ string) string {
			return b.FToF(x, tileir.NewTile(lanes, tileir.Float32))
		})
		if err := mod.CheckOpTable(); err != nil {
			t.Fatal(err)
		}
		in := make([]uint8, n)
		for i := range n {
			in[i] = uint8(i)
		}
		out := make([]float32, n)
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": in, "y": in, "z": out}); err != nil {
			t.Fatal(err)
		}
		for i := range n {
			want := cuda.E5M2frombits(uint8(i))
			if (i & 0x7f) > 0x7c {
				// Measured on NVIDIA GB10 (sm_121, driver 580.173.02, CUDA 13.5 V13.5.37):
				// hardware ftof maps all 6 E5M2 NaN codes (including 0xfd..0xff) to positive NaN (0x7fffffff).
				if !math.IsNaN(float64(out[i])) || math.Signbit(float64(out[i])) {
					t.Errorf("code %#02x: got %v (%#08x), want positive NaN", i, out[i], math.Float32bits(out[i]))
				}
				continue
			}
			if math.Float32bits(out[i]) != math.Float32bits(want) {
				t.Errorf("code %#02x: got %v (%#08x), want %v (%#08x)", i, out[i], math.Float32bits(out[i]), want, math.Float32bits(want))
			}
		}
	})

	t.Run("f32 to E4M3 and E5M2", func(t *testing.T) {
		const n = 32
		lanes := []int64{n}
		in := float32s(
			0x00000000,                             // 0: +0
			0x80000000,                             // 1: -0
			math.Float32bits(float32(1.0/65536.0)), // 2: 2^-16 (E5M2 min subnormal)
			math.Float32bits(-float32(1.0/65536.0)), // 3: -2^-16
			math.Float32bits(1),                     // 4: 1
			math.Float32bits(-1),                    // 5: -1
			math.Float32bits(1.5),                   // 6: 1.5
			math.Float32bits(256),                   // 7: 256
			math.Float32bits(448),                   // 8: 448 (E4M3 max finite)
			math.Float32bits(-448),                  // 9: -448
			math.Float32bits(49152),                 // 10: 49152
			math.Float32bits(-49152),                // 11: -49152
			math.Float32bits(57343),                 // 12: 57343 -> 57344
			math.Float32bits(-57343),                // 13: -57343 -> -57344
			math.Float32bits(57344),                 // 14: +57344 (E5M2 max finite)
			math.Float32bits(-57344),                // 15: -57344
			math.Float32bits(61439),                 // 16: +61439
			math.Float32bits(-61439),                // 17: -61439
			math.Float32bits(61440),                 // 18: +61440 (overflow midpoint -> satfinite 0x7b)
			math.Float32bits(-61440),                // 19: -61440 -> satfinite 0xfb
			math.Float32bits(65536),                 // 20: +65536 -> satfinite 0x7b
			math.Float32bits(-65536),                // 21: -65536 -> satfinite 0xfb
			math.Float32bits(1e6),                   // 22: +1e6 -> satfinite 0x7b
			math.Float32bits(-1e6),                  // 23: -1e6 -> satfinite 0xfb
			0x7f7fffff,                              // 24: +max_f32 -> satfinite 0x7b
			0xff7fffff,                              // 25: -max_f32 -> satfinite 0xfb
			0x7f800000,                              // 26: +Inf -> satfinite 0x7b
			0xff800000,                              // 27: -Inf -> satfinite 0xfb
			0x7fc00000,                              // 28: +qNaN -> 0x7f
			0xffc00000,                              // 29: -qNaN -> 0x7f
			0x7f800001,                              // 30: +sNaN -> 0x7f
			0xff800001,                              // 31: -sNaN -> 0x7f
		)
		wantE4M3 := [n]uint8{
			0x00, 0x80, 0x00, 0x80, 0x38, 0xb8, 0x3c, 0x78,
			0x7e, 0xfe, 0x7e, 0xfe, 0x7e, 0xfe, 0x7e, 0xfe,
			0x7e, 0xfe, 0x7e, 0xfe, 0x7e, 0xfe, 0x7e, 0xfe,
			0x7e, 0xfe, 0x7e, 0xfe, 0x7f, 0x7f, 0x7f, 0x7f,
		}
		wantE5M2 := [n]uint8{
			0x00, 0x80, 0x01, 0x81, 0x3c, 0xbc, 0x3e, 0x5c,
			0x5f, 0xdf, 0x7a, 0xfa, 0x7b, 0xfb, 0x7b, 0xfb,
			0x7b, 0xfb, 0x7b, 0xfb, 0x7b, 0xfb, 0x7b, 0xfb,
			0x7b, 0xfb, 0x7b, 0xfb, 0x7f, 0x7f, 0x7f, 0x7f,
		}
		for _, tt := range []struct {
			name string
			out  tileir.Type
			want [n]uint8
		}{
			{"f8E4M3FN", tileir.Float8E4M3, wantE4M3},
			{"f8E5M2_satfinite", tileir.Float8E5M2, wantE5M2},
		} {
			mod := typedKernel(n, tileir.Float32, tt.out, func(b *tilebuild.Builder, x, _ string) string {
				return b.FToF(x, tileir.NewTile(lanes, tt.out))
			})
			if err := mod.CheckOpTable(); err != nil {
				t.Fatal(err)
			}
			z := make([]uint8, n)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": in, "y": in, "z": z}); err != nil {
				t.Fatal(err)
			}
			for i, f := range in {
				if got, want := z[i], tt.want[i]; got != want {
					t.Errorf("%s[%d] (%v / %#08x): got %#02x, want %#02x", tt.name, i, f, math.Float32bits(f), got, want)
				}
			}
		}

		// Measured on NVIDIA GB10 (sm_121, driver 580.173.02, CUDA 13.5 V13.5.37):
		// hardware ftof f32->f8E4M3FN and f32->f8E5M2 map all NaNs including -NaN to 0x7f.
		const nanN = 4
		nanIn := float32s(0x7fc00000, 0xffc00000, 0xff800001, 0xffa00000)
		for _, dst := range []tileir.Type{tileir.Float8E4M3, tileir.Float8E5M2} {
			mod := typedKernel(nanN, tileir.Float32, dst, func(b *tilebuild.Builder, x, _ string) string {
				return b.FToF(x, tileir.NewTile([]int64{nanN}, dst))
			})
			out := make([]uint8, nanN)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": nanIn, "y": nanIn, "z": out}); err != nil {
				t.Fatal(err)
			}
			for i, got := range out {
				if got != 0x7f {
					t.Errorf("ftof %v NaN[%d] (%#08x): got %#02x, want 0x7f", dst, i, math.Float32bits(nanIn[i]), got)
				}
			}
		}
	})

	t.Run("f64 to E8M0 zero and positive_inf", func(t *testing.T) {
		const n = 16
		lanes := []int64{n}
		in := []float64{
			1.0,
			1.0 + 1e-12, // positive_inf -> 2.0 (0x80), zero -> 1.0 (0x7f)
			2.0 - 1e-12, // positive_inf -> 2.0 (0x80), zero -> 1.0 (0x7f)
			2.0,
			math.Ldexp(1, -127),
			math.Ldexp(1, -126) - 1e-45,
			math.Ldexp(1, 127),
			math.NaN(),
			math.Copysign(0, -1),          // -0 -> 0x00
			-math.Ldexp(1, -9),            // |-2^-9| -> 0x76
			-1.0,                          // |-1.0| -> 0x7f
			-448.0,                        // |-448| -> 0x87 (zero) / 0x88 (positive_inf)
			-math.Ldexp(1, 127),           // |-2^127| -> 0xfe
			math.Copysign(math.NaN(), -1), // -NaN -> 0xff
			0.5,                           // 0x7e
			0.25,                          // 0x7d
		}
		for _, tt := range []struct {
			mode string
			want []uint8
		}{
			{"positive_inf", []uint8{0x7f, 0x80, 0x80, 0x80, 0x00, 0x01, 0xfe, 0xff, 0x00, 0x76, 0x7f, 0x88, 0xfe, 0xff, 0x7e, 0x7d}},
			{"zero", []uint8{0x7f, 0x7f, 0x7f, 0x80, 0x00, 0x00, 0xfe, 0xff, 0x00, 0x76, 0x7f, 0x87, 0xfe, 0xff, 0x7e, 0x7d}},
		} {
			mod := typedKernel(n, tileir.Float64, tileir.Float8E8M0, func(b *tilebuild.Builder, x, _ string) string {
				return emitFToFMode(b, x, tileir.NewTile(lanes, tileir.Float8E8M0), tt.mode)
			})
			if err := mod.CheckOpTable(); err != nil {
				t.Fatal(err)
			}
			z := make([]uint8, n)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": in, "y": in, "z": z}); err != nil {
				t.Fatal(err)
			}
			for i := range n {
				if z[i] != tt.want[i] {
					t.Errorf("%s[%d] (%g): got %#02x, want %#02x", tt.mode, i, in[i], z[i], tt.want[i])
				}
			}
		}
	})

	t.Run("itof and ftoi E4M3 finite upper codes", func(t *testing.T) {
		const n = 4
		lanes := []int64{n}
		modItof := typedKernel(n, tileir.Int32, tileir.Float8E4M3, func(b *tilebuild.Builder, x, _ string) string {
			return b.IToF(x, true, tileir.NewTile(lanes, tileir.Float8E4M3))
		})
		if err := modItof.CheckOpTable(); err != nil {
			t.Fatal(err)
		}
		out8 := make([]uint8, n)
		if err := EvalBuffers(modItof, [3]int{1, 1, 1}, map[string]any{
			"x": []int32{-448, 0, 256, 448},
			"y": []int32{0, 0, 0, 0},
			"z": out8,
		}); err != nil {
			t.Fatal(err)
		}
		want8 := []uint8{0xfe, 0x00, 0x78, 0x7e}
		for i := range n {
			if out8[i] != want8[i] {
				t.Errorf("itof[%d]: got %#02x, want %#02x", i, out8[i], want8[i])
			}
		}

		// Non-saturating ftoi on E4M3 0x78..0x7e must treat them as finite integers, not NaN.
		modFtoi := typedKernel(n, tileir.Float8E4M3, tileir.Int32, func(b *tilebuild.Builder, x, _ string) string {
			res := b.Name("ftoi")
			b.Emit([]string{res}, "ftoi", []string{x}, "{signedness = signed, rounding_mode = nearest_int_to_zero}", tileir.NewTile(lanes, tileir.Int32))
			return res
		})
		if err := modFtoi.CheckOpTable(); err != nil {
			t.Fatal(err)
		}
		outI := make([]int32, n)
		if err := EvalBuffers(modFtoi, [3]int{1, 1, 1}, map[string]any{
			"x": []uint8{0x78, 0x7a, 0x7e, 0xf8},
			"y": []uint8{0, 0, 0, 0},
			"z": outI,
		}); err != nil {
			t.Fatal(err)
		}
		wantI := []int32{256, 320, 448, -256}
		for i := range n {
			if outI[i] != wantI[i] {
				t.Errorf("ftoi[%d]: got %d, want %d", i, outI[i], wantI[i])
			}
		}
	})

	t.Run("view padding and buffer rejection", func(t *testing.T) {
		const n = 4
		for _, tt := range []struct {
			elem    tileir.Type
			padding string
			wantPad uint8
		}{
			{tileir.Float8E4M3, tileir.PadZero, 0x00},
			{tileir.Float8E4M3, tileir.PadNegZero, 0x80},
			{tileir.Float8E4M3, tileir.PadNaN, 0x7f},
			{tileir.Float8E5M2, tileir.PadPosInf, 0x7c},
			{tileir.Float8E5M2, tileir.PadNegInf, 0xfc},
		} {
			tn := tensor{shape: []int64{2}, strides: []int64{1}, tile: []int64{n}, static: true, padding: tt.padding}
			var b tilebuild.Builder
			ptr := tileir.NewTile(nil, tileir.NewPointer(tt.elem))
			params := []*tileir.Param{tilebuild.Param("%z", ptr), tilebuild.Param("%x", ptr)}
			tok := b.MakeToken()
			zero := b.ConstI64("i", 0, nil)
			from, fromType := tn.emit(&b, tt.elem, "%x", &params, nil)
			valTile, tok := b.LoadView(from, fromType, []string{zero}, tok)
			b.Store(b.OffsetPtrOf(tt.elem, "%z", b.Iota(n), []int64{n}), valTile, tok)
			mod := viewModule(params, &b)
			if err := mod.CheckOpTable(); err != nil {
				t.Fatal(err)
			}
			z := make([]uint8, n)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": []uint8{0x38, 0x3c}, "z": z}); err != nil {
				t.Fatal(err)
			}
			if z[0] != 0x38 || z[1] != 0x3c || z[2] != tt.wantPad || z[3] != tt.wantPad {
				t.Errorf("%v/%s: got %#x, want [0x38 0x3c %#02x %#02x]", tt.elem, tt.padding, z, tt.wantPad, tt.wantPad)
			}
		}

		// Reject wrong buffer element type ([]float32 cannot hold f8E4M3FN).
		mod := typedKernel(n, tileir.Float8E4M3, tileir.Float8E4M3, func(b *tilebuild.Builder, x, _ string) string { return x })
		err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": make([]float32, n), "y": make([]uint8, n), "z": make([]uint8, n)})
		if err == nil {
			t.Fatal("expected buffer type error for []float32 holding f8E4M3FN, got nil")
		}
	})

	t.Run("i32 and u32 itof to E4M3 and E5M2", func(t *testing.T) {
		const n = 16
		lanes := []int64{n}
		inS32 := []int32{
			0, 1, -1, 240,
			448, 449, -448, -449,
			57344, 61439, 61440, 65536,
			-57344, -61440, math.MaxInt32, math.MinInt32,
		}
		wantS32E4M3 := [n]uint8{
			0x00, 0x38, 0xb8, 0x77,
			0x7e, 0x7e, 0xfe, 0xfe,
			0x7e, 0x7e, 0x7e, 0x7e,
			0xfe, 0xfe, 0x7e, 0xfe,
		}
		wantS32E5M2 := [n]uint8{
			0x00, 0x3c, 0xbc, 0x5c,
			0x5f, 0x5f, 0xdf, 0xdf,
			0x7b, 0x7b, 0x7b, 0x7b,
			0xfb, 0xfb, 0x7b, 0xfb,
		}
		for _, tc := range []struct {
			name string
			dst  tileir.Type
			want [n]uint8
		}{
			{"s32->f8E4M3FN", tileir.Float8E4M3, wantS32E4M3},
			{"s32->f8E5M2", tileir.Float8E5M2, wantS32E5M2},
		} {
			mod := typedKernel(n, tileir.Int32, tc.dst, func(b *tilebuild.Builder, x, _ string) string {
				res := b.Name("itof")
				b.Emit([]string{res}, "itof", []string{x}, "{signedness = signed, rounding_mode = nearest_even}", tileir.NewTile(lanes, tc.dst))
				return res
			})
			got := make([]uint8, n)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": inS32, "y": inS32, "z": got}); err != nil {
				t.Fatalf("%s: %v", tc.name, err)
			}
			for i := range n {
				if got[i] != tc.want[i] {
					t.Errorf("%s[%d] (%d): got 0x%02x, want 0x%02x", tc.name, i, inS32[i], got[i], tc.want[i])
				}
			}
		}

		inU32 := []uint32{
			0, 1, 240, 248,
			448, 449, 57344, 61439,
			61440, 65536, 1_000_000, 0x7fffffff,
			0x80000000, 0xffffffff, 255, 512,
		}
		wantU32E5M2 := [n]uint8{
			0x00, 0x3c, 0x5c, 0x5c,
			0x5f, 0x5f, 0x7b, 0x7b,
			0x7b, 0x7b, 0x7b, 0x7b,
			0x7b, 0x7b, 0x5c, 0x60,
		}
		modU32 := typedKernel(n, tileir.Int32, tileir.Float8E5M2, func(b *tilebuild.Builder, x, _ string) string {
			res := b.Name("itof")
			b.Emit([]string{res}, "itof", []string{x}, "{signedness = unsigned, rounding_mode = nearest_even}", tileir.NewTile(lanes, tileir.Float8E5M2))
			return res
		})
		gotU32 := make([]uint8, n)
		if err := EvalBuffers(modU32, [3]int{1, 1, 1}, map[string]any{"x": inU32, "y": inU32, "z": gotU32}); err != nil {
			t.Fatalf("u32->f8E5M2: %v", err)
		}
		for i := range n {
			if gotU32[i] != wantU32E5M2[i] {
				t.Errorf("u32->f8E5M2[%d] (%d): got 0x%02x, want 0x%02x", i, inU32[i], gotU32[i], wantU32E5M2[i])
			}
		}
	})
}

func TestFP8RoundToOddAndNonFP8NaNSign(t *testing.T) {
	t.Run("f64 round-to-odd midpoints", func(t *testing.T) {
		const n = 2
		eps52 := math.Ldexp(1, -52)
		eps53 := math.Ldexp(1, -53)

		cases := []struct {
			name string
			out  tileir.Type
			mode string
			in   []float64
			want []uint8
		}{
			{
				name: "f64->f8E4M3FN",
				out:  tileir.Float8E4M3,
				mode: "nearest_even",
				// 1.0625 is midpoint between 0x38 (1.0) and 0x39 (1.125);
				// 1.1875 is midpoint between 0x39 (1.125) and 0x3a (1.25).
				in:   []float64{1.0625 + eps52, 1.1875 - eps52},
				want: []uint8{0x39, 0x39},
			},
			{
				name: "f64->f8E5M2",
				out:  tileir.Float8E5M2,
				mode: "nearest_even",
				// 1.125 is midpoint between 0x3c (1.0) and 0x3d (1.25);
				// 1.375 is midpoint between 0x3d (1.25) and 0x3e (1.5).
				in:   []float64{1.125 + eps52, 1.375 - eps52},
				want: []uint8{0x3d, 0x3d},
			},
			{
				name: "f64->f8E8M0FNU zero",
				out:  tileir.Float8E8M0,
				mode: "zero",
				in:   []float64{1.0 - eps52, 1.0 - eps53},
				want: []uint8{0x7e, 0x7e},
			},
			{
				name: "f64->f8E8M0FNU positive_inf",
				out:  tileir.Float8E8M0,
				mode: "positive_inf",
				in:   []float64{1.0 + eps52, 1.0 + eps52},
				want: []uint8{0x80, 0x80},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				outTy := tileir.NewTile([]int64{n}, tc.out)
				mod := typedKernel(n, tileir.Float64, tc.out, func(b *tilebuild.Builder, x, _ string) string {
					res := b.Name("ftof")
					b.Emit([]string{res}, "ftof", []string{x}, "{rounding_mode = "+tc.mode+"}", outTy)
					return res
				})
				got := make([]uint8, n)
				if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": tc.in, "y": tc.in, "z": got}); err != nil {
					t.Fatalf("EvalBuffers: %v", err)
				}
				for i := range n {
					if got[i] != tc.want[i] {
						t.Errorf("lane %d (in=%g bits=0x%016x): got 0x%02x, want 0x%02x",
							i, tc.in[i], math.Float64bits(tc.in[i]), got[i], tc.want[i])
					}
				}
			})
		}
	})

	t.Run("non-FP8 negative NaN preserves signbit", func(t *testing.T) {
		const n = 2
		f32In := []float32{math.Float32frombits(0xffc00000), math.Float32frombits(0xffc00001)}

		f16Out := make([]uint16, n)
		modF16 := typedKernel(n, tileir.Float32, tileir.Float16, func(b *tilebuild.Builder, x, _ string) string {
			return b.FToF(x, tileir.NewTile([]int64{n}, tileir.Float16))
		})
		if err := EvalBuffers(modF16, [3]int{1, 1, 1}, map[string]any{"x": f32In, "y": f32In, "z": f16Out}); err != nil {
			t.Fatalf("f32->f16: %v", err)
		}
		for i, b := range f16Out {
			if (b&0x7fff) <= 0x7c00 || (b&0x8000) == 0 {
				t.Errorf("f32->f16 lane %d: got 0x%04x, want negative NaN", i, b)
			}
		}

		bf16Out := make([]uint16, n)
		modBF16 := typedKernel(n, tileir.Float32, tileir.BFloat16, func(b *tilebuild.Builder, x, _ string) string {
			return b.FToF(x, tileir.NewTile([]int64{n}, tileir.BFloat16))
		})
		if err := EvalBuffers(modBF16, [3]int{1, 1, 1}, map[string]any{"x": f32In, "y": f32In, "z": bf16Out}); err != nil {
			t.Fatalf("f32->bf16: %v", err)
		}
		for i, b := range bf16Out {
			if (b&0x7fff) <= 0x7f80 || (b&0x8000) == 0 {
				t.Errorf("f32->bf16 lane %d: got 0x%04x, want negative NaN", i, b)
			}
		}

		f64In := []float64{math.Float64frombits(0xfff8000000000000), math.Float64frombits(0xfff8000000000001)}
		f32Out := make([]float32, n)
		modF32 := typedKernel(n, tileir.Float64, tileir.Float32, func(b *tilebuild.Builder, x, _ string) string {
			return b.FToF(x, tileir.NewTile([]int64{n}, tileir.Float32))
		})
		if err := EvalBuffers(modF32, [3]int{1, 1, 1}, map[string]any{"x": f64In, "y": f64In, "z": f32Out}); err != nil {
			t.Fatalf("f64->f32: %v", err)
		}
		for i, v := range f32Out {
			if !math.IsNaN(float64(v)) || !math.Signbit(float64(v)) {
				t.Errorf("f64->f32 lane %d: got 0x%08x, want negative NaN", i, math.Float32bits(v))
			}
		}
	})
}
