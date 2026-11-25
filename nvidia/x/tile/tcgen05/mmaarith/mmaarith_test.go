// To regenerate, set SF_TENSOR_TCGEN05_DIR to the pinned checkout in testdata/SOURCES.
//
//go:generate python3 gen_vectors.py

package mmaarith

import (
	"encoding/hex"
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

type vectorFile struct {
	SchemaVersion int             `json:"schema_version"`
	Provenance    string          `json:"provenance"`
	BF16          []u16DotVector  `json:"bf16"`
	F16           []u16DotVector  `json:"f16"`
	MXF8          []mxf8DotVector `json:"mxf8"`
}

type u16DotVector struct {
	Name       string   `json:"name"`
	Provenance string   `json:"provenance"`
	A          []string `json:"a"`
	B          []string `json:"b"`
	C          string   `json:"c"`
	Expected   string   `json:"expected"`
}

type mxf8DotVector struct {
	Name       string   `json:"name"`
	Provenance string   `json:"provenance"`
	A          []string `json:"a"`
	B          []string `json:"b"`
	ScaleA     string   `json:"scale_a"`
	ScaleB     string   `json:"scale_b"`
	C          string   `json:"c"`
	Expected   string   `json:"expected"`
}

func loadVectorFile(t *testing.T, name, wantProvenance string) vectorFile {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatalf("read testdata/%s: %v", name, err)
	}
	var vf vectorFile
	if err := json.Unmarshal(raw, &vf); err != nil {
		t.Fatalf("unmarshal testdata/%s: %v", name, err)
	}
	if vf.Provenance != wantProvenance {
		t.Fatalf("testdata/%s provenance = %q, want %q", name, vf.Provenance, wantProvenance)
	}
	return vf
}

func parseHexU8(t *testing.T, s string) byte {
	t.Helper()
	v, err := strconv.ParseUint(s, 0, 8)
	if err != nil {
		t.Fatalf("parse uint8 %q: %v", s, err)
	}
	return byte(v)
}

func parseHexU16(t *testing.T, s string) uint16 {
	t.Helper()
	v, err := strconv.ParseUint(s, 0, 16)
	if err != nil {
		t.Fatalf("parse uint16 %q: %v", s, err)
	}
	return uint16(v)
}

func parseHexU32(t *testing.T, s string) uint32 {
	t.Helper()
	v, err := strconv.ParseUint(s, 0, 32)
	if err != nil {
		t.Fatalf("parse uint32 %q: %v", s, err)
	}
	return uint32(v)
}

func runU16Vectors(t *testing.T, vecs []u16DotVector, wantProvenance string, fn func(*[16]uint16, *[16]uint16, uint32) uint32) {
	t.Helper()
	if len(vecs) == 0 {
		t.Fatal("expected non-empty vector set")
	}
	for _, vec := range vecs {
		if vec.Provenance != wantProvenance {
			t.Errorf("%s: provenance = %q, want %q", vec.Name, vec.Provenance, wantProvenance)
		}
		if len(vec.A) != 16 || len(vec.B) != 16 {
			t.Fatalf("%s: expected 16 elements, got len(A)=%d len(B)=%d", vec.Name, len(vec.A), len(vec.B))
		}
		var a, b [16]uint16
		for i := 0; i < 16; i++ {
			a[i] = parseHexU16(t, vec.A[i])
			b[i] = parseHexU16(t, vec.B[i])
		}
		c := parseHexU32(t, vec.C)
		want := parseHexU32(t, vec.Expected)
		got := fn(&a, &b, c)
		if got != want {
			t.Errorf("%s: got 0x%08x, want 0x%08x", vec.Name, got, want)
		}
	}
}

func runMXF8Vectors(t *testing.T, vecs []mxf8DotVector, wantProvenance string) {
	t.Helper()
	if len(vecs) == 0 {
		t.Fatal("expected non-empty vector set")
	}
	for _, vec := range vecs {
		if vec.Provenance != wantProvenance {
			t.Errorf("%s: provenance = %q, want %q", vec.Name, vec.Provenance, wantProvenance)
		}
		if len(vec.A) != 32 || len(vec.B) != 32 {
			t.Fatalf("%s: expected 32 elements, got len(A)=%d len(B)=%d", vec.Name, len(vec.A), len(vec.B))
		}
		var a, b [32]byte
		for i := 0; i < 32; i++ {
			a[i] = parseHexU8(t, vec.A[i])
			b[i] = parseHexU8(t, vec.B[i])
		}
		sa := parseHexU8(t, vec.ScaleA)
		sb := parseHexU8(t, vec.ScaleB)
		c := parseHexU32(t, vec.C)
		want := parseHexU32(t, vec.Expected)
		got := MXF8Dot(&a, &b, sa, sb, c)
		if got != want {
			t.Errorf("%s: got 0x%08x, want 0x%08x", vec.Name, got, want)
		}
	}
}

// Frozen NVIDIA B200 (sm_100a) hardware validation tests.

func TestBF16DotFrozenB200Hardware(t *testing.T) {
	vf := loadVectorFile(t, "b200_hardware_vectors.json", "b200_hardware_frozen")
	runU16Vectors(t, vf.BF16, "b200_hardware_frozen", BF16Dot)
	t.Logf("verified %d frozen B200 BF16 hardware vectors", len(vf.BF16))
}

func TestF16DotFrozenB200Hardware(t *testing.T) {
	vf := loadVectorFile(t, "b200_hardware_vectors.json", "b200_hardware_frozen")
	runU16Vectors(t, vf.F16, "b200_hardware_frozen", F16Dot)
	t.Logf("verified %d frozen B200 F16 hardware vectors", len(vf.F16))
}

func TestMXF8DotFrozenB200Hardware(t *testing.T) {
	vf := loadVectorFile(t, "b200_hardware_vectors.json", "b200_hardware_frozen")
	runMXF8Vectors(t, vf.MXF8, "b200_hardware_frozen")
	t.Logf("verified %d frozen B200 MXF8 hardware vectors", len(vf.MXF8))
}

// sf-tensor/tcgen05 software model prediction stress tests.

func TestBF16DotSFTensorModelVectors(t *testing.T) {
	vf := loadVectorFile(t, "sftensor_model_vectors.json", "sftensor_model_prediction")
	runU16Vectors(t, vf.BF16, "sftensor_model_prediction", BF16Dot)
	t.Logf("verified %d sf-tensor BF16 model prediction vectors", len(vf.BF16))
}

func TestF16DotSFTensorModelVectors(t *testing.T) {
	vf := loadVectorFile(t, "sftensor_model_vectors.json", "sftensor_model_prediction")
	runU16Vectors(t, vf.F16, "sftensor_model_prediction", F16Dot)
	t.Logf("verified %d sf-tensor F16 model prediction vectors", len(vf.F16))
}

func TestMXF8DotSFTensorModelVectors(t *testing.T) {
	vf := loadVectorFile(t, "sftensor_model_vectors.json", "sftensor_model_prediction")
	var filtered []mxf8DotVector
	sawKnownGap := false
	for _, vec := range vf.MXF8 {
		if vec.Name == "mxf8-no-minus133-window-clamp" {
			// Upstream sf-tensor/tcgen05@d96b821 omits the -133 subnormal window
			// floor for MXF8 (predicting 0x00000000). Real sm_103a hardware
			// measured 0x00000001 and pinned the floor at exactly -133; B200 is
			// untested in max_raw_exp < -133, so this is an upstream model gap
			// until proven otherwise.
			sawKnownGap = true
			var a, b [32]byte
			for i := 0; i < 32; i++ {
				a[i] = parseHexU8(t, vec.A[i])
				b[i] = parseHexU8(t, vec.B[i])
			}
			got := MXF8Dot(&a, &b, parseHexU8(t, vec.ScaleA), parseHexU8(t, vec.ScaleB), parseHexU32(t, vec.C))
			if got != 0x00000001 {
				t.Errorf("%s: got 0x%08x, want sm_103a hardware word 0x00000001", vec.Name, got)
			}
			continue
		}
		filtered = append(filtered, vec)
	}
	if !sawKnownGap {
		t.Fatal("expected known upstream model gap vector mxf8-no-minus133-window-clamp")
	}
	runMXF8Vectors(t, filtered, "sftensor_model_prediction")
	t.Logf("verified %d sf-tensor MXF8 model vectors (+1 known upstream -133 floor gap)", len(filtered))
}

// Direct bit-level edge-case unit tests.

func TestBF16DotEdgeCases(t *testing.T) {
	tests := []struct {
		name string
		a, b [16]uint16
		c    uint32
		want uint32
	}{
		{
			name: "all_zeros_neg_zero_c_canonicalizes_to_pos_zero",
			c:    0x80000000,
			want: 0x00000000,
		},
		{
			name: "neg_zero_products_canonicalize_to_pos_zero",
			a:    [16]uint16{0x8000},
			b:    [16]uint16{0x3f80},
			c:    0x80000000,
			want: 0x00000000,
		},
		{
			name: "canonical_nan_from_a_qnan",
			a:    [16]uint16{0x7fc1},
			b:    [16]uint16{0x3f80},
			want: CanonicalNaN,
		},
		{
			name: "canonical_nan_from_b_snan",
			a:    [16]uint16{0x3f80},
			b:    [16]uint16{0x7f81},
			want: CanonicalNaN,
		},
		{
			name: "canonical_nan_from_c_nan",
			a:    [16]uint16{0x3f80},
			b:    [16]uint16{0x3f80},
			c:    0x7f800001,
			want: CanonicalNaN,
		},
		{
			name: "inf_times_zero_is_canonical_nan",
			a:    [16]uint16{0x7f80},
			b:    [16]uint16{0x8000},
			want: CanonicalNaN,
		},
		{
			name: "pos_inf_plus_neg_inf_is_canonical_nan",
			a:    [16]uint16{0x7f80, 0xff80},
			b:    [16]uint16{0x3f80, 0x3f80},
			want: CanonicalNaN,
		},
		{
			name: "neg_inf_times_neg_one_is_pos_inf",
			a:    [16]uint16{0xff80},
			b:    [16]uint16{0xbf80},
			want: 0x7f800000,
		},
		{
			name: "overflow_pos_inf",
			a:    [16]uint16{0x7f7f, 0x7f7f},
			b:    [16]uint16{0x7f7f, 0x7f7f},
			want: 0x7f800000,
		},
		{
			name: "overflow_neg_inf",
			a:    [16]uint16{0xff7f, 0xff7f},
			b:    [16]uint16{0x7f7f, 0x7f7f},
			want: 0xff800000,
		},
		{
			name: "subnormal_a_times_one",
			a:    [16]uint16{0x0001},
			b:    [16]uint16{0x3f80},
			want: 0x00010000,
		},
		{
			name: "negative_underflow_to_pos_zero",
			a:    [16]uint16{0x8001},
			b:    [16]uint16{0x0001},
			want: 0x00000000,
		},
		{
			name: "c_max_f32_dominates_min_subnormal_products",
			a:    [16]uint16{0x0001},
			b:    [16]uint16{0x0001},
			c:    0x7f7fffff,
			want: 0x7f7fffff,
		},
		{
			name: "c_min_subnormal_with_zero_products",
			c:    0x00000001,
			want: 0x00000001,
		},
		{
			name: "window_25bit_kept_and_26bit_dropped",
			// 1.0 - 1.0 + 2^-25 (kept) + 2^-26 (dropped) = 2^-25 (0x33000000)
			a:    [16]uint16{0x3f80, 0xbf80, 0x3300, 0x3280},
			b:    [16]uint16{0x3f80, 0x3f80, 0x3f80, 0x3f80},
			want: 0x33000000,
		},
		{
			name: "neg_26bit_truncates_toward_zero",
			a:    [16]uint16{0x3f80, 0xbf80, 0xb280},
			b:    [16]uint16{0x3f80, 0x3f80, 0x3f80},
			want: 0x00000000,
		},
		{
			name: "final_rz_truncates_magnitude_not_rne",
			// 1.0 + 3 * 2^-25 -> RZ yields 1.0 (0x3f800000), whereas RNE would round up.
			a:    [16]uint16{0x3f80, 0x3300, 0x3300, 0x3300},
			b:    [16]uint16{0x3f80, 0x3f80, 0x3f80, 0x3f80},
			want: 0x3f800000,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := BF16Dot(&tc.a, &tc.b, tc.c)
			if got != tc.want {
				t.Fatalf("BF16Dot = 0x%08x, want 0x%08x", got, tc.want)
			}
		})
	}
}

func TestF16DotEdgeCases(t *testing.T) {
	tests := []struct {
		name string
		a, b [16]uint16
		c    uint32
		want uint32
	}{
		{
			name: "all_zeros_neg_zero_c_canonicalizes_to_pos_zero",
			c:    0x80000000,
			want: 0x00000000,
		},
		{
			name: "canonical_nan_from_a",
			a:    [16]uint16{0x7e00},
			b:    [16]uint16{0x3c00},
			want: CanonicalNaN,
		},
		{
			name: "canonical_nan_from_inf_times_zero",
			a:    [16]uint16{0x7c00},
			b:    [16]uint16{0x8000},
			want: CanonicalNaN,
		},
		{
			name: "canonical_nan_from_pos_plus_neg_inf",
			a:    [16]uint16{0x7c00, 0xfc00},
			b:    [16]uint16{0x3c00, 0x3c00},
			want: CanonicalNaN,
		},
		{
			name: "min_subnormal_times_one",
			a:    [16]uint16{0x0001},
			b:    [16]uint16{0x3c00},
			want: 0x33800000, // 2^-24
		},
		{
			name: "min_subnormal_squared",
			a:    [16]uint16{0x0001},
			b:    [16]uint16{0x0001},
			want: 0x27800000, // 2^-48
		},
		{
			name: "window_25bit_kept_and_26bit_dropped",
			// 1.0 - 1.0 + 2^-25 (0x0800*0x0c00) + 2^-26 (0x0800*0x0800, dropped) = 2^-25
			a:    [16]uint16{0x3c00, 0xbc00, 0x0800, 0x0800},
			b:    [16]uint16{0x3c00, 0x3c00, 0x0c00, 0x0800},
			want: 0x33000000,
		},
		{
			name: "c_max_f32_dominates_f16_products",
			a:    [16]uint16{0x0001},
			b:    [16]uint16{0x0001},
			c:    0x7f7fffff,
			want: 0x7f7fffff,
		},
		{
			name: "c_min_subnormal_preserved",
			c:    0x00000001,
			want: 0x00000001,
		},
		{
			name: "c_pos_inf_with_finite_products",
			a:    [16]uint16{0x3c00},
			b:    [16]uint16{0x3c00},
			c:    0x7f800000,
			want: 0x7f800000,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := F16Dot(&tc.a, &tc.b, tc.c)
			if got != tc.want {
				t.Fatalf("F16Dot = 0x%08x, want 0x%08x", got, tc.want)
			}
		})
	}
}

func TestMXF8DotEdgeCases(t *testing.T) {
	var allOne [32]byte
	for i := range allOne {
		allOne[i] = 0x38 // E4M3 1.0
	}
	var allNegOne [32]byte
	for i := range allNegOne {
		allNegOne[i] = 0xb8 // E4M3 -1.0
	}
	var allMinSub [32]byte
	for i := range allMinSub {
		allMinSub[i] = 0x01 // E4M3 2^-9
	}

	tests := []struct {
		name           string
		a, b           [32]byte
		scaleA, scaleB byte
		c              uint32
		want           uint32
	}{
		{
			name:   "scale_a_nan_even_with_zero_data",
			scaleA: 0xff,
			scaleB: 0x7f,
			want:   CanonicalNaN,
		},
		{
			name:   "scale_b_nan_even_with_zero_data",
			scaleA: 0x7f,
			scaleB: 0xff,
			want:   CanonicalNaN,
		},
		{
			name:   "e4m3_pos_nan_in_a",
			a:      [32]byte{0x7f},
			b:      [32]byte{0x38},
			scaleA: 0x7f,
			scaleB: 0x7f,
			want:   CanonicalNaN,
		},
		{
			name:   "e4m3_neg_nan_in_b",
			a:      [32]byte{0x38},
			b:      [32]byte{0xff},
			scaleA: 0x7f,
			scaleB: 0x7f,
			want:   CanonicalNaN,
		},
		{
			name:   "all_zero_products_c_neg_zero_to_pos_zero",
			scaleA: 0x7f,
			scaleB: 0x7f,
			c:      0x80000000,
			want:   0x00000000,
		},
		{
			name:   "all_zero_products_preserve_subnormal_c_verbatim",
			scaleA: 0x00,
			scaleB: 0x00,
			c:      0x80000001,
			want:   0x80000001,
		},
		{
			name:   "all_zero_products_preserve_max_f32_c_verbatim",
			scaleA: 0xfe,
			scaleB: 0xfe,
			c:      0x7f7fffff,
			want:   0x7f7fffff,
		},
		{
			name:   "scale_00_00_underflow_to_pos_zero",
			a:      allNegOne,
			b:      allOne,
			scaleA: 0x00,
			scaleB: 0x00,
			want:   0x00000000,
		},
		{
			name:   "scale_fe_fe_overflow_to_pos_inf",
			a:      allOne,
			b:      allOne,
			scaleA: 0xfe,
			scaleB: 0xfe,
			want:   0x7f800000,
		},
		{
			name:   "scale_fe_fe_overflow_to_neg_inf",
			a:      allNegOne,
			b:      allOne,
			scaleA: 0xfe,
			scaleB: 0xfe,
			want:   0xff800000,
		},
		{
			name:   "scale_00_fe_cancels_to_unit_scale",
			a:      allOne,
			b:      allOne,
			scaleA: 0x00,
			scaleB: 0xfe,
			want:   0x42000000, // 32.0
		},
		{
			name:   "extreme_c_max_f32_with_scale_00_00",
			a:      allOne,
			b:      allOne,
			scaleA: 0x00,
			scaleB: 0x00,
			c:      0x7f7fffff,
			want:   0x7f7fffff,
		},
		{
			name:   "extreme_c_min_subnormal_with_scale_fe_fe",
			a:      allMinSub,
			b:      allMinSub,
			scaleA: 0xfe,
			scaleB: 0xfe,
			c:      0x00000001,
			want:   0x7f800000, // 32 * 2^-18 * 2^254 = 2^241 -> +Inf
		},
		{
			name: "minus133_clamp_below_minus133",
			// scale_raw = -141; p0+p1 cancel at raw=-134; p2=+2^-149; p3=-2^-159.
			// With -133 floor (measured on sm_103a; B200 untested below -133):
			// q=-158 drops p3=-2^-159, leaving +2^-149 = 0x00000001.
			a:      [32]byte{0x70, 0xf0, 0x18, 0x81},
			b:      [32]byte{0x38, 0x38, 0x18, 0x01},
			scaleA: 0x00,
			scaleB: 0x71,
			want:   0x00000001,
		},
		{
			name:   "floor_boundary_m135_clamped",
			a:      [32]byte{0x78, 0xf8, 0x70, 0x98},
			b:      [32]byte{0x58, 0x58, 0x01, 0x01},
			scaleA: 0x00,
			scaleB: 0x6b,
			want:   0x00000001,
		},
		{
			name:   "floor_boundary_m134_clamped",
			a:      [32]byte{0x78, 0xf8, 0x68, 0x98},
			b:      [32]byte{0x58, 0x58, 0x01, 0x01},
			scaleA: 0x00,
			scaleB: 0x6c,
			want:   0x00000001,
		},
		{
			name:   "floor_boundary_m133_unclamped",
			a:      [32]byte{0x78, 0xf8, 0x60, 0x98},
			b:      [32]byte{0x58, 0x58, 0x01, 0x01},
			scaleA: 0x00,
			scaleB: 0x6d,
			want:   0x00000000,
		},
		{
			name:   "floor_boundary_m132_unclamped",
			a:      [32]byte{0x78, 0xf8, 0x58, 0x98},
			b:      [32]byte{0x58, 0x58, 0x01, 0x01},
			scaleA: 0x00,
			scaleB: 0x6e,
			want:   0x00000000,
		},
		{
			name:   "floor_boundary_m131_unclamped",
			a:      [32]byte{0x78, 0xf8, 0x50, 0x98},
			b:      [32]byte{0x58, 0x58, 0x01, 0x01},
			scaleA: 0x00,
			scaleB: 0x6f,
			want:   0x00000000,
		},
		{
			name:   "c_nan_returns_canonical_nan",
			a:      allOne,
			b:      allOne,
			scaleA: 0x7f,
			scaleB: 0x7f,
			c:      0x7fc00001,
			want:   CanonicalNaN,
		},
		{
			name:   "c_neg_inf_returns_neg_inf",
			a:      allOne,
			b:      allOne,
			scaleA: 0x7f,
			scaleB: 0x7f,
			c:      0xff800000,
			want:   0xff800000,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := MXF8Dot(&tc.a, &tc.b, tc.scaleA, tc.scaleB, tc.c)
			if got != tc.want {
				t.Fatalf("MXF8Dot = 0x%08x, want 0x%08x", got, tc.want)
			}
		})
	}
}

// TestNoHostFloatInImplementation guards the strict requirement that mmaarith.go
// uses pure integer arithmetic with zero host float32/float64 operations.
func TestNoHostFloatInImplementation(t *testing.T) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "mmaarith.go", nil, 0)
	if err != nil {
		t.Fatalf("parse mmaarith.go: %v", err)
	}
	for _, imp := range file.Imports {
		if imp.Path.Value == `"math"` {
			t.Errorf("mmaarith.go must not import math (use pure integer math/bits only)")
		}
	}
	ast.Inspect(file, func(n ast.Node) bool {
		switch node := n.(type) {
		case *ast.Ident:
			if node.Name == "float32" || node.Name == "float64" {
				t.Errorf("mmaarith.go:%v: forbidden host float type %q", fset.Position(node.Pos()), node.Name)
			}
		case *ast.BasicLit:
			if node.Kind == token.FLOAT {
				t.Errorf("mmaarith.go:%v: forbidden float literal %s", fset.Position(node.Pos()), node.Value)
			}
		}
		return true
	})
}

func TestMXF4ModelVectors(t *testing.T) {
	var fixture struct {
		Provenance string
		Vectors    []struct {
			Name              string
			A, B, C, Expected string
			ScaleA            [2]byte `json:"scale_a"`
			ScaleB            [2]byte `json:"scale_b"`
		}
	}
	data, err := os.ReadFile("testdata/mxf4_model_vectors.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	if fixture.Provenance != "sftensor_model_prediction" || len(fixture.Vectors) != 46 {
		t.Fatalf("unexpected MXF4 model fixture: %q, %d vectors", fixture.Provenance, len(fixture.Vectors))
	}
	for _, v := range fixture.Vectors {
		t.Run(v.Name, func(t *testing.T) {
			readOperand := func(s string) [32]byte {
				t.Helper()
				b, err := hex.DecodeString(s)
				if err != nil || len(b) != 32 {
					t.Fatalf("invalid MXF4 operand %q: %v", s, err)
				}
				return [32]byte(b)
			}
			readWord := func(s string) uint32 {
				t.Helper()
				word, err := strconv.ParseUint(s, 0, 32)
				if err != nil {
					t.Fatal(err)
				}
				return uint32(word)
			}
			a, b := readOperand(v.A), readOperand(v.B)
			c, want := readWord(v.C), readWord(v.Expected)
			if got := MXF4Dot(&a, &b, v.ScaleA, v.ScaleB, c); got != want {
				t.Errorf("MXF4Dot = %08x, want %08x", got, want)
			}
		})
	}
}
