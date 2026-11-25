package lower

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestDTypeScaleAndTileIRMapping(t *testing.T) {
	tests := []struct {
		dt       DType
		name     string
		bits     int
		unsigned bool
		oobPad   byte
		wantKind tileir.TypeKind
	}{
		{F32, "f32", 32, false, 0x00, tileir.KindFloat32},
		{BF16, "bf16", 16, false, 0x00, tileir.KindBFloat16},
		{F16, "f16", 16, false, 0x00, tileir.KindFloat16},
		{E4M3, "e4m3", 8, false, 0x00, tileir.KindFloat8E4M3},
		{E5M2, "e5m2", 8, false, 0x00, tileir.KindFloat8E5M2},
		{UE8M0, "ue8m0", 8, true, 0x7F, tileir.KindFloat8E8M0},
		{UE4M3, "ue4m3", 8, true, 0x38, tileir.KindFloat8E4M3},
		{E2M1, "e2m1", 4, false, 0x00, tileir.KindFloat4E2M1},
		{U8, "u8", 8, false, 0x00, tileir.KindInt8},
		{I32, "i32", 32, false, 0x00, tileir.KindInt32},
		{I64, "i64", 64, false, 0x00, tileir.KindInt64},
	}
	for _, tc := range tests {
		if got := tc.dt.String(); got != tc.name {
			t.Errorf("%v.String() = %q, want %q", tc.dt, got, tc.name)
		}
		parsed, err := ParseDType(tc.name)
		if err != nil || parsed != tc.dt {
			t.Errorf("ParseDType(%q) = (%v, %v), want (%v, nil)", tc.name, parsed, err, tc.dt)
		}
		if got := tc.dt.Bits(); got != tc.bits {
			t.Errorf("%s.Bits() = %d, want %d", tc.name, got, tc.bits)
		}
		if got := tc.dt.IsUnsignedScale(); got != tc.unsigned {
			t.Errorf("%s.IsUnsignedScale() = %v, want %v", tc.name, got, tc.unsigned)
		}
		if got := tc.dt.OOBPadByte(); got != tc.oobPad {
			t.Errorf("%s.OOBPadByte() = %#02x, want %#02x", tc.name, got, tc.oobPad)
		}
		ty, ok := tc.dt.TileIRType()
		if !ok || ty.Kind() != tc.wantKind {
			t.Errorf("%s.TileIRType() = (%v, %v), want kind %v", tc.name, ty, ok, tc.wantKind)
		}
	}

	// Explicitly lock UE8M0 OOB pad != 0x00.
	if UE8M0.OOBPadByte() == 0x00 || UE8M0.OOBPadByte() != 0x7F {
		t.Fatalf("UE8M0.OOBPadByte() = %#02x, must be 0x7F (1.0), never 0x00", UE8M0.OOBPadByte())
	}
	// Signed E4M3 data must remain distinct from unsigned UE4M3 scale.
	if E4M3 == UE4M3 {
		t.Fatal("E4M3 and UE4M3 must be distinct DType values")
	}
	if E4M3.IsUnsignedScale() || !UE4M3.IsUnsignedScale() {
		t.Fatal("E4M3 must not be unsigned scale; UE4M3 must be unsigned scale")
	}
}
