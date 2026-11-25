package egraph

import (
	"errors"
	"testing"

	cudashape "github.com/tmc/lib/nvidia/x/host/shape"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestDTypeProperties(t *testing.T) {
	tests := []struct {
		dt       DType
		name     string
		unsigned bool
		oobPad   byte
	}{
		{DTypeF32, "f32", false, 0x00},
		{DTypeBF16, "bf16", false, 0x00},
		{DTypeF16, "f16", false, 0x00},
		{DTypeE4M3, "e4m3", false, 0x00},
		{DTypeE5M2, "e5m2", false, 0x00},
		{DTypeE2M1, "e2m1", false, 0x00},
		{DTypeUE8M0, "ue8m0", true, 0x7F},
		{DTypeUE4M3, "ue4m3", true, 0x38},
		{DTypeI32, "i32", false, 0x00},
		{DTypeI64, "i64", false, 0x00},
		{DTypeU8, "u8", false, 0x00},
	}
	for _, tc := range tests {
		if got := tc.dt.String(); got != tc.name {
			t.Errorf("%v.String() = %q, want %q", tc.dt, got, tc.name)
		}
		parsed, err := ParseDType(tc.name)
		if err != nil || parsed != tc.dt {
			t.Errorf("ParseDType(%q) = %v, %v; want %v, nil", tc.name, parsed, err, tc.dt)
		}
		if got := tc.dt.IsUnsignedScale(); got != tc.unsigned {
			t.Errorf("%s.IsUnsignedScale() = %v, want %v", tc.name, got, tc.unsigned)
		}
		if got := tc.dt.OOBPadByte(); got != tc.oobPad {
			t.Errorf("%s.OOBPadByte() = %#02x, want %#02x", tc.name, got, tc.oobPad)
		}
	}
	if _, err := ParseDType("bogus"); err == nil {
		t.Error("ParseDType(bogus) succeeded, want error")
	}
}

func TestScaleSpecPresetsAndValidation(t *testing.T) {
	valid := []struct {
		name string
		spec ScaleSpec
	}{
		{"bf16", ScaleSpecBF16()},
		{"fp8_e4m3", ScaleSpecFP8E4M3()},
		{"fp8_e5m2", ScaleSpecFP8E5M2()},
		{"mxfp8_flat_1x", ScaleSpecMXFP8(ScaleStorageFlat, ScaleVec1X)},
		{"mxfp8_swizzle_2x", ScaleSpecMXFP8(ScaleStorageSwizzle32_4_4, ScaleVec2X)},
		{"mxfp8_e5m2", ScaleSpecMXFP8E5M2(ScaleStorageFlat, ScaleVec1X)},
		{"nvfp4_flat_4x", ScaleSpecNVFP4(ScaleStorageFlat, ScaleVec4X)},
		{"nvfp4_swizzle_4x", ScaleSpecNVFP4(ScaleStorageSwizzle32_4_4, ScaleVec4X)},
		{"f32", ScaleSpec{DataDType: DTypeF32, AccumDType: DTypeF32}},
	}
	for _, tc := range valid {
		if err := tc.spec.Validate(); err != nil {
			t.Errorf("%s: Validate() = %v, want nil", tc.name, err)
		}
	}

	// Verify preset fields explicitly.
	mx := ScaleSpecMXFP8(ScaleStorageSwizzle32_4_4, ScaleVec2X)
	if mx.DataDType != DTypeE4M3 || mx.ScaleDType != DTypeUE8M0 || mx.BlockSize != 32 || mx.HasGlobalScale || mx.AccumDType != DTypeF32 {
		t.Errorf("unexpected MXFP8 preset: %+v", mx)
	}
	nv := ScaleSpecNVFP4(ScaleStorageSwizzle32_4_4, ScaleVec4X)
	if nv.DataDType != DTypeE2M1 || nv.ScaleDType != DTypeUE4M3 || nv.BlockSize != 16 || !nv.HasGlobalScale || nv.AccumDType != DTypeF32 {
		t.Errorf("unexpected NVFP4 preset: %+v", nv)
	}

	invalid := []struct {
		name string
		spec ScaleSpec
	}{
		{"zero", ScaleSpec{}},
		{"signed_e4m3_as_scale", ScaleSpec{DataDType: DTypeE2M1, ScaleDType: DTypeE4M3, BlockSize: 16, HasGlobalScale: true, AccumDType: DTypeF32}},
		{"signed_e5m2_as_scale", ScaleSpec{DataDType: DTypeE4M3, ScaleDType: DTypeE5M2, BlockSize: 32, AccumDType: DTypeF32}},
		{"f32_as_scale", ScaleSpec{DataDType: DTypeE4M3, ScaleDType: DTypeF32, BlockSize: 32, AccumDType: DTypeF32}},
		{"scale_as_data", ScaleSpec{DataDType: DTypeUE8M0, AccumDType: DTypeF32}},
		{"bf16_non_f32_accum", ScaleSpec{DataDType: DTypeBF16, AccumDType: DTypeBF16}},
		{"fp8_non_f32_accum", ScaleSpec{DataDType: DTypeE4M3, AccumDType: DTypeF16}},
		{"mxfp8_bad_block_16", ScaleSpec{DataDType: DTypeE4M3, ScaleDType: DTypeUE8M0, BlockSize: 16, AccumDType: DTypeF32}},
		{"mxfp8_global_scale", ScaleSpec{DataDType: DTypeE4M3, ScaleDType: DTypeUE8M0, BlockSize: 32, HasGlobalScale: true, AccumDType: DTypeF32}},
		{"nvfp4_bad_block_32", ScaleSpec{DataDType: DTypeE2M1, ScaleDType: DTypeUE4M3, BlockSize: 32, HasGlobalScale: true, AccumDType: DTypeF32}},
		{"nvfp4_unscaled", ScaleSpec{DataDType: DTypeE2M1, AccumDType: DTypeF32}},
		{"unscaled_with_block", ScaleSpec{DataDType: DTypeBF16, BlockSize: 32, AccumDType: DTypeF32}},
		{"unscaled_with_gs", ScaleSpec{DataDType: DTypeBF16, HasGlobalScale: true, AccumDType: DTypeF32}},
		{"bad_storage", ScaleSpec{DataDType: DTypeBF16, Storage: ScaleStorage(99), AccumDType: DTypeF32}},
		{"bad_vec", ScaleSpec{DataDType: DTypeBF16, Vec: ScaleVec(99), AccumDType: DTypeF32}},
	}
	for _, tc := range invalid {
		if err := tc.spec.Validate(); err == nil {
			t.Errorf("%s: Validate() = nil, want error for %+v", tc.name, tc.spec)
		}
	}
}

func TestLegalAdapterScaleSpec(t *testing.T) {
	g := New()
	a := NewLegalAdapter(g)

	shape, err := cudashape.New(16, 64)
	if err != nil {
		t.Fatal(err)
	}
	meta := TypedMetadata{
		Shape:     shape,
		DType:     cudair.BFloat16,
		Layout:    cudashape.LayoutRowMajor,
		Effect:    cudair.EffectReadOnly,
		Alignment: 16,
	}

	idBF16a := g.Add(NewLeaf("a_bf16"))
	idBF16b := g.Add(NewLeaf("b_bf16"))
	idMX := g.Add(NewLeaf("c_mxfp8"))
	idNV := g.Add(NewLeaf("d_nvfp4"))
	idUnannotated := g.Add(NewLeaf("e_plain"))

	for _, id := range []Id{idBF16a, idBF16b, idMX, idNV, idUnannotated} {
		if err := a.SetMetadata(id, meta); err != nil {
			t.Fatal(err)
		}
	}

	if err := a.SetScaleSpec(idBF16a, ScaleSpecBF16()); err != nil {
		t.Fatal(err)
	}
	if err := a.SetScaleSpec(idBF16b, ScaleSpecBF16()); err != nil {
		t.Fatal(err)
	}
	if err := a.SetScaleSpec(idMX, ScaleSpecMXFP8(ScaleStorageFlat, ScaleVec1X)); err != nil {
		t.Fatal(err)
	}
	if err := a.SetScaleSpec(idNV, ScaleSpecNVFP4(ScaleStorageSwizzle32_4_4, ScaleVec4X)); err != nil {
		t.Fatal(err)
	}

	// Reject invalid scale spec in SetScaleSpec.
	if err := a.SetScaleSpec(idBF16a, ScaleSpec{DataDType: DTypeE2M1, ScaleDType: DTypeE4M3, BlockSize: 16, AccumDType: DTypeF32}); err == nil {
		t.Fatal("SetScaleSpec accepted signed E4M3 scale dtype")
	}

	// Matching scale specs merge cleanly.
	root, merged, err := a.LegalUnion(idBF16a, idBF16b)
	if err != nil || !merged {
		t.Fatalf("LegalUnion(bf16, bf16) = (%d, %v, %v), want merged", root, merged, err)
	}
	gotSpec, ok, err := a.GetScaleSpecChecked(root)
	if err != nil || !ok || gotSpec != ScaleSpecBF16() {
		t.Fatalf("GetScaleSpecChecked(root) = (%+v, %v, %v), want BF16", gotSpec, ok, err)
	}

	// Mismatched scale specs must be refused.
	if _, _, err := a.LegalUnion(root, idMX); !errors.Is(err, ErrIncompatibleScaleSpec) {
		t.Fatalf("LegalUnion(bf16, mxfp8) = %v, want ErrIncompatibleScaleSpec", err)
	}
	if _, _, err := a.LegalUnion(idMX, idNV); !errors.Is(err, ErrIncompatibleScaleSpec) {
		t.Fatalf("LegalUnion(mxfp8, nvfp4) = %v, want ErrIncompatibleScaleSpec", err)
	}
	// Annotated vs unannotated must also be refused.
	if _, _, err := a.LegalUnion(root, idUnannotated); !errors.Is(err, ErrIncompatibleScaleSpec) {
		t.Fatalf("LegalUnion(bf16, unannotated) = %v, want ErrIncompatibleScaleSpec", err)
	}

	// Incompatible storage or vec must be refused.
	idMXSwizzle := g.Add(NewLeaf("c_mxfp8_swizzle"))
	if err := a.SetMetadata(idMXSwizzle, meta); err != nil {
		t.Fatal(err)
	}
	if err := a.SetScaleSpec(idMXSwizzle, ScaleSpecMXFP8(ScaleStorageSwizzle32_4_4, ScaleVec1X)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := a.LegalUnion(idMX, idMXSwizzle); !errors.Is(err, ErrIncompatibleScaleSpec) {
		t.Fatalf("LegalUnion(flat, swizzle) = %v, want ErrIncompatibleScaleSpec", err)
	}
}

func TestScaledTensorQuantizeAndDeviceScalar(t *testing.T) {
	mxSpec := ScaleSpecMXFP8(ScaleStorageFlat, ScaleVec1X)
	nvSpec := ScaleSpecNVFP4(ScaleStorageSwizzle32_4_4, ScaleVec4X)

	// (scaled_tensor data sf) for MXFP8 (2 children).
	mxExpr, err := NewScaledTensorExpr(mxSpec, NewLeafNode("data"), NewLeafNode("sf"))
	if err != nil {
		t.Fatalf("NewScaledTensorExpr(mxfp8): %v", err)
	}
	parsedMX, err := ParseScaledTensor(mxExpr)
	if err != nil {
		t.Fatalf("ParseScaledTensor(mxfp8): %v", err)
	}
	if parsedMX.Spec != mxSpec || parsedMX.Data.Op != "data" || parsedMX.ScaleFactor.Op != "sf" || parsedMX.GlobalScale != nil {
		t.Fatalf("unexpected parsed MXFP8 scaled_tensor: %+v", parsedMX)
	}
	if _, err := NewScaledTensorExpr(mxSpec, NewLeafNode("data"), NewLeafNode("sf"), NewLeafNode("gs")); err == nil {
		t.Error("expected error passing global scale to MXFP8 scaled_tensor")
	}

	// (scaled_tensor data sf gs) for NVFP4 (3 children).
	nvExpr, err := NewScaledTensorExpr(nvSpec, NewLeafNode("data"), NewLeafNode("sf"), NewLeafNode("gs"))
	if err != nil {
		t.Fatalf("NewScaledTensorExpr(nvfp4): %v", err)
	}
	parsedNV, err := ParseScaledTensor(nvExpr)
	if err != nil {
		t.Fatalf("ParseScaledTensor(nvfp4): %v", err)
	}
	if parsedNV.Spec != nvSpec || parsedNV.GlobalScale == nil || parsedNV.GlobalScale.Op != "gs" {
		t.Fatalf("unexpected parsed NVFP4 scaled_tensor: %+v", parsedNV)
	}
	if _, err := NewScaledTensorExpr(nvSpec, NewLeafNode("data"), NewLeafNode("sf")); err == nil {
		t.Error("expected error omitting global scale for NVFP4 scaled_tensor")
	}

	// (quantize x) and (dequantize x).
	qExpr, err := NewQuantizeExpr(mxSpec, NewLeafNode("x"))
	if err != nil {
		t.Fatalf("NewQuantizeExpr: %v", err)
	}
	parsedQ, err := ParseQuantize(qExpr)
	if err != nil || parsedQ.Spec != mxSpec || parsedQ.Input.Op != "x" {
		t.Fatalf("ParseQuantize = (%+v, %v)", parsedQ, err)
	}
	dqExpr, err := NewDequantizeExpr(nvSpec, nvExpr)
	if err != nil {
		t.Fatalf("NewDequantizeExpr: %v", err)
	}
	parsedDQ, err := ParseDequantize(dqExpr)
	if err != nil || parsedDQ.Spec != nvSpec || parsedDQ.Input.Op != OpScaledTensor {
		t.Fatalf("ParseDequantize = (%+v, %v)", parsedDQ, err)
	}

	// (device_scalar ptr) for CUDA-graph purity.
	dsSpec := DeviceScalarSpec{Name: "cache_seqlens", DType: DTypeI32}
	dsExpr, err := NewDeviceScalarExpr(dsSpec, NewLeafNode("seqlens_ptr"))
	if err != nil {
		t.Fatalf("NewDeviceScalarExpr: %v", err)
	}
	parsedDS, err := ParseDeviceScalar(dsExpr)
	if err != nil || parsedDS.Spec != dsSpec || parsedDS.Ptr.Op != "seqlens_ptr" {
		t.Fatalf("ParseDeviceScalar = (%+v, %v)", parsedDS, err)
	}
	if _, err := NewDeviceScalarExpr(DeviceScalarSpec{Name: "", DType: DTypeI32}, NewLeafNode("p")); err == nil {
		t.Error("expected error for empty DeviceScalarSpec.Name")
	}
	if _, err := NewDeviceScalarExpr(DeviceScalarSpec{Name: "bad", DType: DTypeUE8M0}, NewLeafNode("p")); err == nil {
		t.Error("expected error for scale dtype in DeviceScalarSpec")
	}

	// Insert into EGraph via Add* helpers.
	g := New()
	dID := g.Add(NewLeaf("data"))
	sfID := g.Add(NewLeaf("sf"))
	gsID := g.Add(NewLeaf("gs"))
	stID, err := AddScaledTensor(g, nvSpec, dID, sfID, gsID)
	if err != nil {
		t.Fatalf("AddScaledTensor: %v", err)
	}
	if _, err := AddDequantize(g, nvSpec, stID); err != nil {
		t.Fatalf("AddDequantize: %v", err)
	}
	if _, err := AddQuantize(g, ScaleSpecBF16(), g.Add(NewLeaf("x"))); err != nil {
		t.Fatalf("AddQuantize: %v", err)
	}
	if _, err := AddDeviceScalar(g, DeviceScalarSpec{Name: "num_active_tiles", DType: DTypeI32}, g.Add(NewLeaf("tiles_ptr"))); err != nil {
		t.Fatalf("AddDeviceScalar: %v", err)
	}
}

func TestQuantizeDequantizeNotIdentity(t *testing.T) {
	// Lossy quantization: (dequantize (quantize x)) MUST NOT be rewritten or
	// merged into x's e-class.
	g := New()
	x := g.Add(NewLeaf("x_bf16"))
	mxSpec := ScaleSpecMXFP8(ScaleStorageFlat, ScaleVec1X)
	q, err := AddQuantize(g, mxSpec, x)
	if err != nil {
		t.Fatalf("AddQuantize: %v", err)
	}
	dq, err := AddDequantize(g, mxSpec, q)
	if err != nil {
		t.Fatalf("AddDequantize: %v", err)
	}

	rules := append(AllTileRules(), LayoutViewRules()...)
	Saturate(g, rules, 10)
	if g.Find(dq) == g.Find(x) {
		t.Fatalf("(dequantize (quantize x)) was illegally merged into x's e-class")
	}

	// LegalAdapter must also refuse merging BF16 source with quantized/dequantized class.
	a := NewLegalAdapter(g)
	shape, err := cudashape.New(16, 64)
	if err != nil {
		t.Fatal(err)
	}
	meta := TypedMetadata{
		Shape:     shape,
		DType:     cudair.BFloat16,
		Layout:    cudashape.LayoutRowMajor,
		Effect:    cudair.EffectReadOnly,
		Alignment: 16,
	}
	if err := a.SetMetadata(x, meta); err != nil {
		t.Fatal(err)
	}
	if err := a.SetMetadata(dq, meta); err != nil {
		t.Fatal(err)
	}
	if err := a.SetScaleSpec(x, ScaleSpecBF16()); err != nil {
		t.Fatal(err)
	}
	if err := a.SetScaleSpec(dq, mxSpec); err != nil {
		t.Fatal(err)
	}
	if _, _, err := a.LegalUnion(x, dq); !errors.Is(err, ErrIncompatibleScaleSpec) {
		t.Fatalf("LegalUnion(x, dequantize(quantize(x))) = %v, want ErrIncompatibleScaleSpec", err)
	}
}

func TestClampUE8M0ExponentRange(t *testing.T) {
	// UE8M0 quantization must stay in [1, 254] and never flush 254 to zero.
	if got := ClampUE8M0Exponent(0); got != 1 {
		t.Errorf("ClampUE8M0Exponent(0) = %d, want 1", got)
	}
	if got := ClampUE8M0Exponent(1); got != 1 {
		t.Errorf("ClampUE8M0Exponent(1) = %d, want 1", got)
	}
	if got := ClampUE8M0Exponent(127); got != 127 {
		t.Errorf("ClampUE8M0Exponent(127) = %d, want 127", got)
	}
	if got := ClampUE8M0Exponent(254); got != 254 {
		t.Errorf("ClampUE8M0Exponent(254) = %d, want 254 (must never flush to 0)", got)
	}
	if got := ClampUE8M0Exponent(255); got != 254 {
		t.Errorf("ClampUE8M0Exponent(255) = %d, want 254", got)
	}
}
