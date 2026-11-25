package egraph

import "fmt"

// DType identifies element storage and scale types in e-graph scale contracts.
// Unsigned scale dtypes (UE8M0, UE4M3) are distinct from signed data dtypes
// (E4M3, E5M2, E2M1) so scale tensors cannot be confused with data tensors.
type DType uint8

const (
	DTypeUnknown DType = iota
	DTypeF32
	DTypeBF16
	DTypeF16
	DTypeE4M3  // signed float8_e4m3fn data
	DTypeE5M2  // signed float8_e5m2 data
	DTypeE2M1  // signed float4_e2m1fn data
	DTypeUE8M0 // unsigned 8-bit exponent-only scale (bias 127; OOB pad = 0x7F, never 0x00)
	DTypeUE4M3 // unsigned float8_e4m3fn scale for NVFP4 (OOB pad = 0x38)
	DTypeI32
	DTypeI64
	DTypeU8
)

var egraphDTypeNames = [...]string{
	DTypeF32:   "f32",
	DTypeBF16:  "bf16",
	DTypeF16:   "f16",
	DTypeE4M3:  "e4m3",
	DTypeE5M2:  "e5m2",
	DTypeE2M1:  "e2m1",
	DTypeUE8M0: "ue8m0",
	DTypeUE4M3: "ue4m3",
	DTypeI32:   "i32",
	DTypeI64:   "i64",
	DTypeU8:    "u8",
}

// String returns the canonical short name of d.
func (d DType) String() string {
	if int(d) < len(egraphDTypeNames) && egraphDTypeNames[d] != "" {
		return egraphDTypeNames[d]
	}
	return fmt.Sprintf("DType(%d)", uint8(d))
}

// ParseDType parses a DType name produced by [DType.String].
func ParseDType(s string) (DType, error) {
	for d, name := range egraphDTypeNames {
		if name != "" && name == s {
			return DType(d), nil
		}
	}
	return DTypeUnknown, fmt.Errorf("egraph: unknown dtype %q", s)
}

// IsUnsignedScale reports whether d is an unsigned block-scale dtype
// (UE8M0 or UE4M3) rather than a signed data or integer dtype.
func (d DType) IsUnsignedScale() bool {
	return d == DTypeUE8M0 || d == DTypeUE4M3
}

// OOBPadByte returns the out-of-bounds padding byte for d.
// For UE8M0 this is 0x7F (2^(127-127) = 1.0, never 0x00); for UE4M3 it is
// 0x38 (1.0); for data and integer types it is 0x00.
func (d DType) OOBPadByte() byte {
	switch d {
	case DTypeUE8M0:
		return 0x7F
	case DTypeUE4M3:
		return 0x38
	default:
		return 0x00
	}
}

// ClampUE8M0Exponent clamps a biased UE8M0 exponent byte into [1, 254]
// (0x01..0xFE). Code 254 (2^127) is preserved as non-zero (confirmed non-zero
// on GB300 silicon); 0 is lifted to 1 and 255 (NaN) is clamped to 254.
func ClampUE8M0Exponent(code uint8) uint8 {
	if code == 0 {
		return 1
	}
	if code == 0xFF {
		return 0xFE
	}
	return code
}

// ScaleStorage identifies how block scale factors are laid out in memory.
type ScaleStorage uint8

const (
	ScaleStorageFlat ScaleStorage = iota
	ScaleStorageSwizzle32_4_4
)

func (s ScaleStorage) String() string {
	switch s {
	case ScaleStorageFlat:
		return "flat"
	case ScaleStorageSwizzle32_4_4:
		return "swizzle_32_4_4"
	default:
		return fmt.Sprintf("ScaleStorage(%d)", uint8(s))
	}
}

// ScaleVec identifies the scale vectorization width for block-scaled MMA.
type ScaleVec uint8

const (
	ScaleVec1X ScaleVec = iota
	ScaleVec2X
	ScaleVec4X
)

func (v ScaleVec) String() string {
	switch v {
	case ScaleVec1X:
		return "1X"
	case ScaleVec2X:
		return "2X"
	case ScaleVec4X:
		return "4X"
	default:
		return fmt.Sprintf("ScaleVec(%d)", uint8(v))
	}
}

// ScaleSpec describes the data dtype, optional unsigned block-scale dtype,
// block size, scale storage layout, scale vectorization, global scale flag,
// and accumulation dtype of a tensor or matrix operation.
type ScaleSpec struct {
	DataDType      DType
	ScaleDType     DType
	BlockSize      int
	Storage        ScaleStorage
	Vec            ScaleVec
	HasGlobalScale bool
	AccumDType     DType
}

// IsScaled reports whether s carries a block scale factor.
func (s ScaleSpec) IsScaled() bool {
	return s.ScaleDType != DTypeUnknown
}

// Validate checks that s is a legal data/scale/accumulation contract.
func (s ScaleSpec) Validate() error {
	switch s.DataDType {
	case DTypeF32, DTypeBF16, DTypeF16, DTypeE4M3, DTypeE5M2, DTypeE2M1:
	default:
		return fmt.Errorf("egraph: invalid ScaleSpec data dtype %v", s.DataDType)
	}
	switch s.Storage {
	case ScaleStorageFlat, ScaleStorageSwizzle32_4_4:
	default:
		return fmt.Errorf("egraph: invalid ScaleStorage %v", s.Storage)
	}
	switch s.Vec {
	case ScaleVec1X, ScaleVec2X, ScaleVec4X:
	default:
		return fmt.Errorf("egraph: invalid ScaleVec %v", s.Vec)
	}
	switch s.DataDType {
	case DTypeBF16, DTypeE4M3, DTypeE5M2, DTypeE2M1, DTypeF32:
		if s.AccumDType != DTypeF32 {
			return fmt.Errorf("egraph: %s requires AccumDType F32, got %v", s.DataDType, s.AccumDType)
		}
	case DTypeF16:
		if s.AccumDType != DTypeF32 && s.AccumDType != DTypeF16 {
			return fmt.Errorf("egraph: f16 requires AccumDType F32 or F16, got %v", s.AccumDType)
		}
	}
	if !s.IsScaled() {
		if s.DataDType == DTypeE2M1 {
			return fmt.Errorf("egraph: e2m1 requires a block scale dtype")
		}
		if s.BlockSize != 0 {
			return fmt.Errorf("egraph: unscaled %s must have BlockSize 0, got %d", s.DataDType, s.BlockSize)
		}
		if s.HasGlobalScale {
			return fmt.Errorf("egraph: unscaled %s cannot have global scale", s.DataDType)
		}
		return nil
	}
	if !s.ScaleDType.IsUnsignedScale() {
		return fmt.Errorf("egraph: scale dtype %v must be an unsigned scale dtype (ue8m0 or ue4m3)", s.ScaleDType)
	}
	switch s.DataDType {
	case DTypeE4M3, DTypeE5M2:
		if s.ScaleDType != DTypeUE8M0 || s.BlockSize != 32 {
			return fmt.Errorf("egraph: %s block scaling requires ue8m0 with BlockSize 32, got %v/%d", s.DataDType, s.ScaleDType, s.BlockSize)
		}
		if s.HasGlobalScale {
			return fmt.Errorf("egraph: MXFP8 %s does not use a global scale", s.DataDType)
		}
	case DTypeE2M1:
		switch s.ScaleDType {
		case DTypeUE4M3:
			if s.BlockSize != 16 {
				return fmt.Errorf("egraph: NVFP4 requires BlockSize 16, got %d", s.BlockSize)
			}
		case DTypeUE8M0:
			if s.BlockSize != 16 && s.BlockSize != 32 {
				return fmt.Errorf("egraph: MXFP4 requires BlockSize 16 or 32, got %d", s.BlockSize)
			}
			if s.HasGlobalScale {
				return fmt.Errorf("egraph: MXFP4 does not use a global scale")
			}
		default:
			return fmt.Errorf("egraph: unsupported scale dtype %v for e2m1", s.ScaleDType)
		}
	default:
		return fmt.Errorf("egraph: data dtype %v does not support block scaling", s.DataDType)
	}
	return nil
}

// ScaleSpecBF16 returns the standard BF16 preset with FP32 accumulation.
func ScaleSpecBF16() ScaleSpec {
	return ScaleSpec{
		DataDType:  DTypeBF16,
		AccumDType: DTypeF32,
	}
}

// ScaleSpecFP8E4M3 returns the standard unscaled FP8 E4M3 preset with FP32 accumulation.
func ScaleSpecFP8E4M3() ScaleSpec {
	return ScaleSpec{
		DataDType:  DTypeE4M3,
		AccumDType: DTypeF32,
	}
}

// ScaleSpecFP8E5M2 returns the standard unscaled FP8 E5M2 preset with FP32 accumulation.
func ScaleSpecFP8E5M2() ScaleSpec {
	return ScaleSpec{
		DataDType:  DTypeE5M2,
		AccumDType: DTypeF32,
	}
}

// ScaleSpecMXFP8 returns the standard MXFP8 (E4M3 + UE8M0, block size 32)
// preset with FP32 accumulation.
func ScaleSpecMXFP8(storage ScaleStorage, vec ScaleVec) ScaleSpec {
	return ScaleSpec{
		DataDType:      DTypeE4M3,
		ScaleDType:     DTypeUE8M0,
		BlockSize:      32,
		Storage:        storage,
		Vec:            vec,
		HasGlobalScale: false,
		AccumDType:     DTypeF32,
	}
}

// ScaleSpecMXFP8E5M2 returns the MXFP8 E5M2 + UE8M0 (block size 32) preset
// with FP32 accumulation.
func ScaleSpecMXFP8E5M2(storage ScaleStorage, vec ScaleVec) ScaleSpec {
	return ScaleSpec{
		DataDType:      DTypeE5M2,
		ScaleDType:     DTypeUE8M0,
		BlockSize:      32,
		Storage:        storage,
		Vec:            vec,
		HasGlobalScale: false,
		AccumDType:     DTypeF32,
	}
}

// ScaleSpecNVFP4 returns the standard NVFP4 (E2M1 + UE4M3, block size 16,
// FP32 global scale) preset with FP32 accumulation.
func ScaleSpecNVFP4(storage ScaleStorage, vec ScaleVec) ScaleSpec {
	return ScaleSpec{
		DataDType:      DTypeE2M1,
		ScaleDType:     DTypeUE4M3,
		BlockSize:      16,
		Storage:        storage,
		Vec:            vec,
		HasGlobalScale: true,
		AccumDType:     DTypeF32,
	}
}

const (
	// OpScaledTensor is the canonical block-scaled tensor bundle:
	// (scaled_tensor data sf) or (scaled_tensor data sf gs).
	OpScaledTensor = "scaled_tensor"

	// OpQuantize is an explicit quantization conversion carrying a ScaleSpec:
	// (quantize x).
	OpQuantize = "quantize"

	// OpDequantize is an explicit dequantization conversion carrying a ScaleSpec:
	// (dequantize x).
	OpDequantize = "dequantize"

	// OpDeviceScalar reads a CUDA-graph-safe device-resident scalar value
	// (e.g. cache_seqlens, num_active_tiles, token_counts): (device_scalar ptr).
	OpDeviceScalar = "device_scalar"
)

// ScaledTensor is the parsed view of (scaled_tensor data sf [gs]).
type ScaledTensor struct {
	Spec        ScaleSpec
	Data        *Expr
	ScaleFactor *Expr
	GlobalScale *Expr
}

// NewScaledTensorNode constructs a canonical (scaled_tensor data sf [gs]) ENode.
func NewScaledTensorNode(spec ScaleSpec, data, sf Id, gs ...Id) (ENode, error) {
	if err := spec.Validate(); err != nil {
		return ENode{}, err
	}
	if !spec.IsScaled() {
		return ENode{}, fmt.Errorf("egraph: %s requires a scaled ScaleSpec", OpScaledTensor)
	}
	if spec.HasGlobalScale {
		if len(gs) != 1 {
			return ENode{}, fmt.Errorf("egraph: %s with HasGlobalScale requires 1 global scale child, got %d", OpScaledTensor, len(gs))
		}
		return ENode{Op: OpScaledTensor, Children: []Id{data, sf, gs[0]}, Data: spec}, nil
	}
	if len(gs) != 0 {
		return ENode{}, fmt.Errorf("egraph: %s without HasGlobalScale accepts 0 global scale children, got %d", OpScaledTensor, len(gs))
	}
	return ENode{Op: OpScaledTensor, Children: []Id{data, sf}, Data: spec}, nil
}

// NewScaledTensorExpr constructs a canonical (scaled_tensor data sf [gs]) Expr.
func NewScaledTensorExpr(spec ScaleSpec, data, sf *Expr, gs ...*Expr) (*Expr, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	if !spec.IsScaled() {
		return nil, fmt.Errorf("egraph: %s requires a scaled ScaleSpec", OpScaledTensor)
	}
	if data == nil || sf == nil {
		return nil, fmt.Errorf("egraph: %s data and scale factor must be non-nil", OpScaledTensor)
	}
	if spec.HasGlobalScale {
		if len(gs) != 1 || gs[0] == nil {
			return nil, fmt.Errorf("egraph: %s with HasGlobalScale requires 1 non-nil global scale child", OpScaledTensor)
		}
		return &Expr{Op: OpScaledTensor, Children: []*Expr{data, sf, gs[0]}, Data: spec}, nil
	}
	if len(gs) != 0 {
		return nil, fmt.Errorf("egraph: %s without HasGlobalScale accepts 0 global scale children, got %d", OpScaledTensor, len(gs))
	}
	return &Expr{Op: OpScaledTensor, Children: []*Expr{data, sf}, Data: spec}, nil
}

// AddScaledTensor inserts a canonical (scaled_tensor data sf [gs]) into g.
func AddScaledTensor(g *EGraph, spec ScaleSpec, data, sf Id, gs ...Id) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewScaledTensorNode(spec, data, sf, gs...)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParseScaledTensor validates and decomposes a (scaled_tensor data sf [gs]) Expr.
func ParseScaledTensor(expr *Expr) (*ScaledTensor, error) {
	if expr == nil {
		return nil, fmt.Errorf("egraph: nil %s expression", OpScaledTensor)
	}
	if expr.Op != OpScaledTensor {
		return nil, fmt.Errorf("egraph: expected %q op, got %q", OpScaledTensor, expr.Op)
	}
	spec, ok := expr.Data.(ScaleSpec)
	if !ok {
		return nil, fmt.Errorf("egraph: %s requires ScaleSpec in Expr.Data", OpScaledTensor)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	if !spec.IsScaled() {
		return nil, fmt.Errorf("egraph: %s requires a scaled ScaleSpec", OpScaledTensor)
	}
	wantChildren := 2
	if spec.HasGlobalScale {
		wantChildren = 3
	}
	if len(expr.Children) != wantChildren {
		return nil, fmt.Errorf("egraph: %s requires %d children, got %d", OpScaledTensor, wantChildren, len(expr.Children))
	}
	for i, ch := range expr.Children {
		if ch == nil {
			return nil, fmt.Errorf("egraph: %s child %d is nil", OpScaledTensor, i)
		}
	}
	out := &ScaledTensor{
		Spec:        spec,
		Data:        expr.Children[0],
		ScaleFactor: expr.Children[1],
	}
	if spec.HasGlobalScale {
		out.GlobalScale = expr.Children[2]
	}
	return out, nil
}

// QuantizeOp is the parsed view of an explicit (quantize x) or (dequantize x) op.
type QuantizeOp struct {
	Spec  ScaleSpec
	Input *Expr
}

// NewQuantizeNode constructs an explicit (quantize x) ENode carrying spec.
func NewQuantizeNode(spec ScaleSpec, x Id) (ENode, error) {
	if err := spec.Validate(); err != nil {
		return ENode{}, err
	}
	return ENode{Op: OpQuantize, Children: []Id{x}, Data: spec}, nil
}

// NewQuantizeExpr constructs an explicit (quantize x) Expr carrying spec.
func NewQuantizeExpr(spec ScaleSpec, x *Expr) (*Expr, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	if x == nil {
		return nil, fmt.Errorf("egraph: %s input is nil", OpQuantize)
	}
	return &Expr{Op: OpQuantize, Children: []*Expr{x}, Data: spec}, nil
}

// AddQuantize inserts an explicit (quantize x) node into g.
func AddQuantize(g *EGraph, spec ScaleSpec, x Id) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewQuantizeNode(spec, x)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParseQuantize validates and decomposes a (quantize x) Expr.
func ParseQuantize(expr *Expr) (*QuantizeOp, error) {
	return parseQuantOp(expr, OpQuantize)
}

// NewDequantizeNode constructs an explicit (dequantize x) ENode carrying spec.
func NewDequantizeNode(spec ScaleSpec, x Id) (ENode, error) {
	if err := spec.Validate(); err != nil {
		return ENode{}, err
	}
	return ENode{Op: OpDequantize, Children: []Id{x}, Data: spec}, nil
}

// NewDequantizeExpr constructs an explicit (dequantize x) Expr carrying spec.
func NewDequantizeExpr(spec ScaleSpec, x *Expr) (*Expr, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	if x == nil {
		return nil, fmt.Errorf("egraph: %s input is nil", OpDequantize)
	}
	return &Expr{Op: OpDequantize, Children: []*Expr{x}, Data: spec}, nil
}

// AddDequantize inserts an explicit (dequantize x) node into g.
func AddDequantize(g *EGraph, spec ScaleSpec, x Id) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewDequantizeNode(spec, x)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParseDequantize validates and decomposes a (dequantize x) Expr.
func ParseDequantize(expr *Expr) (*QuantizeOp, error) {
	return parseQuantOp(expr, OpDequantize)
}

func parseQuantOp(expr *Expr, wantOp string) (*QuantizeOp, error) {
	if expr == nil {
		return nil, fmt.Errorf("egraph: nil %s expression", wantOp)
	}
	if expr.Op != wantOp {
		return nil, fmt.Errorf("egraph: expected %q op, got %q", wantOp, expr.Op)
	}
	spec, ok := expr.Data.(ScaleSpec)
	if !ok {
		return nil, fmt.Errorf("egraph: %s requires ScaleSpec in Expr.Data", wantOp)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	if len(expr.Children) != 1 || expr.Children[0] == nil {
		return nil, fmt.Errorf("egraph: %s requires 1 non-nil child, got %d", wantOp, len(expr.Children))
	}
	return &QuantizeOp{Spec: spec, Input: expr.Children[0]}, nil
}

// DeviceScalarSpec describes a device-resident scalar parameter read in-kernel
// to preserve CUDA-graph capture purity (for example cache_seqlens,
// num_active_tiles, or token_counts).
type DeviceScalarSpec struct {
	Name  string
	DType DType
}

// Validate checks that s names a valid scalar device parameter.
func (s DeviceScalarSpec) Validate() error {
	if s.Name == "" {
		return fmt.Errorf("egraph: device_scalar name must not be empty")
	}
	switch s.DType {
	case DTypeI32, DTypeI64, DTypeF32, DTypeU8:
		return nil
	default:
		return fmt.Errorf("egraph: device_scalar %q has unsupported scalar dtype %v", s.Name, s.DType)
	}
}

// DeviceScalar is the parsed view of (device_scalar ptr).
type DeviceScalar struct {
	Spec DeviceScalarSpec
	Ptr  *Expr
}

// NewDeviceScalarNode constructs a canonical (device_scalar ptr) ENode.
func NewDeviceScalarNode(spec DeviceScalarSpec, ptr Id) (ENode, error) {
	if err := spec.Validate(); err != nil {
		return ENode{}, err
	}
	return ENode{Op: OpDeviceScalar, Children: []Id{ptr}, Data: spec}, nil
}

// NewDeviceScalarExpr constructs a canonical (device_scalar ptr) Expr.
func NewDeviceScalarExpr(spec DeviceScalarSpec, ptr *Expr) (*Expr, error) {
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	if ptr == nil {
		return nil, fmt.Errorf("egraph: %s ptr is nil", OpDeviceScalar)
	}
	return &Expr{Op: OpDeviceScalar, Children: []*Expr{ptr}, Data: spec}, nil
}

// AddDeviceScalar inserts a canonical (device_scalar ptr) node into g.
func AddDeviceScalar(g *EGraph, spec DeviceScalarSpec, ptr Id) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewDeviceScalarNode(spec, ptr)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParseDeviceScalar validates and decomposes a (device_scalar ptr) Expr.
func ParseDeviceScalar(expr *Expr) (*DeviceScalar, error) {
	if expr == nil {
		return nil, fmt.Errorf("egraph: nil %s expression", OpDeviceScalar)
	}
	if expr.Op != OpDeviceScalar {
		return nil, fmt.Errorf("egraph: expected %q op, got %q", OpDeviceScalar, expr.Op)
	}
	spec, ok := expr.Data.(DeviceScalarSpec)
	if !ok {
		return nil, fmt.Errorf("egraph: %s requires DeviceScalarSpec in Expr.Data", OpDeviceScalar)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	if len(expr.Children) != 1 || expr.Children[0] == nil {
		return nil, fmt.Errorf("egraph: %s requires 1 non-nil child, got %d", OpDeviceScalar, len(expr.Children))
	}
	return &DeviceScalar{Spec: spec, Ptr: expr.Children[0]}, nil
}
