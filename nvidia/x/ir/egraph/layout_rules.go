package egraph

import (
	"fmt"
	"strconv"

	"github.com/tmc/lib/nvidia/x/tile/layout"
)

// LayoutFact records physical layout and schedule facts for an e-class.
// LegalAdapter registers nvidia.layout_fact so LegalUnion refuses merging
// classes with incompatible LayoutFact values (for example, before and after
// repack_layout).
type LayoutFact struct {
	CuTe       string
	AlignBytes int
	Swizzle    layout.Swizzle
	Transpose  bool
	SplitK     int
}

// Validate checks that f carries well-formed alignment, swizzle, and split-K
// parameters.
func (f LayoutFact) Validate() error {
	if f.AlignBytes < 0 || (f.AlignBytes > 0 && f.AlignBytes&(f.AlignBytes-1) != 0) {
		return fmt.Errorf("egraph: LayoutFact AlignBytes %d must be 0 or a positive power of two", f.AlignBytes)
	}
	switch f.Swizzle {
	case layout.SwizzleNone, layout.Swizzle32B, layout.Swizzle64B, layout.Swizzle128B:
	default:
		return fmt.Errorf("egraph: LayoutFact unsupported swizzle %v", f.Swizzle)
	}
	if f.SplitK < 0 {
		return fmt.Errorf("egraph: LayoutFact SplitK %d must be non-negative", f.SplitK)
	}
	return nil
}

// RowScheduleFact describes the vectorization width and tail predication
// required for row-major widths such as D=960 or D=1920.
type RowScheduleFact struct {
	VecBytes       int
	PredicatedTail bool
}

// Validate checks that r carries a valid vector width.
func (r RowScheduleFact) Validate() error {
	if r.VecBytes < 0 || (r.VecBytes > 0 && r.VecBytes&(r.VecBytes-1) != 0) {
		return fmt.Errorf("egraph: RowScheduleFact VecBytes %d must be 0 or a positive power of two", r.VecBytes)
	}
	return nil
}

// RowScheduleForWidth derives the RowScheduleFact for a row of d elements of
// elemBytes bytes each. Non-power-of-two widths (such as D=960 or D=1920)
// require PredicatedTail=true while retaining 16-byte vector loads when
// d*elemBytes is 16-byte aligned.
func RowScheduleForWidth(d, elemBytes int) RowScheduleFact {
	rowBytes := d * elemBytes
	vec := 16
	for vec > elemBytes && rowBytes%vec != 0 {
		vec >>= 1
	}
	if vec < elemBytes {
		vec = elemBytes
	}
	predTail := d <= 0 || d&(d-1) != 0
	return RowScheduleFact{
		VecBytes:       vec,
		PredicatedTail: predTail,
	}
}

// CheckTMALegality validates a TMA descriptor and shared-memory tile pair by
// delegating to [layout.Descriptor.Validate] and [layout.Descriptor.AgreesWithTile].
// It enforces inner extent*elem >= 16 bytes, non-inner strides % 16 == 0 and
// < 2^40, box <= 256, swizzle span agreement, 16-byte tile alignment, and
// static unit inner stride.
func CheckTMALegality(desc layout.Descriptor, tile layout.Tile) error {
	if err := desc.Validate(); err != nil {
		return fmt.Errorf("egraph: tma descriptor: %w", err)
	}
	if tile.Rows() <= 0 || tile.Cols() <= 0 || tile.ElementBytes() <= 0 {
		return fmt.Errorf("egraph: tma tile is uninitialized")
	}
	if tile.AlignmentBytes() < 16 {
		return fmt.Errorf("egraph: tma tile alignment %d bytes is less than 16", tile.AlignmentBytes())
	}
	if desc.Dims[0]*uint64(desc.ElementBytes) < 16 {
		return fmt.Errorf("egraph: tma inner extent %d*%d=%d bytes is less than 16",
			desc.Dims[0], desc.ElementBytes, desc.Dims[0]*uint64(desc.ElementBytes))
	}
	if tile.Cols()*tile.ElementBytes() < 16 {
		return fmt.Errorf("egraph: tma tile inner width %d*%d=%d bytes is less than 16",
			tile.Cols(), tile.ElementBytes(), tile.Cols()*tile.ElementBytes())
	}
	tmaSwizzle, err := layout.TMASwizzleFromBytes(int(tile.Swizzle()))
	if err != nil {
		return fmt.Errorf("egraph: tma tile swizzle: %w", err)
	}
	swizzled, err := layout.NewSwizzledTile(tile.Rows(), tile.Cols(), tile.ElementBytes(), tmaSwizzle)
	if err != nil {
		return fmt.Errorf("egraph: tma swizzled tile: %w", err)
	}
	if err := desc.AgreesWithTile(swizzled); err != nil {
		return fmt.Errorf("egraph: tma tile agreement: %w", err)
	}
	return nil
}

// CheckViewTMALegality validates TMA tensor-view preconditions across all
// e-graph dtypes (including 1-byte FP8 and 4-bit E2M1):
//   - alignBytes >= 16 and power of two,
//   - rank in [1, layout.MaxRank],
//   - static unit inner stride (strides[rank-1] == 1),
//   - inner extent * elem >= 16 bytes (when static),
//   - non-inner static strides % 16 == 0 bytes and < 2^40 bytes,
//   - tile box extents are positive powers of two <= 256,
//   - for E2M1: even non-packing static strides and even packing tile extent.
func CheckViewTMALegality(dtype DType, shape, strides, tileShape []int64, alignBytes int) error {
	if alignBytes < 16 || alignBytes&(alignBytes-1) != 0 {
		return fmt.Errorf("egraph: tma view alignment %d must be a power of two >= 16", alignBytes)
	}
	rank := len(shape)
	if rank < 1 || rank > layout.MaxRank {
		return fmt.Errorf("egraph: tma view rank %d must be in [1, %d]", rank, layout.MaxRank)
	}
	if len(strides) != rank || len(tileShape) != rank {
		return fmt.Errorf("egraph: tma view shape/strides/tile rank mismatch (%d/%d/%d)", rank, len(strides), len(tileShape))
	}
	elemBits, ok := dtypeBitWidth(dtype)
	if !ok {
		return fmt.Errorf("egraph: tma view unsupported dtype %v", dtype)
	}
	if strides[rank-1] != 1 {
		return fmt.Errorf("egraph: tma view requires static unit inner stride 1, got %d", strides[rank-1])
	}
	for d, box := range tileShape {
		if box <= 0 || box&(box-1) != 0 || box > 256 {
			return fmt.Errorf("egraph: tma view box[%d]=%d must be a power of two in [1, 256]", d, box)
		}
	}
	innerBoxBits := tileShape[rank-1] * int64(elemBits)
	if innerBoxBits < 128 || innerBoxBits%128 != 0 {
		return fmt.Errorf("egraph: tma view inner box width %d bits must be a 16-byte multiple >= 16 bytes", innerBoxBits)
	}
	if shape[rank-1] > 0 {
		innerExtBits := shape[rank-1] * int64(elemBits)
		if innerExtBits < 128 {
			return fmt.Errorf("egraph: tma view inner extent %d bits is less than 16 bytes", innerExtBits)
		}
	}
	if dtype == DTypeE2M1 {
		if tileShape[rank-1]%2 != 0 {
			return fmt.Errorf("egraph: tma view e2m1 packing tile extent %d must be even", tileShape[rank-1])
		}
		for d := 0; d < rank-1; d++ {
			if strides[d] > 0 && strides[d]%2 != 0 {
				return fmt.Errorf("egraph: tma view e2m1 non-packing stride[%d]=%d must be even", d, strides[d])
			}
		}
	}
	for d := 0; d < rank-1; d++ {
		if strides[d] <= 0 {
			continue // dynamic stride
		}
		strideBits := strides[d] * int64(elemBits)
		if strideBits%128 != 0 {
			return fmt.Errorf("egraph: tma view stride[%d]=%d (%d bits) is not 16-byte aligned", d, strides[d], strideBits)
		}
		strideBytes := uint64(strideBits / 8)
		if strideBytes >= 1<<40 {
			return fmt.Errorf("egraph: tma view stride[%d]=%d bytes exceeds 2^40 limit", d, strideBytes)
		}
	}
	return nil
}

func dtypeBitWidth(dt DType) (int, bool) {
	switch dt {
	case DTypeE2M1:
		return 4, true
	case DTypeE4M3, DTypeE5M2, DTypeUE8M0, DTypeUE4M3, DTypeU8:
		return 8, true
	case DTypeBF16, DTypeF16:
		return 16, true
	case DTypeF32, DTypeI32:
		return 32, true
	case DTypeI64:
		return 64, true
	default:
		return 0, false
	}
}

const (
	// OpAssumeAligned annotates a pointer or tensor with a byte-alignment
	// guarantee: (assume_aligned x 16).
	OpAssumeAligned = "assume_aligned"

	// OpLayoutView attaches a CuTe layout descriptor to a tensor:
	// (layout_view x L).
	OpLayoutView = "layout_view"

	// OpRepackLayout explicitly repacks a tensor from L_src to L_dst:
	// (repack_layout x L_src L_dst). LegalUnion never elides repack_layout
	// across distinct LayoutFact e-classes.
	OpRepackLayout = "repack_layout"

	// OpSliceView creates a non-copying sub-tensor view (e.g. gate or up
	// half of paired w1): (slice_view x offset extent).
	OpSliceView = "slice_view"

	// OpMakeTensorView lowers a tensor or view to a Tile IR tensor_view:
	// (make_tensor_view x) or (make_tensor_view w :transpose true).
	OpMakeTensorView = "make_tensor_view"

	// OpTileMMAView represents a Tile IR MMA consuming tensor_view operands:
	// (tile_mma_view lhs_view rhs_view).
	OpTileMMAView = "tile_mma_view"
)

// Canonical CuTe layout strings used in layout_view and MoE rewrite rules.
const (
	LayoutNK         = "[N,K]:(K,1)"
	LayoutKN         = "[K,N]:(N,1)"
	LayoutMoEENK     = "[E,N,K]:(N*K,K,1)"
	LayoutMoEEKN     = "[E,K,N]:(K*N,N,1)"
	LayoutMoELHSM128 = "[M128,K]:(K,1)"
)

// NewAssumeAlignedExpr constructs (assume_aligned x alignBytes).
func NewAssumeAlignedExpr(x *Expr, alignBytes int) (*Expr, error) {
	if x == nil {
		return nil, fmt.Errorf("egraph: %s operand is nil", OpAssumeAligned)
	}
	if alignBytes <= 0 || alignBytes&(alignBytes-1) != 0 {
		return nil, fmt.Errorf("egraph: %s alignment %d must be a positive power of two", OpAssumeAligned, alignBytes)
	}
	return NewNodeExpr(OpAssumeAligned, x, NewLeafNode(strconv.Itoa(alignBytes))), nil
}

// AddAssumeAligned inserts (assume_aligned x alignBytes) into g.
func AddAssumeAligned(g *EGraph, x Id, alignBytes int) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	if alignBytes <= 0 || alignBytes&(alignBytes-1) != 0 {
		return 0, fmt.Errorf("egraph: %s alignment %d must be a positive power of two", OpAssumeAligned, alignBytes)
	}
	alignID := g.Add(NewLeaf(strconv.Itoa(alignBytes)))
	return g.Add(NewNode(OpAssumeAligned, x, alignID)), nil
}

// ParseAssumeAligned decomposes (assume_aligned x alignBytes).
func ParseAssumeAligned(expr *Expr) (*Expr, int, error) {
	if expr == nil || expr.Op != OpAssumeAligned || len(expr.Children) != 2 || expr.Children[0] == nil || expr.Children[1] == nil {
		return nil, 0, fmt.Errorf("egraph: invalid %s expression", OpAssumeAligned)
	}
	align, err := strconv.Atoi(expr.Children[1].Op)
	if err != nil || align <= 0 || align&(align-1) != 0 {
		return nil, 0, fmt.Errorf("egraph: %s invalid alignment %q", OpAssumeAligned, expr.Children[1].Op)
	}
	return expr.Children[0], align, nil
}

// NewLayoutViewExpr constructs (layout_view x cuteLayout).
func NewLayoutViewExpr(x *Expr, cuteLayout string) (*Expr, error) {
	if x == nil {
		return nil, fmt.Errorf("egraph: %s operand is nil", OpLayoutView)
	}
	if cuteLayout == "" {
		return nil, fmt.Errorf("egraph: %s layout string must not be empty", OpLayoutView)
	}
	return NewNodeExpr(OpLayoutView, x, NewLeafNode(cuteLayout)), nil
}

// AddLayoutView inserts (layout_view x cuteLayout) into g.
func AddLayoutView(g *EGraph, x Id, cuteLayout string) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	if cuteLayout == "" {
		return 0, fmt.Errorf("egraph: %s layout string must not be empty", OpLayoutView)
	}
	lID := g.Add(NewLeaf(cuteLayout))
	return g.Add(NewNode(OpLayoutView, x, lID)), nil
}

// ParseLayoutView decomposes (layout_view x cuteLayout).
func ParseLayoutView(expr *Expr) (*Expr, string, error) {
	if expr == nil || expr.Op != OpLayoutView || len(expr.Children) != 2 || expr.Children[0] == nil || expr.Children[1] == nil {
		return nil, "", fmt.Errorf("egraph: invalid %s expression", OpLayoutView)
	}
	if expr.Children[1].Op == "" {
		return nil, "", fmt.Errorf("egraph: %s layout string is empty", OpLayoutView)
	}
	return expr.Children[0], expr.Children[1].Op, nil
}

// RepackLayout is the parsed view of (repack_layout x L_src L_dst).
type RepackLayout struct {
	Input     *Expr
	SrcLayout string
	DstLayout string
}

// NewRepackLayoutExpr constructs (repack_layout x srcLayout dstLayout).
func NewRepackLayoutExpr(x *Expr, srcLayout, dstLayout string) (*Expr, error) {
	if x == nil {
		return nil, fmt.Errorf("egraph: %s operand is nil", OpRepackLayout)
	}
	if srcLayout == "" || dstLayout == "" {
		return nil, fmt.Errorf("egraph: %s requires non-empty src and dst layouts", OpRepackLayout)
	}
	return NewNodeExpr(OpRepackLayout, x, NewLeafNode(srcLayout), NewLeafNode(dstLayout)), nil
}

// AddRepackLayout inserts (repack_layout x srcLayout dstLayout) into g.
func AddRepackLayout(g *EGraph, x Id, srcLayout, dstLayout string) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	if srcLayout == "" || dstLayout == "" {
		return 0, fmt.Errorf("egraph: %s requires non-empty src and dst layouts", OpRepackLayout)
	}
	srcID := g.Add(NewLeaf(srcLayout))
	dstID := g.Add(NewLeaf(dstLayout))
	return g.Add(NewNode(OpRepackLayout, x, srcID, dstID)), nil
}

// ParseRepackLayout decomposes (repack_layout x srcLayout dstLayout).
func ParseRepackLayout(expr *Expr) (*RepackLayout, error) {
	if expr == nil || expr.Op != OpRepackLayout || len(expr.Children) != 3 {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpRepackLayout)
	}
	for i, ch := range expr.Children {
		if ch == nil {
			return nil, fmt.Errorf("egraph: %s child %d is nil", OpRepackLayout, i)
		}
	}
	if expr.Children[1].Op == "" || expr.Children[2].Op == "" {
		return nil, fmt.Errorf("egraph: %s requires non-empty src and dst layouts", OpRepackLayout)
	}
	return &RepackLayout{
		Input:     expr.Children[0],
		SrcLayout: expr.Children[1].Op,
		DstLayout: expr.Children[2].Op,
	}, nil
}

// SliceView is the parsed view of a non-copying (slice_view x offset extent).
type SliceView struct {
	Base   *Expr
	Offset int64
	Extent int64
}

// NewSliceViewExpr constructs a non-copying (slice_view x offset extent).
func NewSliceViewExpr(x *Expr, offset, extent int64) (*Expr, error) {
	if x == nil {
		return nil, fmt.Errorf("egraph: %s base is nil", OpSliceView)
	}
	if offset < 0 || extent <= 0 {
		return nil, fmt.Errorf("egraph: %s requires offset >= 0 and extent > 0, got (%d, %d)", OpSliceView, offset, extent)
	}
	return NewNodeExpr(OpSliceView, x, NewLeafNode(strconv.FormatInt(offset, 10)), NewLeafNode(strconv.FormatInt(extent, 10))), nil
}

// AddSliceView inserts a non-copying (slice_view x offset extent) into g.
func AddSliceView(g *EGraph, x Id, offset, extent int64) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	if offset < 0 || extent <= 0 {
		return 0, fmt.Errorf("egraph: %s requires offset >= 0 and extent > 0, got (%d, %d)", OpSliceView, offset, extent)
	}
	offID := g.Add(NewLeaf(strconv.FormatInt(offset, 10)))
	extID := g.Add(NewLeaf(strconv.FormatInt(extent, 10)))
	return g.Add(NewNode(OpSliceView, x, offID, extID)), nil
}

// ParseSliceView decomposes (slice_view x offset extent).
func ParseSliceView(expr *Expr) (*SliceView, error) {
	if expr == nil || expr.Op != OpSliceView || len(expr.Children) != 3 {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpSliceView)
	}
	for i, ch := range expr.Children {
		if ch == nil {
			return nil, fmt.Errorf("egraph: %s child %d is nil", OpSliceView, i)
		}
	}
	off, err := strconv.ParseInt(expr.Children[1].Op, 10, 64)
	if err != nil || off < 0 {
		return nil, fmt.Errorf("egraph: %s invalid offset %q", OpSliceView, expr.Children[1].Op)
	}
	ext, err := strconv.ParseInt(expr.Children[2].Op, 10, 64)
	if err != nil || ext <= 0 {
		return nil, fmt.Errorf("egraph: %s invalid extent %q", OpSliceView, expr.Children[2].Op)
	}
	return &SliceView{
		Base:   expr.Children[0],
		Offset: off,
		Extent: ext,
	}, nil
}

// LayoutViewRules returns rewrite rules lowering layout-annotated matmuls,
// non-copying paired gate+up slice views, and MoE [E,N,K] vs [E,K,N] / M=128
// transposed tensor_view patterns into tile_mma_view.
func LayoutViewRules() []*Rewrite {
	return []*Rewrite{
		// 1. Transposed row-major weight [N,K]:(K,1) -> tensor_view with :transpose true.
		{
			Name: "matmul_layout_view_nk_transpose",
			LHS:  Pat("matmul", Var("?x"), Pat(OpLayoutView, Var("?w"), Pat(LayoutNK))),
			RHS: Pat(OpTileMMAView,
				Pat(OpMakeTensorView, Var("?x")),
				Pat(OpMakeTensorView, Var("?w"), Pat(":transpose"), Pat("true")),
			),
		},
		// 2. Non-transposed row-major weight [K,N]:(N,1) -> tensor_view with :transpose false.
		{
			Name: "matmul_layout_view_kn",
			LHS:  Pat("matmul", Var("?x"), Pat(OpLayoutView, Var("?w"), Pat(LayoutKN))),
			RHS: Pat(OpTileMMAView,
				Pat(OpMakeTensorView, Var("?x")),
				Pat(OpMakeTensorView, Var("?w"), Pat(":transpose"), Pat("false")),
			),
		},
		// 3. MoE transposed expert weight [E,N,K]:(N*K,K,1) -> :transpose true.
		{
			Name: "moe_matmul_enk_transpose",
			LHS:  Pat("moe_matmul", Var("?x"), Pat(OpLayoutView, Var("?w"), Pat(LayoutMoEENK))),
			RHS: Pat(OpTileMMAView,
				Pat(OpMakeTensorView, Var("?x")),
				Pat(OpMakeTensorView, Var("?w"), Pat(":transpose"), Pat("true")),
			),
		},
		// 4. MoE non-transposed expert weight [E,K,N]:(K*N,N,1) -> :transpose false.
		{
			Name: "moe_matmul_ekn",
			LHS:  Pat("moe_matmul", Var("?x"), Pat(OpLayoutView, Var("?w"), Pat(LayoutMoEEKN))),
			RHS: Pat(OpTileMMAView,
				Pat(OpMakeTensorView, Var("?x")),
				Pat(OpMakeTensorView, Var("?w"), Pat(":transpose"), Pat("false")),
			),
		},
		// 5. MoE LHS M=128 Swap-AB rule: C = X @ W^T <-> C^T = W @ X^T so W
		//    stays contiguous [E,N,K] and X is transposed without unioning X
		//    and X^T into the same e-class.
		{
			Name: "moe_lhs_m128_transpose",
			LHS: Pat("moe_matmul",
				Pat(OpLayoutView, Var("?x"), Pat(LayoutMoELHSM128)),
				Pat(OpLayoutView, Var("?w"), Pat(LayoutMoEENK)),
			),
			RHS: Pat(OpTranspose,
				Pat(OpTileMMAView,
					Pat(OpMakeTensorView, Var("?w")),
					Pat(OpMakeTensorView, Var("?x"), Pat(":transpose"), Pat("true")),
				),
			),
		},
		// 6. Non-copying slice_view for paired gate+up w1 weights.
		{
			Name: "matmul_slice_view_no_copy",
			LHS:  Pat("matmul", Var("?x"), Pat(OpSliceView, Var("?w1"), Var("?off"), Var("?ext"))),
			RHS: Pat(OpTileMMAView,
				Pat(OpMakeTensorView, Var("?x")),
				Pat(OpMakeTensorView, Pat(OpSliceView, Var("?w1"), Var("?off"), Var("?ext"))),
			),
		},
	}
}
