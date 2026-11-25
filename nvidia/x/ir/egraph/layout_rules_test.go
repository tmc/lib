package egraph

import (
	"errors"
	"testing"

	cudashape "github.com/tmc/lib/nvidia/x/host/shape"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func TestCheckTMALegality(t *testing.T) {
	validDesc := layout.Descriptor{
		Target:       layout.TargetSM121a,
		Rank:         2,
		Base:         0x1000,
		Dims:         [layout.MaxRank]uint64{64, 32},
		Strides:      [layout.MaxRank]uint64{128}, // 64 * 2B = 128B (16B-aligned)
		Box:          [layout.MaxRank]uint32{64, 16},
		ElementBytes: 2,
		ElementType:  layout.ElementTypeBfloat16,
		Swizzle:      128,
	}
	validTile, err := layout.NewTile(16, 64, 2, layout.WithAlignment(16), layout.WithSwizzle(layout.Swizzle128B))
	if err != nil {
		t.Fatalf("NewTile: %v", err)
	}
	if err := CheckTMALegality(validDesc, validTile); err != nil {
		t.Fatalf("CheckTMALegality(valid BF16 128B swizzle) = %v, want nil", err)
	}

	// Unswizzled valid FP32 tile.
	fp32Desc := layout.Descriptor{
		Target:       layout.TargetSM100a,
		Rank:         2,
		Base:         0x2000,
		Dims:         [layout.MaxRank]uint64{32, 64},
		Strides:      [layout.MaxRank]uint64{128},
		Box:          [layout.MaxRank]uint32{16, 16},
		ElementBytes: 4,
		ElementType:  layout.ElementTypeFloat32,
		Swizzle:      0,
	}
	fp32Tile, err := layout.NewTile(16, 16, 4, layout.WithAlignment(16))
	if err != nil {
		t.Fatalf("NewTile(fp32): %v", err)
	}
	if err := CheckTMALegality(fp32Desc, fp32Tile); err != nil {
		t.Fatalf("CheckTMALegality(valid FP32) = %v, want nil", err)
	}

	// Reject inner box width < 16 bytes.
	narrowDesc := validDesc
	narrowDesc.Box[0] = 4 // 4 * 2B = 8B < 16B
	narrowDesc.Swizzle = 0
	narrowTile, err := layout.NewTile(16, 4, 2, layout.WithAlignment(16))
	if err != nil {
		t.Fatalf("NewTile(narrow): %v", err)
	}
	if err := CheckTMALegality(narrowDesc, narrowTile); err == nil {
		t.Error("CheckTMALegality accepted inner width < 16B, want error")
	}

	// Reject non-16B-aligned outer stride.
	unalignedStride := validDesc
	unalignedStride.Strides[0] = 136 // not a multiple of 16
	if err := CheckTMALegality(unalignedStride, validTile); err == nil {
		t.Error("CheckTMALegality accepted non-16B-aligned outer stride, want error")
	}

	// Reject outer stride >= 2^40.
	hugeStride := validDesc
	hugeStride.Strides[0] = 1 << 40
	if err := CheckTMALegality(hugeStride, validTile); err == nil {
		t.Error("CheckTMALegality accepted stride >= 2^40, want error")
	}

	// Reject box > 256.
	hugeBox := validDesc
	hugeBox.Dims[1] = 512
	hugeBox.Box[1] = 257
	hugeTile, err := layout.NewTile(257, 64, 2, layout.WithAlignment(16), layout.WithSwizzle(layout.Swizzle128B))
	if err != nil {
		t.Fatalf("NewTile(hugeBox): %v", err)
	}
	if err := CheckTMALegality(hugeBox, hugeTile); err == nil {
		t.Error("CheckTMALegality accepted box > 256, want error")
	}

	// Reject swizzle disagreement between descriptor and tile.
	swizzleMismatchTile, err := layout.NewTile(16, 64, 2, layout.WithAlignment(16), layout.WithSwizzle(layout.Swizzle64B))
	if err != nil {
		t.Fatalf("NewTile(swizzleMismatch): %v", err)
	}
	if err := CheckTMALegality(validDesc, swizzleMismatchTile); err == nil {
		t.Error("CheckTMALegality accepted swizzle mismatch, want error")
	}

	// Reject tile alignment < 16B.
	lowAlignTile, err := layout.NewTile(16, 64, 2, layout.WithAlignment(8), layout.WithSwizzle(layout.Swizzle128B))
	if err != nil {
		t.Fatalf("NewTile(lowAlign): %v", err)
	}
	if err := CheckTMALegality(validDesc, lowAlignTile); err == nil {
		t.Error("CheckTMALegality accepted tile alignment < 16B, want error")
	}
}

func TestCheckViewTMALegality(t *testing.T) {
	tests := []struct {
		name      string
		dtype     DType
		shape     []int64
		strides   []int64
		tileShape []int64
		align     int
		wantErr   bool
	}{
		{
			name:      "bf16_pl20_valid",
			dtype:     DTypeBF16,
			shape:     []int64{32, 1920},
			strides:   []int64{1920, 1},
			tileShape: []int64{32, 64},
			align:     16,
		},
		{
			name:      "fp8_valid",
			dtype:     DTypeE4M3,
			shape:     []int64{32, 1920},
			strides:   []int64{1920, 1},
			tileShape: []int64{32, 64},
			align:     16,
		},
		{
			name:      "e2m1_valid_even_stride",
			dtype:     DTypeE2M1,
			shape:     []int64{32, 1920},
			strides:   []int64{1920, 1},
			tileShape: []int64{32, 64},
			align:     16,
		},
		{
			name:      "e2m1_odd_non_packing_stride_rejected",
			dtype:     DTypeE2M1,
			shape:     []int64{32, 64},
			strides:   []int64{65, 1},
			tileShape: []int64{32, 64},
			align:     16,
			wantErr:   true,
		},
		{
			name:      "non_unit_inner_stride_rejected",
			dtype:     DTypeBF16,
			shape:     []int64{32, 64},
			strides:   []int64{1, 32},
			tileShape: []int64{32, 64},
			align:     16,
			wantErr:   true,
		},
		{
			name:      "inner_under_16B_rejected",
			dtype:     DTypeBF16,
			shape:     []int64{32, 4},
			strides:   []int64{8, 1},
			tileShape: []int64{16, 4},
			align:     16,
			wantErr:   true,
		},
		{
			name:      "outer_stride_unaligned_16B_rejected",
			dtype:     DTypeBF16,
			shape:     []int64{32, 20},
			strides:   []int64{20, 1}, // 20*2B = 40B, not % 16
			tileShape: []int64{16, 16},
			align:     16,
			wantErr:   true,
		},
		{
			name:      "box_over_256_rejected",
			dtype:     DTypeBF16,
			shape:     []int64{512, 1920},
			strides:   []int64{1920, 1},
			tileShape: []int64{512, 64},
			align:     16,
			wantErr:   true,
		},
		{
			name:      "align_under_16_rejected",
			dtype:     DTypeBF16,
			shape:     []int64{32, 64},
			strides:   []int64{64, 1},
			tileShape: []int64{16, 32},
			align:     8,
			wantErr:   true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := CheckViewTMALegality(tc.dtype, tc.shape, tc.strides, tc.tileShape, tc.align)
			if tc.wantErr && err == nil {
				t.Errorf("CheckViewTMALegality = nil, want error")
			}
			if !tc.wantErr && err != nil {
				t.Errorf("CheckViewTMALegality = %v, want nil", err)
			}
		})
	}
}

func TestLayoutFactAndRowScheduleFact(t *testing.T) {
	// RowScheduleFact for D=960 and D=1920 (PL20 BF16 widths).
	for _, d := range []int{960, 1920} {
		rs := RowScheduleForWidth(d, 2)
		if err := rs.Validate(); err != nil {
			t.Fatalf("RowScheduleForWidth(%d, 2).Validate(): %v", d, err)
		}
		if rs.VecBytes != 16 || !rs.PredicatedTail {
			t.Fatalf("RowScheduleForWidth(%d, 2) = %+v, want VecBytes=16 PredicatedTail=true", d, rs)
		}
	}
	// Power-of-two width needs no predicated tail.
	if rs := RowScheduleForWidth(1024, 2); rs.VecBytes != 16 || rs.PredicatedTail {
		t.Fatalf("RowScheduleForWidth(1024, 2) = %+v, want VecBytes=16 PredicatedTail=false", rs)
	}
	if err := (RowScheduleFact{VecBytes: 12}).Validate(); err == nil {
		t.Error("expected error for non-power-of-two RowScheduleFact.VecBytes")
	}

	// LayoutFact validation.
	validLF := LayoutFact{
		CuTe:       "[N,K]:(K,1)",
		AlignBytes: 16,
		Swizzle:    layout.Swizzle128B,
		Transpose:  true,
		SplitK:     2,
	}
	if err := validLF.Validate(); err != nil {
		t.Fatalf("validLF.Validate(): %v", err)
	}
	for _, bad := range []LayoutFact{
		{AlignBytes: 12},
		{Swizzle: layout.Swizzle(48)},
		{SplitK: -1},
	} {
		if err := bad.Validate(); err == nil {
			t.Errorf("Validate(%+v) = nil, want error", bad)
		}
	}

	// LegalAdapter nvidia.layout_fact checks.
	g := New()
	a := NewLegalAdapter(g)
	shape, err := cudashape.New(32, 1920)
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

	idA := g.Add(NewLeaf("w_a"))
	idB := g.Add(NewLeaf("w_b"))
	idC := g.Add(NewLeaf("w_transposed"))
	idRepack, err := AddRepackLayout(g, idA, "[K,N]:(N,1)", "[N,K]:(K,1)")
	if err != nil {
		t.Fatalf("AddRepackLayout: %v", err)
	}
	idPlain := g.Add(NewLeaf("w_plain"))

	for _, id := range []Id{idA, idB, idC, idRepack, idPlain} {
		if err := a.SetMetadata(id, meta); err != nil {
			t.Fatal(err)
		}
	}

	lfKN := LayoutFact{CuTe: "[K,N]:(N,1)", AlignBytes: 16, Swizzle: layout.Swizzle128B, Transpose: false}
	lfNK := LayoutFact{CuTe: "[N,K]:(K,1)", AlignBytes: 16, Swizzle: layout.Swizzle128B, Transpose: true}

	if err := a.SetLayoutFact(idA, lfKN); err != nil {
		t.Fatal(err)
	}
	if err := a.SetLayoutFact(idB, lfKN); err != nil {
		t.Fatal(err)
	}
	if err := a.SetLayoutFact(idC, lfNK); err != nil {
		t.Fatal(err)
	}
	if err := a.SetLayoutFact(idRepack, lfNK); err != nil {
		t.Fatal(err)
	}

	// Matching LayoutFacts merge cleanly.
	root, merged, err := a.LegalUnion(idA, idB)
	if err != nil || !merged {
		t.Fatalf("LegalUnion(matching LayoutFact) = (%d, %v, %v), want merged", root, merged, err)
	}
	gotLF, ok, err := a.GetLayoutFactChecked(root)
	if err != nil || !ok || gotLF != lfKN {
		t.Fatalf("GetLayoutFactChecked(root) = (%+v, %v, %v), want %+v", gotLF, ok, err, lfKN)
	}

	// Mismatched LayoutFacts must be refused.
	if _, _, err := a.LegalUnion(root, idC); !errors.Is(err, ErrIncompatibleLayoutFact) {
		t.Fatalf("LegalUnion(lfKN, lfNK) = %v, want ErrIncompatibleLayoutFact", err)
	}
	// repack_layout changes layout fact and must NEVER be elided into source by LegalUnion.
	if _, _, err := a.LegalUnion(root, idRepack); !errors.Is(err, ErrIncompatibleLayoutFact) {
		t.Fatalf("LegalUnion(src, repack_layout) = %v, want ErrIncompatibleLayoutFact", err)
	}
	// Annotated vs unannotated must be refused.
	if _, _, err := a.LegalUnion(root, idPlain); !errors.Is(err, ErrIncompatibleLayoutFact) {
		t.Fatalf("LegalUnion(annotated, plain) = %v, want ErrIncompatibleLayoutFact", err)
	}
}

func TestLayoutViewConstructorsAndRules(t *testing.T) {
	// Test canonical constructors and parsers.
	aaExpr, err := NewAssumeAlignedExpr(NewLeafNode("x"), 16)
	if err != nil {
		t.Fatalf("NewAssumeAlignedExpr: %v", err)
	}
	if x, align, err := ParseAssumeAligned(aaExpr); err != nil || x.Op != "x" || align != 16 {
		t.Fatalf("ParseAssumeAligned = (%v, %d, %v)", x, align, err)
	}

	lvExpr, err := NewLayoutViewExpr(NewLeafNode("w"), "[N,K]:(K,1)")
	if err != nil {
		t.Fatalf("NewLayoutViewExpr: %v", err)
	}
	if w, cute, err := ParseLayoutView(lvExpr); err != nil || w.Op != "w" || cute != "[N,K]:(K,1)" {
		t.Fatalf("ParseLayoutView = (%v, %q, %v)", w, cute, err)
	}

	svExpr, err := NewSliceViewExpr(NewLeafNode("w1"), 0, 1920)
	if err != nil {
		t.Fatalf("NewSliceViewExpr: %v", err)
	}
	if sv, err := ParseSliceView(svExpr); err != nil || sv.Base.Op != "w1" || sv.Offset != 0 || sv.Extent != 1920 {
		t.Fatalf("ParseSliceView = (%+v, %v)", sv, err)
	}

	rpExpr, err := NewRepackLayoutExpr(NewLeafNode("w"), "[K,N]:(N,1)", "[N,K]:(K,1)")
	if err != nil {
		t.Fatalf("NewRepackLayoutExpr: %v", err)
	}
	if rp, err := ParseRepackLayout(rpExpr); err != nil || rp.Input.Op != "w" || rp.SrcLayout != "[K,N]:(N,1)" || rp.DstLayout != "[N,K]:(K,1)" {
		t.Fatalf("ParseRepackLayout = (%+v, %v)", rp, err)
	}

	rules := LayoutViewRules()

	t.Run("matmul_transposed_nk_layout_view", func(t *testing.T) {
		g := New()
		x := g.Add(NewLeaf("x"))
		w := g.Add(NewLeaf("w"))
		lv, err := AddLayoutView(g, w, LayoutNK)
		if err != nil {
			t.Fatal(err)
		}
		mm := g.Add(NewNode("matmul", x, lv))
		_, merges := Saturate(g, rules, 8)
		if merges == 0 {
			t.Fatalf("expected transposed layout_view rule to fire")
		}
		wantPat := Pat(OpTileMMAView,
			Pat(OpMakeTensorView, Var("?x")),
			Pat(OpMakeTensorView, Var("?w"), Pat(":transpose"), Pat("true")),
		)
		if matches := wantPat.Search(g); len(matches) == 0 {
			t.Fatalf("expected (tile_mma_view (make_tensor_view x) (make_tensor_view w :transpose true)) in class %d", g.Find(mm))
		}
	})

	t.Run("moe_layout_distinguishes_enk_vs_ekn", func(t *testing.T) {
		g := New()
		x := g.Add(NewLeaf("x"))
		wENK := g.Add(NewLeaf("w_enk"))
		wEKN := g.Add(NewLeaf("w_ekn"))
		lvENK, err := AddLayoutView(g, wENK, LayoutMoEENK)
		if err != nil {
			t.Fatal(err)
		}
		lvEKN, err := AddLayoutView(g, wEKN, LayoutMoEEKN)
		if err != nil {
			t.Fatal(err)
		}
		mmENK := g.Add(NewNode("moe_matmul", x, lvENK))
		mmEKN := g.Add(NewNode("moe_matmul", x, lvEKN))
		Saturate(g, rules, 8)

		patTrue := Pat(OpTileMMAView,
			Pat(OpMakeTensorView, Pat("x")),
			Pat(OpMakeTensorView, Pat("w_enk"), Pat(":transpose"), Pat("true")),
		)
		patFalse := Pat(OpTileMMAView,
			Pat(OpMakeTensorView, Pat("x")),
			Pat(OpMakeTensorView, Pat("w_ekn"), Pat(":transpose"), Pat("false")),
		)
		if len(patTrue.Search(g)) == 0 {
			t.Fatalf("expected [E,N,K] MoE weight to rewrite to :transpose true")
		}
		if len(patFalse.Search(g)) == 0 {
			t.Fatalf("expected [E,K,N] MoE weight to rewrite to :transpose false")
		}
		if g.Find(mmENK) == g.Find(mmEKN) {
			t.Fatalf("distinct [E,N,K] and [E,K,N] MoE matmuls must not share an e-class")
		}
	})

	t.Run("moe_lhs_m128_transpose_rule", func(t *testing.T) {
		g := New()
		x := g.Add(NewLeaf("x"))
		w := g.Add(NewLeaf("w"))
		lvX, err := AddLayoutView(g, x, LayoutMoELHSM128)
		if err != nil {
			t.Fatal(err)
		}
		lvW, err := AddLayoutView(g, w, LayoutMoEENK)
		if err != nil {
			t.Fatal(err)
		}
		g.Add(NewNode("moe_matmul", lvX, lvW))
		allRules := append(append([]*Rewrite(nil), rules...), SwapABRules()...)
		Saturate(g, allRules, 8)

		patM128 := Pat(OpTranspose,
			Pat(OpTileMMAView,
				Pat(OpMakeTensorView, Pat("w")),
				Pat(OpMakeTensorView, Pat("x"), Pat(":transpose"), Pat("true")),
			),
		)
		if len(patM128.Search(g)) == 0 {
			t.Fatalf("expected MoE LHS M=128 rule to produce Swap-AB (transpose (tile_mma_view (make_tensor_view w) (make_tensor_view x :transpose true)))")
		}

		old := Pat(OpTileMMAView,
			Pat(OpMakeTensorView, Pat("x"), Pat(":transpose"), Pat("true")),
			Pat(OpMakeTensorView, Pat("w"), Pat(":transpose"), Pat("true")),
		)
		if len(old.Search(g)) != 0 {
			t.Fatal("saturation retained the obsolete double-transposed matmul")
		}

		// Layout rewrites preserve the distinction between normal and transposed views.
		tx, err := AddTranspose(g, x)
		if err != nil {
			t.Fatal(err)
		}
		if g.Find(x) == g.Find(tx) {
			t.Fatalf("lhs x and (transpose x) were erroneously unioned into the same e-class")
		}
		mtvX := g.Add(NewNode(OpMakeTensorView, x))
		mtvXT := g.Add(NewNode(OpMakeTensorView, x, g.Add(NewLeaf(":transpose")), g.Add(NewLeaf("true"))))
		if g.Find(mtvX) == g.Find(mtvXT) {
			t.Fatalf("(make_tensor_view x) and (make_tensor_view x :transpose true) were erroneously unioned")
		}
		mtvLvX := g.Add(NewNode(OpMakeTensorView, lvX))
		if g.Find(mtvLvX) == g.Find(mtvXT) {
			t.Fatalf("(make_tensor_view (layout_view x ...)) and (make_tensor_view x :transpose true) were erroneously unioned")
		}
	})

	t.Run("non_copying_slice_view_paired_gate_up_w1", func(t *testing.T) {
		g := New()
		x := g.Add(NewLeaf("x"))
		w1 := g.Add(NewLeaf("w1"))
		gateW, err := AddSliceView(g, w1, 0, 1920)
		if err != nil {
			t.Fatal(err)
		}
		upW, err := AddSliceView(g, w1, 1920, 1920)
		if err != nil {
			t.Fatal(err)
		}
		mmGate := g.Add(NewNode("matmul", x, gateW))
		mmUp := g.Add(NewNode("matmul", x, upW))
		silu := g.Add(NewNode("silu", mmGate))
		g.Add(NewNode("mul", silu, mmUp))

		_, merges := Saturate(g, rules, 8)
		if merges == 0 {
			t.Fatalf("expected slice_view rules to fire")
		}
		patGateView := Pat(OpTileMMAView,
			Pat(OpMakeTensorView, Pat("x")),
			Pat(OpMakeTensorView, Pat(OpSliceView, Pat("w1"), Pat("0"), Pat("1920"))),
		)
		if len(patGateView.Search(g)) == 0 {
			t.Fatalf("expected non-copying slice_view matmul rewrite")
		}
		// Alignment hints require evidence.
		if len(Pat(OpAssumeAligned, Var("?v"), Var("?a")).Search(g)) != 0 {
			t.Fatalf("slice_view rule must not invent assume_aligned without evidence")
		}
		// Ensure no copy node was introduced for w1.
		if len(Pat("copy", Var("?v")).Search(g)) != 0 {
			t.Fatalf("slice_view must not introduce a copy node")
		}
	})
}
