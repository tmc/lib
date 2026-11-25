package egraph_test

import (
	"errors"
	"strings"
	"testing"

	cudashape "github.com/tmc/lib/nvidia/x/host/shape"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestLoopRegionRoundTripAndExtract(t *testing.T) {
	// Build (for k 0 K 32 (init acc0 tok0) (continue (mmaf a b acc) tok1))
	expr := egraph.NewForExpr(
		egraph.NewLeafNode("k"),
		egraph.NewLeafNode(0),
		egraph.NewLeafNode("K"),
		egraph.NewLeafNode(32),
		[]*egraph.Expr{
			egraph.NewLeafNode("acc0"),
			egraph.NewLeafNode("tok0"),
		},
		egraph.NewContinueExpr(
			egraph.NewNodeExpr("mmaf", egraph.NewLeafNode("a"), egraph.NewLeafNode("b"), egraph.NewLeafNode("acc")),
			egraph.NewLeafNode("tok1"),
		),
	)

	wantStr := "(for k 0 K 32 (init acc0 tok0) (continue (mmaf a b acc) tok1))"
	if got := expr.String(); got != wantStr {
		t.Fatalf("expr.String() =\n  %s\nwant:\n  %s", got, wantStr)
	}

	parsed, err := egraph.ParseLoopRegion(expr)
	if err != nil {
		t.Fatalf("ParseLoopRegion: %v", err)
	}
	if parsed.IV.Op != "k" || parsed.Lo.Op != "0" || parsed.Hi.Op != "K" || parsed.Step.Op != "32" {
		t.Fatalf("unexpected bounds: iv=%s lo=%s hi=%s step=%s", parsed.IV, parsed.Lo, parsed.Hi, parsed.Step)
	}
	if len(parsed.Init) != 2 || len(parsed.Continue) != 2 {
		t.Fatalf("got %d init and %d continue values, want 2 and 2", len(parsed.Init), len(parsed.Continue))
	}

	g := egraph.New()
	rootID, err := egraph.AddLoopExpr(g, expr)
	if err != nil {
		t.Fatalf("AddLoopExpr: %v", err)
	}
	extracted, _, err := egraph.ExtractBest(g, rootID, egraph.AstSizeCost{})
	if err != nil {
		t.Fatalf("ExtractBest: %v", err)
	}
	if !extracted.Equal(expr) {
		t.Fatalf("extracted expr = %s, want %s", extracted, expr)
	}
	reparsed, err := egraph.ParseLoopRegion(extracted)
	if err != nil {
		t.Fatalf("ParseLoopRegion(extracted): %v", err)
	}
	if reparsed.Hi.Op != "K" || len(reparsed.Init) != 2 || len(reparsed.Continue) != 2 {
		t.Fatalf("reparsed loop mismatch: %+v", reparsed)
	}
}

func TestLoopRegionAddForAndRejectMalformed(t *testing.T) {
	g := egraph.New()
	iv := g.Add(egraph.NewLeaf("k"))
	lo := g.Add(egraph.NewLeaf(0))
	hi := g.Add(egraph.NewLeaf("K"))
	step := g.Add(egraph.NewLeaf(16))
	acc0 := g.Add(egraph.NewLeaf("acc0"))
	tok0 := g.Add(egraph.NewLeaf("tok0"))
	acc1 := g.Add(egraph.NewNode("addf", acc0, g.Add(egraph.NewLeaf("x"))))
	tok1 := g.Add(egraph.NewLeaf("tok1"))
	body := g.Add(egraph.NewContinueNode(acc1, tok1))

	forID, err := egraph.AddFor(g, iv, lo, hi, step, []egraph.Id{acc0, tok0}, body)
	if err != nil {
		t.Fatalf("AddFor: %v", err)
	}
	extracted, _, err := egraph.ExtractBest(g, forID, egraph.AstSizeCost{})
	if err != nil {
		t.Fatalf("ExtractBest: %v", err)
	}
	lr, err := egraph.ParseLoopRegion(extracted)
	if err != nil {
		t.Fatalf("ParseLoopRegion: %v", err)
	}
	if lr.Hi.Op != "K" || len(lr.Init) != 2 || len(lr.Continue) != 2 {
		t.Fatalf("unexpected LoopRegion: %+v", lr)
	}

	// Arity mismatch between init (2) and continue (1) must be rejected.
	bad := egraph.NewForExpr(
		egraph.NewLeafNode("k"),
		egraph.NewLeafNode(0),
		egraph.NewLeafNode("K"),
		egraph.NewLeafNode(16),
		[]*egraph.Expr{egraph.NewLeafNode("acc0"), egraph.NewLeafNode("tok0")},
		egraph.NewContinueExpr(egraph.NewLeafNode("acc1")),
	)
	if _, err := egraph.ParseLoopRegion(bad); err == nil {
		t.Fatal("ParseLoopRegion accepted mismatched init/continue arity")
	}
	if _, err := egraph.AddLoopExpr(g, bad); err == nil {
		t.Fatal("AddLoopExpr accepted mismatched init/continue arity")
	}

	// Non-continue body must be rejected.
	noCont := egraph.NewForExpr(
		egraph.NewLeafNode("k"),
		egraph.NewLeafNode(0),
		egraph.NewLeafNode("K"),
		egraph.NewLeafNode(16),
		[]*egraph.Expr{egraph.NewLeafNode("acc0")},
		egraph.NewLeafNode("acc1"),
	)
	if _, err := egraph.ParseLoopRegion(noCont); err == nil {
		t.Fatal("ParseLoopRegion accepted body without continue")
	}
}

func TestLoopRegionLegalAdapter(t *testing.T) {
	g := egraph.New()
	adapter := egraph.NewLegalAdapter(g)

	shape, err := cudashape.New(16, 64)
	if err != nil {
		t.Fatal(err)
	}
	accMeta := egraph.TypedMetadata{
		Shape:     shape,
		DType:     cudair.Float32,
		Layout:    cudashape.LayoutRowMajor,
		Effect:    cudair.EffectReadOnly,
		Alignment: 16,
	}
	tokMeta := egraph.TypedMetadata{
		DType:  cudair.Int64,
		Effect: cudair.EffectReadOnly,
	}

	iv := g.Add(egraph.NewLeaf("k"))
	lo := g.Add(egraph.NewLeaf(0))
	hi := g.Add(egraph.NewLeaf("K"))
	step := g.Add(egraph.NewLeaf(32))
	acc0 := g.Add(egraph.NewLeaf("acc0"))
	tok0 := g.Add(egraph.NewLeaf("tok0"))
	acc1 := g.Add(egraph.NewLeaf("acc1"))
	tok1 := g.Add(egraph.NewLeaf("tok1"))

	for _, pair := range []struct {
		id   egraph.Id
		meta egraph.TypedMetadata
	}{
		{acc0, accMeta}, {acc1, accMeta},
		{tok0, tokMeta}, {tok1, tokMeta},
	} {
		if err := adapter.SetMetadata(pair.id, pair.meta); err != nil {
			t.Fatalf("SetMetadata: %v", err)
		}
	}

	if err := egraph.CheckLoopRegionLegality(adapter, []egraph.Id{acc0, tok0}, []egraph.Id{acc1, tok1}); err != nil {
		t.Fatalf("CheckLoopRegionLegality(matching): %v", err)
	}

	// Mismatched dtype on carried value must fail legality check.
	badAcc := g.Add(egraph.NewLeaf("acc_fp16"))
	badMeta := accMeta
	badMeta.DType = cudair.Float16
	if err := adapter.SetMetadata(badAcc, badMeta); err != nil {
		t.Fatalf("SetMetadata(badAcc): %v", err)
	}
	if err := egraph.CheckLoopRegionLegality(adapter, []egraph.Id{acc0, tok0}, []egraph.Id{badAcc, tok1}); !errors.Is(err, egraph.ErrIncompatibleDType) {
		t.Fatalf("CheckLoopRegionLegality(mismatched dtype) = %v, want ErrIncompatibleDType", err)
	}

	// Equivalent loop e-classes merge cleanly under LegalUnion.
	body1 := g.Add(egraph.NewContinueNode(acc1, tok1))
	body2 := g.Add(egraph.NewContinueNode(g.Add(egraph.NewLeaf("acc2")), tok1))
	for1, err := egraph.AddFor(g, iv, lo, hi, step, []egraph.Id{acc0, tok0}, body1)
	if err != nil {
		t.Fatal(err)
	}
	for2, err := egraph.AddFor(g, iv, lo, hi, step, []egraph.Id{acc0, tok0}, body2)
	if err != nil {
		t.Fatal(err)
	}
	if err := adapter.SetMetadata(for1, accMeta); err != nil {
		t.Fatal(err)
	}
	if err := adapter.SetMetadata(for2, accMeta); err != nil {
		t.Fatal(err)
	}
	if _, merged, err := adapter.LegalUnion(for1, for2); err != nil || !merged {
		t.Fatalf("LegalUnion(for1, for2) = merged:%v err:%v, want merged:true err:nil", merged, err)
	}
}

func TestGenerateDeclarativeTileLoopRegionsLargeAndRuntimeK(t *testing.T) {
	shapes := []struct {
		name  string
		shape egraph.TileNormalizedProjection
	}{
		{"PL20_K1920", egraph.TileNormalizedProjection{M: 4, N: 64, K: 1920}},
		{"PL20_K3840", egraph.TileNormalizedProjection{M: 4, N: 64, K: 3840}},
		{"PL20_K7680", egraph.TileNormalizedProjection{M: 4, N: 64, K: 7680}},
		{"PL20_K14336", egraph.TileNormalizedProjection{M: 4, N: 64, K: 14336}},
		{"RuntimeK", egraph.TileNormalizedProjection{M: 4, N: 64, RuntimeK: true}},
	}
	for _, op := range []string{"tile_rmsnorm_proj", "tile_rmsnorm_qkv", "tile_rmsnorm_qkv_split"} {
		for _, tc := range shapes {
			t.Run(op+"/"+tc.name, func(t *testing.T) {
				expr := normalizedFixture(op, tc.shape)
				src, err := egraph.GenerateDeclarativeTile(expr, egraph.CodegenOptions{KernelName: "pl20_" + tc.name})
				if err != nil {
					t.Fatalf("GenerateDeclarativeTile: %v", err)
				}
				if !strings.Contains(src, "ct::irange(") {
					t.Fatalf("expected loop region (ct::irange) in generated source:\n%s", src)
				}
				// Source must stay O(1) in K, never statically unrolling 14336 iterations.
				if len(src) > 16*1024 {
					t.Fatalf("generated source too large (%d bytes); appears statically unrolled", len(src))
				}
				if tc.shape.RuntimeK && !strings.Contains(src, "long long K") {
					t.Fatalf("RuntimeK source missing runtime K parameter:\n%s", src)
				}
			})
		}
	}
}
