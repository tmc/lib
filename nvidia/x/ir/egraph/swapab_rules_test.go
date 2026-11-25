package egraph

import "testing"

func TestSwapABEligible(t *testing.T) {
	tests := []struct {
		m, n int
		want bool
	}{
		{1, 960, true},
		{8, 960, true},
		{16, 1920, true},
		{32, 3840, true},
		{32, 32, false},
		{33, 960, false},
		{128, 960, false},
		{0, 960, false},
		{-1, 960, false},
	}
	for _, tc := range tests {
		if got := SwapABEligible(tc.m, tc.n); got != tc.want {
			t.Errorf("SwapABEligible(%d, %d) = %v, want %v", tc.m, tc.n, got, tc.want)
		}
	}
}

func TestSwapABRulesBF16AndMXFP8(t *testing.T) {
	rules := SwapABRules()

	t.Run("bf16_matmul_bidirectional", func(t *testing.T) {
		g := New()
		a := g.Add(NewLeaf("A"))
		b := g.Add(NewLeaf("B"))
		mm := g.Add(NewNode("matmul", a, b))

		_, merges := Saturate(g, rules, 8)
		if merges == 0 {
			t.Fatalf("expected swap_ab rules to fire on (matmul A B)")
		}

		// Forward swapped form must live in the same e-class as (matmul A B).
		swappedPat := Pat(OpTranspose,
			Pat("matmul",
				Pat(OpTranspose, Pat("B")),
				Pat(OpTranspose, Pat("A")),
			),
		)
		matches := swappedPat.Search(g)
		if len(matches) == 0 {
			t.Fatalf("expected (transpose (matmul (transpose B) (transpose A))) after saturation")
		}
		foundSameClass := false
		for _, m := range matches {
			if g.Find(m.ClassID) == g.Find(mm) {
				foundSameClass = true
				break
			}
		}
		if !foundSameClass {
			t.Fatalf("swapped matmul not unified with original class %d", g.Find(mm))
		}
	})

	t.Run("bf16_matmul_reverse", func(t *testing.T) {
		g := New()
		a := g.Add(NewLeaf("A"))
		b := g.Add(NewLeaf("B"))
		aT, err := AddTranspose(g, a)
		if err != nil {
			t.Fatal(err)
		}
		bT, err := AddTranspose(g, b)
		if err != nil {
			t.Fatal(err)
		}
		inner := g.Add(NewNode("matmul", bT, aT))
		swapped, err := AddTranspose(g, inner)
		if err != nil {
			t.Fatal(err)
		}

		Saturate(g, rules, 8)

		origPat := Pat("matmul", Pat("A"), Pat("B"))
		matches := origPat.Search(g)
		if len(matches) == 0 {
			t.Fatalf("expected reverse swap_ab rule to recover (matmul A B)")
		}
		if g.Find(matches[0].ClassID) != g.Find(swapped) {
			t.Fatalf("recovered (matmul A B) class %d != swapped class %d", g.Find(matches[0].ClassID), g.Find(swapped))
		}
	})

	t.Run("mxfp8_scaled_matmul_preserves_scale_correspondence", func(t *testing.T) {
		g := New()
		a := g.Add(NewLeaf("A_e4m3"))
		b := g.Add(NewLeaf("B_e4m3"))
		sa := g.Add(NewLeaf("SA_ue8m0"))
		sb := g.Add(NewLeaf("SB_ue8m0"))
		smm, err := AddScaledMatmul(g, a, b, sa, sb)
		if err != nil {
			t.Fatal(err)
		}

		_, merges := Saturate(g, rules, 8)
		if merges == 0 {
			t.Fatalf("expected swap_ab_scaled_matmul_fwd to fire")
		}

		// B^T must pair with SB^T, and A^T must pair with SA^T.
		wantPat := Pat(OpTranspose,
			Pat(OpScaledMatmul,
				Pat(OpTranspose, Pat("B_e4m3")),
				Pat(OpTranspose, Pat("A_e4m3")),
				Pat(OpTranspose, Pat("SB_ue8m0")),
				Pat(OpTranspose, Pat("SA_ue8m0")),
			),
		)
		matches := wantPat.Search(g)
		if len(matches) == 0 {
			t.Fatalf("expected swapped scaled_matmul with (B^T, A^T, SB^T, SA^T)")
		}
		if g.Find(matches[0].ClassID) != g.Find(smm) {
			t.Fatalf("swapped scaled_matmul class %d != original class %d", g.Find(matches[0].ClassID), g.Find(smm))
		}

		// Verify mismatched scale pairing (B^T with SA^T) is NEVER produced.
		badPat := Pat(OpTranspose,
			Pat(OpScaledMatmul,
				Pat(OpTranspose, Pat("B_e4m3")),
				Pat(OpTranspose, Pat("A_e4m3")),
				Pat(OpTranspose, Pat("SA_ue8m0")),
				Pat(OpTranspose, Pat("SB_ue8m0")),
			),
		)
		if len(badPat.Search(g)) != 0 {
			t.Fatalf("swap_ab must never mispair B^T with SA^T")
		}
	})

	t.Run("tile_mma_view_nk_elides_b_transpose", func(t *testing.T) {
		g := New()
		x := g.Add(NewLeaf("x"))
		w := g.Add(NewLeaf("w"))
		lv, err := AddLayoutView(g, w, LayoutNK)
		if err != nil {
			t.Fatal(err)
		}
		mm := g.Add(NewNode("matmul", x, lv))

		allRules := append(append([]*Rewrite(nil), LayoutViewRules()...), rules...)
		Saturate(g, allRules, 8)

		wantPat := Pat(OpTranspose,
			Pat(OpTileMMAView,
				Pat(OpMakeTensorView, Pat("w")),
				Pat(OpMakeTensorView, Pat("x"), Pat(":transpose"), Pat("true")),
			),
		)
		matches := wantPat.Search(g)
		if len(matches) == 0 {
			t.Fatalf("expected Swap-AB tile_mma_view with contiguous B and transposed A")
		}
		if g.Find(matches[0].ClassID) != g.Find(mm) {
			t.Fatalf("swapped tile_mma_view class %d != original class %d", g.Find(matches[0].ClassID), g.Find(mm))
		}
	})

	t.Run("constructors_validate_nil", func(t *testing.T) {
		if _, err := NewTransposeExpr(nil); err == nil {
			t.Error("NewTransposeExpr(nil) = nil, want error")
		}
		if _, err := AddTranspose(nil, 0); err == nil {
			t.Error("AddTranspose(nil, 0) = nil, want error")
		}
		if _, err := NewScaledMatmulExpr(nil, NewLeafNode("b"), NewLeafNode("sa"), NewLeafNode("sb")); err == nil {
			t.Error("NewScaledMatmulExpr(nil, ...) = nil, want error")
		}
		if _, err := AddScaledMatmul(nil, 0, 0, 0, 0); err == nil {
			t.Error("AddScaledMatmul(nil, ...) = nil, want error")
		}
	})
}
