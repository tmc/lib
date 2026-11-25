package lower

import (
	"bytes"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

func opIndex(ops []*tileir.Operation, opCode string) int {
	for i, op := range ops {
		if op.OpCode == opCode {
			return i
		}
	}
	return -1
}

func lastOpIndex(ops []*tileir.Operation, opCode string) int {
	for i := len(ops) - 1; i >= 0; i-- {
		if ops[i].OpCode == opCode {
			return i
		}
	}
	return -1
}

func verifyTileIRRoundTrip(t *testing.T, mod *tileir.Module) []byte {
	t.Helper()
	if err := mod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	if errs := mod.VerifyShapes(); len(errs) != 0 {
		t.Fatalf("VerifyShapes: %v", errs)
	}
	code, err := mod.EncodeBytecode()
	if err != nil {
		t.Fatalf("EncodeBytecode: %v\n%s", err, mod)
	}
	parsed, err := tileir.ParseString(mod.String())
	if err != nil {
		t.Fatalf("ParseString: %v\n%s", err, mod)
	}
	parsed.Producer = mod.Producer
	again, err := parsed.EncodeBytecode()
	if err != nil || !bytes.Equal(again, code) {
		t.Fatalf("printed module parses to different bytecode: err=%v (got %d bytes, want %d bytes)", err, len(again), len(code))
	}
	dec, err := tileir.DecodeBytecodeBytes(code)
	if err != nil {
		t.Fatalf("DecodeBytecodeBytes: %v", err)
	}
	if len(dec.Functions) == 0 || dec.Functions[0].BodyDecodeError != nil {
		t.Fatalf("decoded body error: %v", dec.Functions[0].BodyDecodeError)
	}
	reenc, err := dec.ToModule().EncodeBytecode()
	if err != nil || !bytes.Equal(reenc, code) {
		t.Fatalf("decoded module re-encodes differently: err=%v", err)
	}
	return code
}

func TestLowerMatmulPDL(t *testing.T) {
	t.Run("producer_trigger_after_store", func(t *testing.T) {
		m := Matmul{
			Name:       "pdl_prod_mm",
			M:          16,
			N:          64,
			K:          32,
			PDLTrigger: true,
		}
		mod, err := LowerMatmul(m)
		if err != nil {
			t.Fatalf("LowerMatmul: %v", err)
		}
		verifyTileIRRoundTrip(t, mod)

		ops := mod.Functions[0].Operations
		storeIdx := lastOpIndex(ops, "cuda_tile.store_view_tko")
		trigIdx := opIndex(ops, "cuda_tile.gdc_launch_dependents_tko")
		retIdx := opIndex(ops, "cuda_tile.return")
		if storeIdx < 0 || trigIdx < 0 || retIdx < 0 {
			t.Fatalf("missing expected ops: store=%d trig=%d ret=%d\n%s", storeIdx, trigIdx, retIdx, mod)
		}
		if !(storeIdx < trigIdx && trigIdx < retIdx) {
			t.Fatalf("op ordering invalid: store=%d, trigger=%d, return=%d", storeIdx, trigIdx, retIdx)
		}

		// Verify numerical correctness via Tile IR interpreter.
		a, b := matmulInputs(m, 41)
		got, err := evalMatmul(mod, m, a, b)
		if err != nil {
			t.Fatalf("evalMatmul: %v", err)
		}
		if _, err := compareMatmul(m, a, b, got); err != nil {
			t.Fatalf("compareMatmul: %v", err)
		}
	})

	t.Run("consumer_wait_after_preamble_before_dep_load", func(t *testing.T) {
		m := Matmul{
			Name:    "pdl_cons_mm",
			M:       16,
			N:       64,
			K:       64,
			PDLWait: true,
		}
		mod, err := LowerMatmul(m)
		if err != nil {
			t.Fatalf("LowerMatmul: %v", err)
		}
		verifyTileIRRoundTrip(t, mod)

		ops := mod.Functions[0].Operations
		viewIdx := lastOpIndex(ops, "cuda_tile.make_partition_view")
		waitIdx := opIndex(ops, "cuda_tile.gdc_wait_tko")
		forIdx := opIndex(ops, "cuda_tile.for")
		if viewIdx < 0 || waitIdx < 0 || forIdx < 0 {
			t.Fatalf("missing expected ops: view=%d wait=%d for=%d\n%s", viewIdx, waitIdx, forIdx, mod)
		}
		if !(viewIdx < waitIdx && waitIdx < forIdx) {
			t.Fatalf("op ordering invalid: last make_partition_view=%d, gdc_wait_tko=%d, for=%d", viewIdx, waitIdx, forIdx)
		}

		// Verify numerical correctness via Tile IR interpreter.
		a, b := matmulInputs(m, 42)
		got, err := evalMatmul(mod, m, a, b)
		if err != nil {
			t.Fatalf("evalMatmul: %v", err)
		}
		if _, err := compareMatmul(m, a, b, got); err != nil {
			t.Fatalf("compareMatmul: %v", err)
		}
	})
}

func TestLowerNormalizedProjectionPDL(t *testing.T) {
	makeExpr := func(wait, trigger bool) *egraph.Expr {
		e := egraph.NewNodeExpr("tile_rmsnorm_proj",
			egraph.NewLeafNode("X"),
			egraph.NewLeafNode("W_norm"),
			egraph.NewLeafNode("eps"),
			egraph.NewLeafNode("W_proj"),
		)
		e.Data = egraph.TileNormalizedProjection{
			M:          4,
			N:          32,
			K:          16,
			PDLWait:    wait,
			PDLTrigger: trigger,
		}
		return e
	}

	t.Run("producer_trigger", func(t *testing.T) {
		mod, err := LowerNormalizedProjection(makeExpr(false, true), "pdl_norm_prod")
		if err != nil {
			t.Fatalf("LowerNormalizedProjection: %v", err)
		}
		verifyTileIRRoundTrip(t, mod)
		ops := mod.Functions[0].Operations
		storeIdx := lastOpIndex(ops, "cuda_tile.store_ptr_tko")
		trigIdx := opIndex(ops, "cuda_tile.gdc_launch_dependents_tko")
		retIdx := opIndex(ops, "cuda_tile.return")
		if !(storeIdx >= 0 && storeIdx < trigIdx && trigIdx < retIdx) {
			t.Fatalf("invalid op order: store=%d trig=%d ret=%d", storeIdx, trigIdx, retIdx)
		}
	})

	t.Run("consumer_wait", func(t *testing.T) {
		mod, err := LowerNormalizedProjection(makeExpr(true, false), "pdl_norm_cons")
		if err != nil {
			t.Fatalf("LowerNormalizedProjection: %v", err)
		}
		verifyTileIRRoundTrip(t, mod)
		ops := mod.Functions[0].Operations
		waitIdx := opIndex(ops, "cuda_tile.gdc_wait_tko")
		forIdx := opIndex(ops, "cuda_tile.for")
		if !(waitIdx > 0 && waitIdx < forIdx) {
			t.Fatalf("invalid op order: wait=%d for=%d", waitIdx, forIdx)
		}
	})
}

func TestLowerPDLChain(t *testing.T) {
	prodMM := &Matmul{Name: "chain_prod", M: 16, N: 64, K: 32}
	consMM := &Matmul{Name: "chain_cons", M: 16, N: 32, K: 64}

	t.Run("rejects_empty_dep_tensors", func(t *testing.T) {
		_, err := LowerPDLChain(
			PDLTileStage{Matmul: prodMM},
			PDLTileStage{Matmul: consMM},
			egraph.PDLEdgeSpec{PreambleWork: true, BatchM: 16},
		)
		if err == nil || !strings.Contains(err.Error(), "dep_tensor") {
			t.Fatalf("LowerPDLChain(empty dep_tensors) = %v, want dep_tensor error", err)
		}
	})

	t.Run("rejects_m_over_256", func(t *testing.T) {
		_, err := LowerPDLChain(
			PDLTileStage{Matmul: prodMM},
			PDLTileStage{Matmul: consMM},
			egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, BatchM: 257},
		)
		if err == nil || !strings.Contains(err.Error(), "256") {
			t.Fatalf("LowerPDLChain(M=257) = %v, want MaxM 256 error", err)
		}
	})

	t.Run("matmul_to_matmul_chain_roundtrip_and_eval", func(t *testing.T) {
		edge := egraph.PDLEdgeSpec{
			DepTensors:   []string{"act"},
			PreambleWork: true,
			BatchM:       16,
		}
		chain, err := LowerPDLChain(
			PDLTileStage{Matmul: prodMM, Args: []string{"act", "x", "w1"}},
			PDLTileStage{Matmul: consMM, Args: []string{"out", "act", "w2"}},
			edge,
		)
		if err != nil {
			t.Fatalf("LowerPDLChain: %v", err)
		}

		// Verify bytecode & round-trip for both producer and consumer.
		prodCode := verifyTileIRRoundTrip(t, chain.Producer.Module)
		consCode := verifyTileIRRoundTrip(t, chain.Consumer.Module)
		if !bytes.Equal(chain.Producer.Bytecode, prodCode) {
			t.Errorf("Producer.Bytecode does not match re-encoded module")
		}
		if !bytes.Equal(chain.Consumer.Bytecode, consCode) {
			t.Errorf("Consumer.Bytecode does not match re-encoded module")
		}

		// Verify gdc ops are present in decoded bytecode.
		prodDec, err := tileir.DecodeBytecodeBytes(chain.Producer.Bytecode)
		if err != nil {
			t.Fatal(err)
		}
		if opCount(prodDec.ToModule().Functions[0].Operations, "cuda_tile.gdc_launch_dependents_tko", false) != 1 {
			t.Errorf("producer decoded bytecode missing cuda_tile.gdc_launch_dependents_tko")
		}
		consDec, err := tileir.DecodeBytecodeBytes(chain.Consumer.Bytecode)
		if err != nil {
			t.Fatal(err)
		}
		if opCount(consDec.ToModule().Functions[0].Operations, "cuda_tile.gdc_wait_tko", false) != 1 {
			t.Errorf("consumer decoded bytecode missing cuda_tile.gdc_wait_tko")
		}

		// Verify PDLStageDesc metadata.
		if len(chain.Stages) != 2 {
			t.Fatalf("len(Stages) = %d, want 2", len(chain.Stages))
		}
		if chain.Stages[0].WaitStage != 0 || chain.Stages[0].TriggerStage != 1 {
			t.Errorf("producer stage sync = (wait=%d, trig=%d), want (0, 1)", chain.Stages[0].WaitStage, chain.Stages[0].TriggerStage)
		}
		if chain.Stages[1].WaitStage != 1 || chain.Stages[1].TriggerStage != 0 {
			t.Errorf("consumer stage sync = (wait=%d, trig=%d), want (1, 0)", chain.Stages[1].WaitStage, chain.Stages[1].TriggerStage)
		}
		wantAttr := "cudaLaunchAttributeProgrammaticStreamSerialization"
		if chain.Producer.LaunchAttribute != wantAttr || chain.Consumer.LaunchAttribute != wantAttr {
			t.Errorf("LaunchAttribute = (%q, %q), want %q", chain.Producer.LaunchAttribute, chain.Consumer.LaunchAttribute, wantAttr)
		}

		// End-to-end numerical evaluation: act = X * W1, out = act * W2.
		x, w1 := matmulInputs(*prodMM, 101)
		_, w2 := matmulInputs(*consMM, 102)
		act, err := evalMatmul(chain.Producer.Module, *prodMM, x, w1)
		if err != nil {
			t.Fatalf("eval producer: %v", err)
		}
		out, err := evalMatmul(chain.Consumer.Module, *consMM, act, w2)
		if err != nil {
			t.Fatalf("eval consumer: %v", err)
		}
		if _, err := compareMatmul(*consMM, act, w2, out); err != nil {
			t.Fatalf("compare consumer output: %v", err)
		}
	})

	t.Run("projection_to_matmul_chain", func(t *testing.T) {
		projExpr := egraph.NewNodeExpr("tile_rmsnorm_proj",
			egraph.NewLeafNode("X"),
			egraph.NewLeafNode("W_norm"),
			egraph.NewLeafNode("eps"),
			egraph.NewLeafNode("W_proj"),
		)
		projExpr.Data = egraph.TileNormalizedProjection{M: 16, N: 64, K: 32}

		chain, err := LowerPDLChain(
			PDLTileStage{Name: "norm_proj_prod", Projection: projExpr},
			PDLTileStage{Matmul: consMM},
			egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, BatchM: 16},
		)
		if err != nil {
			t.Fatalf("LowerPDLChain(proj->matmul): %v", err)
		}
		verifyTileIRRoundTrip(t, chain.Producer.Module)
		verifyTileIRRoundTrip(t, chain.Consumer.Module)
		if opCount(chain.Producer.Module.Functions[0].Operations, "cuda_tile.gdc_launch_dependents_tko", false) != 1 {
			t.Errorf("producer missing gdc_launch_dependents_tko")
		}
		if opCount(chain.Consumer.Module.Functions[0].Operations, "cuda_tile.gdc_wait_tko", false) != 1 {
			t.Errorf("consumer missing gdc_wait_tko")
		}
	})

	t.Run("raw_module_injection_chain", func(t *testing.T) {
		makeCopyMod := func(name string) *tileir.Module {
			var b tilebuild.Builder
			ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
			tok := b.MakeToken()
			v, tok := b.LoadOf(tileir.Float32, "%in", tok, nil)
			b.Store("%out", v, tok)
			b.Return()
			return &tileir.Module{
				Name: name + "_mod",
				Functions: []*tileir.Function{{
					Name:  name,
					Entry: true,
					Params: []*tileir.Param{
						tilebuild.Param("%out", ptr),
						tilebuild.Param("%in", ptr),
					},
					Operations: b.Ops(),
				}},
			}
		}

		chain, err := LowerPDLChain(
			PDLTileStage{Module: makeCopyMod("raw_prod"), Grid: [3]int{1, 1, 1}},
			PDLTileStage{Module: makeCopyMod("raw_cons"), Grid: [3]int{1, 1, 1}},
			egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, BatchM: 1},
		)
		if err != nil {
			t.Fatalf("LowerPDLChain(raw modules): %v", err)
		}
		verifyTileIRRoundTrip(t, chain.Producer.Module)
		verifyTileIRRoundTrip(t, chain.Consumer.Module)

		prodOps := chain.Producer.Module.Functions[0].Operations
		if !(lastOpIndex(prodOps, "cuda_tile.store_ptr_tko") < opIndex(prodOps, "cuda_tile.gdc_launch_dependents_tko")) {
			t.Errorf("raw producer trigger not after store:\n%s", chain.Producer.Module)
		}
		consOps := chain.Consumer.Module.Functions[0].Operations
		if !(opIndex(consOps, "cuda_tile.gdc_wait_tko") < opIndex(consOps, "cuda_tile.load_ptr_tko")) {
			t.Errorf("raw consumer wait not before load:\n%s", chain.Consumer.Module)
		}
	})
}

func TestInjectPDLWaitBeforeWriteAndControl(t *testing.T) {
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	ptrI32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Int32))
	i1Scalar := tileir.NewTile(nil, tileir.Int1)

	tests := []struct {
		name     string
		buildMod func() *tileir.Module
		firstOp  string
	}{
		{
			name:    "store_before_load",
			firstOp: "cuda_tile.store_ptr_tko",
			buildMod: func() *tileir.Module {
				var b tilebuild.Builder
				tok := b.MakeToken()
				zero := b.ConstF32("zero", 0, nil)
				tok = b.Store("%out", zero, tok)
				v, tok := b.LoadOf(tileir.Float32, "%in", tok, nil)
				b.Store("%out", v, tok)
				b.Return()
				return &tileir.Module{
					Name: "store_first_mod",
					Functions: []*tileir.Function{{
						Name:       "store_first",
						Entry:      true,
						Params:     []*tileir.Param{tilebuild.Param("%out", ptrF32), tilebuild.Param("%in", ptrF32)},
						Operations: b.Ops(),
					}},
				}
			},
		},
		{
			name:    "atomic_before_load",
			firstOp: "cuda_tile.atomic_rmw_tko",
			buildMod: func() *tileir.Module {
				var b tilebuild.Builder
				tok := b.MakeToken()
				one := b.ConstI32("one", 1, nil)
				_, tok = b.AtomicRMW(tilebuild.Ordering{Semantics: "acq_rel", Scope: "device"}, "add", tileir.Int32, "%sem", one, "", tok, nil)
				v, tok := b.LoadOf(tileir.Float32, "%in", tok, nil)
				b.Store("%out", v, tok)
				b.Return()
				return &tileir.Module{
					Name: "atomic_first_mod",
					Functions: []*tileir.Function{{
						Name:  "atomic_first",
						Entry: true,
						Params: []*tileir.Param{
							tilebuild.Param("%out", ptrF32),
							tilebuild.Param("%in", ptrF32),
							tilebuild.Param("%sem", ptrI32),
						},
						Operations: b.Ops(),
					}},
				}
			},
		},
		{
			name:    "if_before_load",
			firstOp: "cuda_tile.if",
			buildMod: func() *tileir.Module {
				var b tilebuild.Builder
				tok := b.MakeToken()
				cond := b.CmpI("equal", b.ConstI32("a", 1, nil), b.ConstI32("b", 1, nil), false, nil)
				_ = i1Scalar
				tok = b.If(cond, []tileir.Type{tileir.Token}, func() {
					t1 := b.Store("%out", b.ConstF32("z", 0, nil), tok)
					b.Yield(t1)
				}, func() {
					b.Yield(tok)
				})[0]
				v, tok := b.LoadOf(tileir.Float32, "%in", tok, nil)
				b.Store("%out", v, tok)
				b.Return()
				return &tileir.Module{
					Name: "if_first_mod",
					Functions: []*tileir.Function{{
						Name:       "if_first",
						Entry:      true,
						Params:     []*tileir.Param{tilebuild.Param("%out", ptrF32), tilebuild.Param("%in", ptrF32)},
						Operations: b.Ops(),
					}},
				}
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			injected, err := InjectPDLWait(tc.buildMod())
			if err != nil {
				t.Fatalf("InjectPDLWait: %v", err)
			}
			ops := injected.Functions[0].Operations
			waitIdx := opIndex(ops, "cuda_tile.gdc_wait_tko")
			firstIdx := opIndex(ops, tc.firstOp)
			if waitIdx < 0 || firstIdx < 0 || !(waitIdx < firstIdx) {
				t.Fatalf("expected gdc_wait_tko (%d) before %s (%d):\n%s", waitIdx, tc.firstOp, firstIdx, injected)
			}
			verifyTileIRRoundTrip(t, injected)
		})
	}
}

func TestInjectPDLWaitOrdersBothTokenChains(t *testing.T) {
	var b tilebuild.Builder
	first := b.MakeToken()
	b.LoadOf(tileir.Float32, "%in", first, nil)
	second := b.MakeToken()
	b.LoadOf(tileir.Float32, "%in", second, nil)
	b.Return()
	mod := &tileir.Module{Name: "chains", Functions: []*tileir.Function{{
		Name: "chains", Entry: true, Operations: b.Ops(),
		Params: []*tileir.Param{tilebuild.Param("%in", tileir.NewTile(nil, tileir.NewPointer(tileir.Float32)))},
	}}}
	got, err := InjectPDLWait(mod)
	if err != nil {
		t.Fatal(err)
	}
	var wait string
	loads := 0
	for _, op := range got.Functions[0].Operations {
		switch op.OpCode {
		case "cuda_tile.gdc_wait_tko":
			wait = op.Results[0]
		case "cuda_tile.load_ptr_tko":
			loads++
			if wait == "" || !slices.Contains(op.Operands, wait) {
				t.Fatalf("load %d bypasses wait: %v", loads, op.Operands)
			}
		}
	}
	if loads != 2 {
		t.Fatalf("got %d loads, want 2", loads)
	}
}
