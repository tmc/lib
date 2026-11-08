package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func TestDetectCheckpointLayoutDialects(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	tests := []struct {
		name            string
		dialect         CheckpointDialect
		tieEmbeddings   bool
		wantDialect     CheckpointDialect
		wantPrefix      string
		wantTied        bool
		wantFourNorm    bool
		wantNormCount   int
		wantQKNorm      bool
		wantGatedAttn   bool
		wantPackedQKV   bool
		wantFusedGateUp bool
		wantStacked3D   bool
		wantExpertBias  bool
	}{
		{
			name:            "standard_2norm_tied_embeddings",
			dialect:         DialectStandardHF,
			tieEmbeddings:   true,
			wantDialect:     DialectStandardHF,
			wantPrefix:      "model.layers.%d.",
			wantTied:        true,
			wantFourNorm:    false,
			wantNormCount:   2,
			wantQKNorm:      false,
			wantGatedAttn:   false,
			wantPackedQKV:   false,
			wantFusedGateUp: false,
			wantStacked3D:   false,
			wantExpertBias:  false,
		},
		{
			name:            "four_norm_qknorm_gated_attn_expert_bias",
			dialect:         DialectMegatron,
			tieEmbeddings:   false,
			wantDialect:     DialectMegatron,
			wantPrefix:      "transformer.h.%d.",
			wantTied:        false,
			wantFourNorm:    true,
			wantNormCount:   4,
			wantQKNorm:      true,
			wantGatedAttn:   true,
			wantPackedQKV:   false,
			wantFusedGateUp: false,
			wantStacked3D:   false,
			wantExpertBias:  true,
		},
		{
			name:            "packed_qkv_fused_gate_up",
			dialect:         DialectPackedQKV,
			tieEmbeddings:   false,
			wantDialect:     DialectPackedQKV,
			wantPrefix:      "model.layers.%d.",
			wantTied:        false,
			wantFourNorm:    false,
			wantNormCount:   2,
			wantQKNorm:      false,
			wantGatedAttn:   false,
			wantPackedQKV:   true,
			wantFusedGateUp: true,
			wantStacked3D:   false,
			wantExpertBias:  false,
		},
		{
			name:            "stacked_3d_experts",
			dialect:         DialectStacked3DExperts,
			tieEmbeddings:   false,
			wantDialect:     DialectStacked3DExperts,
			wantPrefix:      "model.layers.%d.",
			wantTied:        false,
			wantFourNorm:    false,
			wantNormCount:   2,
			wantQKNorm:      false,
			wantGatedAttn:   false,
			wantPackedQKV:   false,
			wantFusedGateUp: true,
			wantStacked3D:   true,
			wantExpertBias:  false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			clone := *topo
			clone.TieWordEmbeddings = tc.tieEmbeddings
			headers, err := SynthesizeDialectHeaders(&clone, tc.dialect)
			if err != nil {
				t.Fatalf("SynthesizeDialectHeaders(%s): %v", tc.dialect, err)
			}

			layout, err := DetectCheckpointLayout(headers)
			if err != nil {
				t.Fatalf("DetectCheckpointLayout: %v", err)
			}
			if layout.Dialect != tc.wantDialect {
				t.Errorf("Dialect = %q, want %q", layout.Dialect, tc.wantDialect)
			}
			if layout.LayerPrefixFmt != tc.wantPrefix {
				t.Errorf("LayerPrefixFmt = %q, want %q", layout.LayerPrefixFmt, tc.wantPrefix)
			}
			if layout.TiedEmbeddings != tc.wantTied {
				t.Errorf("TiedEmbeddings = %v, want %v", layout.TiedEmbeddings, tc.wantTied)
			}
			if layout.FourNorm != tc.wantFourNorm {
				t.Errorf("FourNorm = %v, want %v", layout.FourNorm, tc.wantFourNorm)
			}
			if layout.NormCountPerLayer != tc.wantNormCount {
				t.Errorf("NormCountPerLayer = %d, want %d", layout.NormCountPerLayer, tc.wantNormCount)
			}
			if layout.HasQKNorm != tc.wantQKNorm {
				t.Errorf("HasQKNorm = %v, want %v", layout.HasQKNorm, tc.wantQKNorm)
			}
			if layout.HasGatedAttn != tc.wantGatedAttn {
				t.Errorf("HasGatedAttn = %v, want %v", layout.HasGatedAttn, tc.wantGatedAttn)
			}
			if layout.HasPackedQKV != tc.wantPackedQKV {
				t.Errorf("HasPackedQKV = %v, want %v", layout.HasPackedQKV, tc.wantPackedQKV)
			}
			if layout.HasFusedGateUp != tc.wantFusedGateUp {
				t.Errorf("HasFusedGateUp = %v, want %v", layout.HasFusedGateUp, tc.wantFusedGateUp)
			}
			if layout.HasStacked3DExperts != tc.wantStacked3D {
				t.Errorf("HasStacked3DExperts = %v, want %v", layout.HasStacked3DExperts, tc.wantStacked3D)
			}
			if layout.HasRouterExpertBias != tc.wantExpertBias {
				t.Errorf("HasRouterExpertBias = %v, want %v", layout.HasRouterExpertBias, tc.wantExpertBias)
			}
			if !layout.HasBlockScales {
				t.Errorf("HasBlockScales = false, want true for MXFP8 topology")
			}
		})
	}
}

func TestResolveCanonicalBindingsAndEPSharding(t *testing.T) {
	baseTopo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	dialects := []struct {
		dialect CheckpointDialect
		tied    bool
	}{
		{DialectStandardHF, true},
		{DialectMegatron, false},
		{DialectPackedQKV, false},
		{DialectStacked3DExperts, false},
	}

	const epDegree = 4
	qDim := baseTopo.NumAttentionHeads * baseTopo.HeadDim
	kvDim := baseTopo.NumKeyValueHeads * baseTopo.HeadDim
	hDim := baseTopo.HiddenSize
	expInter := baseTopo.MoE.ExpertInterSize

	for _, dc := range dialects {
		for epRank := 0; epRank < epDegree; epRank++ {
			name := fmt.Sprintf("%s_ep%d_rank%d", dc.dialect, epDegree, epRank)
			t.Run(name, func(t *testing.T) {
				topo := *baseTopo
				topo.TieWordEmbeddings = dc.tied
				headers, err := SynthesizeDialectHeaders(&topo, dc.dialect)
				if err != nil {
					t.Fatalf("SynthesizeDialectHeaders: %v", err)
				}
				bindings, err := ResolveCanonicalBindings(&topo, headers, epRank, epDegree)
				if err != nil {
					t.Fatalf("ResolveCanonicalBindings: %v", err)
				}

				byCanonical := make(map[string]CanonicalTensorBinding, len(bindings))
				for _, b := range bindings {
					byCanonical[b.CanonicalName] = b
				}

				// Verify every non-scale tensor in ExpectedTensors is present in bindings.
				expected, err := topo.ExpectedTensors(epRank, epDegree)
				if err != nil {
					t.Fatalf("ExpectedTensors: %v", err)
				}
				for _, exp := range expected {
					if exp.IsScale {
						continue
					}
					b, ok := byCanonical[exp.Name]
					if !ok {
						t.Fatalf("missing canonical binding for expected tensor %q", exp.Name)
					}
					if b.ByteLength != exp.Bytes {
						t.Errorf("%s: ByteLength = %d, want %d", exp.Name, b.ByteLength, exp.Bytes)
					}
				}

				// Verify lm_head.weight binding (tied vs untied).
				lmHead, ok := byCanonical["lm_head.weight"]
				if !ok {
					t.Fatalf("missing canonical binding for lm_head.weight")
				}
				if dc.tied {
					if lmHead.SliceKind != SliceTiedAlias || lmHead.SourceName != "model.embed_tokens.weight" {
						t.Errorf("tied lm_head: got kind=%s src=%s, want SliceTiedAlias to model.embed_tokens.weight",
							lmHead.SliceKind, lmHead.SourceName)
					}
				} else {
					if lmHead.SliceKind != SliceDirect || lmHead.SourceName != "lm_head.weight" {
						t.Errorf("untied lm_head: got kind=%s src=%s, want SliceDirect to lm_head.weight",
							lmHead.SliceKind, lmHead.SourceName)
					}
				}

				// Check Q/K/V projection slicing on layer 0.
				qB := byCanonical["model.layers.0.self_attn.q_proj.weight"]
				kB := byCanonical["model.layers.0.self_attn.k_proj.weight"]
				vB := byCanonical["model.layers.0.self_attn.v_proj.weight"]
				if dc.dialect == DialectPackedQKV {
					if qB.SliceKind != SliceRowWindow || qB.RowOffset != 0 || qB.RowCount != qDim {
						t.Errorf("packed q_proj: got %+v", qB)
					}
					if kB.SliceKind != SliceRowWindow || kB.RowOffset != qDim || kB.RowCount != kvDim || kB.ByteOffset != int64(qDim*hDim) {
						t.Errorf("packed k_proj: got %+v", kB)
					}
					if vB.SliceKind != SliceRowWindow || vB.RowOffset != qDim+kvDim || vB.RowCount != kvDim || vB.ByteOffset != int64((qDim+kvDim)*hDim) {
						t.Errorf("packed v_proj: got %+v", vB)
					}
					if !vB.HasScale || vB.ScaleByteOffset != int64(qDim+kvDim)*int64(hDim/32) {
						t.Errorf("packed v_proj scale offset = %d, want %d", vB.ScaleByteOffset, int64(qDim+kvDim)*int64(hDim/32))
					}
				} else {
					if qB.SliceKind != SliceDirect || kB.SliceKind != SliceDirect || vB.SliceKind != SliceDirect {
						t.Errorf("expected SliceDirect for split QKV in dialect %s", dc.dialect)
					}
				}

				// Check 4-norm + QK-Norm + gated attn + expert_bias in Megatron dialect.
				if dc.dialect == DialectMegatron {
					for _, extra := range []string{
						"model.layers.0.self_attn.q_norm.weight",
						"model.layers.0.self_attn.k_norm.weight",
						"model.layers.0.self_attn.gate_proj.weight",
						"model.layers.0.pre_mlp_layernorm.weight",
						"model.layers.0.post_mlp_layernorm.weight",
						"model.layers.1.mlp.gate.expert_bias",
					} {
						if _, ok := byCanonical[extra]; !ok {
							t.Errorf("megatron dialect missing canonical binding %q", extra)
						}
					}
				}

				// Check EP sharding: rank epRank should only bind routed experts [epRank*2, epRank*2+1].
				wantExpStart := epRank * (topo.MoE.NumExperts / epDegree)
				wantExpEnd := (epRank + 1) * (topo.MoE.NumExperts / epDegree)
				for e := 0; e < topo.MoE.NumExperts; e++ {
					gateKey := fmt.Sprintf("model.layers.1.mlp.experts.%d.gate_proj.weight", e)
					upKey := fmt.Sprintf("model.layers.1.mlp.experts.%d.up_proj.weight", e)
					downKey := fmt.Sprintf("model.layers.1.mlp.experts.%d.down_proj.weight", e)
					gb, gOK := byCanonical[gateKey]
					ub, uOK := byCanonical[upKey]
					db, dOK := byCanonical[downKey]
					inRange := e >= wantExpStart && e < wantExpEnd
					if inRange && (!gOK || !uOK || !dOK) {
						t.Fatalf("missing routed expert %d bindings on epRank=%d", e, epRank)
					}
					if !inRange && (gOK || uOK || dOK) {
						t.Fatalf("unexpected routed expert %d bound on epRank=%d (want [%d, %d))", e, epRank, wantExpStart, wantExpEnd)
					}
					if !inRange {
						continue
					}

					if dc.dialect == DialectStacked3DExperts {
						wantGateOff := int64(e) * int64(2*expInter*hDim)
						wantUpOff := (int64(e)*int64(2*expInter) + int64(expInter)) * int64(hDim)
						wantDownOff := int64(e) * int64(hDim*expInter)
						if gb.SliceKind != SliceExpert3DRow || gb.ExpertIndex != e || gb.ByteOffset != wantGateOff {
							t.Errorf("3D expert %d gate_proj: got kind=%s exp=%d off=%d, want off=%d",
								e, gb.SliceKind, gb.ExpertIndex, gb.ByteOffset, wantGateOff)
						}
						if ub.SliceKind != SliceExpert3DRow || ub.ExpertIndex != e || ub.RowOffset != expInter || ub.ByteOffset != wantUpOff {
							t.Errorf("3D expert %d up_proj: got kind=%s exp=%d off=%d, want off=%d",
								e, ub.SliceKind, ub.ExpertIndex, ub.ByteOffset, wantUpOff)
						}
						if db.SliceKind != SliceExpert3D || db.ExpertIndex != e || db.ByteOffset != wantDownOff {
							t.Errorf("3D expert %d down_proj: got kind=%s exp=%d off=%d, want off=%d",
								e, db.SliceKind, db.ExpertIndex, db.ByteOffset, wantDownOff)
						}
						wantUpScaleOff := (int64(e)*int64(2*expInter) + int64(expInter)) * int64(hDim/32)
						if !ub.HasScale || ub.ScaleByteOffset != wantUpScaleOff {
							t.Errorf("3D expert %d up_proj scale off=%d, want %d", e, ub.ScaleByteOffset, wantUpScaleOff)
						}
					}
				}
			})
		}
	}
}

func TestSplitPackedQKVAnd3DExperts(t *testing.T) {
	const (
		qRows    = 16
		kvRows   = 4
		interRow = 8
		numExp   = 4
		cols     = 64
		scCols   = cols / 32
	)

	for _, dt := range []DType{DTypeBF16, DTypeMXFP8} {
		t.Run(string(dt), func(t *testing.T) {
			// 1. Test SplitPackedQKV.
			qkvRows := qRows + 2*kvRows
			packedQKV := makeTestBuffer(dt, qkvRows, cols)
			q, k, v, err := SplitPackedQKV(packedQKV, qRows, kvRows, cols)
			if err != nil {
				t.Fatalf("SplitPackedQKV(%s): %v", dt, err)
			}
			verifyRowsMatch(t, packedQKV, q, 0, qRows, cols)
			verifyRowsMatch(t, packedQKV, k, qRows, kvRows, cols)
			verifyRowsMatch(t, packedQKV, v, qRows+kvRows, kvRows, cols)

			// 2. Test SplitFusedGateUp.
			fusedGU := makeTestBuffer(dt, 2*interRow, cols)
			gate, up, err := SplitFusedGateUp(fusedGU, interRow, cols)
			if err != nil {
				t.Fatalf("SplitFusedGateUp(%s): %v", dt, err)
			}
			verifyRowsMatch(t, fusedGU, gate, 0, interRow, cols)
			verifyRowsMatch(t, fusedGU, up, interRow, interRow, cols)

			// 3. Test Unstack3DExpertTensor + SplitFusedGateUp per expert.
			rowsPerExp := 2 * interRow
			stacked := makeTestBuffer(dt, numExp*rowsPerExp, cols)
			stacked.Shape = []int{numExp, rowsPerExp, cols}
			if dt == DTypeMXFP8 {
				stacked.ScaleShape = []int{numExp, rowsPerExp, scCols}
			}

			experts, err := Unstack3DExpertTensor(stacked)
			if err != nil {
				t.Fatalf("Unstack3DExpertTensor(%s): %v", dt, err)
			}
			if len(experts) != numExp {
				t.Fatalf("len(experts) = %d, want %d", len(experts), numExp)
			}
			for e, expBuf := range experts {
				verifyRowsMatch(t, stacked, expBuf, e*rowsPerExp, rowsPerExp, cols)
				eGate, eUp, err := SplitFusedGateUp(expBuf, interRow, cols)
				if err != nil {
					t.Fatalf("expert %d SplitFusedGateUp: %v", e, err)
				}
				verifyRowsMatch(t, stacked, eGate, e*rowsPerExp, interRow, cols)
				verifyRowsMatch(t, stacked, eUp, e*rowsPerExp+interRow, interRow, cols)
			}
		})
	}
}

func makeTestBuffer(dt DType, rows, cols int) TensorBuffer {
	n := rows * cols
	if dt == DTypeBF16 {
		bf := make([]uint16, n)
		for i := range bf {
			bf[i] = uint16((i*37 + 11) & 0xFFFF)
		}
		return TensorBuffer{
			DType: DTypeBF16,
			Shape: []int{rows, cols},
			BF16:  bf,
		}
	}
	fp8 := make([]uint8, n)
	for i := range fp8 {
		fp8[i] = uint8((i*29 + 7) & 0xFF)
	}
	scCols := cols / 32
	scales := make([]uint8, rows*scCols)
	for i := range scales {
		scales[i] = uint8(120 + (i % 15))
	}
	return TensorBuffer{
		DType:      DTypeMXFP8,
		Shape:      []int{rows, cols},
		FP8:        fp8,
		Scales:     scales,
		ScaleShape: []int{rows, scCols},
	}
}

func verifyRowsMatch(t *testing.T, parent, child TensorBuffer, rowOff, rowCount, cols int) {
	t.Helper()
	if len(child.Shape) != 2 || child.Shape[0] != rowCount || child.Shape[1] != cols {
		t.Fatalf("child shape = %v, want [%d, %d]", child.Shape, rowCount, cols)
	}
	elemStart := rowOff * cols
	elemEnd := (rowOff + rowCount) * cols
	if parent.DType == DTypeBF16 {
		want := parent.BF16[elemStart:elemEnd]
		for i := range want {
			if child.BF16[i] != want[i] {
				t.Fatalf("BF16 mismatch at %d: got %d, want %d", i, child.BF16[i], want[i])
			}
		}
		return
	}
	wantFP8 := parent.FP8[elemStart:elemEnd]
	if !bytes.Equal(child.FP8, wantFP8) {
		t.Fatalf("MXFP8 data mismatch for row window [%d, %d)", rowOff, rowOff+rowCount)
	}
	scCols := cols / 32
	wantScales := parent.Scales[rowOff*scCols : (rowOff+rowCount)*scCols]
	if !bytes.Equal(child.Scales, wantScales) {
		t.Fatalf("MXFP8 scale mismatch for row window [%d, %d)", rowOff, rowOff+rowCount)
	}
}

func TestResolveCLI(t *testing.T) {
	for _, dialect := range []string{"standard", "megatron", "packed", "stacked3d"} {
		t.Run(dialect, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := run([]string{"resolve", "-preset", "small", "-dialect", dialect, "-ep", "4", "-ep-rank", "0"}, &stdout, &stderr)
			if code != 0 {
				t.Fatalf("run(resolve -dialect %s) exited %d, stderr=%s", dialect, code, stderr.String())
			}
			outStr := stdout.String()
			if !strings.Contains(outStr, "CanonicalTensor") || !strings.Contains(outStr, "model.embed_tokens.weight") {
				t.Errorf("unexpected table output for %s:\n%s", dialect, outStr)
			}

			var jsonOut, jsonErr bytes.Buffer
			code = run([]string{"resolve", "-preset", "small", "-dialect", dialect, "-ep", "4", "-ep-rank", "0", "-json"}, &jsonOut, &jsonErr)
			if code != 0 {
				t.Fatalf("run(resolve -json -dialect %s) exited %d, stderr=%s", dialect, code, jsonErr.String())
			}
			var parsed ResolveOutput
			if err := json.Unmarshal(jsonOut.Bytes(), &parsed); err != nil {
				t.Fatalf("unmarshal resolve JSON: %v", err)
			}
			if string(parsed.Dialect) != dialect {
				t.Errorf("parsed.Dialect = %q, want %q", parsed.Dialect, dialect)
			}
			if parsed.EPDegree != 4 || parsed.EPRank != 0 {
				t.Errorf("unexpected shard coordinates: rank=%d ep=%d", parsed.EPRank, parsed.EPDegree)
			}
			if len(parsed.Bindings) == 0 {
				t.Errorf("expected non-empty canonical bindings")
			}
		})
	}
}
