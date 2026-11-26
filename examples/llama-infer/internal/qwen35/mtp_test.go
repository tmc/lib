package qwen35

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

func mtpBF16(values ...float32) []byte {
	b := make([]byte, len(values)*2)
	for i, v := range values {
		binary.LittleEndian.PutUint16(b[2*i:], F32ToBF16(v))
	}
	return b
}

func TestDenseMTPReference(t *testing.T) {
	for _, tc := range []struct {
		name string
		fp8  bool
		sign float32
		want int
	}{
		{"accept", false, 1, 3},
		{"reject", true, -1, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := &Config{
				HiddenSize: 2, IntermediateSize: 2, MTPNumHiddenLayers: 1,
				NumAttentionHeads: 1, NumKeyValueHeads: 1, HeadDim: 2,
				VocabSize: 2, MaxPositionEmbeddings: 16, RMSNormEps: 1e-6,
				PartialRotaryFactor: 1, RopeTheta: 10000,
			}
			if tc.fp8 {
				cfg.Quant.Method = "fp8"
				cfg.Quant.WeightBlockSize = [2]int{128, 128}
			}
			dir := t.TempDir()
			header := map[string]SafetensorsEntry{}
			var payload []byte
			put := func(name, dtype string, b []byte, shape ...int) {
				header[name] = SafetensorsEntry{
					DType: dtype, Shape: shape,
					DataOffsets: [2]int64{int64(len(payload)), int64(len(payload) + len(b))},
				}
				payload = append(payload, b...)
			}
			const layer = "mtp.layers.0."
			for _, name := range []string{
				"mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.norm.weight",
				layer + "input_layernorm.weight", layer + "post_attention_layernorm.weight",
				layer + "self_attn.q_norm.weight", layer + "self_attn.k_norm.weight",
			} {
				put(name, "BF16", mtpBF16(0, 0), 2)
			}
			put("mtp.fc.weight", "BF16", mtpBF16(0, 0, tc.sign, 0, 0, 0, 0, tc.sign), 2, 4)
			for _, name := range []string{
				"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
				"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
			} {
				if tc.fp8 {
					var diag byte
					switch name {
					case "self_attn.v_proj":
						diag = 0x38 // 1
					case "self_attn.o_proj":
						diag = 0x20 // 1/8
					}
					put(layer+name+".weight", "F8_E4M3", []byte{diag, 0, 0, diag}, 2, 2)
					put(layer+name+".weight_scale_inv", "BF16", mtpBF16(1), 1, 1)
				} else {
					var diag float32
					switch name {
					case "self_attn.v_proj":
						diag = 1
					case "self_attn.o_proj":
						diag = 0.125
					}
					put(layer+name+".weight", "BF16", mtpBF16(diag, 0, 0, diag), 2, 2)
				}
			}
			raw, err := json.Marshal(header)
			if err != nil {
				t.Fatal(err)
			}
			file := binary.LittleEndian.AppendUint64(nil, uint64(len(raw)))
			file = append(file, raw...)
			file = append(file, payload...)
			if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), file, 0600); err != nil {
				t.Fatal(err)
			}
			idx, err := OpenSafetensorsIndex(dir)
			if err != nil {
				t.Fatal(err)
			}
			w, err := loadMTPWeights(cfg, idx)
			if err != nil {
				t.Fatal(err)
			}
			target := &CPUModel{
				Config: cfg, EmbedTokens: []float32{1, 0, 0, 1}, FinalNorm: []float32{0, 0},
				LMHead: &CPUWeight{Format: QuantBF16, Rows: 2, Cols: 2, Data: mtpBF16(1, 0, 0, 1)},
			}
			setMTPTestTargetLayers(target)
			prompt := []int32{0, 1}
			state := NewCPUState(cfg, 9)
			var logits []float32
			for pos, tok := range prompt {
				logits = ForwardTokenCPU(target, state, tok, pos)
			}
			var want []int32
			for i := range 7 {
				token := mtpArgmax(logits)
				want = append(want, token)
				logits = ForwardTokenCPU(target, state, token, len(prompt)+i)
			}
			got, accepted, err := w.Greedy(target, prompt, 7)
			if err != nil || !slices.Equal(got, want) || accepted != tc.want {
				t.Fatalf("Greedy: %v, %d, %v, want %v, %d, nil", got, accepted, err, want, tc.want)
			}
			draft, err := w.NewState(2)
			if err != nil {
				t.Fatal(err)
			}
			embed, hidden := []float32{1, 0}, []float32{0, 1}
			first, err := w.Draft(draft, embed, hidden, target.LMHead)
			if err != nil {
				t.Fatal(err)
			}
			if err := draft.Rewind(2); err == nil {
				t.Fatal("rewind advanced the draft")
			}
			if err := draft.Rewind(0); err != nil {
				t.Fatal(err)
			}
			replayed, err := w.Draft(draft, embed, hidden, target.LMHead)
			if err != nil || !slices.Equal(first, replayed) {
				t.Fatalf("rewound logits: %v, %v, want %v", replayed, err, first)
			}
			if tc.fp8 {
				checkMTPRejectState(t, w, target, prompt)
				delete(idx.Tensors, layer+"self_attn.q_proj.weight_scale_inv")
				if _, err := loadMTPWeights(cfg, idx); err == nil || !strings.Contains(err.Error(), "weight_scale_inv") {
					t.Fatalf("missing FP8 scale: %v", err)
				}
			}
			cfg.ModelType = "qwen3_5_moe_text"
			if _, err := loadMTPWeights(cfg, idx); err == nil {
				t.Fatal("dense reference accepted routed MTP")
			}
		})
	}
}

// The layers update their caches without disturbing the target's greedy
// decision. This isolates rollback from numeric drift in the logits.
func setMTPTestTargetLayers(m *CPUModel) {
	cfg := m.Config
	cfg.NumHiddenLayers = 2
	cfg.LayerTypes = []string{"linear_attention", "full_attention"}
	cfg.LinearConvKernelDim = 2
	cfg.LinearKeyHeadDim = 1
	cfg.LinearNumKeyHeads = 1
	cfg.LinearValueHeadDim = 1
	cfg.LinearNumValueHeads = 1
	weight := func(rows, cols int, data ...float32) *CPUWeight {
		return &CPUWeight{Format: QuantBF16, Rows: rows, Cols: cols, Data: mtpBF16(data...)}
	}
	zeros := weight(2, 2, 0, 0, 0, 0)
	identity := weight(2, 2, 1, 0, 0, 1)
	norm := []float32{0, 0}
	m.Layers = []CPULayerWeights{
		{
			IsLinear: true, InputNorm: norm, PostNorm: norm,
			InProjQKV: weight(3, 2, 1, 1, 1, 1, 1, 2),
			InProjZ:   weight(1, 2, 1, 1), InProjA: weight(1, 2, 0, 0),
			InProjB: weight(1, 2, 0, 0), Conv1DW: []float32{0, 1, 0, 1, 0, 1},
			ALog: []float32{0}, DtBias: []float32{0}, LinearNorm: []float32{1},
			OutProj: weight(2, 1, 0, 0), GateProj: zeros, UpProj: zeros, DownProj: zeros,
		},
		{
			InputNorm: norm, PostNorm: norm, QNorm: norm, KNorm: norm,
			QProj: identity, KProj: identity, VProj: identity, OProj: zeros,
			GateProj: zeros, UpProj: zeros, DownProj: zeros,
		},
	}
}

func checkMTPRejectState(t *testing.T, w *CPUMTP, target *CPUModel, prompt []int32) {
	t.Helper()
	const count = 2
	maxSeq := len(prompt) + count
	state := NewCPUState(target.Config, maxSeq)
	wantState := NewCPUState(target.Config, maxSeq)
	draft, err := w.NewState(maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	got, accepted, err := w.greedy(target, state, draft, prompt, count)
	if err != nil || accepted != 0 || !slices.Equal(got, []int32{1, 1}) {
		t.Fatalf("rejected run = %v, accepted = %d, err = %v", got, accepted, err)
	}
	for pos, tok := range append(slices.Clone(prompt), got[0]) {
		ForwardTokenCPU(target, wantState, tok, pos)
	}
	// The reject path returns the last known token without forwarding it.
	// Every state buffer must therefore match ordinary forward through
	// just the prompt and first known token.
	if !reflect.DeepEqual(state.Linear, wantState.Linear) {
		t.Errorf("rejected proposal changed committed recurrent buffers: got %+v, want %+v",
			state.Linear[0], wantState.Linear[0])
	}
	if !reflect.DeepEqual(state.KV, wantState.KV) {
		t.Errorf("rejected proposal changed committed KV buffers: got %+v, want %+v",
			state.KV[0], wantState.KV[0])
	}
}

func TestMTPPositionRollback(t *testing.T) {
	conv := []float32{10, 11}
	ssm := []float32{12, 13}
	k := []float32{1, 2, 3, 4}
	v := []float32{5, 6, 7, 8}
	state := &CPUState{
		Linear: []*CPULinearState{{ConvState: conv, SSMState: ssm}},
		KV:     []*CPUKVCache{{NumKVHeads: 1, HeadDim: 2, MaxSeq: 2, K: k, V: v}},
	}
	s := snapshotMTPPosition(state, 1)
	copy(conv, []float32{20, 21})
	copy(ssm, []float32{22, 23})
	copy(k[2:], []float32{30, 40})
	copy(v[2:], []float32{70, 80})
	s.restore()
	for _, tc := range []struct {
		name      string
		got, want []float32
	}{
		{"conv", conv, []float32{10, 11}},
		{"ssm", ssm, []float32{12, 13}},
		{"keys", k, []float32{1, 2, 3, 4}},
		{"values", v, []float32{5, 6, 7, 8}},
	} {
		if !slices.Equal(tc.got, tc.want) {
			t.Errorf("%s after rollback = %v, want %v", tc.name, tc.got, tc.want)
		}
	}
}
