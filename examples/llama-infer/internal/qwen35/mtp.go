package qwen35

import (
	"fmt"
	"math"
	"slices"
)

// CPUMTP holds the dense one-layer draft network. The target supplies its
// embedding row, final-normalized hidden row, and vocabulary projection.
// CPUMTP is a dense, one-layer Qwen MTP reference model.
type CPUMTP struct {
	cfg                   Config
	fusion                *CPUWeight
	embedNorm, hiddenNorm []float32
	finalNorm             []float32
	layer                 CPULayerWeights
}

// LoadCPUMTP reads the dense layer shipped by Qwen3.8 FP8 and NVFP4
// checkpoints. ModelOpt leaves this layer unquantized. The routed 122B layout
// has a different feed-forward network and needs its own executor.
func LoadCPUMTP(modelDir string) (*CPUMTP, error) {
	cfg, err := LoadConfig(modelDir)
	if err != nil {
		return nil, err
	}
	if cfg.MTPNumHiddenLayers != 1 || cfg.IsMoE() {
		return nil, fmt.Errorf("qwen35: MTP draft requires a checkpoint with one dense MTP layer")
	}
	idx, err := OpenSafetensorsIndex(modelDir)
	if err != nil {
		return nil, err
	}
	return loadMTPWeights(cfg, idx)
}

func loadMTPWeights(cfg *Config, idx *SafetensorsIndex) (*CPUMTP, error) {
	if cfg.MTPNumHiddenLayers != 1 || cfg.IsMoE() {
		return nil, fmt.Errorf("qwen35: MTP draft requires a checkpoint with one dense MTP layer")
	}
	h := cfg.HiddenSize
	if h <= 0 || h > math.MaxInt/2 || cfg.NumKeyValueHeads <= 0 || cfg.NumAttentionHeads <= 0 ||
		cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 || cfg.HeadDim <= 0 ||
		cfg.NumAttentionHeads > math.MaxInt/cfg.HeadDim/2 || cfg.IntermediateSize <= 0 ||
		cfg.VocabSize <= 0 || cfg.MaxPositionEmbeddings <= 0 ||
		cfg.PartialRotaryFactor < 0 || cfg.PartialRotaryFactor > 1 {
		return nil, fmt.Errorf("qwen35: invalid MTP dimensions")
	}
	q := cfg.NumAttentionHeads * cfg.HeadDim
	kv := cfg.NumKeyValueHeads * cfg.HeadDim
	qRows := q
	if cfg.AttnOutputGate {
		qRows *= 2
	}
	const layer = "mtp.layers.0."
	w := &CPUMTP{cfg: *cfg}
	for _, norm := range []struct {
		name string
		size int
		dst  *[]float32
	}{
		{"mtp.pre_fc_norm_embedding.weight", h, &w.embedNorm},
		{"mtp.pre_fc_norm_hidden.weight", h, &w.hiddenNorm},
		{"mtp.norm.weight", h, &w.finalNorm},
		{layer + "input_layernorm.weight", h, &w.layer.InputNorm},
		{layer + "post_attention_layernorm.weight", h, &w.layer.PostNorm},
		{layer + "self_attn.q_norm.weight", cfg.HeadDim, &w.layer.QNorm},
		{layer + "self_attn.k_norm.weight", cfg.HeadDim, &w.layer.KNorm},
	} {
		raw, err := readMTPTensor(idx, norm.name, "BF16", norm.size)
		if err != nil {
			return nil, err
		}
		*norm.dst, err = DecodeFloatSlice("BF16", raw)
		if err != nil {
			return nil, fmt.Errorf("qwen35: decode %s: %w", norm.name, err)
		}
	}
	for _, projection := range []struct {
		name       string
		rows, cols int
		dst        **CPUWeight
		bf16       bool
	}{
		{"mtp.fc", h, 2 * h, &w.fusion, true},
		{layer + "self_attn.q_proj", qRows, h, &w.layer.QProj, false},
		{layer + "self_attn.k_proj", kv, h, &w.layer.KProj, false},
		{layer + "self_attn.v_proj", kv, h, &w.layer.VProj, false},
		{layer + "self_attn.o_proj", h, q, &w.layer.OProj, false},
		{layer + "mlp.gate_proj", cfg.IntermediateSize, h, &w.layer.GateProj, false},
		{layer + "mlp.up_proj", cfg.IntermediateSize, h, &w.layer.UpProj, false},
		{layer + "mlp.down_proj", h, cfg.IntermediateSize, &w.layer.DownProj, false},
	} {
		name := projection.name + ".weight"
		dtype := "BF16"
		format := QuantBF16
		if !projection.bf16 && cfg.Quant.Method == "fp8" {
			if cfg.Quant.WeightBlockSize != [2]int{128, 128} {
				return nil, fmt.Errorf("qwen35: MTP draft requires 128x128 FP8 block scales")
			}
			dtype = "F8_E4M3"
			format = QuantFP8Block
		}
		raw, err := readMTPTensor(idx, name, dtype, projection.rows, projection.cols)
		if err != nil {
			return nil, err
		}
		proj := &CPUWeight{Format: format, Rows: projection.rows, Cols: projection.cols, Data: raw}
		if format == QuantFP8Block {
			scaleName := projection.name + ".weight_scale_inv"
			scaleData, err := readMTPTensor(idx, scaleName, "BF16",
				ceilDiv(projection.rows, 128), ceilDiv(projection.cols, 128))
			if err != nil {
				return nil, err
			}
			proj.BlockScales, err = DecodeFloatSlice("BF16", scaleData)
			if err != nil {
				return nil, fmt.Errorf("qwen35: decode %s: %w", scaleName, err)
			}
		}
		*projection.dst = proj
	}
	return w, nil
}

func readMTPTensor(idx *SafetensorsIndex, name, dtype string, shape ...int) ([]byte, error) {
	loc, ok := idx.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("qwen35: missing MTP tensor %q", name)
	}
	bytes := 1
	if dtype == "BF16" {
		bytes = 2
	}
	for _, n := range shape {
		if n <= 0 || bytes > math.MaxInt/n {
			return nil, fmt.Errorf("qwen35: invalid MTP tensor %q size", name)
		}
		bytes *= n
	}
	offsets := loc.Entry.DataOffsets
	if loc.Entry.DType != dtype || !slices.Equal(loc.Entry.Shape, shape) ||
		offsets[0] < 0 || offsets[1] < offsets[0] ||
		loc.Entry.ByteLen() != int64(bytes) || loc.DataOffset < 0 ||
		offsets[1] > math.MaxInt64-loc.DataOffset {
		return nil, fmt.Errorf("qwen35: MTP tensor %q must be %s %v (%d bytes), got %s %v",
			name, dtype, shape, bytes, loc.Entry.DType, loc.Entry.Shape)
	}
	raw, _, err := idx.ReadTensor(name)
	return raw, err
}

// CPUMTPState tracks the draft cache position. After rejection, rewinding the
// logical end hides the speculative rows. A replacement step overwrites them
// before attention can read them again.
type CPUMTPState struct {
	kv    *CPUKVCache
	model *CPUMTP
	next  int
}

// NewState allocates a private draft cache for maxSeq tokens.
func (w *CPUMTP) NewState(maxSeq int) (*CPUMTPState, error) {
	if w == nil || maxSeq <= 0 || maxSeq > w.cfg.MaxPositionEmbeddings ||
		maxSeq > math.MaxInt/4/w.cfg.NumKeyValueHeads/w.cfg.HeadDim {
		return nil, fmt.Errorf("qwen35: invalid MTP context size %d", maxSeq)
	}
	return &CPUMTPState{kv: NewCPUKVCache(&w.cfg, maxSeq), model: w}, nil
}

// Rewind restores the draft cache's logical length to a prior position.
func (st *CPUMTPState) Rewind(next int) error {
	if next < 0 || next > st.next {
		return fmt.Errorf("qwen35: cannot rewind MTP from %d to %d", st.next, next)
	}
	st.next = next
	return nil
}

// Draft advances the dense MTP by one token and returns the draft logits. The
// embedding is for the next known target token. The final-normalized hidden
// row corresponds to its preceding target token. The caller keeps target and draft caches separate.
func (w *CPUMTP) Draft(st *CPUMTPState, embedding, hidden []float32, head *CPUWeight) ([]float32, error) {
	h := w.cfg.HiddenSize
	if st == nil || st.model != w || head == nil ||
		st.next >= st.kv.MaxSeq || len(embedding) != h || len(hidden) != h ||
		head.Cols != h || head.Rows != w.cfg.VocabSize {
		return nil, fmt.Errorf("qwen35: invalid MTP draft input or cache position")
	}
	normed := w.appendDraft(st, embedding, hidden)
	logits := make([]float32, head.Rows)
	head.MatVec(logits, normed)
	return logits, nil
}

func (w *CPUMTP) appendDraft(st *CPUMTPState, embedding, hidden []float32) []float32 {
	h := w.cfg.HiddenSize
	concat := make([]float32, 2*h)
	RMSNormGemma(concat[:h], embedding, w.embedNorm, w.cfg.RMSNormEps)
	RMSNormGemma(concat[h:], hidden, w.hiddenNorm, w.cfg.RMSNormEps)
	x, n := make([]float32, h), make([]float32, h)
	w.fusion.MatVec(x, concat)
	RMSNormGemma(n, x, w.layer.InputNorm, w.cfg.RMSNormEps)
	for i, a := range FullAttentionStep(&w.cfg, &w.layer, st.kv, st.next, n) {
		x[i] += a
	}
	RMSNormGemma(n, x, w.layer.PostNorm, w.cfg.RMSNormEps)
	for i, a := range SwiGLUMLPStep(&w.cfg, &w.layer, n) {
		x[i] += a
	}
	RMSNormGemma(n, x, w.finalNorm, w.cfg.RMSNormEps)
	st.next++
	return n
}

// Greedy runs the CPU reference target with the dense MTP draft and returns
// exactly count greedy tokens and the number of accepted draft tokens. It
// verifies each proposal with the same target forward pass as ordinary
// decoding. On rejection it restores the target's recurrent state and KV
// row to their state after the verified token. The draft cache advances
// only for verified tokens. This reference does not batch target work.
func (w *CPUMTP) Greedy(target *CPUModel, prompt []int32, count int) ([]int32, int, error) {
	if target == nil || target.Config == nil || target.Config.IsMoE() ||
		w.cfg.HiddenSize != target.Config.HiddenSize || w.cfg.VocabSize != target.Config.VocabSize ||
		len(prompt) == 0 || count < 0 || len(prompt) > w.cfg.MaxPositionEmbeddings ||
		count > w.cfg.MaxPositionEmbeddings-len(prompt) ||
		len(prompt)+count > target.Config.MaxPositionEmbeddings {
		return nil, 0, fmt.Errorf("qwen35: incompatible target or MTP sequence length")
	}
	for _, tok := range prompt {
		if tok < 0 || int(tok) >= w.cfg.VocabSize {
			return nil, 0, fmt.Errorf("qwen35: invalid MTP prompt token %d", tok)
		}
	}
	if count == 0 {
		return []int32{}, 0, nil
	}
	h := w.cfg.HiddenSize
	if target.LMHead == nil || target.LMHead.Cols != h || target.LMHead.Rows != w.cfg.VocabSize ||
		len(target.EmbedTokens)/h < w.cfg.VocabSize {
		return nil, 0, fmt.Errorf("qwen35: invalid target embedding or MTP head")
	}
	maxSeq := len(prompt) + count
	draft, err := w.NewState(maxSeq)
	if err != nil {
		return nil, 0, err
	}
	state := NewCPUState(target.Config, maxSeq)
	return w.greedy(target, state, draft, prompt, count)
}

func (w *CPUMTP) greedy(target *CPUModel, state *CPUState, draft *CPUMTPState, prompt []int32, count int) ([]int32, int, error) {
	h := w.cfg.HiddenSize
	embedding := func(token int32) []float32 {
		return target.EmbedTokens[int(token)*h : (int(token)+1)*h]
	}
	var logits, hidden []float32
	for pos, tok := range prompt {
		if pos != 0 {
			w.appendDraft(draft, embedding(tok), hidden)
		}
		logits, hidden = forwardTokenCPU(target, state, tok, pos)
	}
	out := make([]int32, 0, count)
	accepted := 0
	for len(out) < count {
		tok := mtpArgmax(logits)
		pos := len(prompt) + len(out)
		out = append(out, tok)
		if len(out) == count {
			break
		}
		guessLogits, err := w.Draft(draft, embedding(tok), hidden, target.LMHead)
		if err != nil {
			return nil, 0, err
		}
		logits, hidden = forwardTokenCPU(target, state, tok, pos)
		guess := mtpArgmax(guessLogits)
		saved := snapshotMTPPosition(state, pos+1)
		nextLogits, nextHidden := forwardTokenCPU(target, state, guess, pos+1)
		if guess != mtpArgmax(logits) {
			saved.restore()
			continue
		}
		out = append(out, guess)
		accepted++
		if len(out) == count {
			break
		}
		w.appendDraft(draft, embedding(guess), hidden)
		logits, hidden = nextLogits, nextHidden
	}
	return out, accepted, nil
}

// An optimistic step only mutates recurrent state and one append position
// in each target layer's KV cache.
type mtpPositionBuffer struct {
	dst, saved []float32
}

type mtpPositionSnapshot []mtpPositionBuffer

func snapshotMTPPosition(state *CPUState, pos int) mtpPositionSnapshot {
	snapshot := make(mtpPositionSnapshot, 0, 2*(len(state.Linear)+len(state.KV)))
	for _, layer := range state.Linear {
		snapshot = append(snapshot,
			mtpPositionBuffer{layer.ConvState, slices.Clone(layer.ConvState)},
			mtpPositionBuffer{layer.SSMState, slices.Clone(layer.SSMState)})
	}
	for _, layer := range state.KV {
		width := layer.NumKVHeads * layer.HeadDim
		k := layer.K[pos*width : (pos+1)*width]
		v := layer.V[pos*width : (pos+1)*width]
		snapshot = append(snapshot,
			mtpPositionBuffer{k, slices.Clone(k)},
			mtpPositionBuffer{v, slices.Clone(v)})
	}
	return snapshot
}

func (s mtpPositionSnapshot) restore() {
	for _, x := range s {
		copy(x.dst, x.saved)
	}
}

func mtpArgmax(logits []float32) int32 {
	best := 0
	for i, x := range logits {
		if x > logits[best] {
			best = i
		}
	}
	return int32(best)
}
