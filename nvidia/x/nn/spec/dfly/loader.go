package dfly

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"

	st "github.com/tmc/lib/nvidia/x/host/safetensors"
)

type tensorSpec struct {
	dtype st.Dtype
	shape []int
	shard string
}

// A Checkpoint holds validated tensor headers and reads data on demand.
// Close releases the underlying files.
type Checkpoint struct {
	Config Config
	files  map[string]*st.File
}

// ValidateIndex validates every name and shard assignment in a B6 export index.
func ValidateIndex(c Config, data []byte) error {
	if !c.exported {
		return fmt.Errorf("dfly: index requires an exported configuration")
	}
	spec, err := c.specs()
	if err != nil {
		return err
	}
	var index struct {
		Metadata struct {
			TotalSize int64 `json:"total_size"`
		} `json:"metadata"`
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := decode(data, &index); err != nil {
		return fmt.Errorf("dfly: read index: %w", err)
	}
	if len(index.WeightMap) != len(spec) {
		return fmt.Errorf("dfly: index has %d tensor names, want %d", len(index.WeightMap), len(spec))
	}
	var size int64
	for name, want := range spec {
		if got := index.WeightMap[name]; got != want.shard {
			return fmt.Errorf("dfly: index tensor %q shard %q, want %q", name, got, want.shard)
		}
		n := int64(want.dtype.Size())
		for _, d := range want.shape {
			n *= int64(d)
		}
		size += n
	}
	if index.Metadata.TotalSize != size {
		return fmt.Errorf("dfly: index size %d, want %d", index.Metadata.TotalSize, size)
	}
	return nil
}

// Open opens a single training safetensors file or a directory containing a
// B6 export index and all four shards. It validates headers before reading weights.
func Open(c Config, path string) (_ *Checkpoint, err error) {
	spec, err := c.specs()
	if err != nil {
		return nil, err
	}
	if c.exported {
		data, err := os.ReadFile(filepath.Join(path, "model.safetensors.index.json"))
		if err != nil {
			return nil, fmt.Errorf("dfly: open shard index: %w", err)
		}
		if err := ValidateIndex(c, data); err != nil {
			return nil, err
		}
	}
	cp := &Checkpoint{Config: c, files: make(map[string]*st.File)}
	defer func() {
		if err != nil {
			cp.Close()
		}
	}()
	for _, want := range spec {
		if cp.files[want.shard] != nil {
			continue
		}
		name := path
		if want.shard != "" {
			name = filepath.Join(path, want.shard)
		}
		f, err := st.Open(name)
		if err != nil {
			return nil, fmt.Errorf("dfly: open weights: %w", err)
		}
		cp.files[want.shard] = f
	}
	n := 0
	for shard, f := range cp.files {
		for _, actual := range f.Tensors {
			want, ok := spec[actual.Name]
			if !ok || want.shard != shard {
				return nil, fmt.Errorf("dfly: unexpected tensor %q in shard %q", actual.Name, shard)
			}
			if actual.Dtype != want.dtype || !slices.Equal(actual.Shape, want.shape) {
				return nil, fmt.Errorf("dfly: tensor %q is %s%v, want %s%v", actual.Name, actual.Dtype, actual.Shape, want.dtype, want.shape)
			}
			n++
		}
	}
	if n != len(spec) {
		return nil, fmt.Errorf("dfly: found %d of %d required tensors", n, len(spec))
	}
	return cp, nil
}

// Tensor reads a validated tensor by checkpoint name.
func (c *Checkpoint) Tensor(name string) (st.Tensor, error) {
	for _, f := range c.files {
		if _, ok := f.Info(name); ok {
			return f.Tensor(name)
		}
	}
	return st.Tensor{}, fmt.Errorf("dfly: tensor %q: %w", name, fs.ErrNotExist)
}

// Close releases the open shard files.
func (c *Checkpoint) Close() error {
	var err error
	for key, f := range c.files {
		err = errors.Join(err, f.Close())
		delete(c.files, key)
	}
	return err
}

func (c Config) specs() (map[string]tensorSpec, error) {
	if err := c.validate(); err != nil {
		return nil, err
	}
	if c.exported && (c.HiddenSize != 5120 || c.HeadDim != 512 || c.QLoRARank != 1280 || c.OLoRARank != 1024 ||
		c.OGroups != 8 || c.NumAttentionHeads != 64 || c.HiddenCorrectionIntermediateSize != 5120 || c.MoEIntermediateSize != 2304) {
		return nil, fmt.Errorf("dfly: unsupported B6 export geometry")
	}
	h, heads, head, q, o, g := c.HiddenSize, c.NumAttentionHeads, c.HeadDim, c.QLoRARank, c.OLoRARank, c.OGroups
	n, ff, corr := c.NumExperts, c.MoEIntermediateSize, c.HiddenCorrectionIntermediateSize
	s := make(map[string]tensorSpec)
	root, shard, dense := "", "", st.F32
	if c.exported {
		root, shard, dense = "model.", exportShard(4), st.BF16
	}
	add := func(key string, dt st.Dtype, dims ...int) {
		s[root+key] = tensorSpec{dtype: dt, shape: dims, shard: shard}
	}
	weight := func(key string, dims ...int) { add(key+".weight", dense, dims...) }
	weight("final_norm", h)
	weight("mtp_fusion.eh_proj", h, 2*h)
	weight("mtp_fusion.enorm", h)
	weight("mtp_fusion.hnorm", h)
	add("mtp_fusion.gate", dense, h)
	if !c.exported {
		weight("embed_tokens", c.VocabSize, h)
		weight("confidence_head.proj", 1, h)
		add("confidence_head.proj.bias", st.F32, 1)
	}
	const correction = "hidden_correction."
	weight(correction+"down_proj", h, corr)
	weight(correction+"gate_proj", corr, 2*h)
	weight(correction+"up_proj", corr, 2*h)
	weight(correction+"embed_norm", h)
	weight(correction+"hidden_norm", h)
	const att = correction + "attention."
	add(att+"attn_sink", st.F32, heads)
	weight(att+"q_in", q, 2*h)
	weight(att+"q_norm", q)
	weight(att+"wq_b", heads*head, q)
	weight(att+"wo_a", g*o, heads*head/g)
	weight(att+"wo_b", h, g*o)
	if c.AttentiveCorrectionBlockKeys {
		weight(att+"kv_in", head, 2*h)
		weight(att+"kv_norm", head)
		weight(att+"block_gate", heads, 2*h)
		add(att+"block_gate_bias", st.F32, heads, 16)
		add(att+"block_rel_bias", st.F32, heads, 16)
		add(att+"block_sink", st.F32, heads)
	}
	for i := 0; i < c.NumHiddenLayers; i++ {
		p := fmt.Sprintf("layers.%d.", i)
		a, f := p+"self_attn.", p+"mlp."
		if c.exported {
			shard, a, f = exportShard(i+1), p+"attn.", p+"ffn."
			weight(p+"attn_norm", h)
			weight(p+"ffn_norm", h)
			weight(f+"gate", n, h)
			add(f+"gate.bias", st.F32, n)
			add(f+"gate.bias_vl", st.F32, n)
			for j := 0; j < n; j++ {
				ex := fmt.Sprintf("%sexperts.%d.", f, j)
				for k, dims := range [][2]int{{ff, h}, {h, ff}, {ff, h}} {
					name := fmt.Sprintf("%sw%d.", ex, k+1)
					add(name+"weight", st.I8, dims[0], dims[1]/2)
					add(name+"scale", st.F8E8M0, dims[0], dims[1]/32)
				}
			}
			weight(f+"shared_experts.w1", ff, h)
			weight(f+"shared_experts.w2", h, ff)
			weight(f+"shared_experts.w3", ff, h)
		} else {
			weight(p+"input_layernorm", h)
			weight(p+"post_attention_layernorm", h)
			weight(f+"router.gate", n, h)
			add(f+"expert_bias", st.F32, n)
			weight(f+"experts_gate_proj", n, h, ff)
			weight(f+"experts_up_proj", n, h, ff)
			weight(f+"experts_down_proj", n, ff, h)
			weight(f+"shared_mlp.gate_proj", ff, h)
			weight(f+"shared_mlp.down_proj", h, ff)
			weight(f+"shared_mlp.up_proj", ff, h)
		}
		add(a+"attn_sink", st.F32, heads)
		weight(a+"wkv", head, h)
		weight(a+"kv_norm", head)
		weight(a+"wq_a", q, h)
		weight(a+"q_norm", q)
		weight(a+"wq_b", heads*head, q)
		weight(a+"wo_a", g*o, heads*head/g)
		weight(a+"wo_b", h, g*o)
		for _, hc := range []string{"hc_attn_", "hc_ffn_"} {
			m := c.HCMult
			add(p+hc+"base", st.F32, 2*m+m*m)
			add(p+hc+"fn", st.F32, 2*m+m*m, m*h)
			add(p+hc+"scale", st.F32, 3)
		}
	}
	return s, nil
}

func exportShard(i int) string {
	return fmt.Sprintf("model-%05d-of-00004.safetensors", i)
}
