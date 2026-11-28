//go:build !darwin && !tpu

package qwen35

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// GPUWeight holds a single linear projection matrix in its native compressed
// format on the GPU (BF16, block-FP8, per-tensor FP8, or NVFP4).
type GPUWeight struct {
	Format      QuantFormat
	Rows, Cols  int
	Data        cuda.Slice[byte]    // raw BF16, F8_E4M3, or packed NVFP4 U8
	BlockScales cuda.Slice[float32] // QuantFP8Block: [ceil(Rows/128), ceil(Cols/128)]
	FP4Scales   cuda.Slice[byte]    // QuantNVFP4: F8_E4M3 [Rows, Cols/16]
	ScaleCols   int                 // QuantFP8Block: ceil(Cols/128)
	ScaleScalar float32             // QuantFP8Tensor: weight_scale; QuantNVFP4: weight_scale_2
}

// Bytes returns the total GPU bytes occupied by this weight and its scales.
func (w *GPUWeight) Bytes() int64 {
	return int64(w.Data.SizeBytes()) + int64(w.BlockScales.SizeBytes()) + int64(w.FP4Scales.SizeBytes())
}

// Close releases GPU allocations owned by this weight.
func (w *GPUWeight) Close() {
	_ = w.Data.Close()
	_ = w.BlockScales.Close()
	_ = w.FP4Scales.Close()
}

// GPULayerWeights holds all device-resident weights for one decoder layer.
type GPULayerWeights struct {
	IsLinear bool

	InputNorm cuda.Slice[float32]
	PostNorm  cuda.Slice[float32]

	// Linear attention (Gated DeltaNet).
	InProjQKV  GPUWeight
	InProjZ    GPUWeight
	InProjA    GPUWeight
	InProjB    GPUWeight
	Conv1DW    cuda.Slice[float32]
	ALog       cuda.Slice[float32]
	DtBias     cuda.Slice[float32]
	LinearNorm cuda.Slice[float32]
	OutProj    GPUWeight

	// Full attention.
	QProj GPUWeight
	KProj GPUWeight
	VProj GPUWeight
	OProj GPUWeight
	QNorm cuda.Slice[float32]
	KNorm cuda.Slice[float32]

	// SwiGLU MLP.
	GateProj GPUWeight
	UpProj   GPUWeight
	DownProj GPUWeight
	MoE      *gpuMoEWeights
}

// GPUModelWeights holds all device-resident weights for a Qwen3.5 / Qwen3.8 model.
type GPUModelWeights struct {
	EmbedTokens cuda.Slice[uint16] // BF16 [VocabSize, HiddenSize]
	Layers      []GPULayerWeights
	FinalNorm   cuda.Slice[float32]
	LMHead      GPUWeight
	TotalBytes  int64
}

// Close frees all GPU weight allocations.
func (m *GPUModelWeights) Close() {
	if m == nil {
		return
	}
	_ = m.EmbedTokens.Close()
	_ = m.FinalNorm.Close()
	m.LMHead.Close()
	for i := range m.Layers {
		l := &m.Layers[i]
		_ = l.InputNorm.Close()
		_ = l.PostNorm.Close()
		l.InProjQKV.Close()
		l.InProjZ.Close()
		l.InProjA.Close()
		l.InProjB.Close()
		_ = l.Conv1DW.Close()
		_ = l.ALog.Close()
		_ = l.DtBias.Close()
		_ = l.LinearNorm.Close()
		l.OutProj.Close()
		l.QProj.Close()
		l.KProj.Close()
		l.VProj.Close()
		l.OProj.Close()
		_ = l.QNorm.Close()
		_ = l.KNorm.Close()
		l.GateProj.Close()
		l.UpProj.Close()
		l.DownProj.Close()
		l.MoE.close()
	}
}

type uploadTask struct {
	stream func(*os.File, []byte) error
	name   string
	loc    LocatedTensor
	fn     func(raw []byte, loc LocatedTensor) error
}

// LoadGPUWeights streams safetensors shards from modelDir directly into GPU
// memory in native compressed format, skipping vision and MTP tensors.
func LoadGPUWeights(dev *cuda.Device, cfg *Config, modelDir string) (*GPUModelWeights, error) {
	idx, err := OpenSafetensorsIndex(modelDir)
	if err != nil {
		return nil, err
	}

	prefix := "model.language_model."
	if _, ok := idx.Tensors[prefix+"embed_tokens.weight"]; !ok {
		prefix = "model."
	}

	if cfg.IsMoE() {
		if err := checkMoEDevice(dev); err != nil {
			return nil, err
		}
		if err := checkMoEHostMemory(idx, prefix); err != nil {
			return nil, err
		}
	}

	w := &GPUModelWeights{
		Layers: make([]GPULayerWeights, cfg.NumHiddenLayers),
	}

	// Group upload tasks by shard so each shard file is opened once and read
	// sequentially with a single reusable host buffer.
	byShard := make(map[string][]uploadTask)
	addTask := func(name string, fn func(raw []byte, loc LocatedTensor) error) error {
		loc, ok := idx.Tensors[name]
		if !ok {
			return fmt.Errorf("qwen35: missing tensor %q", name)
		}
		byShard[loc.Shard] = append(byShard[loc.Shard], uploadTask{name: name, loc: loc, fn: fn})
		return nil
	}

	addStream := func(name string, fn func(*os.File, []byte) error) error {
		loc, ok := idx.Tensors[name]
		if !ok {
			return fmt.Errorf("qwen35: missing tensor %q", name)
		}
		byShard[loc.Shard] = append(byShard[loc.Shard], uploadTask{name: name, loc: loc, stream: fn})
		return nil
	}

	uploadBytes := func(name string, dst *cuda.Slice[byte]) error {
		loc := idx.Tensors[name]
		return addStream(name, func(f *os.File, scratch []byte) error {
			sl, err := cuda.Alloc[byte](dev, int(loc.Entry.ByteLen()))
			if err != nil {
				return err
			}
			if err := copyTensorBytes(f, loc, sl, scratch); err != nil {
				_ = sl.Close()
				return err
			}
			*dst = sl
			w.TotalBytes += int64(sl.SizeBytes())
			return nil
		})
	}

	uploadF32 := func(name string, dst *cuda.Slice[float32]) error {
		return addTask(name, func(raw []byte, loc LocatedTensor) error {
			vals, err := DecodeFloatSlice(loc.Entry.DType, raw)
			if err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
			sl, err := cuda.Alloc[float32](dev, len(vals))
			if err != nil {
				return fmt.Errorf("%s: alloc: %w", name, err)
			}
			if err := sl.CopyFromHost(vals); err != nil {
				_ = sl.Close()
				return fmt.Errorf("%s: upload: %w", name, err)
			}
			*dst = sl
			w.TotalBytes += int64(sl.SizeBytes())
			return nil
		})
	}

	uploadLinear := func(base string, dst *GPUWeight) error {
		wName := base + ".weight"
		wLoc, ok := idx.Tensors[wName]
		if !ok {
			return fmt.Errorf("qwen35: missing weight %q", wName)
		}
		if len(wLoc.Entry.Shape) != 2 {
			return fmt.Errorf("qwen35: weight %q has rank %d, want 2", wName, len(wLoc.Entry.Shape))
		}
		rows := wLoc.Entry.Shape[0]
		cols := wLoc.Entry.Shape[1]

		sInvLoc, hasSInv := idx.Tensors[base+".weight_scale_inv"]
		sLoc, hasS := idx.Tensors[base+".weight_scale"]
		s2Loc, hasS2 := idx.Tensors[base+".weight_scale_2"]

		switch {
		case wLoc.Entry.DType == "F8_E4M3" && hasSInv:
			dst.Format = QuantFP8Block
			dst.Rows = rows
			dst.Cols = cols
			dst.ScaleCols = sInvLoc.Entry.Shape[1]
			if err := addTask(wName, func(raw []byte, _ LocatedTensor) error {
				sl, err := cuda.Alloc[byte](dev, len(raw))
				if err != nil {
					return err
				}
				if err := sl.CopyFromHost(raw); err != nil {
					_ = sl.Close()
					return err
				}
				dst.Data = sl
				w.TotalBytes += int64(sl.SizeBytes())
				return nil
			}); err != nil {
				return err
			}
			return addTask(base+".weight_scale_inv", func(raw []byte, loc LocatedTensor) error {
				vals, err := DecodeFloatSlice(loc.Entry.DType, raw)
				if err != nil {
					return err
				}
				sl, err := cuda.Alloc[float32](dev, len(vals))
				if err != nil {
					return err
				}
				if err := sl.CopyFromHost(vals); err != nil {
					_ = sl.Close()
					return err
				}
				dst.BlockScales = sl
				w.TotalBytes += int64(sl.SizeBytes())
				return nil
			})

		case wLoc.Entry.DType == "F8_E4M3" && hasS:
			dst.Format = QuantFP8Tensor
			dst.Rows = rows
			dst.Cols = cols
			dst.ScaleScalar = 1.0
			if err := addTask(wName, func(raw []byte, _ LocatedTensor) error {
				sl, err := cuda.Alloc[byte](dev, len(raw))
				if err != nil {
					return err
				}
				if err := sl.CopyFromHost(raw); err != nil {
					_ = sl.Close()
					return err
				}
				dst.Data = sl
				w.TotalBytes += int64(sl.SizeBytes())
				return nil
			}); err != nil {
				return err
			}
			return addTask(base+".weight_scale", func(raw []byte, loc LocatedTensor) error {
				vals, err := DecodeFloatSlice(loc.Entry.DType, raw)
				if err != nil {
					return err
				}
				if len(vals) != 1 {
					return fmt.Errorf("%s: expected scalar weight_scale, got %d elems", base, len(vals))
				}
				dst.ScaleScalar = vals[0]
				return nil
			})

		case wLoc.Entry.DType == "U8" && hasS && sLoc.Entry.DType == "F8_E4M3":
			dst.Format = QuantNVFP4
			dst.Rows = rows
			dst.Cols = cols * 2
			dst.ScaleScalar = 1.0
			if err := addTask(wName, func(raw []byte, _ LocatedTensor) error {
				sl, err := cuda.Alloc[byte](dev, len(raw))
				if err != nil {
					return err
				}
				if err := sl.CopyFromHost(raw); err != nil {
					_ = sl.Close()
					return err
				}
				dst.Data = sl
				w.TotalBytes += int64(sl.SizeBytes())
				return nil
			}); err != nil {
				return err
			}
			if err := addTask(base+".weight_scale", func(raw []byte, _ LocatedTensor) error {
				sl, err := cuda.Alloc[byte](dev, len(raw))
				if err != nil {
					return err
				}
				if err := sl.CopyFromHost(raw); err != nil {
					_ = sl.Close()
					return err
				}
				dst.FP4Scales = sl
				w.TotalBytes += int64(sl.SizeBytes())
				return nil
			}); err != nil {
				return err
			}
			if hasS2 {
				_ = s2Loc
				return addTask(base+".weight_scale_2", func(raw []byte, loc LocatedTensor) error {
					vals, err := DecodeFloatSlice(loc.Entry.DType, raw)
					if err != nil {
						return err
					}
					if len(vals) != 1 {
						return fmt.Errorf("%s: expected scalar weight_scale_2, got %d elems", base, len(vals))
					}
					dst.ScaleScalar = vals[0]
					return nil
				})
			}
			return nil

		case wLoc.Entry.DType == "BF16":
			dst.Format = QuantBF16
			dst.Rows = rows
			dst.Cols = cols
			return uploadBytes(wName, &dst.Data)

		default:
			return fmt.Errorf("qwen35: unsupported linear weight %q (dtype=%s)", wName, wLoc.Entry.DType)
		}
	}

	// Copy the embedding bytes directly, then view the allocation as BF16.
	embedName := prefix + "embed_tokens.weight"
	embed := idx.Tensors[embedName]
	if embed.Entry.DType != "BF16" {
		return nil, fmt.Errorf("embed_tokens: expected BF16, got %s", embed.Entry.DType)
	}
	if err := addStream(embedName, func(f *os.File, scratch []byte) error {
		sl, err := cuda.Alloc[uint16](dev, int(embed.Entry.ByteLen()/2))
		if err != nil {
			return err
		}
		b, err := cuda.Reinterpret[byte](sl)
		if err == nil {
			err = copyTensorBytes(f, embed, b, scratch)
		}
		if err != nil {
			_ = sl.Close()
			return err
		}
		w.EmbedTokens = sl
		w.TotalBytes += int64(sl.SizeBytes())
		return nil
	}); err != nil {
		return nil, err
	}

	// Register final norm and lm_head.
	if err := uploadF32(prefix+"norm.weight", &w.FinalNorm); err != nil {
		return nil, err
	}
	lmBase := "lm_head"
	if _, ok := idx.Tensors["lm_head.weight"]; !ok {
		lmBase = strings.TrimSuffix(prefix, ".") + ".lm_head"
	}
	if err := uploadLinear(lmBase, &w.LMHead); err != nil {
		return nil, err
	}

	// Register all decoder layers.
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		lw := &w.Layers[i]
		lw.IsLinear = cfg.IsLinearLayer(i)
		lp := fmt.Sprintf("%slayers.%d.", prefix, i)

		if err := uploadF32(lp+"input_layernorm.weight", &lw.InputNorm); err != nil {
			return nil, err
		}
		if err := uploadF32(lp+"post_attention_layernorm.weight", &lw.PostNorm); err != nil {
			return nil, err
		}

		if lw.IsLinear {
			la := lp + "linear_attn."
			if cfg.isQwen3Next() {
				if err := planNextLinear(dev, cfg, idx, la, lw, addTask, &w.TotalBytes); err != nil {
					return nil, err
				}
			} else {
				if err := uploadLinear(la+"in_proj_qkv", &lw.InProjQKV); err != nil {
					return nil, err
				}
				if err := uploadLinear(la+"in_proj_z", &lw.InProjZ); err != nil {
					return nil, err
				}
				if err := uploadLinear(la+"in_proj_a", &lw.InProjA); err != nil {
					return nil, err
				}
				if err := uploadLinear(la+"in_proj_b", &lw.InProjB); err != nil {
					return nil, err
				}
			}
			if err := uploadF32(la+"conv1d.weight", &lw.Conv1DW); err != nil {
				return nil, err
			}
			if err := uploadF32(la+"A_log", &lw.ALog); err != nil {
				return nil, err
			}
			if err := uploadF32(la+"dt_bias", &lw.DtBias); err != nil {
				return nil, err
			}
			if err := uploadF32(la+"norm.weight", &lw.LinearNorm); err != nil {
				return nil, err
			}
			if err := uploadLinear(la+"out_proj", &lw.OutProj); err != nil {
				return nil, err
			}
		} else {
			sa := lp + "self_attn."
			if err := uploadLinear(sa+"q_proj", &lw.QProj); err != nil {
				return nil, err
			}
			if err := uploadLinear(sa+"k_proj", &lw.KProj); err != nil {
				return nil, err
			}
			if err := uploadLinear(sa+"v_proj", &lw.VProj); err != nil {
				return nil, err
			}
			if err := uploadLinear(sa+"o_proj", &lw.OProj); err != nil {
				return nil, err
			}
			if err := uploadF32(sa+"q_norm.weight", &lw.QNorm); err != nil {
				return nil, err
			}
			if err := uploadF32(sa+"k_norm.weight", &lw.KNorm); err != nil {
				return nil, err
			}
		}

		mlp := lp + "mlp."
		if cfg.IsMoE() {
			lw.MoE = new(gpuMoEWeights)
			if err := planMoEWeights(dev, cfg, idx, mlp, lw.MoE, uploadLinear, addStream, &w.TotalBytes); err != nil {
				return nil, err
			}
			mlp += "shared_expert."
		}
		if err := uploadLinear(mlp+"gate_proj", &lw.GateProj); err != nil {
			return nil, err
		}
		if err := uploadLinear(mlp+"up_proj", &lw.UpProj); err != nil {
			return nil, err
		}
		if err := uploadLinear(mlp+"down_proj", &lw.DownProj); err != nil {
			return nil, err
		}
	}

	// Stream each shard once, reusing one host scratch buffer.
	var scratch []byte
	streamScratch := make([]byte, 4<<20)
	for _, shard := range idx.Shards {
		tasks := byShard[shard]
		if len(tasks) == 0 {
			continue
		}
		f, err := os.Open(filepath.Join(modelDir, shard))
		if err != nil {
			w.Close()
			return nil, fmt.Errorf("qwen35: open shard %s: %w", shard, err)
		}
		sort.Slice(tasks, func(i, j int) bool {
			return tasks[i].loc.Entry.DataOffsets[0] < tasks[j].loc.Entry.DataOffsets[0]
		})
		for _, t := range tasks {
			if t.stream != nil {
				if err := t.stream(f, streamScratch); err != nil {
					_ = f.Close()
					w.Close()
					return nil, fmt.Errorf("qwen35: upload %s: %w", t.name, err)
				}
				continue
			}
			scratch, err = ReadTensorFrom(f, t.loc, scratch)
			if err != nil {
				_ = f.Close()
				w.Close()
				return nil, err
			}
			if err := t.fn(scratch, t.loc); err != nil {
				_ = f.Close()
				w.Close()
				return nil, fmt.Errorf("qwen35: upload %s: %w", t.name, err)
			}
		}
		_ = f.Close()
	}

	return w, nil
}
