//go:build linux && !tpu

package qwen35

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func allocPackedCopy[T any](dev *cuda.Device, dst *cuda.Slice[T], n int) error {
	b, err := cuda.Alloc[T](dev, n)
	if err == nil {
		*dst = b
	}
	return err
}

func allocPackedWorkspace(base *Engine) (_ *Engine, err error) {
	q := &Engine{dev: base.dev, stream: base.stream, cfg: base.cfg, opts: base.opts,
		weights: base.weights, k: base.k, convSlotStride: base.convSlotStride, ssmSlotBytes: base.ssmSlotBytes}
	defer func() {
		if err != nil {
			closePackedWorkspace(q)
		}
	}()
	for _, p := range []struct{ dst, src *cuda.Slice[float32] }{
		{&q.dHidden, &base.dHidden}, {&q.dNormed, &base.dNormed}, {&q.dMixOut, &base.dMixOut},
		{&q.dQKV, &base.dQKV}, {&q.dZ, &base.dZ}, {&q.dA, &base.dA}, {&q.dB, &base.dB},
		{&q.dGDNOut, &base.dGDNOut}, {&q.dQ, &base.dQ}, {&q.dGate, &base.dGate},
		{&q.dK, &base.dK}, {&q.dV, &base.dV}, {&q.dAttnOut, &base.dAttnOut},
		{&q.dMLPGate, &base.dMLPGate}, {&q.dMLPUp, &base.dMLPUp}, {&q.dLogits, &base.dLogits},
	} {
		if err := allocPackedCopy(q.dev, p.dst, p.src.Len()); err != nil {
			return nil, err
		}
	}
	for _, p := range []*cuda.Slice[int32]{&q.dOutTokens, &q.dTokenIDs, &q.dSlotIDs, &q.dPosIDs} {
		if err := allocPackedCopy(q.dev, p, base.opts.MaxBatch); err != nil {
			return nil, err
		}
	}
	if err := allocPackedCopy(q.dev, &q.dXF16, base.dXF16.Len()); err != nil {
		return nil, err
	}
	return q, nil
}

func closePackedWorkspace(q *Engine) {
	if q != nil {
		q.dev, q.stream, q.mod, q.weights = nil, nil, nil, nil
		q.Close()
	}
}

func (d *packedDraftCUDA) close() {
	for _, w := range []*GPUWeight{&d.fusion, &d.layer.QProj, &d.layer.KProj, &d.layer.VProj,
		&d.layer.OProj, &d.layer.GateProj, &d.layer.UpProj, &d.layer.DownProj} {
		w.Close()
	}
	for _, v := range []cuda.Slice[float32]{d.concat, d.previous, d.history, d.embedNorm, d.hiddenNorm, d.finalNorm,
		d.layer.InputNorm, d.layer.PostNorm, d.layer.QNorm, d.layer.KNorm} {
		_ = v.Close()
	}
	closePackedWorkspace(d.decoder)
}

func loadPackedDraft(base *Engine, path string) (_ *packedDraftCUDA, err error) {
	idx, err := OpenSafetensorsIndex(path)
	if err != nil {
		return nil, err
	}
	d := new(packedDraftCUDA)
	defer func() {
		if err != nil {
			d.close()
		}
	}()
	if d.decoder, err = allocPackedWorkspace(base); err != nil {
		return nil, err
	}
	c, dev := base.cfg, base.dev
	h, q, kv := c.HiddenSize, c.NumAttentionHeads*c.HeadDim, c.NumKeyValueHeads*c.HeadDim
	tensor := func(name, dtype string, shape ...int) ([]byte, error) {
		n := 1
		for _, dim := range shape {
			n *= dim
		}
		if dtype == "BF16" {
			n *= 2
		}
		loc, ok := idx.Tensors[name]
		if !ok || loc.Entry.DType != dtype || !slices.Equal(loc.Entry.Shape, shape) || loc.Entry.ByteLen() != int64(n) {
			return nil, fmt.Errorf("invalid draft tensor %s, expected %s %v (%d bytes)", name, dtype, shape, n)
		}
		raw, _, err := idx.ReadTensor(name)
		return raw, err
	}
	upload := func(dst *cuda.Slice[float32], name string, shape ...int) error {
		raw, err := tensor(name, "BF16", shape...)
		if err != nil {
			return err
		}
		values, err := DecodeFloatSlice("BF16", raw)
		if err != nil {
			return err
		}
		if err := allocPackedCopy(dev, dst, len(values)); err != nil {
			return err
		}
		return dst.CopyFromHost(values)
	}
	const p = "mtp.layers.0."
	l := &d.layer
	for _, n := range []struct {
		dst  *cuda.Slice[float32]
		name string
		size int
	}{
		{&d.embedNorm, "mtp.pre_fc_norm_embedding", h}, {&d.hiddenNorm, "mtp.pre_fc_norm_hidden", h},
		{&d.finalNorm, "mtp.norm", h}, {&l.InputNorm, p + "input_layernorm", h},
		{&l.PostNorm, p + "post_attention_layernorm", h}, {&l.QNorm, p + "self_attn.q_norm", c.HeadDim},
		{&l.KNorm, p + "self_attn.k_norm", c.HeadDim},
	} {
		if err := upload(n.dst, n.name+".weight", n.size); err != nil {
			return nil, err
		}
	}
	for _, x := range []struct {
		dst        *GPUWeight
		name       string
		rows, cols int
		dtype      string
	}{
		{&d.fusion, "mtp.fc", h, 2 * h, "BF16"},
		{&l.QProj, p + "self_attn.q_proj", 2 * q, h, "F8_E4M3"},
		{&l.KProj, p + "self_attn.k_proj", kv, h, "F8_E4M3"},
		{&l.VProj, p + "self_attn.v_proj", kv, h, "F8_E4M3"},
		{&l.OProj, p + "self_attn.o_proj", h, q, "F8_E4M3"},
		{&l.GateProj, p + "mlp.gate_proj", c.IntermediateSize, h, "F8_E4M3"},
		{&l.UpProj, p + "mlp.up_proj", c.IntermediateSize, h, "F8_E4M3"},
		{&l.DownProj, p + "mlp.down_proj", h, c.IntermediateSize, "F8_E4M3"},
	} {
		raw, err := tensor(x.name+".weight", x.dtype, x.rows, x.cols)
		if err != nil {
			return nil, err
		}
		x.dst.Rows, x.dst.Cols, x.dst.Format = x.rows, x.cols, QuantBF16
		if err := allocPackedCopy(dev, &x.dst.Data, len(raw)); err != nil {
			return nil, err
		}
		if err := x.dst.Data.CopyFromHost(raw); err != nil {
			return nil, err
		}
		if x.dtype == "F8_E4M3" {
			x.dst.Format, x.dst.ScaleCols = QuantFP8Block, x.cols/128
			if err := upload(&x.dst.BlockScales, x.name+".weight_scale_inv", (x.rows+127)/128, x.dst.ScaleCols); err != nil {
				return nil, err
			}
		}
	}
	n := base.opts.MaxBatch * base.opts.MaxSeqLen * kv
	for _, dst := range []*cuda.Slice[uint16]{&d.decoder.dKCache, &d.decoder.dVCache} {
		if err := allocPackedCopy(dev, dst, n); err != nil {
			return nil, err
		}
	}
	for _, buf := range []struct {
		dst *cuda.Slice[float32]
		n   int
	}{{&d.concat, base.opts.MaxBatch * 2 * h}, {&d.previous, base.opts.MaxBatch * h},
		{&d.history, base.opts.MaxBatch * h}} {
		if err := allocPackedCopy(dev, buf.dst, buf.n); err != nil {
			return nil, err
		}
	}
	return d, nil
}
