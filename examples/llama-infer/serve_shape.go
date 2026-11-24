package main

import "fmt"

// checkServeShape reports whether the serving step's kernels support the
// model shape cfg, with fp8 projections when fp8 is set.
//
// ServeAttention holds up to eight query heads of at most 128 dimensions per
// key head. ServeRMSNorm and ServeRMSNormFP8 hold a row in registers, eight
// values per thread in whole warps of at most 1024 threads, so the hidden
// width is a multiple of 256 and at most 8192. ServeSwiGLU, ServeSwiGLUFP8,
// ServeQuantRowsBF16ToFP8 and ServeScaleLogitsFP8 move four values at a
// time, so every width they read is a multiple of 4. The intermediate width
// has no upper bound: ServeSwiGLUFP8 computes a row wider than it can hold
// in registers twice instead.
func checkServeShape(cfg ModelConfig, fp8 bool) error {
	hd := cfg.HeadDim()
	group := 0
	if cfg.NumKeyValueHeads > 0 {
		group = cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	}
	if hd < 8 || hd > 128 || hd&(hd-1) != 0 || group < 1 || group > 8 || group*cfg.NumKeyValueHeads != cfg.NumAttentionHeads {
		return fmt.Errorf("unsupported attention shape: %d heads, %d kv heads, head dim %d", cfg.NumAttentionHeads, cfg.NumKeyValueHeads, hd)
	}
	h, inter, vocab := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	if h%256 != 0 || h > 8*1024 || inter <= 0 || inter%4 != 0 {
		return fmt.Errorf("unsupported widths: hidden %d, intermediate %d", h, inter)
	}
	if !fp8 {
		return nil
	}
	if err := cfg.refuseQKNorm("fp8 serving"); err != nil {
		return err
	}
	qDim := cfg.NumAttentionHeads * hd
	qkvDim := qDim + 2*cfg.NumKeyValueHeads*hd
	if qDim%4 != 0 || qkvDim%4 != 0 || vocab <= 0 || vocab%4 != 0 {
		return fmt.Errorf("unsupported fp8 widths: hidden %d, intermediate %d, vocab %d", h, inter, vocab)
	}
	return nil
}
