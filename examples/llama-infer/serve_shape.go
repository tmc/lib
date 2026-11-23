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
	qDim := cfg.NumAttentionHeads * hd
	qkvDim := qDim + 2*cfg.NumKeyValueHeads*hd
	if qDim%4 != 0 || qkvDim%4 != 0 || vocab <= 0 || vocab%4 != 0 {
		return fmt.Errorf("unsupported fp8 widths: hidden %d, intermediate %d, vocab %d", h, inter, vocab)
	}
	return nil
}

// A servePrefillKernel is a ServePrefillAttention variant of serve.cu.
type servePrefillKernel struct {
	name   string // the entry function
	keys   int    // keys per shared-memory chunk, PC
	reason string
}

// servePrefillTiles are the head dims ServePrefillAttention serves, the
// kernel's PD, with a bf16 KV cache. Each block attends 64 queries, four
// warps of 16 mma rows, so a tile of a model of group query heads per key
// head is 64/group rows. The kernel budget census compiles each entry and
// checks that it does not spill.
var servePrefillTiles = map[int]servePrefillKernel{
	64: {"ServePrefillAttention", 64, "two 64-key stages of K and V are 36 KiB of static shared memory"},
	128: {"ServePrefillAttention128", 32, "64-key stages would be 68 KiB, above the 48 KiB of static shared memory; " +
		"32 keys are 34 KiB, and keep the score fragments in registers beside 64 output values per thread"},
}

// serveNVFP4PrefillTile is the rows of a tile of serve_nvfp4_kv.cu's one
// tiled kernel, ServeNVFP4PrefillAttention64, which serves head dim 64
// and groups of 4 only.
const serveNVFP4PrefillTile = 16

// servePrefillTileRows returns the rows of an attention tile for a model of
// head dim hd and group query heads per key head, with an NVFP4 KV cache
// if nvfp4 is set, and the kernel that attends it. It returns an error,
// and the step attends each row by itself, when no tiled kernel serves
// the shape.
func servePrefillTileRows(hd, group int, nvfp4 bool) (int, servePrefillKernel, error) {
	if nvfp4 {
		if hd != 64 || group*serveNVFP4PrefillTile != 64 {
			return 0, servePrefillKernel{}, fmt.Errorf("tiled prefill attention: no nvfp4 kernel for head dim %d, group %d (want 64, %d)", hd, group, 64/serveNVFP4PrefillTile)
		}
		return serveNVFP4PrefillTile, servePrefillKernel{name: "ServeNVFP4PrefillAttention64", keys: 64}, nil
	}
	k, ok := servePrefillTiles[hd]
	if !ok {
		return 0, servePrefillKernel{}, fmt.Errorf("tiled prefill attention: no kernel for head dim %d", hd)
	}
	// A tile is at least two rows: one row is attended alone.
	if group < 1 || 64%group != 0 || 64/group < 2 {
		return 0, servePrefillKernel{}, fmt.Errorf("tiled prefill attention: group %d does not divide 64 queries into tiles of at least 2 rows", group)
	}
	return 64 / group, k, nil
}

// servePrefillTiling returns servePrefillTileRows's tile rows and kernel for
// model cfg, or 0 and "" if no tiled kernel serves it.
func servePrefillTiling(cfg ModelConfig, nvfp4 bool) (int, string) {
	group := 0
	if cfg.NumKeyValueHeads > 0 {
		group = cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	}
	rows, k, err := servePrefillTileRows(cfg.HeadDim(), group, nvfp4)
	if err != nil {
		return 0, ""
	}
	return rows, k.name
}
