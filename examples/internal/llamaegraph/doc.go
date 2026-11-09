// Package llamaegraph builds the kernel plans of a dense Llama decoder step
// with the e-graph generator in [github.com/tmc/lib/nvidia/x/egraph/cudalower].
//
// [Decode] builds one step's plans over a given number of rows. Every layer
// shares them; only the buffers bound to their inputs change:
//
//	norm:   xn = cast_bf16(rmsnorm(x, norm))
//	attnIn: qkv = xn · w_qkvᵀ [+ b_qkv]
//	post:   h = cast_bf16(attn) · w_oᵀ + x
//	        res = swiglu(cast_bf16(rmsnorm(h, ffn_norm)) · w_guᵀ) · w_downᵀ + h
//	        xn = cast_bf16(rmsnorm(res, next_norm))
//	head:   logits = xn · lm_headᵀ
//
// The row count selects the GEMM kernel [Family]: [Skinny] up to 16 rows,
// [SkinnyMMA] up to 32, and [Tile] beyond. [Layer] builds a layer's two
// plans without choosing a family, for callers that set their own kernels.
// [Rope] and [Attention] configure the directly emitted rotary and
// attention kernels, which have no term in the generator.
//
// The package only builds plans. Emitting their source, compiling it and
// binding device buffers are the caller's.
package llamaegraph
