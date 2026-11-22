package budget

import paralleldraft "github.com/tmc/lib/nvidia/x/nn/spec/paralleldraft"

// paralleldraft.Compile builds KernelSource with WithPhysicalArch and no
// other options. Launches are in kernels.go, device_backbone.go and
// device_dneo.go; block sizes are fixed there except attention's and the
// head norm's, which take the head dimension. The sizes below are the
// released Qwen3-4B DNeo drafter's: head dimension 128, head rank 256,
// and a block of 16 rows against 2048 rows of context.
func paralleldraftUnits() []unit {
	const (
		dim, rank, ctx, block = 128, 256, 2048, 16
		attendSmem            = 4 * (ctx + block + 32) // kernels.go Module.Attend
		latentSmem            = 4 * rank               // kernels.go Module.FoldedRollout
	)
	const pd = "nvidia/x/nn/spec/paralleldraft/"
	return []unit{{
		name:   "paralleldraft/kernels",
		archs:  allArchs,
		source: text(paralleldraft.KernelSource),
		kernels: []kernel{
			{entry: "pd_capture", block: 256, launcher: pd + "kernels.go (*Module).Capture"},
			{entry: "pd_mofa", block: 256, launcher: pd + "kernels.go (*Module).MoFA"},
			{entry: "pd_mofa_bf16", block: 256, launcher: pd + "kernels.go (*Module).MoFABF16"},
			{entry: "pd_conv2", block: 256, launcher: pd + "kernels.go (*Module).conv2"},
			{entry: "pd_attend", block: dim, smem: attendSmem, declared: attendSmem, launcher: pd + "kernels.go (*Module).Attend"},
			{entry: "pd_matvec", block: 256, launcher: pd + "kernels.go (*Module).DenseEncode"},
			{entry: "pd_rmsnorm", block: 1024, launcher: pd + "kernels.go (*Module).DenseEncode"},
			{entry: "pd_markov_bias", block: 256, launcher: pd + "kernels.go (*Module).MarkovRollout"},
			{entry: "pd_markov_confidence", block: 256, launcher: pd + "kernels.go (*Module).MarkovRollout"},
			{entry: "pd_argmax", block: 1024, launcher: pd + "kernels.go (*Module).MarkovRollout"},
			{entry: "pd_confidence_prefix", block: 1, launcher: pd + "kernels.go (*Module).MarkovRollout"},
			{entry: "pd_folded_latent", block: 256, smem: latentSmem, declared: latentSmem, launcher: pd + "kernels.go (*Module).FoldedRollout"},
			{entry: "pd_folded_logits", block: 256, launcher: pd + "kernels.go (*Module).FoldedRollout"},
			{entry: "pd_accept_greedy", block: 1, launcher: pd + "kernels.go (*Module).AcceptGreedy"},
			{entry: "pd_gemm_bf16", block: 256, launcher: pd + "device_backbone.go (*Module).gemm"},
			{entry: "pd_rmsnorm_rows", block: 256, launcher: pd + "device_backbone.go (*Module).BackboneForward"},
			{entry: "pd_head_norm_rope", block: dim, launcher: pd + "device_backbone.go (*Module).BackboneForward"},
			{entry: "pd_swiglu", block: 256, launcher: pd + "device_backbone.go (*Module).BackboneForward"},
			{entry: "pd_add", block: 256, launcher: pd + "device_backbone.go (*Module).BackboneForward"},
			{entry: "pd_embed_bf16", block: 256, launcher: pd + "device_dneo.go (*DeviceDNeo).Draft"},
		},
	}}
}
