// A clean-room launcher with the shape of an attention host API. Each
// entry point has a near miss for the guard its clause requires: a check
// of the wrong operand, a check that admits zero, a check that holds only
// for paged caches, or a launch condition on the other length.

#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == shape_of(__VA_ARGS__), "bad shape")

void set_params_fprop(Params &params, float softmax_scale) {
    params.scale_softmax_log2 = softmax_scale * kLog2e;
    TORCH_CHECK(softmax_scale == softmax_scale, "scale is NaN");
}

std::vector<Tensor> mha_fwd(Tensor &q, Tensor &k, Tensor &v, float softmax_scale) {
    const int seqlen_q = q.size(1);
    int seqlen_k = int(k.size(1));
    const int head_size = q.size(3);
    TORCH_CHECK(head_size >= 0, "head size");
    TORCH_CHECK(head_size <= 256, "head size");
    Params params;
    set_params_fprop(params, softmax_scale);
    if (0 < seqlen_k) {
        run_mha_fwd(params, stream());
    } else {
        out.fill_(0);
    }
    return {out};
}

std::vector<Tensor> mha_varlen_fwd(Tensor &q, Tensor &k, int max_seqlen_q, int max_seqlen_k) {
    const int head_size = q.size(2);
    TORCH_CHECK(head_size % 8 == 0, "head size");
    if (max_seqlen_k == 0) {
        out.fill_(0);
        return {out};
    }
    run_mha_fwd(params, stream(), /*paged=*/false);
    return {out};
}

std::vector<Tensor> mha_bwd(Tensor &dout, Tensor &q, Tensor &k) {
    const int seqlen_q = q.size(1);
    int seqlen_k = int(k.size(1));
    const int head_size = q.size(3);
    auto *launch = run_mha_bwd;
    if (0 < seqlen_q) {
        launch(params, stream());
    }
    return {dq};
}

std::vector<Tensor> mha_varlen_bwd(Tensor &dout, Tensor &q, int max_seqlen_q, int max_seqlen_k) {
    const int head_size = q.size(2);
    auto *launch = run_mha_bwd;
    if (max_seqlen_q > 0)
        launch(params, stream());
    return {dq};
}

std::vector<Tensor> mha_fwd_kvcache(Tensor &q, Tensor &kcache, std::optional<Tensor> &k_,
                                    std::optional<Tensor> &seqlens_k_,
                                    std::optional<Tensor> &cache_batch_idx_, bool paged_KV) {
    const int batch_size = q.size(0);
    const int seqlen_q = q.size(1);
    const int seqlen_k = kcache.size(1);
    const int head_size_og = q.size(3);
    if (k_) {
        const Tensor &k = *k_;
        TORCH_CHECK(seqlen_q <= seqlen_k, "new keys must fit");
        int n_new = k.size(1);
        CHECK_SHAPE(k, batch_size, n_new, head_size_og);
    }
    if (seqlens_k_) {
        if (paged_KV) {
            int64_t longest = n_new + seqlens_k.max().item<int64_t>();
            TORCH_CHECK(longest <= seqlen_k, "paged capacity");
        }
    }
    if (cache_batch_idx_) {
        TORCH_CHECK(cache_batch_idx.scalar_type() == kInt32, "dtype");
    }
    run_mha_fwd(params, stream(), /*force_split=*/true);
    return {out};
}
