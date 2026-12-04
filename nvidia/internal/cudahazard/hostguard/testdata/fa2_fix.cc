// The launcher of fa2_bug.cc with each guard in place. Some guards take
// a different form from the one upstream chose (an early return, a size
// comparison, a reversed operand order), so that a clause that matched
// only one spelling would fail here.

#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == shape_of(__VA_ARGS__), "bad shape")

void set_params_fprop(Params &params, float softmax_scale) {
    params.scale_softmax_log2 = softmax_scale * kLog2e;
    TORCH_CHECK(std::isfinite(params.scale_softmax_log2), "scale must be finite");
    TORCH_CHECK(FLT_MIN <= params.scale_softmax_log2, "scale must be a normal float");
}

std::vector<Tensor> mha_fwd(Tensor &q, Tensor &k, Tensor &v, float softmax_scale) {
    const int seqlen_q = q.size(1);
    int seqlen_k = int(k.size(1));
    const int head_size = q.size(3);
    TORCH_CHECK(head_size > 0 && head_size <= 256, "head size");
    Params params;
    set_params_fprop(params, softmax_scale);
    if (seqlen_k > 0 && seqlen_q > 0) {
        run_mha_fwd(params, stream());
    } else {
        out.fill_(0);
    }
    return {out};
}

std::vector<Tensor> mha_varlen_fwd(Tensor &q, Tensor &k, int max_seqlen_q, int max_seqlen_k) {
    const int head_size = q.size(2);
    TORCH_CHECK(0 < head_size, "head size");
    TORCH_CHECK(head_size % 8 == 0, "head size");
    if (max_seqlen_k == 0 || max_seqlen_q == 0) {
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
    TORCH_CHECK(head_size >= 1, "head size");
    auto *launch = run_mha_bwd;
    if (seqlen_k > 0 && seqlen_q > 0) {
        launch(params, stream());
    }
    return {dq};
}

std::vector<Tensor> mha_varlen_bwd(Tensor &dout, Tensor &q, int max_seqlen_q, int max_seqlen_k) {
    const int head_size = q.size(2);
    TORCH_CHECK(head_size != 0, "head size");
    auto *launch = run_mha_bwd;
    if (max_seqlen_q > 0 && max_seqlen_k > 0)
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
    TORCH_CHECK(head_size_og > 0, "head size");
    if (k_) {
        const Tensor &k = *k_;
        int n_new = k.size(1);
        TORCH_CHECK(seqlen_k >= n_new, "new keys must fit");
        CHECK_SHAPE(k, batch_size, n_new, head_size_og);
    }
    if (seqlens_k_) {
        int64_t longest = n_new + seqlens_k.max().item<int64_t>();
        if (paged_KV) {
            TORCH_CHECK(longest <= capacity, "paged capacity");
        } else {
            TORCH_CHECK(longest <= seqlen_k, "cache capacity");
        }
    }
    if (cache_batch_idx_) {
        TORCH_CHECK(cache_batch_idx.scalar_type() == kInt32, "dtype");
        TORCH_CHECK(cache_batch_idx.size(0) == batch_size, "one index per batch row");
    }
    if (seqlen_q == 0) {
        out.fill_(0);
        return {out};
    }
    run_mha_fwd(params, stream(), /*force_split=*/true);
    return {out};
}
