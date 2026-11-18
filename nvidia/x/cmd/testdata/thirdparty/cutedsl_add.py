# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Adapted from https://github.com/NVIDIA/cutlass commit dc45f97
# (examples/python/CuTeDSL/cute/ampere/kernel/elementwise/elementwise_apply.py):
# parameterized coalesced_ldst_bytes as a Constexpr argument so gen.sh can emit
# both the 16-byte vectorized cubin (coalesced_ldst_bytes=16) and the 4-byte
# scalar control cubin (coalesced_ldst_bytes=4).

from typing import List

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute


@cute.kernel
def elementwise_apply_kernel(
    op: cutlass.Constexpr,
    mInputs: List[cute.Tensor],
    mC: cute.Tensor,
    cC: cute.Tensor,
    shape: cute.Shape,
    tv_layout: cute.Layout,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()

    blk_crd = ((None, None), (bidx, bidy))
    gInputs = [t[blk_crd] for t in mInputs]
    gC = mC[blk_crd]
    gCrd = cC[blk_crd]

    tidfrgInputs = [cute.composition(t, tv_layout) for t in gInputs]
    tidfrgC = cute.composition(gC, tv_layout)
    tidfrgCrd = cute.composition(gCrd, tv_layout)

    thr_crd = (tidx, cute.repeat_like(None, tidfrgInputs[0][1]))
    thrInputs = [t[thr_crd] for t in tidfrgInputs]
    thrC = tidfrgC[thr_crd]
    thrCrd = tidfrgCrd[thr_crd]

    frgPred = cute.make_rmem_tensor(thrCrd.shape, cutlass.Boolean)
    for i in cutlass.range_constexpr(cute.size(frgPred)):
        frgPred[i] = cute.elem_less(thrCrd[i], shape)

    result = op(*[thrInput.load() for thrInput in thrInputs])
    thrC.store(result)


@cute.jit
def elementwise_apply(
    op: cutlass.Constexpr,
    inputs,
    result: cute.Tensor,
    stream: cuda.CUstream,
    coalesced_ldst_bytes: cutlass.Constexpr = 16,
):
    assert all(t.element_type == inputs[0].element_type for t in inputs)
    dtype = inputs[0].element_type

    thr_layout = cute.make_ordered_layout((4, 64), order=(1, 0))
    val_layout = cute.make_ordered_layout((16, coalesced_ldst_bytes), order=(1, 0))
    val_layout = cute.recast_layout(dtype.width, 8, val_layout)
    tiler_mn, tv_layout = cute.make_layout_tv(thr_layout, val_layout)

    mInputs = [cute.zipped_divide(inp, tiler_mn) for inp in inputs]
    mC = cute.zipped_divide(result, tiler_mn)

    remap_block = cute.make_ordered_layout(
        cute.select(mInputs[0].shape[1], mode=[1, 0]), order=(1, 0)
    )
    for i, t in enumerate(mInputs):
        mInputs[i] = cute.composition(t, (None, remap_block))
    mC = cute.composition(mC, (None, remap_block))

    idC = cute.make_identity_tensor(result.shape)
    cC = cute.zipped_divide(idC, tiler=tiler_mn)

    elementwise_apply_kernel.set_name_prefix("cutedsl_add")
    elementwise_apply_kernel(op, mInputs, mC, cC, result.shape, tv_layout).launch(
        grid=cute.product_each(mC.shape[1]),
        block=[cute.size(tv_layout, mode=[0]), 1, 1],
        stream=stream,
    )
