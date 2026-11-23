#!/usr/bin/env python3
"""PyTorch F.rms_norm + residual-add benchmark matching rmsnorm-roofline shapes.

Usage on a CUDA host under gpu-lock:
  # Timed CUDA-event run (with 64 MiB cold-L2 scrub between iterations):
  gpu-lock python3 pytorch_bench.py --rows 1024 --hidden 4096 --dtype fp32 --eps 1e-5 --iters 20

  # Single-iteration Nsight Compute (ncu) capture for rmsnorm-roofline -mode analyze:
  gpu-lock ncu --csv --page raw \
    --metrics gpu__time_duration.sum,lts__t_sectors_srcunit_tex_lookup_miss.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active \
    python3 pytorch_bench.py --rows 1024 --hidden 4096 --dtype fp32 --eps 1e-5 --warmup 0 --iters 1 --l2-scrub-mb 0
"""

import argparse
import json
import statistics
import sys


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ResidualAdd + PyTorch F.rms_norm benchmark")
    p.add_argument("--rows", type=int, default=1024, help="number of token rows")
    p.add_argument("--hidden", type=int, default=4096, help="hidden dimension")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32", help="output dtype")
    p.add_argument("--eps", type=float, default=1e-5, help="RMSNorm epsilon")
    p.add_argument("--warmup", type=int, default=5, help="warmup iterations")
    p.add_argument("--iters", type=int, default=20, help="timed iterations")
    p.add_argument("--l2-scrub-mb", type=int, default=64, help="L2 scrub buffer size in MiB (0 disables)")
    p.add_argument("--verify", action="store_true", help="verify parity against float64 reference")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.rows <= 0 or args.hidden <= 0 or args.eps <= 0 or args.iters <= 0 or args.warmup < 0:
        print("pytorch_bench: invalid positive shape/eps/iters arguments", file=sys.stderr)
        return 2

    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        print(f"pytorch_bench: torch import failed: {exc}", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("pytorch_bench: CUDA device unavailable; refusing to fabricate numbers", file=sys.stderr)
        return 2

    if not hasattr(F, "rms_norm"):
        print("pytorch_bench: torch.nn.functional.rms_norm requires PyTorch >= 2.4", file=sys.stderr)
        return 2

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    x = torch.randn((args.rows, args.hidden), dtype=torch.float32, device=device)
    residual_init = torch.randn((args.rows, args.hidden), dtype=torch.float32, device=device)
    residual = residual_init.clone()
    weight = torch.ones((args.hidden,), dtype=torch.float32, device=device) + 0.1 * torch.randn(
        (args.hidden,), dtype=torch.float32, device=device
    )

    scrub = None
    if args.l2_scrub_mb > 0:
        scrub = torch.empty((args.l2_scrub_mb * 1024 * 1024 // 4,), dtype=torch.int32, device=device)

    def run_once() -> torch.Tensor:
        residual.add_(x)
        out = F.rms_norm(residual, (args.hidden,), weight, args.eps)
        if args.dtype == "bf16":
            out = out.to(torch.bfloat16)
        return out

    verified = False
    if args.verify:
        residual.copy_(residual_init)
        out = run_once()
        torch.cuda.synchronize()
        ref_r = x.double() + residual_init.double()
        inv_rms = torch.rsqrt(ref_r.pow(2).mean(dim=-1, keepdim=True) + float(args.eps))
        ref_out = (ref_r * inv_rms * weight.double()).float()
        if args.dtype == "bf16":
            ref_out = ref_out.to(torch.bfloat16)
        max_diff = (out.float() - ref_out.float()).abs().max().item()
        tol = 2e-2 if args.dtype == "bf16" else 1e-4
        if max_diff > tol:
            print(f"pytorch_bench: parity failure max_diff={max_diff} > {tol}", file=sys.stderr)
            return 1
        verified = True

    for i in range(args.warmup):
        if scrub is not None:
            scrub.fill_(i + 1)
        run_once()
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    stop_ev = torch.cuda.Event(enable_timing=True)
    times_us = []
    for i in range(args.iters):
        if scrub is not None:
            scrub.fill_(i + 100)
            torch.cuda.synchronize()
        start_ev.record()
        run_once()
        stop_ev.record()
        stop_ev.synchronize()
        times_us.append(start_ev.elapsed_time(stop_ev) * 1e3)

    median_us = statistics.median(times_us)
    out_bytes = 2 if args.dtype == "bf16" else 4
    n = args.rows * args.hidden
    fused_min_bytes = (12 + out_bytes) * n + 4 * args.hidden
    report = {
        "evidence": "MEASURED",
        "arm": "pytorch",
        "torch_version": torch.__version__,
        "device_name": torch.cuda.get_device_name(0),
        "rows": args.rows,
        "hidden": args.hidden,
        "dtype": args.dtype,
        "eps": args.eps,
        "iters": args.iters,
        "l2_scrub_mb": args.l2_scrub_mb,
        "parity_verified": verified,
        "median_us": median_us,
        "min_us": min(times_us),
        "effective_gbps_vs_fused_min": (fused_min_bytes / (median_us * 1e3)),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
