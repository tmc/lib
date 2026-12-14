#!/usr/bin/env python3
"""ABBA interleaved benchmark runner: Python compiled qwen3_130m (A_py) vs Go BF16Trainer (B_go).

Follows PROTOCOL.md §3:
  - Balanced interleaved A, B, B, A blocks (default 5 blocks = 10 samples/arm)
    inside a single MemoryMax=48G + gpu-lock session.
  - Identical workload: B=16 (mb=1, ga=16), T=32768, seed=0, data_seed=42,
    lr_mult=0.5, total_steps=300, --time_schedule 0, 2 untimed warmup steps,
    3 timed steps/sample (1,572,864 tokens).
  - Enforces GB10 unified-memory guard: torch.cuda.set_per_process_memory_fraction(0.35)
    on Python arm and DefaultMaxVRAMBytes (36 GiB) on Go arm.
  - Emits exact PROTOCOL.md §3.1 JSONL schema + §3.2/§3.3 summary statistics.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def query_gpu_telemetry():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        temp = float(parts[0]) if parts[0] not in ("", "[N/A]") else None
        power = float(parts[1]) if len(parts) > 1 and parts[1] not in ("", "[N/A]") else None
        return temp, power
    except Exception:
        return None, None


def mann_whitney_u_pvalue(xs, ys):
    """Exact two-sided Mann-Whitney U p-value for small samples (n1, n2 <= 15) via DP."""
    n1, n2 = len(xs), len(ys)
    combined = sorted([(v, 0) for v in xs] + [(v, 1) for v in ys], key=lambda t: t[0])
    ranks = [0.0] * (n1 + n2)
    i = 0
    while i < len(combined):
        j = i
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_r
        i = j
    r1 = sum(r for r, (_, grp) in zip(ranks, combined) if grp == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u = min(u1, u2)
    has_ties = len(set(xs + ys)) < (n1 + n2)
    if not has_ties and n1 <= 15 and n2 <= 15:
        @lru_cache(maxsize=None)
        def ways(a, b, inv):
            if inv < 0:
                return 0
            if a == 0 or b == 0:
                return 1 if inv == 0 else 0
            return ways(a - 1, b, inv) + ways(a, b - 1, inv - a)

        total = math.comb(n1 + n2, n1)
        tail = sum(ways(n1, n2, k) for k in range(int(u) + 1))
        return min(1.0, 2.0 * tail / total), u
    mu = n1 * n2 / 2.0
    sigma = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    z = abs(u - mu) / max(sigma, 1e-12)
    p = math.erfc(z / math.sqrt(2.0))
    return p, u


def summarize(vals):
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    mean = statistics.mean(s)
    sd = statistics.stdev(s) if n > 1 else 0.0
    q25 = s[n // 4] if n >= 4 else s[0]
    q75 = s[(3 * n) // 4] if n >= 4 else s[-1]
    return {
        "n": n,
        "median": round(med, 3),
        "mean": round(mean, 3),
        "p25": round(q25, 3),
        "p75": round(q75, 3),
        "iqr": round(q75 - q25, 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
        "cv_pct": round(100.0 * sd / max(mean, 1e-12), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data", default=os.path.expanduser("~/swe-pretrain-gb10/swe_pretrain_data"))
    ap.add_argument("--repo", default=os.path.expanduser("~/swe-pretrain-gb10/swe-pretrain"))
    ap.add_argument("--go-bin", default=os.path.expanduser("~/swe-pretrain-gb10/step7/swepretrain"))
    ap.add_argument("--py-venv", default=os.path.expanduser("~/swe-pretrain-gb10/.venv/bin"))
    ap.add_argument("--go-commit", required=True)
    ap.add_argument("--py-commit", default="5e2639e+be7e4ae7")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jsonl_path = os.path.join(args.out_dir, "abba_samples.jsonl")
    summary_path = os.path.join(args.out_dir, "abba_summary.json")

    go_sha = sha256_file(args.go_bin)
    py_train = os.path.join(args.repo, "baselines", "qwen3_130m", "train.py")
    py_sha = sha256_file(py_train)

    py_wrapper = os.path.join(args.out_dir, "py_train_capped.py")
    with open(py_wrapper, "w") as f:
        f.write(
            "import runpy, sys, torch\n"
            "torch.cuda.set_per_process_memory_fraction(0.35, device=0)\n"
            f"sys.argv[0] = {py_train!r}\n"
            f"runpy.run_path({py_train!r}, run_name='__main__')\n"
        )

    schedule = [(b, arm) for b in range(args.blocks) for arm in ("A_py", "B_go", "B_go", "A_py")]
    sample_idx = {"A_py": 0, "B_go": 0}
    records = []
    tokens_per_sample = args.steps * 16 * 32768

    with open(jsonl_path, "w") as jf:
        for run_i, (blk, arm) in enumerate(schedule):
            sidx = sample_idx[arm]
            sample_idx[arm] += 1
            sdir = os.path.join(args.out_dir, f"run_{run_i:02d}_b{blk}_{arm}_s{sidx}")
            if os.path.exists(sdir):
                shutil.rmtree(sdir)
            os.makedirs(sdir, exist_ok=True)

            if arm == "A_py":
                env = dict(
                    os.environ,
                    HF_HUB_OFFLINE="1",
                    TOKENIZERS_PARALLELISM="false",
                    SWE_PRETRAIN_TRAIN_SECONDS="3600",
                )
                cmd = [
                    os.path.join(args.py_venv, "torchrun"),
                    "--standalone", "--nproc_per_node=1",
                    py_wrapper,
                    "--data", args.data,
                    "--out", sdir,
                    "--seed", "0",
                    "--batch", "16",
                    "--grad_accum", "16",
                    "--seq_len", "32768",
                    "--sparse_embed_reduce", "0",
                    "--time_schedule", "0",
                    "--lr_mult", "0.5",
                    "--steps", "300",
                    "--max_steps", str(args.steps),
                    "--save_resume", "0",
                    "--log_every", "1",
                    "--eval_split", "__none__",
                ]
                p = subprocess.run(cmd, cwd=args.repo, env=env, capture_output=True, text=True)
                if p.returncode != 0:
                    print(p.stdout[-2000:], p.stderr[-2000:], file=sys.stderr)
                    raise RuntimeError(f"Python arm failed at run {run_i} (rc={p.returncode})")
                summ = json.load(open(os.path.join(sdir, "summary.json")))
                logs = [json.loads(l) for l in open(os.path.join(sdir, "train_log.jsonl")) if l.strip()]
                wall_s = float(summ["train_seconds"])
                step_ms = float(summ["step_s_mean"]) * 1000.0
                tok_s = tokens_per_sample / wall_s
                loss_first = float(logs[0]["loss"])
                loss_last = float(logs[-1]["loss"])
                peak_vram_mb = round(float(summ.get("peak_vram_gb", 0.0)) * 1000.0, 1)
                commit = args.py_commit
                bsha = py_sha
                mpt = os.path.join(sdir, "model.pt")
                if os.path.exists(mpt):
                    os.remove(mpt)
            else:
                cmd = [
                    args.go_bin,
                    "--data", args.data,
                    "--out", sdir,
                    "--batch", "16",
                    "--mb", "1",
                    "--seq-len", "32768",
                    "--ce-chunk", "4096",
                    "--steps", "300",
                    "--warmup", "2",
                    "--max-steps", str(args.steps),
                    "--lr-mult", "0.5",
                    "--seed", "0",
                    "--save-final=false",
                ]
                p = subprocess.run(cmd, capture_output=True, text=True)
                if p.returncode != 0:
                    print(p.stdout[-2000:], p.stderr[-2000:], file=sys.stderr)
                    raise RuntimeError(f"Go arm failed at run {run_i} (rc={p.returncode})")
                summ = json.load(open(os.path.join(sdir, "summary.json")))
                wall_s = float(summ["train_seconds"])
                step_ms = float(summ["step_s_mean"]) * 1000.0
                tok_s = float(summ["tok_s_mean"])
                loss_first = float(summ["loss_first"])
                loss_last = float(summ["loss_last"])
                peak_vram_mb = None
                commit = args.go_commit
                bsha = go_sha

            temp_c, power_w = query_gpu_telemetry()
            rec = {
                "arm": arm,
                "sample_idx": sidx,
                "block_idx": blk,
                "run_order": run_i,
                "commit": commit,
                "binary_sha256": bsha,
                "steps": args.steps,
                "tokens": tokens_per_sample,
                "wall_s": round(wall_s, 4),
                "tok_s": round(tok_s, 2),
                "step_ms": round(step_ms, 2),
                "loss_first": round(loss_first, 6),
                "loss_last": round(loss_last, 6),
                "gpu_temp_c": temp_c,
                "gpu_power_w": power_w,
                "peak_vram_mb": peak_vram_mb,
            }
            records.append(rec)
            jf.write(json.dumps(rec) + "\n")
            jf.flush()
            print(
                f"[{run_i+1:2d}/{len(schedule)}] blk={blk} {arm:4s} s={sidx} | "
                f"step_ms={rec['step_ms']:8.2f} tok_s={rec['tok_s']:8.1f} "
                f"loss={loss_first:.4f}->{loss_last:.4f} temp={temp_c}C pwr={power_w}W",
                flush=True,
            )

    a_ms = [r["step_ms"] for r in records if r["arm"] == "A_py"]
    b_ms = [r["step_ms"] for r in records if r["arm"] == "B_go"]
    a_tok = [r["tok_s"] for r in records if r["arm"] == "A_py"]
    b_tok = [r["tok_s"] for r in records if r["arm"] == "B_go"]

    a_sum = summarize(a_ms)
    b_sum = summarize(b_ms)
    pval, u_stat = mann_whitney_u_pvalue(a_ms, b_ms)
    speedup_pct = (a_sum["median"] - b_sum["median"]) / a_sum["median"] * 100.0
    speedup_x = a_sum["median"] / b_sum["median"]

    parts_a = [a_ms[0::3], a_ms[1::3], a_ms[2::3]]
    part_meds = [statistics.median(p) for p in parts_a]
    drift_ms = max(part_meds) - min(part_meds)
    drift_pct = drift_ms / a_sum["median"] * 100.0

    summary = {
        "blocks": args.blocks,
        "steps_per_sample": args.steps,
        "tokens_per_sample": tokens_per_sample,
        "A_py_commit": args.py_commit,
        "A_py_sha256": py_sha,
        "B_go_commit": args.go_commit,
        "B_go_sha256": go_sha,
        "A_py_step_ms": a_sum,
        "B_go_step_ms": b_sum,
        "A_py_tok_s": summarize(a_tok),
        "B_go_tok_s": summarize(b_tok),
        "median_delta_ms": round(a_sum["median"] - b_sum["median"], 3),
        "median_speedup_pct": round(speedup_pct, 3),
        "median_speedup_x": round(speedup_x, 4),
        "mann_whitney_u": u_stat,
        "mann_whitney_p": pval,
        "A_py_3split_medians_ms": [round(x, 3) for x in part_meds],
        "A_py_drift_band_ms": round(drift_ms, 3),
        "A_py_drift_band_pct": round(drift_pct, 3),
    }
    with open(summary_path, "w") as sf:
        json.dump(summary, sf, indent=2)
    print("=== ABBA SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
