"""Export the 18 graded NSA cases x {neon, carbon} as raw blobs, and recompute
analyze_err.stats with the slice-1 single-RNE bf16 cast (SLICE1 §16.5 c).

usage: nsa_export.py CHECKDIR OUTDIR
Writes OUTDIR/<key>/{o.f64,margin.f64,neon.bf16,carbon.bf16}, OUTDIR/manifest.json
and OUTDIR/err-rne.json. CPU only. Asserts the double-rounding path reproduces
CHECKDIR/out/err.json exactly, so this harness is analyze_err's arithmetic.
"""
import json
import sys
from pathlib import Path

import torch

check = Path(sys.argv[1])
outdir = Path(sys.argv[2])
sys.path.insert(0, str(check / "stage" / "scripts"))
import nsalib as L

C = L.OUTLIER_CH
KERNELS = ["neon", "carbon"]
CASES = ["nominal", "large_qkv", "vout_shift_100"]
ref_err = json.loads((check / "out" / "err.json").read_text())


def rne_bf16(x):
    """Round float64 x once to bf16 (ties to even); return float64."""
    x = x.double()
    m, e = torch.frexp(x)  # |x| = |m| 2^e, |m| in [0.5, 1)
    e = torch.clamp(e - 1, min=-126)  # |x| in [2^e, 2^(e+1))
    q = torch.ldexp(torch.ones_like(x), e - 7)
    r = torch.round(x / q) * q  # torch.round is half-to-even
    return torch.where(x == 0, x, r)


def non_out(x):
    return torch.cat([x[..., :C], x[..., C + 1:]], -1)


def stats(sol, ref, rb, tol, keep):
    atol, rtol = tol
    finite = bool(torch.isfinite(sol).all())
    err = (sol - ref).abs()
    terr = (rb - sol).abs()
    tr = terr / (atol + rtol * sol.abs())
    k = keep[..., None]
    trk = torch.where(k, tr, torch.zeros_like(tr))
    ek = torch.where(k, err, torch.zeros_like(err))
    ne = non_out(ek)
    nrows = keep.sum() * (sol.shape[-1] - 1)
    return {
        "finite": finite,
        "pass": finite and bool((tr <= 1).all()),
        "pass_nt": finite and bool((trk <= 1).all()),
        "n_bad": int((tr > 1).sum()),
        "tr_no": float(non_out(trk).max()),
        "tr_oc": float(trk[..., C].max()),
        "max_abs": float(err.max()),
        "no_max": float(ne.max()),
        "no_mean": float(ne.sum() / nrows),
        "no_n": int(nrows),
    }


def raw(t, path):
    path.write_bytes(t.contiguous().numpy().tobytes() if t.dtype != torch.bfloat16
                     else t.contiguous().view(torch.int16).numpy().tobytes())


manifest, rne, bad_harness = [], {}, []
for si, shape in enumerate(L.SHAPES):
    for case in CASES:
        key = f"s{si}_{case}"
        d = outdir / key
        d.mkdir(parents=True, exist_ok=True)
        ref = torch.load(check / "out" / "ref" / f"{key}.pt")
        qk = L.CASES[case]["qk"]
        mg = torch.load(check / "out" / "ref" / f"s{si}_margin_qk{qk:g}.pt")
        assert ref.dtype == torch.float64 and mg.dtype == torch.float64
        assert not torch.isnan(mg).any(), key
        keep = mg >= L.TIE_REL
        raw(ref, d / "o.f64")
        raw(mg, d / "margin.f64")
        rb_double = ref.to(torch.bfloat16).double()
        rb_single = rne_bf16(ref)
        diff = rb_double != rb_single
        row = {"_tie_rows": int((~keep).sum()), "_round_diff_elems": int(diff.sum())}
        if diff.any():
            row["_round_diff_index"] = [list(map(int, ix)) for ix in diff.nonzero()[:50]]
        for kname in KERNELS:
            sol_bf = torch.load(check / "out" / "kern" / kname / f"{key}.pt")
            assert sol_bf.dtype == torch.bfloat16, (key, kname, sol_bf.dtype)
            raw(sol_bf.cpu(), d / f"{kname}.bf16")
            sol = sol_bf.double().cpu()
            tol = L.tol_for(case)
            old = stats(sol, ref, rb_double, tol, keep)
            for f in ["n_bad", "tr_no", "tr_oc", "max_abs", "no_max", "no_mean"]:
                if old[f] != ref_err[key][kname][f]:
                    bad_harness.append((key, kname, f, old[f], ref_err[key][kname][f]))
            new = stats(sol, ref, rb_single, tol, keep)
            new["sum_abs_upper"] = float(non_out(torch.where(keep[..., None], (sol - ref).abs(), torch.zeros_like(ref))).sum())
            row[kname] = new
        rne[key] = row
        manifest.append({"key": key, "id": f"s{si}/{case}", "shape": [shape[k] for k in "BHSD"],
                         "atol": L.tol_for(case)[0], "rtol": L.tol_for(case)[1]})
        print(key, "round_diff", row["_round_diff_elems"], flush=True)

(outdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
(outdir / "err-rne.json").write_text(json.dumps(rne, indent=1))
print("harness mismatches vs err.json:", bad_harness)
sys.exit(1 if bad_harness else 0)
