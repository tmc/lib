# `kernelreceipt/v0` Specification

Package `receipt` (`github.com/tmc/lib/nvidia/x/host/receipt`) implements the
vendor-neutral **`kernelreceipt/v0`** JSON wire format, validation rules, gate
definition digests, and re-execution verifier (`cudabin receipt` and
`cudabin verify`). Package `receipt` imports only the Go standard library.

A receipt answers two questions about a candidate GPU kernel relative to a
baseline kernel:

1. **Correctness:** Did the candidate produce bit-exact (or declared
   within-tolerance) outputs on a deterministic input generator when the output
   buffer was pre-filled with quiet `NaN`?
2. **Speedup:** Under randomly interleaved device-event paired timing, did the
   lower bound of the 95% bootstrap confidence interval for median speedup clear
   the declared threshold?

When `verdict` is `"PASS"` and `end_to_end` is absent (`scope` is
`"isolated_kernel"`), `Receipt.StatusNote()` reports:

```text
faster in isolation (warm L2), 3 runs, medians 1.0452–1.0470, worst CI [1.0436, 1.0464], not verified end to end
```

naming the timing section's L2 mode (`warm` or `flushed`) and the
independent runs behind it. A gate-version-2 receipt, timed in one run,
reports `faster in isolation (warm L2, 1 run; between-run spread not
measured), not verified end to end`.

What `cudabin verify` asserts, including when it may repeat that statement
(only after re-timing), is specified in [VERIFY.md](VERIFY.md). The Lean
model of that decision, its theorems, and what they do and do not cover are
in [lean/README.md](lean/README.md).

---

## 1. JSON Wire Format

Receipts are UTF-8 JSON objects with `format` equal to `"kernelreceipt/v0"`.
Conforming parsers MUST reject unknown fields and trailing tokens after the
top-level JSON object. Conforming producers and validators MUST reject host
filesystem prefixes (such as `/Users/`, `/home/`, `/Volumes/`, or `C:\Users\`)
anywhere in string fields.

```json
{
  "format": "kernelreceipt/v0",
  "created_at": "2026-11-18T23:00:00Z",
  "verdict": "PASS",
  "scope": "isolated_kernel",
  "baseline": {
    "sha256": "sha256:<64-lowercase-hex>",
    "source_hint": "tutorial.cubin.hex",
    "kernel": "add_kernel",
    "launch": {
      "grid": { "mode": "ceil_div_1d", "elems_per_program": 1024 },
      "block": [128, 1, 1],
      "shared_mem_bytes": 0,
      "param_offset": 0,
      "args": [
        { "name": "param_0", "kind": "global_ptr", "size_bytes": 8, "align_bytes": 16 }
      ]
    }
  },
  "candidate": {
    "sha256": "sha256:<64-lowercase-hex>",
    "source_hint": "b128_w4_a16.cubin.hex",
    "kernel": "add_kernel",
    "launch": {
      "grid": { "mode": "ceil_div_1d", "elems_per_program": 128 },
      "block": [128, 1, 1],
      "shared_mem_bytes": 0,
      "param_offset": 0,
      "args": [
        { "name": "param_0", "kind": "global_ptr", "size_bytes": 8, "align_bytes": 16 }
      ]
    }
  },
  "checks": [
    {
      "name": "static-contract",
      "definition_digest": "sha256:e166d7c2b59d65a1a524445c0d0d0adf88a03ee4235a3408c06d9740376f36c2",
      "tool": "cudabin",
      "tool_sha256": "sha256:<64-lowercase-hex>",
      "verdict": "PASS"
    },
    {
      "name": "device-parity",
      "definition_digest": "sha256:<64-lowercase-hex>",
      "tool": "cudabin",
      "tool_sha256": "sha256:<64-lowercase-hex>",
      "verdict": "PASS"
    },
    {
      "name": "paired-timing",
      "definition_digest": "sha256:<64-lowercase-hex>",
      "tool": "cudabin",
      "tool_sha256": "sha256:<64-lowercase-hex>",
      "verdict": "PASS"
    }
  ],
  "correctness": {
    "workload": "vector_add_f32",
    "reference": "ieee754_float32_sum",
    "input": {
      "generator": "modular_linear_f32_v1",
      "seed": 1,
      "n": 67108864,
      "dtype": "f32"
    },
    "tolerance": { "mode": "bit_exact" },
    "max_abs_diff": 0,
    "max_ulp": 0,
    "mismatches": 0,
    "verdict": "PASS"
  },
  "timing": {
    "n": 67108864,
    "warmup": 20,
    "rounds": 200,
    "seed": 1,
    "order_randomization": "interleaved_bernoulli_pcg64",
    "bootstrap_resamples": 2000,
    "baseline_median_us": 3404.12,
    "candidate_median_us": 3272.55,
    "median_speedup": 1.0402,
    "ci95": [1.0394, 1.0409],
    "threshold": 1.02,
    "device_name": "NVIDIA GB10",
    "driver_version": "580.173.02",
    "persistence_reset": true,
    "post_parity": {"checked": 25, "passed": 25},
    "verdict": "PASS"
  },
  "extensions": {
    "nvidia": {
      "sm_target": "sm_121a",
      "cuda_driver_version": "13.0",
      "baseline": {
        "registers": 22,
        "param_bytes": 48,
        "param_count": 6,
        "shared_bytes": 0,
        "req_ntid": [128, 1, 1],
        "required_align": [16, 16, 16],
        "encodings_verified": true,
        "contract_complete": true,
        "launch_ok": true,
        "sass_parity": "equal",
        "misaligned_control": "caught (param 0 offset 4B is not 16-byte aligned: LDG.E.128 at add_kernel+0x120)"
      },
      "candidate": {
        "registers": 22,
        "param_bytes": 48,
        "param_count": 6,
        "shared_bytes": 0,
        "req_ntid": [128, 1, 1],
        "required_align": [16, 16, 16],
        "encodings_verified": true,
        "contract_complete": true,
        "launch_ok": true,
        "sass_parity": "equal",
        "misaligned_control": "caught (param 0 offset 4B is not 16-byte aligned: LDG.E.128 at add_kernel+0x120)"
      }
    }
  }
}
```

### Field Rules

- **Top-level fields:**
  - `format`: MUST be `"kernelreceipt/v0"`.
  - `created_at`: RFC 3339 UTC timestamp (`Z` offset required).
  - `verdict`: `"PASS"` or `"FAIL"`. MUST be `"PASS"` if and only if every
    check in `checks` is `"PASS"`, `correctness` is present and `"PASS"`,
    `timing` is present and `"PASS"` with `ci95[0] >= threshold`, `quality`
    (when present) is `"PASS"`, and (when
    `scope == "end_to_end"`) `end_to_end` is present and `"PASS"`. An early-gate
    `"FAIL"` receipt (for example, rejected at `static-contract` or
    `device-parity`) omits downstream unexecuted sections (`correctness` and/or
    `timing`).
- **`timing`:** `l2` is optional: `"warm"` (the default when absent) or
  `"flushed"`. `l2_bytes`, `l2_scrub_bytes` and `persistence_reset` are set
  by the timer. A flushed section MUST have `l2_bytes > 0`,
  `l2_scrub_bytes >= 2 * l2_bytes` and `persistence_reset: true`; a warm
  section MUST have no `l2_scrub_bytes`. See
  [VERIFY.md](VERIFY.md#l2-mode). Every timing section MUST record
  `persistence_reset: true` and `post_parity: {"checked": c, "passed": p}`
  with `1 <= c <= rounds` and `p == c`: `c` randomly chosen timed candidate
  launches were parity-checked after timing began. See
  [VERIFY.md](VERIFY.md#post-timing-parity-and-scratch). A timing section
  written before these rules lacks both fields and fails validation; such a
  receipt must be reissued (VERIFY.md, v0 → v1 item 12).
  - `checks`: a `timing` section MUST be backed by a `paired-timing` check,
    a `correctness` section by a `device-parity` check, and a `quality`
    section by a `paired-quality` check, and vice versa.
  - `checks[].tool` and `checks[].tool_sha256` name the producer and the
    digest of its executable (`ToolDigest`). They are the producer's word,
    not evidence: `verify` reports each recorded digest beside its own in an
    `info:` line and never checks it, so no outcome, status or note depends
    on it.
  - `scope`: `"isolated_kernel"` (`end_to_end` MUST be omitted) or
    `"end_to_end"` (`end_to_end` MUST be present).
- **`baseline` and `candidate` (`KernelArtifact`):**
  - `sha256`: `"sha256:<64-lowercase-hex>"` over the **raw decoded binary ELF
    bytes** (after hex-decoding `.cubin.hex` if stored as hex text).
  - `source_hint`: optional plain basename (no `/` or `\` or `..`).
  - `kernel`: non-empty entry symbol name.
  - `launch`:
    - `grid`:
      - `"ceil_div_1d"` (`elems_per_program > 0`): grid is
        `[ceil(n / elems_per_program), 1, 1]`.
      - `"fixed"` (`dims: [gx, gy, gz]`, all `> 0`).
      - `"tile_2d"` (`tile_m > 0`, `tile_n > 0`): grid is
        `[ceil(N / tile_n), ceil(M / tile_m), 1]`.
    - `block`: `[bx, by, bz]`, all `> 0`.
    - `cluster`: optional `[cx, cy, cz]`, all `> 0` (reserved for thread-block
      cluster launches).
    - `shared_mem_bytes`: dynamic shared memory bytes (`uint32`).
    - `param_offset`: byte offset applied to parameter 0 (`>= 0`).
    - `args`: optional parameter descriptors (`kind` in `"global_ptr"`,
      `"scalar"`, `"tensor_map"`; `align_bytes` `0` or a power of two).
    - `assumes`: optional shape assumptions the kernel relies on, such as
      `[{"param": "n", "multiple_of": 16}]`. Every tested `n`
      (`correctness.input.n`, `timing.n`) MUST satisfy them. See
      [VERIFY.md](VERIFY.md#shape-assumptions).
- **`quality` (`Quality`, optional):** the paired evaluation of a lossy
  candidate, one whose outputs differ from the baseline's on purpose
  (quantized weights, FP8 attention, skipped steps). See
  [§5](#5-paired-quality-lossy-candidates). Receipts without it serialize
  exactly as before.
- **`extensions.nvidia` (`NVIDIAExtension`):**
  - Optional vendor-specific static facts (`sm_target`, `cuda_driver_version`,
    `toolkit_version`, `baseline`, `candidate`, including optional
    `tma_descriptors`). Core receipt validation works with `extensions` omitted.

---

## 2. Canonical Digests

Every digest string has the form `"sha256:"` followed by 64 lowercase ASCII
hexadecimal digits.

### Gate `definition_digest`

A gate's `definition_digest` hashes the compact UTF-8 JSON serialization (no
whitespace, no trailing newline, no HTML escaping) of:

```json
{"name":"<gate-name>","params":{"<k1>":"<v1>","<k2>":"<v2>"}}
```

where `params` keys are sorted in ascending UTF-8 byte order (omitting `"params"`
only when the map is empty). Standard gate parameter maps:

1. **`static-contract`** (`sha256:e166d7c2b59d65a1a524445c0d0d0adf88a03ee4235a3408c06d9740376f36c2`):
   `clauses="target,resources,alignment,access,async,waits"`,
   `encodings="exact_16b"`, `misaligned_control_offset="4"`,
   `sass_parity="bounded_equiv"`.
2. **`device-parity`**: `dtype`, `generator`, `n` (base-10 integer),
   `nan_prefill="true"`, `reference`, `tolerance`, `workload`.
3. **`paired-timing`**: `bootstrap_resamples`, `clock="cuda_events"`,
   `min_speedup` (`%g` shortest decimal), `n`, `order_randomization`,
   `pcg_stream="0x9e3779b97f4a7c15"`, `rounds`,
   `statistic="median_speedup_ci95_lower"`, `warmup`, and (gate version 2)
   `gate_version="2"`, `persistence_reset="before_each_timed_launch"`,
   `post_parity="random_timed_candidate_launches"`. A flushed timing section
   adds `l2="flushed"` and
   `l2_scrub="before_each_timed_launch_at_least_2x_l2"`. A gate-version-3
   section (with `runs`) sets `gate_version="3"`,
   `statistic="worst_run_ci95_lower"`, and adds `runs` (the run count) and
   `run_seeds="pcg_draws"`.
4. **`shape-assumptions`**: `method="probe_parity_v1"`, `n0` (base-10
   integer), `probes` (the probe sizes, base 10, comma-separated, in order),
   `input_guard="0x7fa5a5a5"`, `output_guard="0x7fc00000"` and
   `guard_elems="max(1024, elems_per_program)"` (the probe guard tails).
5. **`paired-quality`**: `bootstrap_resamples`, `eval_digest`, `k` (only for
   `recall_at_k`), `max_drop` (`%g` shortest decimal), `max_item_drop`
   (`%g`, only when set), `metric`, `min_base_mean` (`%g`, only when set),
   `min_n`, `n`, `pcg_stream="0x9e3779b97f4a7c15"`,
   `power="planted_shift_2x_max_drop"`, `seed`,
   `statistic="mean_paired_delta_ci95_percentile"`.

`quality.eval_digest` uses the same encoding with name `"quality-eval"` and
params `eval_set` (`quality.eval_set_sha256`), `k` (only for `recall_at_k`),
`metric` and `scorer`. It pins the evaluation set's bytes, the scorer and its
version, the metric and k.

Python reference implementation:

```python
import hashlib, json

def gate_definition_digest(name: str, params: dict[str, str]) -> str:
    obj = {"name": name}
    if params:
        obj["params"] = dict(sorted(params.items()))
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()
```

---

## 3. Correctness & Input Generator (`modular_linear_f32_v1`)

For index $i \in [0, n)$ and unsigned 64-bit `seed`, let $k = i + \text{seed} \pmod{2^{64}}$:

$$a[i] = \text{float32}(k \bmod 4096) \times 0.25 + 1.0$$
$$b[i] = \text{float32}(k \bmod 8192) \times 0.5 - 3.0$$
$$\text{want}[i] = \text{float32}(a[i] + b[i])$$

All constants ($0.25 = 2^{-2}$, $0.5 = 2^{-1}$, $1.0$, $-3.0$) and bounded
integer remainders are exact in IEEE-754 binary32. Before launching each kernel,
the device output buffer MUST be filled with quiet `NaN` (`0x7fc00000`) so an
unlaunched or short-grid kernel fails parity. Under `tolerance.mode == "bit_exact"`,
every element MUST satisfy `Float32bits(got[i]) == Float32bits(want[i])`
(`mismatches == 0`, `max_ulp == 0`, `max_abs_diff == 0`). Schema fields
`ulp` (`max_ulp`) and `abs_rel` (`atol`, `rtol`) are reserved for matrix/tensor
workloads; `kernelcheck` returns `cuda.ErrUnsupported` for non-`bit_exact`
execution in v0. Mode `bound` judges each element against its own error
bound: `tolerance.bound` names the bound's source and algorithm (such as
`errbound/v1`), the precision it was derived for, SHA-256 digests of the
FP64 references and bounds, how many elements were certified, and the
bound's looseness. A certified element passes iff
`|float64(got) - ref| <= err·(1 + 2⁻⁴⁰)` in float64; NaN fails.

---

## 4. Interleaved Paired Timing & Verification Rule

1. **Trial order (`interleaved_bernoulli_pcg64`):** Seed Go's `math/rand/v2`
   64-bit PCG-XSL-RR generator with `(seed, 0x9e3779b97f4a7c15)`. For each round
   $r \in [0, \text{rounds})$ (`rounds >= 10`):
   - Draw `coin = rng.IntN(2)`.
   - If `coin == 0`, time one launch of `baseline` then one launch of
     `candidate`; if `coin == 1`, time `candidate` then `baseline`.
   - For `seed = 1`, the first 10 `rng.IntN(2)` draws are
     `[1, 1, 1, 1, 1, 0, 1, 0, 1, 1]`.
   - Each launch is bracketed by device stream events (`cuEventRecord` +
     `cuEventElapsedTime`), never host wall-clock timers.
   - Before each timed launch, outside the events, the timer zeroes that
     side's own scratch buffer, resets L2 persistence
     (`cuCtxResetPersistingL2Cache`, then the persisting limit held at 0)
     and, in flushed mode, writes `4 * l2_bytes` bytes.
   - `out` is NaN-filled before every timed launch of both sides, outside
     the events. After `max(4, rounds/8)` timed candidate launches, chosen
     at random from a `crypto/rand` seed, `out` is compared bit for bit
     with the reference (`post_parity`). Any mismatch makes the receipt
     FAIL at `device-parity`.
   - Per-round speedup ratio is `ratio[r] = base_time[r] / cand_time[r]`.
2. **Bootstrap 95% interval:** Continuing on the same `rng` state after the
   `rounds` coin flips, draw `B = 2000` bootstrap resamples of length `rounds`
   (`idx = rng.IntN(rounds)`), compute each resample's median, sort the `B`
   medians ascending, and take `[meds[int(0.025*B)], meds[int(0.975*B)-1]]`
   (indices `50` and `1949` for `B = 2000`).
3. **Decision rule:** Timing passes (`"PASS"`) iff `ci95[0] >= threshold` (with
   self-consistency invariant `ci95[0] <= median_speedup <= ci95[1]`).
   In gate version 3 steps 1–2 run R ≥ 3 times, each in its own process,
   with order seed `RunSeeds(seed, R)[i]` for run `i`; the top-level
   numbers are the worst run's (smallest `ci95[0]`, first on a tie), so
   timing passes iff every run's `ci95[0] >= threshold`. See VERIFY.md,
   "Independent runs".
   Before timing, the `shape-assumptions` check runs bit-exact parity of
   both kernels at each probe size and fails if a kernel fails at a size its
   own contract's `assumes` does not exclude (VERIFY.md, "Shape
   assumptions").
4. **Re-verification rule (`Verify` / `cudabin verify`):**
   - Exact fields (`baseline.sha256`, `candidate.sha256`, `receipt.validate`,
     `definition_digest`s, static ELF `.nv.info` counts, and 6-clause SASS
     contract facts) MUST match byte-for-byte / value-for-value.
   - Re-measured paired timing MUST **reproduce the verdict** (every
     observed run's `ci95[0] >= recorded.threshold` agrees with
     `recorded.verdict`), not identical raw microsecond medians, re-timed in
     the recorded L2 mode with persistence reset and, for gate version 3, in
     at least 3 independent runs.
   - Re-run probes MUST fail at exactly the recorded probe sizes.
   - A verify that did not re-time (`-static`) asserts nothing about timing:
     it reports `timing unverified (static)`, never a speedup. No digest
     covers the timing numbers, so a consistently forged timing section
     passes every static check (see [VERIFY.md](VERIFY.md)).

---

## 5. Paired Quality (Lossy Candidates)

A speedup bought by changing outputs is a result only with its quality cost.
The `quality` section records that cost as a paired comparison: the
baseline and the candidate are scored on the same evaluation items, and the
statistic is the mean over items of the change, candidate minus baseline.

```json
"quality": {
  "eval": "synthetic-exact_match",
  "eval_set_sha256": "sha256:<64-lowercase-hex>",
  "scorer": "receipt-test/exact_match@1",
  "eval_digest": "sha256:<64-lowercase-hex>",
  "metric": "exact_match",
  "n": 1000,
  "min_n": 150,
  "seed": 1,
  "bootstrap_resamples": 2000,
  "base_scores_sha256": "sha256:<64-lowercase-hex>",
  "cand_scores_sha256": "sha256:<64-lowercase-hex>",
  "base_mean": 0.604,
  "cand_mean": 0.603,
  "mean_delta": -0.001,
  "ci95": [-0.007, 0.005],
  "max_drop": 0.02,
  "power": {"planted_drop": 0.04, "planted_mean_delta": -0.025,
            "planted_ci95": [-0.031, -0.019], "planted_verdict": "FAIL"},
  "tail": {"n": 1000, "p99": 1, "max": 1, "over": 12},
  "worst": [{"item": "add3-017", "base": 1, "cand": 0}, ...],
  "verdict": "PASS"
}
```

1. **Metrics.** Every score is higher-is-better except `kl_mean`'s.
   - `exact_match`: 1 if the output equals the reference answer, else 0.
   - `mean_logprob`: the mean natural-log probability per token of a fixed
     text; perplexity is `exp(-score)`.
   - `recall_at_k` (`k > 0`): for one query, the fraction of its `k` nearest
     neighbours under the baseline's embeddings that are also in the
     candidate's top `k`. The baseline scores 1. This metric exists because
     a cosine similarity of 0.99 between embeddings can still reorder
     neighbours.
   - `kl_mean`: the mean per-token `KL(reference || model)`, in nats, of the
     next-token distributions on a fixed text, teacher-forced; the reference
     is the baseline's FP64 logits. Lower is better, and the section
     records `"better": "lower"` (the field is absent for every other
     metric). It is a proxy, not a downstream evaluation: the section's
     `detail` MUST begin with `proxy only`, and a speedup note says so (step 8).
     The baseline's file holds its own divergence from the reference (zero,
     or a rerun's noise); scores MUST be non-negative. Each score is the
     exact KL over the full vocabulary at each position, averaged over the
     item's positions; sampled estimators (k1, k2, k3) are not accepted,
     since k1 cancels across signs and k3 is not additive, and divergences
     from different stages are never summed.

   `exact_match` and `recall_at_k` are *bounded*: every score lies in
   `[0, 1]`.
2. **Score files.** One JSON object per line, `{"item": ID, "score": X}`,
   where ID is a string or a number. A line may also carry `"n_tokens": N`,
   the positive number of tokens a per-token mean such as `mean_logprob`
   averages; it is checked but does not yet enter the section. Any other
   key is an error. An item listed more than once (several
   runs) is averaged. Both files must score the same items. `n` is the
   number of items. `base_scores_sha256` and `cand_scores_sha256` are the
   digests of the two files' bytes.
3. **Interval.** `delta[i] = cand[i] - base[i]` over items in sorted ID
   order. Seed the PCG with `(seed, 0x9e3779b97f4a7c15)`. Draw
   `bootstrap_resamples` resamples of length `n` (`idx = rng.IntN(n)`), sum
   each in draw order and divide by `n`, sort the means, and take
   `[means[int(0.025*B)], means[int(0.975*B)-1]]`. Means are computed the
   same way, by summing in order.
4. **Floor.** `min_n` MUST satisfy `min_n >= 100` and, for a bounded metric,
   `min_n * max_drop >= 3`, computed exactly on `max_drop`'s shortest
   decimal (its JSON text), so `100 * 0.03` meets it. The second condition is the
   rule of three. When no item changes, the interval collapses to `[0, 0]`,
   yet zero changes in `n` items still allow a rate of change up to about
   `3/n` at 95% confidence. With `max_drop = 0` a bounded metric can never
   PASS.
5. **Evidence.** With `w[i]` the worsening of item `i` (`base - cand`, or
   `cand - base` for `kl_mean`; positive is a loss):
   - `power`: the comparison for a planted candidate `planted_drop =
     2 * max_drop` worse than the baseline and as noisy as the real one:
     `planted[i] = delta[i] - mean_delta + (plant(base[i]) - base[i])`,
     where `plant` moves a score `planted_drop` in the worse direction,
     clamped to `[0, 1]` for a bounded metric and to `>= 0` for `kl_mean`.
     The interval uses the same seed; `planted_verdict` is the interval
     rule below applied to `planted_ci95`. An item already at the floor
     cannot degrade, so an evaluation the baseline scores 0 on has no
     power.
   - `tail`: `n`, the nearest-rank 99th percentile `p99` of `w` (index
     `ceil(0.99 n) - 1` of `w` sorted ascending), `max`, and `over`, the
     count of items with `w[i] > max_drop`. A mean hides one bad item; the
     tail does not. Maxima compare only at equal `n`.
   - `worst`: the `min(5, n)` items with the largest `w`, ties by item ID
     (byte order), each with its averaged `base` and `cand` scores.
   - `max_item_drop` (optional, continuous metrics only): a single-item
     floor.
   - `min_base_mean` (optional, `exact_match` and `recall_at_k` only, in
     `(0, 1]`): the score the baseline must reach. Two configs that both
     answer every item wrong agree perfectly; a stated reference floor
     keeps that agreement from accepting anything. Fix it from a
     baseline-only run before comparing any candidate. (For
     `exact_match` the power rule already withholds every `PASS` on a
     baseline below 0.5, since the planted drop moves only correct items.)
6. **Verdict**, in order (for `kl_mean`, negate each interval first, so a
   rise in divergence is a drop: PASS needs `ci95[1] <= max_drop` and FAIL
   `ci95[0] > max_drop`):
   - `WITHHELD` if `n < min_n`, even when the interval lies wholly below
     `-max_drop`;
   - `FAIL` if `max_item_drop > 0` and `tail.max > max_item_drop`, detail
     `item outlier`;
   - `PASS` if `ci95[0] >= -max_drop` — unless `min_base_mean > 0` and
     `base_mean < min_base_mean`, which is `WITHHELD` with detail
     `reference below floor`, or else `planted_verdict` is also `PASS`,
     which is `WITHHELD` with detail `no detection power`: the evaluation
     cannot tell a degradation of `planted_drop` from none;
   - `FAIL` if `ci95[1] < -max_drop`;
   - `WITHHELD` otherwise, because the interval straddles `-max_drop`.

   `detail` is exactly the `"; "`-join of the tags that apply, in the order
   `proxy only`, `item outlier`, `reference below floor`, `no detection
   power`. An underpowered
   evaluation therefore never passes. The
   `paired-quality` check records `PASS` only for a `PASS` section, and
   `FAIL` for both `FAIL` and `WITHHELD`.
7. **Consistency.**
   - `ci95[0] <= mean_delta <= ci95[1]`, and all values are finite.
   - For a bounded metric, the means lie in `[0, 1]` and the interval
     in `[-1, 1]`.
   - `k` is set iff the metric is `recall_at_k`.
   - `better` is `lower` iff the metric is `kl_mean`, whose means are
     non-negative.
   - `planted_drop = 2 * max_drop`; `planted_ci95` brackets
     `planted_mean_delta`.
   - `tail.n = n`, `p99 <= max`, `over > 0` iff `max > max_drop`;
     `worst` holds `min(5, n)` items in order, the first worsening by
     exactly `tail.max`.
   - The verdict and detail equal the rule above.

   Conformance vectors (score files plus the section they produce) are in
   `testdata/quality/`.
8. **Re-verification.** `cudabin verify -base-scores F -cand-scores G`
   recomputes the section from the score files, with no GPU, and requires
   the same verdict and `n`. Without score files the quality claim is
   `unverified`, and no speedup is stated. For `kl_mean` a reproduced
   speedup statement is followed by `; quality proxy only (kl_mean)`: a
   proxy alone never certifies downstream accuracy. The score files are
   not checked for truth: a verifier that wants that re-runs the
   evaluation.

---

## 6. CLI Usage & Exit Codes

Both subcommands follow the standard three-code exit convention:

| Exit code | `cudabin receipt` | `cudabin verify` |
|---|---|---|
| `0` | Candidate passed all gates (`verdict: "PASS"`) | Local re-check agreed with receipt (`verify: AGREE`) |
| `1` | Candidate rejected (`verdict: "FAIL"`; receipt still written) | Disagreement or tampered receipt (`verify: DISAGREE`) |
| `2` | Setup error (bad flags, missing file, no `gpu-lock` / GPU) | Setup error (missing file, malformed JSON, no `gpu-lock` / GPU without `-static`) |

### Commands

```sh
# 1. Produce a receipt on an NVIDIA GPU host under gpu-lock:
gpu-lock cudabin receipt \
  -base baseline/tutorial.cubin.hex -base-launch baseline/tutorial.launch \
  -cand candidates/b128_w4_a16.cubin.hex -cand-launch candidates/b128_w4_a16.launch \
  -out triton-vecadd-b128_w4_a16.receipt.json
#    Add -l2 flushed to scrub L2 before every timed launch (default: warm),
#    -runs R for R >= 3 independent timing runs (default 3), and
#    -assume-n-multiple K when both kernels need n % K == 0.

# 2. Re-verify all static, numerical parity, shape-assumptions, and
#    paired-timing gates on a GPU host (-timing-runs R overrides the recorded
#    number of runs, R >= 3):
gpu-lock cudabin verify triton-vecadd-b128_w4_a16.receipt.json

# 3. Verify SHA-256 digests, schema/statistical invariants, ELF .nv.info, and
#    6-clause SASS contracts on any CPU-only machine (macOS/Linux, no GPU):
#    (uses adjacent .sass sidecar, nvdisasm on PATH, or local pure-Go ISA tables
#    from `go generate -run gensasstables ./x/isa/sass`)
cudabin verify -static triton-vecadd-b128_w4_a16.receipt.json
```

---

## 7. Measured `sm_121a` Receipt & Cross-Machine Verification

Measured on NVIDIA GB10 (`sm_121a`, driver `580.173.02`, CUDA driver `13.0`,
`nvidia-smi` compute-app count `0` before and after inside `gpu-lock`) comparing
Triton 3.7.1 tutorial `01-vector-add` baseline (`tutorial.cubin.hex`,
`elems_per_program=1024`, `threads=128`, 28 registers, 16-byte global alignment)
against the `BLOCK_SIZE=128, num_warps=4` winner (`b128_w4_a16.cubin.hex`,
`elems_per_program=128`, `threads=128`, 14 registers, 4-byte global alignment)
over $n = 2^{26} = 67{,}108{,}864$ `float32` elements (`warmup=20`,
`rounds=200`, `seed=1`, `threshold=1.02`):

| Artifact / Run | Observed Result |
|---|---|
| Baseline SHA-256 (`tutorial.cubin.hex`) | `sha256:537ae4eb25080eec2c4a06ec04f1dba0c6cf80b4d7b9a00f9c8bc8f49c2b94a1` |
| Candidate SHA-256 (`b128_w4_a16.cubin.hex`) | `sha256:06b08d2964d7d1495c521cf2b772eac1c7c477aca7fb6ad5dad8a4ba6a27f1eb` |
| Run 1 (`gpu-lock cudabin receipt`, `linux/arm64` GB10) | `PASS` (`faster in isolation, not verified end to end`): `0` parity mismatches (`0` ULP); baseline median `3650.14 us`, candidate median `3508.40 us`, median speedup `1.0407x`, 95% CI `[1.0392, 1.0416]` $\ge 1.02$ |
| Run 2 (`gpu-lock cudabin verify`, clean dir on `linux/arm64` GB10) | Exit `0` (`verify: AGREE`): 37/37 fields agree; independent paired-timing run measured `3644.93 us` vs `3493.26 us`, median speedup `1.0435x`, 95% CI `[1.0423, 1.0441]` $\ge 1.02$ |
| Run 3 (`cudabin verify -static`, `darwin/arm64` CPU-only host, no GPU, no `nvdisasm`, no `.sass` files) | Exit `0` (`verify: AGREE`): 30/30 static/schema/digest/ELF/SASS fields agree (`skipped: device-parity, paired-timing (mode=static)`); running without `-static` exits `2`; swapped cubins, flipped `verdict`, widened `ci95`, and tampered ELF register counts exit `1` (`DISAGREE`). Run with the v0 verifier; v1 prints `timing unverified (static)` for this run, because static mode did not re-time |


---

## 8. Refutation Receipts (Parity Sections)

A refutation receipt records that a published kernel fails its own
correctness contract on named inputs. It replaces `correctness` with a
`parity` section graded from tensor bytes, and adds `inputs`, `oracles`,
`oracle_agreement`, `controls`, `claim_scope` and, optionally, `claim`. The
full contract is the slice-1 spec (SLICE1); this section lists what the Go
package implements.

- **Subjects.** A candidate or control with `"kind": "program"` and
  `"replay": "run"` is a program the verifier runs through its own embedded
  driver. It carries `runtime`, `driver_sha256`, `entry`, `init`, `env`
  (required, even when empty) and `process`. A ported subject also carries
  `original` and `port`. A program subject carries no `kernel` or `launch`.
  The `baseline` is optional. Without one, there may be no `timing` and no
  `end_to_end`.
- **Bundle.** Inputs, oracle outputs and subject outputs are blobs named by
  digest in a content-addressed directory (`blobs/sha256/<hex>`, next to the
  receipt by default). Files with `"source": "environment"` (authors'
  originals and reference oracles) are supplied by the verifier.
- **Grading** is normative f64 arithmetic: an unfused tolerance
  `float64(rtol*|c|) + atol`, exactly rounded sums (Shewchuk), and a single
  RNE rounding for `@dtype`. Its id, `f64_unfused_fsum_v1`, is in the gate
  digest.
- **Gate digest.** With `parity`, the `device-parity` definition digest is
  gate version 2: `GateDefinitionDigest("device-parity", params)` with
  `gate_version="2"`, `grading`, and JCS (RFC 8785) digests of `inputs`,
  `oracles` with `oracle_agreement`, the verdict-deciding spec (everything
  in `parity` but the recorded results and `detection.e_min`), the subjects
  (`candidate`, `controls`) and `claim_scope`. Each JCS digest covers the
  parsed Go section re-encoded, not the producer's bytes. `claim` is
  informational and not under the digest. Without `parity` the v0 map is
  unchanged.
- **Verdict.** `parity.verdict` is `PASS`, `FAIL` or `WITHHELD`
  (`oracle_disagreement`, `exclusion_bound` or `non_discriminating`). The
  `device-parity` check is `PASS` iff it is `PASS`. `PASS` is forbidden for a
  run-only candidate. `refutes` lists the discriminating failing cases and
  is non-empty exactly when the verdict is `FAIL`.

`RecordParity` fills a section's recorded results from a bundle, and
`ParityGateDigest` gives its definition digest. A producer runs both after
writing the evidence.

```bash
# Recompute every recorded result from the bundle on any machine, no GPU:
cudabin verify -static -env site-checkout/ nsa.receipt.json
# -> verify: AGREE (receipt=FAIL, parity recomputed from stored outputs (not re-run)) scope: ...
```
