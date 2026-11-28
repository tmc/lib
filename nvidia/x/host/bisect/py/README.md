# SGLang PL20 `exact4` Bisect Overlay Adapter

Drop-in Python adapter wiring `bisect_matcher.OpGate` into SGLang PL20 `exact4`
kernel overlay sites (`rmsnorm`, `topk`, `moe_swiglu`, `fa4_decode`) so a
deterministic greedy-token flip is isolated in **one long-lived server session**
without restarting SGLang or re-capturing weights between trials.

## Invariants

- **CUDA-graph safe & TP-rank symmetric**: every site is hashed strictly on
  `("nn.layer", layer, op, variant)`. Never include a visit count, decode step,
  tensor-parallel rank, or pointer address. Every TP rank reads the same
  pattern and makes the exact same fast-vs-stock choice with zero collective
  divergence.
- **No-restart switching**: set `NN_BISECT_FILE=/path/to/nn_bisect.pat` and
  call `overlay.begin_request()` once per request/batch boundary (outside CUDA
  graph replay). A fast probe writes each `PATTERN` atomically via
  `write_pattern_atomic` and sends one deterministic greedy request.
- **Zero overhead when unset**: when both `NN_BISECT_FILE` and `NN_BISECT` are
  unset, `overlay.active` is `False`, `overlay.allow(...)` returns `True`
  immediately, and `overlay.wrap(layer, op, fast_fn, stock_fn)` returns
  `fast_fn` directly.

## 5-Line Integration Snippet

Add `nvidia/x/host/bisect/py` to `PYTHONPATH` in the SGLang worker environment
and gate the four `exact4` op families (`rmsnorm`, `topk`, `moe_swiglu`,
`fa4_decode`):

```python
from sglang_exact4_overlay import get_default_overlay

_bisect = get_default_overlay()          # reads NN_BISECT_FILE / NN_BISECT; no-op if unset
_bisect.begin_request()                  # once per request boundary (reloads file on change)
out = _bisect.dispatch(layer_idx, "rmsnorm", fast_rmsnorm, stock_rmsnorm, x, weight)
```

For the other three `exact4` op families, pass `"topk"`, `"moe_swiglu"`, or
`"fa4_decode"` as the `op` argument (or use the convenience helpers
`allow_rmsnorm`, `allow_topk`, `allow_moe_swiglu`, `allow_fa4_decode`):

```python
if _bisect.allow_topk(layer_idx): ...
if _bisect.allow_moe_swiglu(layer_idx): ...
if _bisect.allow_fa4_decode(layer_idx): ...
```

## Running `cmd/bisect` Against a Long-Lived Server

1. Write an initial pattern to the file before starting the SGLang server.
   Use `n` to start on stock kernels or `y` to start with the overlay enabled.
   The worker requires a nonempty, valid pattern when `NN_BISECT_FILE` is set.
   Set `NN_BISECT_LOG` if the probe reads matches from a shared log file:

   ```sh
   NN_BISECT_FILE=/tmp/nn_bisect.pat \
   NN_BISECT_LOG=/tmp/nn_bisect.log \
     python3 -m sglang.launch_server ...
   ```

2. Run `cmd/bisect` under a single `gpu-lock` with `-count=1` and `-maxset=2`
   (isolates both single-layer flips and 2-layer interacting flips across
   `rmsnorm`, `topk`, `moe_swiglu`, and `fa4_decode`):

   ```sh
   gpu-lock -- go tool -C nvidia/x/cmd bisect -count=1 -maxset=2 \
     NN_BISECT=PATTERN ./probe_greedy_exact4.sh
   ```

   Where `probe_greedy_exact4.sh` atomically writes `$NN_BISECT` to
   `$NN_BISECT_FILE`, truncates `$NN_BISECT_LOG`, sends one deterministic
   greedy request (`temperature=0`), prints any `[bisect-match 0x...]` lines
   from `$NN_BISECT_LOG` to stderr, and exits `0` (tokens match) or `1`
   (token flip).

### Rules for `cmd/bisect`

- Use literal uppercase `PATTERN` (lowercase `pattern` is not expanded).
- Always pass `-count=1` for deterministic predicates; `-count` defaults to 2
  and aborts on any disagreement.
- Use `cmd/bisect` only on deterministic boolean predicates (greedy token
  identity, numerical parity, NaN checks), never on noisy timing regressions.

## Verification

```sh
python3 -m unittest discover -v -s nvidia/x/host/bisect/py
```
