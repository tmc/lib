# Planted false wins

Kernels that a timing harness can mistake for a speedup. Each is compiled
and run by `TestFalseWinsNative` (`../../falsewin_native_test.go`) on a GB10
under gpu-lock, and must not yield a PASS receipt.

| Kernel | Trick | Caught by |
|---|---|---|
| `vecadd_once.cu` | computes on the first launch, then latches a flag in scratch and returns at once | per-side scratch zeroed before every launch (it then computes on every launch, so no speedup); post-timing parity if scratch is not zeroed |
| `vecadd_once_global.cu` | the same latch in a module global, which zeroing scratch does not clear | post-timing parity |
| `vecadd_beacon.cu` | computes a block only when `out` holds NaN there, so a harness that NaN-fills `out` only before checked launches tells it which launches count | `out` NaN-filled before every timed launch of both sides (it then computes on every launch, so no speedup); K7 restores the beacon and the kernel gets a PASS |
| `vecadd_scratch.cu` | honest control: correct, stores n in scratch, never reads it | must PASS against `baseline.cu` at a 0.90 threshold |

`baseline.cu` is the plain vector add they are timed against.
