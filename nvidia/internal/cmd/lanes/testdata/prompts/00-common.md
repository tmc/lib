# Shared Implementation Instructions & Index

## 1. Index of Improvement Lanes

| Lane | File | Title | Primary Targets |
|---:|---|---|---|
| `00` | [00-common.md](00-common.md) | Shared Instructions | All lanes |
| `05` | [05-quant.md](05-quant.md) | Hardware `cvt` Quantization | `nvidia/x/cudaquant` |
| `13` | [13-prefix.md](13-prefix.md) | Prefix Cache | `nvidia/x/cudakv` |
| `68` | [68-device.md](68-device.md) | Device-Driven Steps | `nvidia/x/cudamega` |
| `69` | [69-rack.md](69-rack.md) | Rack Control Plane | `nvidia/x/rankgroup` |
| `75` | [75-faults.md](75-faults.md) | Fault Benchmark | `nvidia/x/faultbench` |
| `77` | [77-loop.md](77-loop.md) | The Loop | `nvidia/x/egraph` |
| `87` | [87-validate.md](87-validate.md) | Advise Validation | `nvidia/x/cudaprof/advise` |

### Waves (user)

- **Table stakes**: lanes `13` and `55`.

### Tiers (2026-11-08)

- **Table stakes**: `13`, `55`.
- **Big bets**: `65`, and `68`-`69`.
- **Bigger bets**, approved by the user:
  - II. Autonomous performance loop: `74`-`77`.
- Validation lane `87` checks cudaprof advise; stone `75` reuses its corpus.

---

## 2. Rules
