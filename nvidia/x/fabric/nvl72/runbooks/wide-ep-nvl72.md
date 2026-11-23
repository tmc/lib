# GB200 / GB300 NVL72 Wide-EP Bring-Up and Operations Runbook

This runbook documents the preflight, IMEX fabric verification, multi-tray
NCCL rendezvous, receive-buffer overflow sizing, host-emulation versus
device-path checklist, and live Expert Parallelism Load Balancer (EPLB)
procedure for 72-GPU Wide Expert Parallelism (Wide-EP) on a GB200 or GB300
NVL72 rack (18 compute trays x 4 Blackwell GPUs per tray).

## Evidence Boundaries

No claim in this runbook reports a measured 72-GPU NVL72 hardware run. Every
item below carries an explicit evidence label:

| Label | Meaning | Applies To |
| --- | --- | --- |
| `MODELLED` | Datasheet-grounded analytical cost model only; no rack hardware executed | `nvl72.EstimateEPAllToAll`, `nvl72.EstimateMultiRackPodEP`, `nvl72.LookupPodSpec`, `nvl72.PlanGINMultiRackEP` |
| `EMULATED` | Verified on host CPU via `cudahostemu` or single-host/loopback Go runtime | `nvl72.NVL72WideEP` (`NVL72WideEPPlan`, `NVL72WideEPDispatch`, `NVL72WideEPExpertScale`, `NVL72WideEPCombine`), `nvl72.FusedMoERouter`, `nvl72.ComputeRoutingPlan`, `ep.RankWorker`, `ep.Rebalance` |
| `COMPILED` | Compiled offline with `nvcc` / `ptxas -v` for target arch without executing on rack GPUs | Single-GPU / rack cubin suites built via `nvl72doctor -build-cubins` |
| `EXECUTED-GB10` | Ran on a single GB10 (`sm_121a`) host (no NVLink ports, no IMEX domain) | `nvl72doctor` capture fixtures and single-process local NCCL sweeps |
| `UNMEASURED` | Requires a live GB200/GB300 NVL72 rack and has not been observed | Multi-tray NVLink 5 all-to-all bandwidth, 72-rank IMEX fabric memory handles, NVSwitch multicast barriers on device, and rack-scale live EPLB P2P latency |

For executable single-host and localhost multi-process MoE expert-parallel
routing, rank-deduped dispatch/combine, capacity enforcement, and live EPLB
P2P weight shuffling (with zero cross-node bandwidth claims), see package
`github.com/tmc/lib/nvidia/x/nn/moe/ep`.

## 1. Per-Tray Preflight (`nvl72doctor`)

Status: `EXECUTED-GB10` on single-GPU captures; `UNMEASURED` on a live GB200
or GB300 NVL72 compute tray.

On each of the 18 compute trays, run `nvl72doctor` under the site GPU lock and
archive the redacted facts JSON for cross-tray comparison:

```sh
# From nvidia/x/cmd (or using a prebuilt linux/arm64 nvtelemetry / nvl72doctor binary):
go run ./nvtelemetry doctor nvl72 -profile gb300-nvl72 -save-facts "tray-${HOST}.json"

# Re-evaluate a saved capture offline (no GPU required):
go run ./nvtelemetry doctor nvl72 -profile gb300-nvl72 -facts "tray-${HOST}.json"
```

Use `-profile gb200-nvl72` for GB200 (`sm_100a`) trays and `-profile gb300-nvl72`
for GB300 (`sm_103a`) trays. Verify on every tray:

1. Driver and CUDA major version match the target toolkit (CUDA 12.9+ / 13.x for `sm_103a`).
2. Four Blackwell GPUs per tray with expected compute capability (`10.0` or `10.3`).
3. All 18 NVLink 5 ports per GPU report active state, version code 7, and remote device type switch.
4. `nvmlGpuFabricInfo_v3` reports matching MNNVL `cluster_uuid` and `clique_id` across all 18 saved tray JSON files.
5. CUDA driver attributes report switch multicast and `CU_MEM_HANDLE_TYPE_FABRIC` support.
6. Optional offline cubin bundle validation (`-build-cubins` on build host, `-load-cubins` on tray) loads every target cubin cleanly and refuses wrong-architecture controls.

## 2. IMEX Domain Verification (`nvl72.VerifyNVL72IMEXDomain`)

Status: `EMULATED` (parser and gate tested against DCGM spec fixtures);
`UNMEASURED` against a live 18-tray `nvidia-imex-ctl` daemon.

Before allocating `CU_MEM_HANDLE_TYPE_FABRIC` symmetric buffers across trays,
capture `nvidia-imex-ctl -N -j` and validate the domain with:

- `nvl72.ReadIMEX` using profile `nvl72.DCGMSpec58030` and bounded `nvl72.Limits`.
- `nvl72.IMEXLinkIssues` to detect missing, unlisted, or non-`CONNECTED` directional links.
- `nvl72.VerifyNVL72IMEXDomain` against `nvl72.GB300NVL72` (or `nvl72.GB200NVL72`), requiring:
  1. `Snapshot.Status == nvl72.DomainUp` (`"UP"`),
  2. `ObservedNodes == 18` (one IMEX node per compute tray),
  3. every tray reports `nvl72.NodeReady` (`"READY"`), and
  4. every directional tray-to-tray link reports `nvl72.ConnectionConnected` (`"CONNECTED"`) so `NVL72DomainReport.FabricAdmitted` is `true`.

Do not launch a 72-rank Wide-EP job if `VerifyNVL72IMEXDomain` returns an error.

## 3. Multi-Tray UniqueID Rendezvous (`ncclboot` and `nccllaunch`)

Status: `EMULATED` / localhost multi-process tested; `UNMEASURED` across 18 NVL72 trays.

Note: earlier gap notes in `TOOLING.md` listed multi-node UniqueID rendezvous
as missing. That gap is now filled in-repo by:

- Package `github.com/tmc/lib/nvidia/x/fabric/ncclx/ncclboot`:
  - `ncclboot.Config` and `ncclboot.ConfigFromEnv` parse `NCCLBOOT_RANK`,
    `NCCLBOOT_NRANKS`, `NCCLBOOT_LOCAL_RANK`, `NCCLBOOT_ROOT_ADDR` (or
    `NCCLBOOT_ID_FILE`), `NCCLBOOT_LISTEN_ADDR`, `NCCLBOOT_LAUNCH_ID`, and
    `NCCLBOOT_TIMEOUT` (default `ncclboot.DefaultTimeout`, 2m).
  - `ncclboot.ShareID` distributes the NCCL UniqueID from rank 0 over TCP (or
    a shared filesystem path) with versioned magic, rank/world-size, and
    launch-ID verification.
  - `ncclboot.InitComm` binds `LocalRank`'s primary CUDA context on the locked
    OS thread and initializes `nccl.CommInitRank` under context cancellation.
- Command `nvtelemetry nccllaunch` (`nvidia/x/cmd/nvtelemetry/internal/nccllaunchcmd`):
  - Launches 1 process per GPU across trays under one host-wide `gpu-lock` per
    compute tray (`-gpus-per-host 4`).

Example 18-tray (72-rank) launch shape (`UNMEASURED` on live rack hardware):

```sh
go run ./nvtelemetry nccllaunch -ssh \
  -hosts tray00,tray01,tray02,tray03,tray04,tray05,tray06,tray07,tray08,tray09,tray10,tray11,tray12,tray13,tray14,tray15,tray16,tray17 \
  -gpus-per-host 4 \
  -root-addr tray00:29517 \
  -boot-timeout 2m \
  -env NCCL_MNNVL_ENABLE=1 \
  -env NCCL_NVLS_ENABLE=1 \
  -- ./wide-ep-worker
```

## 4. Wide-EP Host Emulation vs. Device-Path Checklist

The 4-stage Wide-EP pipeline in `nvidia/x/fabric/nvl72` consists of:

1. `nvl72.NVL72WideEPPlan` (count `tokens_per_expert`, compute `expert_offsets` and deterministic `dest_slots`),
2. `nvl72.NVL72WideEPDispatch` (push routed activations into symmetric `sym_recv_x` with overflow counting),
3. `nvl72.NVL72WideEPExpertScale` (local HBM3e hot-expert path + Grace NVLink-C2C cold-expert fallback), and
4. `nvl72.NVL72WideEPCombine` (weighted Top-K gather + residual RMSNorm),
bundled by `nvl72.NVL72WideEP`.

| Path | Status | Verification Scope |
| --- | --- | --- |
| `NVL72WideEP` + `NVL72WideEPHelpers` under `EG_HOST_EMU` / `EG_EMU` | `EMULATED` | Verified against Go float64 references (`NVL72WideEPPlan.Reference`, `NVL72WideEPDispatch.ReferenceInto`, `NVL72WideEPCombine.Reference`) under `cudahostemu`. |
| `FusedMoERouter` + `ComputeRoutingPlan` | `EMULATED` / `COMPILED` | Matches warp-shuffle reduction order under `cudahostemu`; compiles for `sm_90a`..`sm_121a`. |
| `NVL72WideEP` device path (outside `EG_HOST_EMU` / `EG_EMU`) | `UNMEASURED` (**NOT IMPLEMENTED**) | Compilation intentionally halts at `#error` inside `nvl72.NVL72WideEPHelpers`. |

### Device-Path Blockers (from `nvl72/doc.go`)

Before removing the `#error` guard in `nvl72.NVL72WideEPHelpers` and executing
on rack GPUs, all five items below must be implemented and native-gated as one
design:

- [ ] **Real rank parameter**: pass the rank explicitly as a kernel parameter (`eg_nvl72_rank` currently returns `0` on the device, which would make every GPU execute as rank 0).
- [ ] **Unicast / multicast pointer pairs (`cuMulticast`)**: wire `cuMulticast` setup so `multimem.st` and `multimem.red` target multicast addresses while plain loads and barrier spins read each rank's unicast mapping, with matching emulator counter layout.
- [ ] **Bounded sys-scope wait (`eg_wait_ge_sys`)**: replace the unbounded `ld.acquire.sys.global.u32` spin in `eg_nvl72_multicast_barrier` with a bounded system-scope wait matching `stepwait`'s contract.
- [ ] **Bounded cooperative barrier abort contract**: add a configurable deadline, host-readable abort word, and per-rank arrival record identifying any non-arriving rank.
- [ ] **Emulator abort parity**: have the host emulator raise `AbortDeadline` into that abort word instead of calling `std::_Exit` on timeout.

## 5. Buffer Sizing and Receive-Overflow Guard (`ncclx.CheckRecv`)

Status: `MODELLED` for rack bandwidth/latency; `EMULATED` for exact layout and
overflow rejection checks.

- **Worst-case vs. balanced receive buffers**:
  - `ncclx.WorstCaseRecvRows(R, S, K)` (`= R * S * K`, mirrored by
    `nvl72.NVL72WideEPPlan.MaxSlotsPerRank`) bounds the case where every route
    of every rank targets one destination rank.
  - `ncclx.NewLayout` sizes `Layout.NvSCapacity` for the balanced load `S * K`
    (`WorstCaseRecvRows / R`) and requires an explicit positive
    `ncclx.Config.NumSMs` matching the cooperative grid size the loaded cubins
    were compiled for.
- **Overflow guard**:
  - Whenever `RecvSlots < MaxSlotsPerRank` (including balanced MoonEP layouts),
    validate routing histograms with `ncclx.CheckRecv` (or `Layout.CheckRecv`)
    before launch. Any skewed batch exceeding capacity is rejected with an error
    wrapping `ncclx.ErrRecvOverflow` (aliased as `nvl72.ErrRecvOverflow`).
  - Under-sized receive buffers passed to `NVL72WideEPDispatch.ReferenceInto`
    are rejected without writing output via `nvl72.ErrRecvBufferTooSmall`.

### Canonical Wide-EP Sizing Config (`MODELLED`)

The JSON block below defines a 72-rank GB300 NVL72 DeepSeek-shaped Wide-EP
sizing profile (256 logical routed experts + 32 redundant EPLB replica slots =
288 physical slots, 4 physical slots per GPU). All throughput and latency
numbers derived from this block by `nvl72.EstimateEPAllToAll` and
`nvl72.EstimateMultiRackPodEP` are `MODELLED` only.

```json
{
  "gen": "GB300",
  "num_racks": 1,
  "ranks": 72,
  "tokens_per_rank": 64,
  "hidden_size": 4096,
  "expert_inter": 2048,
  "top_k": 8,
  "num_logical_experts": 256,
  "num_redundant_experts": 32,
  "total_experts": 288,
  "num_sms": 132,
  "vmm_gran_bytes": 2097152,
  "mc_gran_bytes": 2097152,
  "rank_dedup": true
}
```

## 6. Live EPLB Rebalance Procedure

Status: `EMULATED` for placement planning (`moe.RebalanceExpertsGlobal`,
`moe.PlanExpertShuffle`) and single-host/loopback live weight shuffling
(`ep.PlanRebalance`, `ep.Rebalance`); `UNMEASURED` for NVLink 5 / NCCL P2P
weight transfers across 72 Blackwell GPUs.

1. **Aggregate expert hit counts**: collect global token-routing counts per
   logical expert across the step window (length `NumRoutedExperts`,
   non-negative).
2. **Resolve physical slot count**: call `moe.ResolveNumPhysicalExperts` to
   round `numRoutedExperts + numRedundantExperts` up to a multiple of `epSize`
   (e.g., `256 + 32 = 288` across `72` ranks = 4 slots/GPU).
3. **Compute placement deterministically on every rank**: call
   `moe.RebalanceExpertsGlobal(loads, moe.EPLBConfig{...})`. Every rank computes
   the identical `moe.EPLBPlacement` (`PhysicalToLogical`, `LogicalToPhysical`,
   `ExpertReplicaCount`, `RankLoads`) without a central bottleneck.
4. **Compute the 3-phase zero-allocation shuffle plan**: call
   `moe.PlanExpertShuffle(oldPhysicalToLogical, newPhysicalToLogical, epSize)`.
5. **Execute the 3 ordered phases into a staging shard buffer**:
   - **Phase 1 (`LocalCopies`)**: intra-rank local weight copies for experts
     already resident on the rank.
   - **Phase 2 (`P2PWaves`)**: circle-method round-robin P2P waves where each
     wave pairs disjoint ranks for contention-free transfer (bidirectional steps
     exchange source slots `SlotA <-> SlotB` and place into the first unfilled
     destination slot matching the received logical expert; unidirectional steps
     copy `RankA[SlotA] -> RankB[SlotB]`).
   - **Phase 3 (`ReplicaFills`)**: intra-rank copies populating duplicate slots
     for hot experts assigned multiple slots on the same rank.
6. **Verify and swap atomically**: verify every local slot holds its target
   logical expert ID before swapping the active placement map and shard buffer.
   On any transfer error or timeout, discard staging buffers and keep the
   previous placement active.
7. **Post-rebalance check**: confirm max/mean rank load skew drops on the next
   skewed step while numerical outputs stay within float32 parity tolerance of
   the single-process reference (`ep.MonolithicForward`).
