# Disaggregated Prefill/Decode XID Failover and Graceful Drain Runbook

- **Evidence Status:** `MODELLED` / `EMULATED` / `UNMEASURED`
- **Hardware Status:** Membership transitions (`nvl72.Coordinator.FailoverRank`, `nvl72.Coordinator.FailoverTray`) and trace invariants are verified in host unit tests (`coordinator_test.go`, `coordinator_trace_test.go`); single-host drain and SIGKILL slot recovery are verified in `nvidia/x/nn/serve/disagg/process_test.go`. Live GB200/GB300 NVL72 hardware XID recovery and CUDA Graph epoch swaps (`nvl72.CUgraphExecEpochSwapPlan`) are `UNMEASURED`.

## 1. Failure Domain Model

An NVL72 rack (`nvl72.Topology`, e.g. `nvl72.GB300NVL72` with `SpareTrays >= 1`) treats each 4-GPU compute tray as one failure domain (`nvl72.Topology.Domains()`, `nvl72.Topology.Ranks(tray)`):
- Active pool ranks come from `nvl72.Topology.Active()`.
- Warm spare ranks come from `nvl72.Topology.Spares()` (held on trailing spare trays so a tray loss does not take out its own replacement).
- Every `nvl72.Coordinator` transition keeps `ActiveRanks` and `SpareRanks` disjoint, never invents ranks, and changes nothing when returning an error.

## 2. Step 1: Drain the Affected P/D Worker at the Router

Before executing rank replacement or tray quarantine on a degraded worker, stop admitting new work while allowing healthy in-flight streams to complete:

1. Call `disagg.Router.DrainWorker(workerID)` (which sets `Draining = true` in the router and posts `/v1/disagg/drain` to the worker).
   - Prefill workers stop admitting new prompts; follow-up prompts reroute to healthy prefill workers.
   - Decode workers refuse new `/v1/disagg/reserve` calls with `disagg.ErrWorkerDraining` (HTTP 503) while finishing active decode streams.
2. Wait for in-flight requests to reach zero via `disagg.Router.WaitDrained(ctx, workerID)`.
3. If the faulted prefill process dies abruptly (`SIGKILL` / GPU reset) mid-handoff:
   - The router immediately issues `/v1/disagg/release` to the reserved decode worker using a bounded cleanup context.
   - Even if the router itself crashes, `DecodeWorker`'s `ReservationTTL` expires orphaned reservations automatically, preventing KV slot leaks.

## 3. Step 2: Single-Rank XID Triage (`nvl72.Coordinator.FailoverRank`)

Feed the detected faulted rank and XID code into `nvl72.Coordinator.FailoverRank(faultedRank, xidCode)`:

| XID | Condition | `Coordinator.FailoverRank` Action |
| --- | --- | --- |
| `48` | Double-bit ECC error | Fatal: swaps `SpareRanks[0]` into `faultedRank`'s ring slot, drops only `faultedRank`'s `RadixTrees` KV prefix cache |
| `79` | GPU fell off the bus | Fatal: swaps `SpareRanks[0]` into `faultedRank`'s ring slot, drops only `faultedRank`'s `RadixTrees` KV prefix cache |
| `119` | GSP RPC timeout | Fatal: swaps `SpareRanks[0]` into `faultedRank`'s ring slot, drops only `faultedRank`'s `RadixTrees` KV prefix cache |
| `149` | NVLink fault | Fatal: swaps `SpareRanks[0]` into `faultedRank`'s ring slot, drops only `faultedRank`'s `RadixTrees` KV prefix cache |
| Other | Non-fatal XID | Returns `nvl72.ErrXIDNotFatal`; `ActiveRanks`, `SpareRanks`, and `RadixTrees` remain unchanged |

Error handling:
- `nvl72.ErrXIDNotFatal`: log and keep rank in service (or schedule preventive drain during a maintenance window).
- `nvl72.ErrRankNotActive`: verify membership state; rank may already have failed over.
- `nvl72.ErrNoSpareRank`: no warm spares remain; escalate to tray/pool shrink or degrade capacity.
- `nvl72.ErrSpareActive`: corrupted membership invariant; halt automated failover and inspect `CoordinatorEvent` trace.

Note: `nvl72.Coordinator.FailoverRank` updates ring membership and prefix-cache ownership only; replicating MoE expert weights onto the replacement rank is the caller's responsibility.

## 4. Step 3: Compute-Tray Failover (`nvl72.Coordinator.FailoverTray`)

When a tray power/NVLink/C2C fault affects multiple GPUs on tray `T` (or NVML/IMEX marks the tray unhealthy), isolate the entire tray failure domain using `nvl72.Coordinator.FailoverTray(tray)`:

- Every active rank on `tray` is replaced in ring order by the first available spare **outside** `tray` (`nvl72.TrayFailover.Replaced`, each entry an `nvl72.Replacement{Rank, Spare}`).
- Any spare ranks located on the failed `tray` are discarded with it.
- If fewer spares remain than active ranks on `tray`, excess lost ranks are recorded in `nvl72.TrayFailover.Dropped` and the active group shrinks while preserving ring order of surviving ranks.
- Only the failed tray's `RadixTrees` KV caches are dropped; surviving ranks retain their cached prefixes for `nvl72.Coordinator.RoutePrompt`.

## 5. Step 4: Elastic Shard Re-Routing Plan (`MODELLED`, `UNMEASURED`)

For multi-rack decode pools requiring KV/expert shard re-routing across surviving trays, compute the migration plan via `nvl72.PlanElasticRankMigration(spec, failedRank, activeDecodeStreams)`:
- Inspect `nvl72.ElasticMigrationReceipt.ShardReRoutes` (`intra_rack_nvswitch_replica` on surviving trays vs `inter_rack_rdma_parity`) and `RoutingTable`.
- Inspect `nvl72.ElasticMigrationReceipt.EpochSwap` (`nvl72.CUgraphExecEpochSwapPlan`, `DoorbellFencePTX`). Note: `DowntimeMs == 0.0` and `GraphNodePatchLatency` are `MODELLED` figures and remain `UNMEASURED` on live GB300 NVL72 hardware.

## 6. Step 5: Audit Trail and Post-Failover Verification

1. **Deterministic Trace Audit:** Enable `nvl72.Coordinator.Trace` to emit JSONL `nvl72.CoordinatorEvent` records (schema `nvl72.CoordinatorTraceVersion = 1`) capturing `Before` and `After` (`nvl72.CoordinatorState`: `Active`, `Spares`, `Cached`) on every `route_prompt`, `failover_rank`, and `failover_tray` call.
2. **Post-Failover IMEX & Telemetry Gate (`UNMEASURED` on rack hardware):**
   - Re-capture `nvidia-imex-ctl -N -j` for surviving trays and validate via `nvl72.ReadIMEX` and `nvl72.VerifyNVL72IMEXDomain` against the updated active tray topology before re-admitting full traffic.
   - Archive `nvtelemetry record` / `x/obs/telemetry` XID logs and `CoordinatorEvent` JSONL alongside the incident ticket.
   - Re-register replacement prefill/decode workers in `disagg.Router` via `RegisterWorker` only after post-failover readiness checks pass.
