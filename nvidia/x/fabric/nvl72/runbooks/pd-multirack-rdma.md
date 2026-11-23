# Multi-Rack RDMA Prefill/Decode Disaggregation Cutover (ConnectX-8 / ConnectX-9)

- **Evidence Status:** `MODELLED` / `UNMEASURED`
- **Hardware Status:** Multi-rack ConnectX-8 (GB300 NVL72) and ConnectX-9 (Vera Rubin NVL72) KV cache transfers and NCCL GIN operations have **not** executed over a live multi-rack RDMA fabric. All multi-rack latency, bandwidth, and throughput outputs from `nvl72.PlanPDDisaggregationRates`, `nvl72.EstimateMultiRackPodEP`, and `nvl72.PlanMultiRackHierarchicalCollective` are `MODELLED` and remain `UNMEASURED` on rack hardware.
- **GB200 Multi-Rack Refusal:** `nvl72.LookupPodSpec(nvl72.GenGB200)` records no cited Tier 4 scale-out bandwidth (`Tier4ScaleOutGBps == 0`), so `nvl72.PlanPDDisaggregationRates` explicitly refuses `totalRacks > 1` on `nvl72.GenGB200`.

## 1. Multi-Rack P/D Pool Sizing (`MODELLED`)

Multi-rack disaggregation dedicates whole 72-GPU racks to prefill (`PrefillRacks`) and decode (`DecodeRacks`), streaming KV/MLA caches over Tier 4 scale-out RDMA:
- **GB300 NVL72 (`nvl72.GenGB300`):** `nvl72.TransportConnectX8RDMA` priced at `nvl72.ConnectX8GBps` (100 GB/s / `nvl72.ConnectX8NICGbps` = 800 Gb/s per GPU).
- **Vera Rubin NVL72 (`nvl72.GenVeraRubinNVL72`):** `nvl72.TransportConnectX9RDMA` priced at `nvl72.VeraRubinScaleOutGBps` (225 GB/s each way). Always inspect `nvl72.PDDisaggPlan.Conflicts`: Vera Rubin carries source disagreements on HBM4 and scale-out bandwidth (`PodSpec.Conflicts`), which must be resolved by hardware measurement before cutover.

### Example A: 4-Rack GB300 NVL72 MLA Split (`MODELLED`, `UNMEASURED`)

```json pd-plan-example
{
  "name": "gb300-4rack-connectx8-mla",
  "generation": "GB300",
  "total_racks": 4,
  "sla": {
    "PromptTokens": 4096,
    "DecodeBatchPerGPU": 64,
    "MaxTTFTMs": 250.0,
    "MaxTPOTMs": 25.0
  },
  "model": {
    "NumLayers": 61,
    "HiddenSize": 7168,
    "NumQHeads": 128,
    "NumKVHeads": 32,
    "HeadDim": 128,
    "CacheKind": "mla",
    "KVLoRARank": 512,
    "RoPEDim": 64,
    "TotalExperts": 288,
    "TopK": 8,
    "ActiveParamsBillions": 37.0,
    "TotalParamsBillions": 671.0
  },
  "rates": {
    "FP4DensePFLOPS": 15.0,
    "TensorUtilization": 0.55,
    "SFUOpsPerSec": 7e14,
    "PrefillQueueFactor": 0.15,
    "HBMUsableFraction": 0.85,
    "SpillCostWeight": 0.25
  },
  "want_transport": "connectx8-800g-rdma",
  "want_kv_bytes_per_token": 640,
  "want_total_gpus": 288,
  "want_meets_sla": true
}
```

### Example B: 2-Rack Vera Rubin NVL72 GQA Split (`MODELLED`, `UNMEASURED`)

`nvl72.PlanPDDisaggregation` refuses `nvl72.GenVeraRubinNVL72` because no default rates are assumed; use `nvl72.PlanPDDisaggregationRates` with measured `nvl72.PDRates` (`FP4DensePFLOPS: 0` resolves to `nvl72.VeraRubinFP4DensePFLOPS` = 35.0):

```json pd-plan-example
{
  "name": "verarubin-2rack-connectx9-gqa",
  "generation": "VeraRubinNVL72",
  "total_racks": 2,
  "sla": {
    "PromptTokens": 4096,
    "DecodeBatchPerGPU": 64,
    "MaxTTFTMs": 250.0,
    "MaxTPOTMs": 25.0
  },
  "model": {
    "NumLayers": 61,
    "HiddenSize": 7168,
    "NumQHeads": 128,
    "NumKVHeads": 32,
    "HeadDim": 128,
    "CacheKind": "gqa",
    "TotalExperts": 288,
    "TopK": 8,
    "ActiveParamsBillions": 37.0,
    "TotalParamsBillions": 671.0
  },
  "rates": {
    "TensorUtilization": 0.50,
    "SFUOpsPerSec": 1e15,
    "PrefillQueueFactor": 0.10,
    "HBMUsableFraction": 0.90,
    "SpillCostWeight": 0.25
  },
  "want_transport": "connectx9-rdma",
  "want_kv_bytes_per_token": 16384,
  "want_total_gpus": 144,
  "want_meets_sla": true,
  "want_has_conflicts": true
}
```

## 2. Cross-Rack `ncclboot` Rendezvous

Multi-process communicator bootstrap across racks uses `github.com/tmc/lib/nvidia/x/fabric/ncclx/ncclboot` (`ConfigFromEnv`, `ShareID`, `InitComm`) launched via `nvtelemetry nccllaunch`.

Required per-rank environment variables read by `ncclboot.ConfigFromEnv`:
- `NCCLBOOT_RANK`: global rank (`0 <= rank < NCCLBOOT_NRANKS`)
- `NCCLBOOT_NRANKS`: total ranks across participating racks (e.g., `288` for 4 NVL72 racks)
- `NCCLBOOT_LOCAL_RANK`: local CUDA device ordinal on the compute tray (`0..3`)
- `NCCLBOOT_ROOT_ADDR`: `host:port` where rank 0 serves the NCCL unique ID over TCP (or `NCCLBOOT_ID_FILE` on a shared filesystem; mutually exclusive)
- `NCCLBOOT_LISTEN_ADDR`: optional bind address override on rank 0
- `NCCLBOOT_LAUNCH_ID`: unique per-launch token to refuse stale frames from prior jobs
- `NCCLBOOT_TIMEOUT`: bootstrap deadline (defaults to `ncclboot.DefaultTimeout` = `2m`)

Example two-host RDMA / GIN bring-up check using `nvtelemetry nccllaunch`:

```sh
nvtelemetry nccllaunch -ssh -hosts rack0-tray0,rack1-tray0 -gpus-per-host 1 \
  -root-addr 10.0.0.2:29517 -C '~/src/lib/nvidia/x/fabric/ncclx' \
  -env NCCL_MNNVL_ENABLE=0 \
  -env NCCL_DEBUG=INFO -env NCCL_DEBUG_SUBSYS=INIT,NET \
  -env NCCLDEV_NATIVE_TEST=1 -env NCCLDEV_REQUIRE_GIN=1 -env NCCLDEV_QUAL_OUT=qual \
  -- ./nccldev.test -test.v -test.run 'TestNativeGinPutSignal|TestNativeQualifyMatrix'
```

Note: `NCCL_MNNVL_ENABLE=0` is required when isolating cross-rack RDMA GIN paths on multi-node NVLink systems so NCCL does not absorb peers into one LSA team.

## 3. Hierarchical EP and IBGDA Budget Check (`MODELLED`)

Evaluate Tier 4 RDMA dispatch/combine overhead and IBGDA doorbell vs CPU-proxy savings before cutover using:
- `nvl72.EstimateMultiRackPodEP` for rack-deduped Stage 1 RDMA + Stage 2 NVLink 5/6 Two-Batch Overlap (`PodEPEstimate.TBOTwoBatchNs`, `RackDedupSavingsRatio`).
- `nvl72.PlanMultiRackHierarchicalCollective` with `nvl72.MultiRackClusterSpec` (`EnableIBGDA`, `EnableSHARPv4`, `StragglerDeadlineNs`).

## 4. KV Transfer Budget and Telemetry Checklist (`UNMEASURED`)

Verify every item during canary rack cutover before shifting production traffic:

1. **Fabric & NIC Readiness (`UNMEASURED`):**
   - `ibv_devinfo` reports active ConnectX-8 / ConnectX-9 ports on every tray rail; `mlx5` and `nvidia_peermem` (or DMA-BUF) are loaded.
   - `NCCLDEV_QUAL_OUT` records `evaluated: true` with non-zero GIN backend and zero data mismatches across canary racks.
2. **KV Transfer Budget:**
   - Measure `TotalKVTransferBytes` per request and compare observed `KVTransferMs` against `nvl72.PDDisaggPlan.KVTransferMs`.
   - Confirm end-to-end CRC32C/checksum mismatch count is `0` on control-plane staging checks (`disagg.ErrCorruptKV` must abort decode immediately).
   - Confirm decode pool reservation rejects excess load before prefill runs (`disagg.ErrDecodeCapacity` backpressure).
3. **Telemetry Capture:**
   - Run `nvtelemetry record -output pd-cutover.jsonl -interval 100ms` across canary prefill and decode trays; validate with `nvtelemetry replay -strict -input pd-cutover.jsonl` and `nvtelemetry summary -input pd-cutover.jsonl`.
   - Record observed TTFT p50/p99, TPOT p50/p99, NIC port counters, and HBM3e/HBM4 residency before scaling beyond the canary rack pair.

## 5. Rollback Trigger

Abort multi-rack cutover and fall back to intra-rack P/D (`pd-gb300-nvl72.md`) if:
- Any cross-rack KV transfer fails integrity verification or exceeds `2x` modelled `KVTransferMs` at p99.
- `ncclboot.InitComm` times out or leaves abandoned ranks (recall `ncclboot.InitComm` cannot interrupt `nccl.CommInitRank`; timed-out processes must exit cleanly before relaunch).
- Any fatal XID (`48`, `79`, `119`, `149`) triggers on a rail-aligned tray without spare capacity (see `pd-failover.md`).
