# Intra-Rack Prefill/Decode Disaggregation on GB300 / GB200 NVL72

- **Evidence Status:** `MODELLED` / `EMULATED` / `UNMEASURED`
- **Hardware Status:** No GB200 NVL72 or GB300 NVL72 rack run has been observed in this repository. All rack-scale latency, throughput, and bandwidth figures produced by `nvl72.PlanPDDisaggregationRates` are `MODELLED`; multi-rank kernel execution of `nvl72.NVL72KVPageTransfer` is `EMULATED` under `nvidia/x/nn/hostemu`; live NVLink 5 / IMEX rack transfers remain `UNMEASURED`.
- **Single-Host Loopback Boundary:** Wire framing, CRC32C checks, slot backpressure, SIGKILL cleanup, and two-process P/D orchestration are verified only on a single host over loopback TCP/Unix sockets in `github.com/tmc/lib/nvidia/x/nn/serve/disagg`.

## 1. Rack Topology and Pre-Flight IMEX Domain Gate

A single GB300 NVL72 (`nvl72.GB300NVL72`) or GB200 NVL72 (`nvl72.GB200NVL72`) rack has 18 compute trays × 4 GPUs = 72 GPUs inside one NVLink 5 / NVSwitch domain (`nvl72.TransportNVLink5IntraRack`). Intra-rack disaggregation partitions the rack on compute-tray boundaries (4 GPUs per tray) so prefill and decode pools share one NVSwitch fabric without crossing Tier 4 RDMA.

Before admitting disaggregated KV allocations across compute trays:

1. Capture per-tray host readiness facts under the site GPU lock:

   ```sh
   nvtelemetry doctor nvl72 -profile gb300-nvl72 -save-facts tray-$HOST.json
   ```

   Compare `cluster_uuid` and `clique_id` across all 18 trays (must match identically).

2. Capture the IMEX daemon domain snapshot and validate it with `nvl72.ReadIMEX` (using profile `nvl72.DCGMSpec58030`) followed by `nvl72.VerifyNVL72IMEXDomain`:

   ```sh
   nvidia-imex-ctl -N -j > imex-rack.json
   ```

   Gate requirements enforced by `nvl72.VerifyNVL72IMEXDomain`:
   - `nvl72.NVL72DomainReport.DomainStatus == nvl72.DomainUp` (`"UP"`)
   - `nvl72.NVL72DomainReport.ObservedNodes == nvl72.Topology.Trays` (`18` for `nvl72.GB300NVL72`)
   - Every tray reports `nvl72.NodeReady` (`"READY"`)
   - `nvl72.IMEXLinkIssues` returns zero directional link faults (every peer link is `nvl72.ConnectionConnected`)
   - `nvl72.NVL72DomainReport.FabricAdmitted == true`

   Do not proceed to multi-tray KV allocation if `FabricAdmitted` is false.

## 2. Intra-Rack Tray-Split Planning (`MODELLED`)

Use `nvl72.PlanPDDisaggregationRates` with caller-measured `nvl72.PDRates` (never rely on uncited defaults in `nvl72.PlanPDDisaggregation` for production capacity planning). Every non-queueing field of `nvl72.PDRates` (`FP4DensePFLOPS`, `TensorUtilization`, `SFUOpsPerSec`, `HBMUsableFraction`, `SpillCostWeight`) must be supplied explicitly; `nvl72.LookupPodSpec` records no cited FP4 dense peak for `nvl72.GenGB300` or `nvl72.GenGB200`, so `PDRates.FP4DensePFLOPS` must be measured with a large dense FP4 GEMM on the target rack.

Prefer MLA (`nvl72.CacheMLA`: `KVLoRARank` FP8 + `RoPEDim * 2` BF16 = 640 B/token/layer for DeepSeek-V3-shaped models) over uncompressed GQA (`nvl72.CacheGQA`) when evaluating intra-rack KV transfer footprints.

Example `MODELLED` single-rack GB300 NVL72 planning input (validated against `nvl72.PlanPDDisaggregationRates` by `pd_runbook_test.go`; rates below are illustrative model placeholders, `UNMEASURED` on GB300 hardware):

```json pd-plan-example
{
  "name": "gb300-single-rack-mla",
  "generation": "GB300",
  "total_racks": 1,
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
  "want_transport": "nvlink5-intra-rack",
  "want_kv_bytes_per_token": 640,
  "want_total_gpus": 72,
  "want_meets_sla": true
}
```

Inspect the returned `nvl72.PDDisaggPlan`:
- Verify `PrefillGPUs + DecodeGPUs == 72` and `PrefillGPUs % 4 == 0` (whole compute trays).
- Verify `TransferTransport == nvl72.TransportNVLink5IntraRack`.
- Check `EstimatedTTFTMs <= PDSLA.MaxTTFTMs` and `EstimatedTPOTMs <= PDSLA.MaxTPOTMs` (`MeetsSLA == true`).

## 3. `NVL72KVPageTransfer` Emulation and Compile Gate

`nvl72.NVL72KVPageTransfer` emits the zero-copy NVLink 5 / Grace NVLink-C2C paged KV/MLA transfer kernel using `st.global.v4.u32` peer stores (`eg_fabric_peer_ptr`), system-scope release ordering (`fence.acq_rel.sys` + `st.release.sys.global.u32`), and decode-side acquire polling (`ld.acquire.sys.global.u32`), with optional Grace LPDDR5X C2C overflow staging (`UseGraceC2CStaging`).

1. **Host emulation gate (`EMULATED`, no GPU required):**

   ```sh
   (cd nvidia && go test -count=1 -v -run TestNVL72KVPageTransfer ./x/fabric/nvl72)
   ```

   Confirms 8-rank and 72-rank MLA direct NVLink 5 and GQA C2C-staged transfers match `nvl72.NVL72KVPageTransfer.Reference` byte-for-byte under `nvidia/x/nn/hostemu`.

2. **Target compile gate (`UNMEASURED` on sm_103a until run with nvcc >= 12.9 under `gpu-lock`):**

   ```sh
   CUDA_NVL72_NATIVE=1 CUDA_NVL72_NATIVE_ARCH=sm_103a \
     gpu-lock go test -count=1 -v ./x/fabric/nvl72
   ```

3. **Single-host control-plane & wire-framing dry run:**

   ```sh
   (cd nvidia && go test -count=1 -race -v ./x/nn/serve/disagg)
   ```

## 4. Hardware Qualification Checklist (`UNMEASURED`)

Before promoting a single-rack GB300/GB200 P/D split from `MODELLED` to hardware-qualified, record measurements under an authorized rack reservation:

- [ ] Real `nvidia-imex-ctl -N -j` capture across all 18 trays passes `nvl72.VerifyNVL72IMEXDomain`.
- [ ] Measured per-GPU dense FP4 GEMM TFLOPS and softmax SFU ops/sec replace placeholder `nvl72.PDRates`.
- [ ] Measured intra-rack NVLink 5 unidirectional KV page transfer throughput vs `nvl72.LookupPodSpec` `Tier2NVLinkGBps` (1,800 GB/s datasheet figure).
- [ ] Measured Grace NVLink-C2C staging throughput when HBM3e usage exceeds `HBMUsableFraction * HBMCapacityGB` (277 GB/GPU on GB300, 186 GB/GPU on GB200).
- [ ] End-to-end TTFT and TPOT p50/p99 logged alongside `nvtelemetry record` streams and verified against `nvl72.PDDisaggPlan`.
