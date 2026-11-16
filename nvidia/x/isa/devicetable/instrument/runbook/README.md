# Measuring a node's hardware values

This runbook measures, on one node of a GB200 or GB300 NVL72 (and later a
Vera Rubin NVL72), the hardware values this module's planners read, and
writes records the device table ingests. Package
`x/isa/devicetable/instrument` lists which instrument measures which value; this is
the script that runs the ones a single GPU cannot.

It needs one compute tray under the site's GPU reservation, a CUDA 13.x
driver, `nvidia-smi`, and `numactl` for the NUMA-bound copies. It installs
nothing and needs no Go or CUDA toolkit on the node; the measuring kernels
are compiled at run time by NVRTC from the driver package. It takes about
ten minutes, most of it the GEMM, icache and launch probes.

## 1. Build the bundle (build host, no GPU)

From a clean checkout of the commit to measure with, in the `nvidia`
module:

    sh x/isa/devicetable/instrument/runbook/build.sh ../measure-bundle

Copy `../measure-bundle` to the node.

## 2. Run it (each compute tray)

    cd measure-bundle
    LABEL="gb300 tray 3" sh measure-node.sh ../measure-results

`LABEL` is recorded as the host of every record. Use a label, not the
host name. `STEPS` selects steps (default: all, in the order below).
`NCCL_RACK_CMD` runs the site's nccl-tests `all_reduce_perf` over the
whole NVLink domain, for example through the site's MPI or Slurm
launcher; without it that step is skipped.

Each step prints `PASS`, `SKIP reason` or `FAIL reason`, and writes the
same line to `steps.txt`. A skipped step measured nothing; count it as
missing, not as passed. The exit status is 1 if any step failed.

| Step | Instrument | Writes | Values |
| --- | --- | --- | --- |
| `facts` | `cudabin devicetable -measure`, bound to the GPU's NUMA node | `facts-gpuN.json` | SMs, shared memory, threads, blocks, L2, cluster sizes, memory size, stream read, local host-to-device copy, peer copy to the next GPU |
| `remote` | the same, memory bound to another NUMA node | `remote/facts-gpuN.json` | host-to-device copy from the remote node |
| `host_memory` | `/sys/devices/system/node` | `host-memory.txt` | Grace memory and cores per NUMA node |
| `nic_rate` | `/sys/class/infiniband` | `nic-rate.txt` | scale-out NIC port rates |
| `doctor` | `nvtelemetry doctor nvl72 -compile=false` | `doctor-facts.json`, `doctor.json` | NVLink link versions and states, fabric clique, IMEX domain, NCCL all-reduce and all-to-all bus bandwidth within the tray |
| `gemm` | `gemmrate.test -test.run TestGEMMRate` | `gemmrate.jsonl` | achieved BF16 and FP8 GEMM rates on GPU 0 |
| `launch_fetch` | `icacheprobe.test -test.run TestLaunchFetch` | `launch-fetch.log` | cold-code launch costs |
| `launch_gap` | `launchprobe.test -test.run TestN9Device` | `launch-gap/` | kernel boundary gaps |
| `nccl_rack` | `$NCCL_RACK_CMD` | `nccl-rack.txt` | rack-wide all-reduce bus bandwidth |

## 3. Using the results

Supply the per-GPU records to any program of this module:

    CUDADEVICETABLE_FACTS=../measure-results go test ./x/...

`devicetable.ReadFacts` reads every `*.json` in the directory, and a
record replaces, value by value, the table's values for the product it
names. Do not supply `remote/` in the same list: a record of a device
displaces an older record of the same device whole, and the remote
records hold only the remote copy rate.

Every other file is a measurement to compare by hand with the figures in
`x/fabric/nvl72`, `x/tile/tcgen05` and `x/isa/devicetable/datasheet.go`. A measured
achievable rate (stream read, NCCL bus bandwidth, GEMM rate) is kept
beside the cited peak, labelled; it does not replace it. Report each
disagreement; do not change a cited figure to match a measurement.

Send `measure-results` back. It holds no host names unless `LABEL` does;
`doctor-facts.json` is redacted by nvtelemetry doctor nvl72.
