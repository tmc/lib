// Command nvl72doctor checks that one compute node is ready to join a GB300
// or GB200 NVL72 rack job, and reports what it could not check.
//
// Usage:
//
//	nvl72doctor [-profile gb300-nvl72] [-imex-nodes n] [-json] [-save-facts file] [-nccl=false] [-compile=false]
//	nvl72doctor [-imex-nodes n] -facts file
//
// It reads, through NVML, the driver and CUDA versions, each GPU's compute
// capability, NVLink port state, version and remote device type, and the
// GPU fabric probe (nvmlGpuFabricInfo_v3: MNNVL cluster UUID, clique ID,
// state, health), and, through the CUDA driver, each device's switch
// multicast and fabric memory handle support and its logical endpoint
// capability (package cudafabric). It lists the IMEX channel nodes,
// parses nvidia-imex-ctl -N -j, requiring the domain to list one node per
// compute tray (-imex-nodes sets another count, for a domain configured
// over fewer trays) and every node to be connected to every other, and
// asks a local Fabric Manager, if one
// answers, for partitions and NVLink training failures. It then runs an
// NCCL all-reduce and all-to-all sweep over the local GPUs in a child
// process, each size checked against a host oracle (package nccltest),
// and compiles the e-graph tile GEMMs, the tcgen05 block-scaled GEMM and
// the NVL72 multimem collectives with nvcc for the node's architecture
// and the profile's, reading registers, spills and shared memory from
// ptxas -v.
//
// A node whose GPUs are not the profile's architecture, such as a GB10
// (sm_121) development box, is not a rack node: checks only a rack node
// can pass are reported as skip, with the reason, and the command exits 0
// unless a check that applies fails. The NCCL sweep runs one communicator
// in one process, so it covers the GPUs of one tray; a cross-tray
// collective needs one process per GPU under a multi-node launcher and is
// always reported as skipped.
//
// -save-facts writes what was observed as JSON; -facts evaluates such a
// file without touching the node, so a capture from a rack can be
// reviewed elsewhere. The file is redacted with package
// github.com/tmc/lib/nvidia/x/redact: host names, addresses, GPU and
// cluster UUIDs, PCI bus IDs, clique IDs, user names in paths and this
// host's name and user become keyed tokens, equal for equal values, so
// the checks evaluate the same. With -redact-key the key is kept in a
// file and tokens match across nodes and runs. If anything identifying
// or secret remains, nothing is written. -no-redact writes the facts as
// observed. The NCCL sweep uses the GPUs: run it under the
// site's GPU lock.
package main
