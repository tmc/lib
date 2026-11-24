// Package ncclx provides NCCL 2.31 device-API resources, GIN and symmetric
// window tables, structured Inspector log/OTLP/stall decoding, cross-rank
// collective joins, RAS JSON/text diagnostics, host-oracle collective
// verification, multi-rank collective transports and rank groups, and MoonEP
// NVLink symmetric expert-parallel buffers, without nvcc or cgo.
//
// [NewWindowTable] allocates and registers symmetric windows and resolves
// their LSA, multicast and peer addresses into a descriptor
// ([WindowTable.Descriptor]) that a kernel reads through the accessors of
// [TableSource].
//
// [NewDevCommSession] creates a device communicator with LSA barriers,
// low-latency all-to-all buffers, and GPU-Initiated Networking (GIN)
// signals, counters and barriers ([QueryGinCapability] and
// [GinCapabilityFromProperties] inspect [GinCapability] backend support;
// [DevCommSession.GinDescriptor] constructs a [GinDescriptor] and
// [GinDescriptor.Bytes] and [DecodeGinDescriptor] pack and unpack the
// reserved GIN handles in the 32-byte nccldevGinDesc device layout of
// [TableSource]; [WindowTable.PutSignal] (validated with [DataTypeSize]),
// [WindowTable.Signal] and [WindowTable.WaitSignal] issue host-initiated
// one-sided RMA).
// [Toolchain.CompileAndLink] compiles kernel source that includes
// [HeaderName] with NVRTC to LTO-IR and links it with libnccl_device.ltoir
// through nvJitLink, so the kernel can call ncclDevComm_Rank,
// ncclLsaBarrierSessionInit, ncclGin_C_init, ncclGinPut, ncclGinSignal,
// ncclGinWaitSignal, ncclGinFlush, ncclGinBarrierSessionInitAllContexts,
// ncclTeamWorld, ncclTeamLsa, ncclTeamRail, ncclGetLocalPointer,
// ncclGetPeerPointerTeam and the rest of nccl_device_wrapper.h.
//
// [PlanGreenComm] and [OpenGreenComm] split a device into a green context
// for a persistent kernel and one for NCCL collectives.
//
// Two consumers are prepared for hardware not yet available. The
// BackendNCCLGin backend of github.com/tmc/lib/nvidia/x/cudamega emits a
// persistent megakernel that puts to and waits on a peer rank through the
// GIN calls above; the loopback backend beside it stays a single-GPU test
// double. A window's multicast address (Window.Multimem, read in a kernel
// with nccldevMultimem) is the operand of the multimem.st and
// multimem.ld_reduce instructions that
// github.com/tmc/lib/nvidia/x/fabric/nvl72 plans.
//
// Tests are gated by environment variables. NCCLDEV_LINK_TEST=1 compiles
// and links without a GPU: the device-API probes, the cudamega
// BackendNCCLGin worker, and multimem PTX compiled by NVRTC for sm_90a,
// sm_100a and sm_103a (refused for sm_89). NCCLDEV_NATIVE_TEST=1, under an
// inherited GPU lock, runs on devices; NCCLDEV_LTOIR overrides the device
// library path and NCCLDEV_INCLUDE the directory holding
// nccl_device_wrapper.h, which otherwise is looked up next to the device
// library (include or ../include) and then in /usr/include. The two-rank GIN and multicast tests skip, giving the
// reason, when the communicator reports no GIN backend or no multicast;
// NCCLDEV_REQUIRE_GIN=1 and NCCLDEV_REQUIRE_MULTICAST=1 turn those skips
// into failures.
//
// The native tests, gated on NCCLDEV_NATIVE_TEST=1 and an inherited GPU
// lock, run on one rank. On a GB10 (48 SMs, sm_121a, driver 580.173.02,
// NCCL 2.31.2, CUDA 13.4) on 2026-11-04 and 2026-11-05 they established:
//
//   - A kernel storing through window 0's LSA address from an uploaded
//     descriptor wrote window 0's buffer; aimed at window 1, it left window
//     0 untouched. DevCommCreate refused a multicast requirement, which the
//     device does not support.
//   - A linked kernel synced two LSA barriers and reported rank 0 of 1, an
//     80-byte barrier session, sizeof(ncclDevComm) equal to that of
//     [nccl.DevComm] (248), and a peer pointer equal to the host's
//     LsaDevicePointer. Given a communicator copy claiming rank 5 of 9 it
//     reported 5 of 9; the same source with the two calls replaced by
//     constants did not. Linked without libnccl_device.ltoir it was
//     refused with an unresolved extern function.
//   - A GIN and hybrid-barrier kernel (ginProbeSource, calling
//     ncclGin_C_init, ncclGinPut, ncclGinSignal, ncclGinWaitSignal,
//     ncclGinFlush, ncclGinBarrierSessionInitAllContexts,
//     ncclGinBarrierSessionSync, ncclTeamWorld, ncclTeamLsa, ncclTeamRail
//     and ncclGetLocalPointer) compiled and linked into a 1,679,456-byte
//     sm_121a CUBIN, reported a 96-byte GIN barrier session and a 368-byte
//     hybrid barrier session, resolved world/LSA/rail team sizes (1, 1, 1),
//     and matched ncclGetLocalPointer(win, 0) against the host's
//     LsaDevicePointer (0x2240200000). On a single-rank GB10 communicator
//     QueryGinCapability reported HostRMASupport=true and GinTypeNone
//     (supported=false), and DevCommCreate cleanly refused a GIN resource
//     requirement when no multi-rank GIN transport is active. The GIN device
//     path is compiled/linked; loopback-emulated; never executed over a network.
//   - With a persistent kernel holding every thread slot of a 40-SM green
//     context, 100 AllReduce calls on the 8-SM green context each
//     completed (p50 about 1.1 ms for 256 KiB) with exact output while the
//     kernel kept running. An AllReduce on a second stream of the 40-SM
//     context waited for the kernel, as one beside a kernel holding all 48
//     SMs of the primary context did: NCCL's collective kernel runs only on
//     its stream's green context. The driver makes 4 coscheduled groups of
//     8 SMs, so the 40 + 8 split requires IgnoreCoscheduling.
//
// On a 2x NVIDIA L4 host (58 SMs, sm_89, PCIe PHB, driver 580.178.04,
// NCCL 2.31.2, CUDA 12.9) on 2026-11-06, the one-rank and two-rank native
// tests (using [FormatComputeArch] to select sm_89) established:
//
//   - NCCL 2.31.2's apt-packaged /usr/lib/x86_64-linux-gnu/libnccl_device.ltoir
//     (libnccl-dev 2.31.2-1+cuda12.9) is compiled with minimum architecture
//     sm_90 and refuses sm_89 targets at nvJitLink time ("ERROR 90 in LTOIR
//     arch newer than target arch"). Rebuilding libnccl_device.ltoir from a
//     detached worktree of the NCCL repository at tag v2.31.2-1 (commit
//     7b83616d, ~/tmp/lib-wt-llama-megakernel/20261106-p10/wt-nccl-v2.31.2)
//     with "make -C bindings/ir clean ltoir LTO_IR_ARCH=sm_89" and passing
//     NCCLDEV_LTOIR=~/tmp/lib-wt-llama-megakernel/20261106-p10/nccl-ltoir-sm89-v2.31.2/libnccl_device.ltoir
//     (847,784 bytes, sha256 8d5879490770194c...) to [FindToolchain] links and
//     runs sm_89 device kernels cleanly without modifying the system package.
//   - TestNativeDescriptorABI verified on-device sizeof and offsetof across
//     all 8 fields of nccldevGinDesc (32 bytes) and all 9 fields of
//     nccldevTable against the Go ABI constants, and caught a planted
//     signal0/signalCount field-swap mutant.
//   - TestNativeGreenAllReduce partitioned the 58-SM L4 (14 groups of 4 SMs,
//     IgnoreCoscheduling not required) into a 48-SM kernel green context
//     (288 blocks) and an 8-SM collective green context, completing 100
//     AllReduce calls (p50 1108 us, max 3326 us, 0 mismatches across
//     101 x 65536 elements) while the persistent kernel advanced from 64 to
//     576 heartbeats; an AllReduce on a second stream of the 48-SM kernel
//     partition blocked until the persistent kernel stopped.
//   - TestNativeTwoRank initialized a 2-rank communicator across devices 0
//     and 1 (world=2, LSA=2, minStride=2), resolved both ranks' symmetric
//     window LSA peer addresses (rank 0 [0x2720400000, 0x2d20400000],
//     rank 1 [0x1b20400000, 0x2120400000]), synced a 2-rank device LSA
//     barrier (ncclLsaBarrierSessionInit + ncclLsaBarrierSessionSync), and
//     verified cross-GPU LSA peer writes from rank 0 read back on rank 1
//     (128/128 words matched 0xcafe0000..0xcafe007f), while the mandatory
//     no-peer-write control (doWrite=0 on a zeroed window) rejected 128/128
//     words. On PCIe without an RDMA NIC, QueryGinCapability reported
//     GinTypeNone (Supported=false, HostRMASupport=true); the GIN device
//     path remains compiled/linked; loopback-emulated; never executed over
//     a network, and multicast remains unverified.
//
// On the same L4 host on 2026-11-11, TestNativeLSAWorkload ran its kernels
// on one rank and on two LSA peers. Two ranks summed each other's 64
// float32 elements exactly in device code between LSA barriers and
// exchanged 8 words in each direction through LSA peer pointers, each in
// the sender's slice of the receiver's window. A kernel that read only its
// own window, or wrote at the receiver's slice, passed on one rank and
// failed on two; one that wrote no sum, or dropped the third word of a
// by-value ncclTeam parameter, failed on both. The same exchange through
// ncclLLA2ASession send and recv passed for two epochs in a row; sending
// the receiver's word failed on two ranks, and sending to the receiver's
// slice left a slot unsent, so recv never returned.
//
// # GIN qualification
//
// TestNativeGinPutSignal runs the GIN probe of internal/ginprobe, either
// over the first two GPUs of one process (nccl.InitAll) or, under
// nccllaunch, with one process per rank (see Running on RDMA hosts).
// Rank 0 writes a fresh 4 KiB pattern into its window and, between two
// world GIN barriers (ncclGinBarrierSessionInitAllContexts,
// ncclGinBarrierSessionSync), issues ncclGinPut into the destination's
// window with a signal, a data-free ncclGinSignal, and ncclGinFlush. The
// destination is rank 1 in one process; under nccllaunch it is the first
// rank of the last host, or the rank NCCLDEV_GIN_PEER names, and only its
// process judges the run. The destination polls each signal with
// ncclGinReadSignal against a %globaltimer deadline, calls
// ncclGinWaitSignal only once the put signal has risen, and reads the
// words back; the host reads the region too. A put is accepted only if
// its signal rose by exactly one and every word matched. The control rows
// skip the put: the put signal must time out and no word may land, while
// the data-free signal must still arrive; a control that fails reports
// whether the signal rose or the words landed. Latencies are
// device-timed medians.
//
// The test skips when NCCL selects no GIN backend for a rank, or fails
// under NCCLDEV_REQUIRE_GIN=1, so that a qualification run cannot pass
// without the probe executing. It fails if the destination is in rank 0's
// LSA team: NCCL would then serve the window by load/store and GIN would not
// be exercised. NCCL 2.31 sizes the LSA team from the node layout, not
// the P2P transport (computeLsaSize in src/dev_runtime.cc), so on one node
// NCCL_LSA_TEAM_SIZE=1 is required; NCCL_P2P_DISABLE=1 and
// NCCL_SHM_DISABLE=1 remove the load/store transports and, on multi-node
// NVLink systems, NCCL_MNNVL_ENABLE=0 removes the fabric. GIN is
// implemented only on the IB verbs transport (src/transport/net_ib/gin.cc):
// GDAKI needs nvidia_peermem, the proxy backend nvidia_peermem or DMA-BUF.
// A single-node run also needs a full (cross-NIC) GIN connection; a
// rail-only connection cannot reach a GPU on the same node. NCCL_GIN_TYPE
// pins the backend (2 proxy, 3 GDAKI).
//
// TestNativeQualifyMatrix runs the same matrix and writes a JSON record
// to the directory NCCLDEV_QUAL_OUT whether it passes, fails or skips:
// nvidia-smi -L and topo -m, ibv_devinfo, the loaded nvidia_peermem and
// mlx5 modules, /sys/module/nvidia_peermem, each GPU's DMA-BUF and
// GPUDirect RDMA attributes, the NCCL version, the SHA-256 of
// libnccl_device.ltoir, the GIN capabilities, every NCCL_*, NCCLDEV_* and
// CUDA_* variable, and the rows. Under nccllaunch each rank writes its
// own record, ginqual-HOST-TIME-rankN.json; only the destination's has
// rows ("evaluated": true).
//
// On an RDMA host (ConnectX-7 or -8 with nvidia_peermem loaded), from the
// nvidia module directory:
//
//	NCCL_LSA_TEAM_SIZE=1 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_MNNVL_ENABLE=0 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET NCCLDEV_NATIVE_TEST=1 NCCLDEV_REQUIRE_GIN=1 NCCLDEV_QUAL_OUT=$HOME/tmp/nccldev-qual gpu-lock go test -count=1 -v -run 'TestNativeGinPutSignal|TestNativeQualifyMatrix' ./x/fabric/ncclx
//
// TestNativeTwoRank is not part of that run: it asserts an LSA team of two,
// which NCCL_LSA_TEAM_SIZE=1 removes.
//
// On the 2x L4 host of 2026-11-06 (no RDMA NIC, ibv_devinfo "No IB
// devices found", no nvidia_peermem), the probe compiled and linked for
// sm_89 against the rebuilt NCCL 2.31.2 device library (a 2,935,584-byte
// CUBIN) and both GIN tests skipped with GinTypeNone and
// GinConnectionNone on both ranks; with NCCLDEV_REQUIRE_GIN=1 both failed,
// and the qualification record was written in each case. NCCL_P2P_DISABLE=1
// alone left the two GPUs in one LSA team of two. NCCL_LSA_TEAM_SIZE=1, or
// NCCL_SHM_DISABLE=1, made NCCL report symmetricSupport 0 there (no GIN
// and more than one LSA team), so window registration failed; on that
// host the RDMA command line above cannot get past setup. No GIN
// operation has executed under these tests.
//
// # Running on RDMA hosts
//
// Build the test binary once per host, from the nvidia module directory:
//
//	go test -c -o x/fabric/ncclx/nccldev.test ./x/fabric/ncclx
//
// Command nccllaunch (github.com/tmc/lib/nvidia/x/cmd/nccllaunch) runs one
// process per rank and takes the GPU lock once per host. On one host with
// two or more GPUs, the settings of the single-process command above
// force the two ranks of the host off load/store, so that GIN is the only
// route between them:
//
//	nccllaunch -gpus-per-host 2 -C x/fabric/ncclx \
//		-env NCCL_LSA_TEAM_SIZE=1 -env NCCL_P2P_DISABLE=1 -env NCCL_SHM_DISABLE=1 -env NCCL_MNNVL_ENABLE=0 \
//		-env NCCLDEV_NATIVE_TEST=1 -env NCCLDEV_REQUIRE_GIN=1 -env NCCLDEV_QUAL_OUT=$HOME/tmp/nccldev-qual \
//		-- ./nccldev.test -test.v -test.run 'TestNativeGinPutSignal|TestNativeQualifyMatrix'
//
// On two hosts, rank 0 puts to the first rank of the second host, which
// no LSA team of one node contains, so NCCL_LSA_TEAM_SIZE=1,
// NCCL_P2P_DISABLE=1 and NCCL_SHM_DISABLE=1 are unnecessary (the test
// still checks the LSA teams). NCCL_MNNVL_ENABLE=0 remains necessary on
// multi-node NVLink systems (GB200/GB300 NVL), where one LSA team spans
// hosts. nccllaunch and gpu-lock must be installed on both hosts, the
// binary built on each at the -C directory, and over ssh only -env
// variables reach the ranks (each host writes its records under qual in
// the -C directory):
//
//	nccllaunch -ssh -hosts a4-0,a4-1 -gpus-per-host 1 -root-addr 10.0.0.2:29517 -C '~/src/lib/nvidia/x/fabric/ncclx' \
//		-env NCCL_DEBUG=INFO -env NCCL_DEBUG_SUBSYS=INIT,NET \
//		-env NCCLDEV_NATIVE_TEST=1 -env NCCLDEV_REQUIRE_GIN=1 -env NCCLDEV_QUAL_OUT=qual \
//		-- ./nccldev.test -test.v -test.run 'TestNativeGinPutSignal|TestNativeQualifyMatrix'
//
// With -gpus-per-host g the destination is rank g, the same local device
// (on a rail-aligned system, the same NIC rail) as rank 0; set
// NCCLDEV_GIN_PEER to choose another. Add -env NCCLDEV_LTOIR=path to link
// against a device library other than the system libnccl_device.ltoir.
// NCCLDEV_REQUIRE_GIN=1 makes every rank fail, rather than skip, when any
// rank has no GIN backend. The cudamega NCCL GIN test runs the same way
// (-- ./cudamega.test -test.run TestNativeNCCLGinTwoRank), pairing rank r
// with rank r+n/2 of n. Tests that need one process (TestNativeTwoRank,
// TestNativeMulticast, and those on one device) skip under nccllaunch, so
// the binary may also run with no -test.run.
//
// On the 2x L4 host of 2026-11-06, under nccllaunch -gpus-per-host 2 with
// one process per rank, both ranks linked the probe for sm_89, agreed on
// rank 1 as the destination, and skipped both GIN tests with GinTypeNone;
// with NCCLDEV_REQUIRE_GIN=1 both ranks failed, and each rank wrote its
// own record. The cudamega test skipped, and failed under
// NCCLDEV_REQUIRE_GIN=1, after the launcher refused with ErrUnsupported on
// each rank. The whole nccldev.test binary under nccllaunch, with no
// -test.run, exited 0: TestNativeMultiProcessLSAWrite passed and the
// single-process tests skipped. No GIN operation executed.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package ncclx
