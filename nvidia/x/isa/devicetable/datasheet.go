package devicetable

import "github.com/tmc/lib/nvidia/x/cuda"

// The datasheet is the one hand-entered table in this package. It exists
// because a generator must be able to plan for hardware nobody here has
// attached, and it is kept honest the same way the probed table is: every
// entry is [Unverified] and cites its source, and [LookupProfile] replaces
// an entry with the probed value wherever a probe of that product exists.
// The exception is a value someone outside this repository measured or
// read from a driver and reported: it is [Reported], and its note cites
// the report.
//
// Sources, abbreviated in the notes:
//
//	[cc]      CUDA Programming Guide 13.x, Compute Capabilities, Tables 30
//	          and 31: docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
//	[cluster] CUDA Programming Guide, Thread Block Clusters (portable size 8):
//	          docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html
//	[hopper]  Hopper Tuning Guide: docs.nvidia.com/cuda/hopper-tuning-guide/
//	[bw]      Blackwell Tuning Guide: docs.nvidia.com/cuda/blackwell-tuning-guide/
//	[ultra]   "Inside NVIDIA Blackwell Ultra", NVIDIA Technical Blog, 2025:
//	          developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/
//	[ptx]     PTX ISA, Tensor Memory (128 lanes × 512 columns × 32 bits per SM):
//	          docs.nvidia.com/cuda/parallel-thread-execution/#tensor-memory
//	[h100]    NVIDIA H100 Tensor Core GPU datasheet, form factors SXM, PCIe
//	          and NVL: www.nvidia.com/en-us/data-center/h100/
//	[a100]    NVIDIA A100 Tensor Core GPU datasheet, 40GB and 80GB, SXM
//	          and PCIe: www.nvidia.com/en-us/data-center/a100/
//	[product] the NVIDIA product page or datasheet for the named product
//	[cudah]   CUDA 13.5 include/cuda.h: CU_TARGET_COMPUTE_107 is "Compute
//	          device class 10.7", and its notes on cuMemMap name
//	          "Rubin+ (SM_107+) GPUs"
//	[vr]      NVIDIA Vera Rubin NVL72 product page, "NVIDIA Vera Rubin NVL72
//	          Specs" table, undated, accessed 2026-11-16:
//	          www.nvidia.com/en-us/data-center/vera-rubin-nvl72/
//	[rubinarch] "Inside NVIDIA Rubin GPU Architecture", NVIDIA Technical
//	          Blog, published 2026-07-21, accessed 2026-11-16: developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/
//	[rubinplat] "Inside the NVIDIA Vera Rubin Platform", NVIDIA Technical
//	          Blog, published 2026-01-05 (updated 2026-03-16), accessed
//	          2026-11-16: developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/
//
// Where [vr] and the blogs disagree on a Rubin figure, the product page's
// is recorded and the note quotes the blog's; [Statements] lists every
// source's figure, so a caller can report the disagreement.
//
// Each bandwidth note ends with what would measure it on hardware: the
// figures here are datasheet peaks, and a measurement replaces them.
//
// A note that says "uncertain" marks a figure the sources above do not
// state directly.

// What would measure a datasheet bandwidth on hardware.
const (
	measureMemory    = "measure: a streaming device-memory read, cudaroofline"
	measureNVLink    = "measure: NCCL all-reduce bus bandwidth over the NVLink domain, nccl-tests all_reduce_perf, and a peer copy, nvbandwidth device_to_device_memcpy_ce"
	measureNVLinkGen = "measure: nvidia-smi nvlink --status, the link version"
)

func sheet(v int64, note string) Value { return Value{Value: v, Source: Unverified, Note: note} }

// unknown is a value no source above states.
func unknown(note string) Value { return Value{Source: Unknown, Note: note} }

// gb300MaxQ is the one source of the GB300 Max-Q's own values.
const gb300MaxQ = "reported by an outside user, 2026-11-12; rows not held in this repository"

func reported(v int64, note string) Value {
	return Value{Value: v, Source: Reported, Note: note + "; " + gb300MaxQ}
}

// Per-compute-capability limits. Compute capabilities 9.0, 10.0 and 10.3
// share them; [cc] lists 228 KB per SM and 227 KB per block for all three.
var (
	hopperBlackwellDC = Profile{
		SharedPerBlock:      sheet(48<<10, "[cc] Table 31 note 3: above 48 KB a block needs dynamic shared memory and an opt-in"),
		SharedPerBlockOptin: sheet(227<<10, "[cc] Table 31: 227 KB per thread block at 9.0, 10.0, 10.3"),
		SharedPerSM:         sheet(228<<10, "[cc] Table 31: 228 KB per SM at 9.0, 10.0, 10.3"),
		ThreadsPerSM:        sheet(2048, "[cc] Table 30: 2048 resident threads per SM at 9.0 through 10.x"),
		BlocksPerSM:         sheet(32, "[cc] Table 30: 32 resident blocks per SM at 9.0 through 10.x"),
		ClusterSize:         sheet(8, "[cluster] the portable maximum"),
	}
	blackwellEdge = Profile{
		SharedPerBlock:      sheet(48<<10, "[cc] Table 31 note 3: above 48 KB a block needs dynamic shared memory and an opt-in"),
		SharedPerBlockOptin: sheet(99<<10, "[cc] Table 31: 99 KB per thread block at 12.x"),
		SharedPerSM:         sheet(100<<10, "[cc] Table 31: 100 KB per SM at 12.x; [bw] says 128 KB, which is the unified L1/shared capacity"),
		ThreadsPerSM:        sheet(1536, "[cc] Table 30: 1536 resident threads per SM at 12.x"),
		BlocksPerSM:         sheet(24, "[cc] Table 30: 24 resident blocks per SM at 12.x"),
		TMEMPerSM:           sheet(0, "no Tensor Memory: 12.x has no tcgen05 (see the tcgen05 feature probe)"),
		ClusterSize:         sheet(8, "[cluster] the portable maximum"),
		ClusterSizeOptin:    sheet(8, "uncertain: no source documents a non-portable cluster size at 12.x, so this is the portable maximum; cudaOccupancyMaxPotentialClusterSize on a device would settle it"),
	}
)

// Per-compute-capability limits before Hopper, and at 11.0. Nothing before
// 9.0 has thread block clusters or Tensor Memory.
func preHopper(cc string, optinKB, smKB, threads, blocks int64) Profile {
	return Profile{
		SharedPerBlock:      sheet(48<<10, "[cc] Table 31 note 3: above 48 KB a block needs dynamic shared memory and an opt-in"),
		SharedPerBlockOptin: sheet(optinKB<<10, "[cc] Table 31: per thread block at "+cc),
		SharedPerSM:         sheet(smKB<<10, "[cc] Table 31: per SM at "+cc),
		ThreadsPerSM:        sheet(threads, "[cc] Table 30: resident threads per SM at "+cc),
		BlocksPerSM:         sheet(blocks, "[cc] Table 30: resident blocks per SM at "+cc),
		TMEMPerSM:           sheet(0, "no Tensor Memory before 10.0"),
		ClusterSize:         sheet(0, "no thread block clusters before 9.0"),
		ClusterSizeOptin:    sheet(0, "no thread block clusters before 9.0"),
	}
}

var (
	turing   = preHopper("7.5", 64, 64, 1024, 16)
	ampereDC = preHopper("8.0", 163, 164, 2048, 32)
	ampere   = preHopper("8.6", 99, 100, 1536, 16)
	orin     = preHopper("8.7", 163, 164, 1536, 16)
	ada      = preHopper("8.9", 99, 100, 1536, 24)
	// rubin is compute capability 10.7. [cc]'s 13.x guide gives its limits
	// in the Device and SM Information and Memory Information tables.
	rubin = Profile{
		SharedPerBlock:      sheet(48<<10, "[cc] Memory Information note: above 48 KB a block needs dynamic shared memory and an opt-in"),
		SharedPerBlockOptin: sheet(327<<10, "[cc] Memory Information: 327 KB per thread block at 10.7; the Shared Memory Capacity note says the 328 KB carveout also needs cudaSharedMemoryModeAllowOversizedSharedMemory, and no source states the limit without it"),
		SharedPerSM:         sheet(328<<10, "[cc] Memory Information: 328 KB per SM at 10.7"),
		ThreadsPerSM:        sheet(1024, "[cc] Device and SM Information: 1024 resident threads (32 warps) per SM at 10.7"),
		BlocksPerSM:         sheet(16, "[cc] Device and SM Information: 16 resident blocks per SM at 10.7"),
		TMEMPerSM:           unknown("[ptx] states the Tensor Memory shape (512 columns × 128 lanes × 32 bits) for sm_100a and sm_100f only; ptxas accepts tcgen05 for sm_107a, but no source states its size"),
		ClusterSize:         sheet(8, "[cluster] the portable maximum"),
		ClusterSizeOptin:    unknown("no source states a non-portable cluster size at 10.7"),
	}
	thor = Profile{
		SharedPerBlock:      sheet(48<<10, "[cc] Table 31 note 3: above 48 KB a block needs dynamic shared memory and an opt-in"),
		SharedPerBlockOptin: sheet(227<<10, "[cc] Table 31: 227 KB per thread block at 11.0"),
		SharedPerSM:         sheet(228<<10, "[cc] Table 31: 228 KB per SM at 11.0"),
		ThreadsPerSM:        sheet(1536, "[cc] Table 30: 1536 resident threads per SM at 11.0"),
		BlocksPerSM:         sheet(24, "[cc] Table 30: 24 resident blocks per SM at 11.0"),
		TMEMPerSM:           sheet(256<<10, "uncertain: [ptx] gives 128 lanes × 512 columns × 4 bytes for tcgen05 targets, and ptxas accepts tcgen05 for sm_110a; no source states Thor's TMEM"),
		ClusterSize:         sheet(8, "[cluster] the portable maximum"),
		ClusterSizeOptin:    sheet(8, "uncertain: no source documents a non-portable cluster size at 11.0, so this is the portable maximum"),
	}
)

// datasheet lists one Profile per product. The first product of a target
// is the one a bare target name selects.
var datasheet = []Profile{
	product("sm_90a", "H200", hopperBlackwellDC, func(p *Profile) {
		p.TMEMPerSM = sheet(0, "no Tensor Memory: 9.0 has wgmma, not tcgen05")
		p.ClusterSizeOptin = sheet(16, "[hopper] H100 allows a non-portable cluster size of 16; H200 is the same GH100 SM array")
		p.SMs = sheet(132, "[product] H200 SXM: 132 SMs (GH100 as in H100 SXM5)")
		p.MemoryGBps = sheet(4800, "[product] H200 SXM: 4.8 TB/s HBM3e")
		p.NVLinkGBps = sheet(900, "[product] H200 SXM: NVLink 4, 900 GB/s")
		p.NVLinkGen = sheet(4, "[product] H200 SXM: NVLink 4")
	}),
	product("sm_90a", "H100 SXM", hopperBlackwellDC, func(p *Profile) {
		p.TMEMPerSM = sheet(0, "no Tensor Memory: 9.0 has wgmma, not tcgen05")
		p.ClusterSizeOptin = sheet(16, "[hopper] H100 allows a non-portable cluster size of 16")
		p.SMs = sheet(132, "[product] H100 SXM5: 132 SMs")
		p.MemoryGBps = sheet(3350, "[h100] H100 SXM: 3.35 TB/s HBM3")
		p.NVLinkGBps = sheet(900, "[h100] H100 SXM: NVLink 4, 900 GB/s")
		p.NVLinkGen = sheet(4, "[h100] H100 SXM: NVLink 4")
	}),
	product("sm_90a", "H100 PCIe", hopperBlackwellDC, func(p *Profile) {
		p.TMEMPerSM = sheet(0, "no Tensor Memory: 9.0 has wgmma, not tcgen05")
		p.ClusterSizeOptin = sheet(16, "[hopper] H100 allows a non-portable cluster size of 16")
		p.SMs = sheet(114, "uncertain: the H100 architecture whitepaper gives the PCIe part 114 SMs (14592 CUDA cores, 128 per SM); [h100] does not state it")
		p.MemoryGBps = sheet(2000, "[h100] H100 PCIe: 2 TB/s HBM2e")
		p.NVLinkGBps = sheet(600, "[h100] H100 PCIe: NVLink bridge, 600 GB/s")
		p.NVLinkGen = unknown("[h100] gives the H100 PCIe bridge's 600 GB/s but not its NVLink generation")
	}),
	product("sm_90a", "H100 NVL", hopperBlackwellDC, func(p *Profile) {
		p.TMEMPerSM = sheet(0, "no Tensor Memory: 9.0 has wgmma, not tcgen05")
		p.ClusterSizeOptin = sheet(16, "[hopper] H100 allows a non-portable cluster size of 16")
		p.SMs = sheet(132, "uncertain: [h100] gives H100 NVL the SXM's FP64 and Tensor Core peaks, which imply its 132 SMs; no source states the count")
		p.MemoryGBps = sheet(3900, "[h100] H100 NVL: 3.9 TB/s HBM3")
		p.NVLinkGBps = sheet(600, "[h100] H100 NVL: NVLink bridge, 600 GB/s")
		p.NVLinkGen = unknown("[h100] gives the H100 NVL bridge's 600 GB/s but not its NVLink generation")
	}),
	product("sm_100a", "B200", hopperBlackwellDC, func(p *Profile) {
		p.TMEMPerSM = sheet(256<<10, "[ptx] 128 lanes × 512 columns × 4 bytes")
		p.ClusterSizeOptin = sheet(16, "[bw] B200 allows a non-portable cluster size of 16")
		p.SMs = sheet(148, "uncertain: 148 SMs (74 per die) as reported by chipsandcheese.com's B200 measurements; NVIDIA's pages do not state it")
		p.MemoryGBps = sheet(8000, "[product] HGX B200: 8 TB/s HBM3e per GPU")
		p.NVLinkGBps = sheet(1800, "[product] HGX B200: NVLink 5, 1.8 TB/s per GPU")
		p.NVLinkGen = sheet(5, "[product] HGX B200: NVLink 5")
	}),
	product("sm_100a", "GB200", hopperBlackwellDC, func(p *Profile) {
		p.MemoryModel = cuda.MemoryCoherentC2C
		p.TMEMPerSM = sheet(256<<10, "[ptx] 128 lanes × 512 columns × 4 bytes")
		p.ClusterSizeOptin = sheet(16, "[bw] B200 allows a non-portable cluster size of 16; GB200 uses the same GPU")
		p.SMs = sheet(148, "uncertain: assumed equal to B200's 148")
		p.MemoryGBps = sheet(8000, "[product] GB200 NVL72: 8 TB/s HBM3e per GPU; "+measureMemory)
		p.NVLinkGBps = sheet(1800, "[product] GB200 NVL72: NVLink 5, 1.8 TB/s per GPU; "+measureNVLink)
		p.NVLinkGen = sheet(5, "[product] GB200 NVL72: NVLink 5; "+measureNVLinkGen)
	}),
	product("sm_103a", "GB300", hopperBlackwellDC, func(p *Profile) {
		p.MemoryModel = cuda.MemoryCoherentC2C
		p.TMEMPerSM = sheet(256<<10, "[ultra] 256 KB of TMEM per SM")
		p.ClusterSizeOptin = sheet(16, "uncertain: [bw] documents 16 for B200; assumed unchanged at 10.3")
		p.SMs = reported(152, `152 live SMs read from the driver on GB300 (sm_103a, driver 580.178.04, CUDA 13.0; commits 55b551450a, 643e80bd65, and nvidia/x/tile/tcgen05/mmaarith/testdata/sm103a_observed.json); [ultra] gives up to 160 SMs for the full Blackwell Ultra die`)
		p.MemoryGBps = reported(7545, "measured streaming HBM3e read rate, 7.545e12 bytes/s (commit 55b551450a); [ultra] datasheet peak is 8 TB/s; "+measureMemory)
		p.NVLinkGBps = sheet(1800, "[ultra] NVLink 5, 1.8 TB/s per GPU (18 links × 100 GB/s); "+measureNVLink)
		p.NVLinkGen = sheet(5, "[ultra] NVLink 5; "+measureNVLinkGen)
	}),
	product("sm_103a", "B300", hopperBlackwellDC, func(p *Profile) {
		p.TMEMPerSM = sheet(256<<10, "[ultra] 256 KB of TMEM per SM")
		p.ClusterSizeOptin = sheet(16, "uncertain: [bw] documents 16 for B200; assumed unchanged at 10.3")
		p.SMs = sheet(160, "uncertain: [ultra] gives 160 SMs for the full Blackwell Ultra chip, not the count enabled on B300")
		p.MemoryGBps = sheet(8000, "[ultra] 8 TB/s HBM3e per GPU")
		p.NVLinkGBps = sheet(1800, "[ultra] NVLink 5, 1.8 TB/s per GPU (18 links × 100 GB/s)")
		p.NVLinkGen = sheet(5, "[ultra] NVLink 5")
	}),
	product("sm_103a", "GB300 Max-Q", hopperBlackwellDC, func(p *Profile) {
		p.MemoryModel = cuda.MemoryCoherentC2C
		p.TMEMPerSM = sheet(256<<10, "[ultra] 256 KB of TMEM per SM")
		p.ClusterSizeOptin = sheet(16, "uncertain: [bw] documents 16 for B200; assumed unchanged at 10.3")
		p.SMs = reported(152, `read from the driver of a device that reports its name as "NVIDIA GB300 Max-Q", compute capability 10.3, with driver 580.178.04 and CUDA 13.0`)
		p.L2Bytes = reported(135266304, "a lower bound: read from the driver and printed as 129 MB, the size shifted right by 20, so 129 MiB <= size < 130 MiB; this is 129 MiB")
		p.MemoryBytes = reported(298013687808, "read from the driver: 284208 MiB")
		p.MemoryGBps = reported(7545, "a measured streaming memory read rate, 7.545e12 bytes/s; not a datasheet peak")
		p.NVLinkGBps = unknown("no source states the GB300 Max-Q's NVLink bandwidth")
		p.NVLinkGen = unknown("no source states the GB300 Max-Q's NVLink generation")
		p.ColdCodeL2Ns = reported(580, "measured: a 16 KiB straight-line kernel whose code is in L2 but not in the SM takes 580 ns more per launch; from 1 to 64 KiB of code the cost is mostly fixed, 0.3-1.5 us, not per KiB, and it is not an instruction-cache limit")
		p.ColdCodeMemoryNs = reported(770, "measured: a 16 KiB straight-line kernel whose code must come from device memory takes 770 ns more per launch; from 1 to 64 KiB of code the cost is mostly fixed, 0.3-1.5 us, not per KiB, and it is not an instruction-cache limit")
		p.HostToDeviceGBps = reported(210, "measured: a host-to-device copy from the GPU's own NUMA node")
		p.HostToDeviceRemoteGBps = reported(125, "measured: a host-to-device copy from the other NUMA node")
		p.PeerGBps = reported(779, "measured: a GPU-to-GPU copy within one container")
	}),
	// Rubin is the GPU of the Vera Rubin NVL72. [cudah] names compute
	// capability 10.7 Rubin; no source ties the product to 10.7 directly.
	product("sm_107a", "Rubin", rubin, func(p *Profile) {
		p.MemoryModel = cuda.MemoryCoherentC2C
		p.SMs = sheet(224, `[rubinplat]: "the Rubin GPU with 224 SMs"; [vr] does not state it; measure: DevAttrMultiprocessorCount`)
		p.MemoryGBps = sheet(19200, `[vr] NVIDIA Rubin GPU: "288 GB HBM4 | 19.2 TB/s"; [rubinarch] says "up to 22 TB/s of peak bandwidth"; `+measureMemory)
		p.NVLinkGBps = sheet(3000, `[vr] NVIDIA Rubin GPU: "NVLink Bandwidth ... 3 TB/s"; [rubinplat] says "3.6 TB/s of bidirectional GPU-to-GPU bandwidth per GPU"; `+measureNVLink)
		p.NVLinkGen = sheet(6, `[vr]: "NVIDIA NVLink | Sixth Generation"; `+measureNVLinkGen)
	}),
	product("sm_120a", "RTX PRO 6000", blackwellEdge, func(p *Profile) {
		p.SMs = sheet(188, "[product] RTX PRO 6000 Blackwell: 24064 CUDA cores, 128 per SM")
		p.MemoryGBps = sheet(1792, "[product] RTX PRO 6000 Blackwell: 1792 GB/s GDDR7")
		p.NVLinkGBps = sheet(0, "[product] no NVLink")
		p.NVLinkGen = sheet(0, "[product] no NVLink")
	}),
	product("sm_120a", "RTX 5090", blackwellEdge, func(p *Profile) {
		p.SMs = sheet(170, "[product] RTX 5090: 21760 CUDA cores, 128 per SM")
		p.MemoryGBps = sheet(1792, "[product] RTX 5090: 1792 GB/s GDDR7")
		p.NVLinkGBps = sheet(0, "[product] no NVLink")
		p.NVLinkGen = sheet(0, "[product] no NVLink")
	}),
	product("sm_121a", "GB10", blackwellEdge, func(p *Profile) {
		p.MemoryModel = cuda.MemoryIntegrated
		p.SMs = sheet(48, "[product] DGX Spark GB10; replaced by the probe")
		p.ClusterSizeOptin = sheet(8, "superseded by probed value 12 in devices.json (cuOccupancyMaxPotentialClusterSize, testdata/facts-gb10-20261116.json); [cluster] portable maximum was 8")
		p.MemoryGBps = sheet(273, "[product] DGX Spark: 273 GB/s LPDDR5x, the datasheet peak, not a measurement; the measured record testdata/facts-gb10.json read 234.3 GB/s and replaces this value where it is supplied")
		p.NVLinkGBps = sheet(0, "[product] no GPU-to-GPU NVLink; NVLink-C2C joins the GPU to the Grace CPU")
		p.NVLinkGen = sheet(0, "[product] no GPU-to-GPU NVLink; NVLink-C2C joins the GPU to the Grace CPU")
	}),
	product("sm_110a", "Thor", thor, func(p *Profile) {
		p.MemoryModel = cuda.MemoryIntegrated
		p.SMs = sheet(20, "uncertain: [product] Jetson AGX Thor has 2560 CUDA cores, 20 SMs at 128 per SM; its 96 Tensor Cores would make 24 at 4 per SM")
		p.MemoryGBps = sheet(273, "[product] Jetson AGX Thor: 273 GB/s LPDDR5X")
		p.NVLinkGBps = sheet(0, "[product] no NVLink")
		p.NVLinkGen = sheet(0, "[product] no NVLink")
	}),
	product("sm_89", "L40S", ada, func(p *Profile) {
		p.SMs = sheet(142, "[product] L40S: 18176 CUDA cores, 128 per SM")
		p.MemoryGBps = sheet(864, "[product] L40S: 864 GB/s GDDR6")
		p.NVLinkGBps = sheet(0, "[product] no NVLink")
		p.NVLinkGen = sheet(0, "[product] no NVLink")
	}),
	product("sm_89", "L4", ada, func(p *Profile) {
		p.SMs = sheet(58, "[product] L4: 7424 CUDA cores, 128 per SM")
		p.MemoryGBps = sheet(300, "[product] L4: 300 GB/s GDDR6")
		p.NVLinkGBps = sheet(0, "[product] no NVLink")
		p.NVLinkGen = sheet(0, "[product] no NVLink")
	}),
	product("sm_89", "RTX 4090", ada, func(p *Profile) {
		p.SMs = sheet(128, "[product] RTX 4090: 16384 CUDA cores, 128 per SM")
		p.MemoryGBps = sheet(1008, "[product] RTX 4090: 1008 GB/s GDDR6X")
		p.NVLinkGBps = sheet(0, "[product] no NVLink")
		p.NVLinkGen = sheet(0, "[product] no NVLink")
	}),
	product("sm_87", "Orin", orin, func(p *Profile) {
		p.MemoryModel = cuda.MemoryIntegrated
		p.SMs = sheet(16, "[product] Jetson AGX Orin 64GB: 2048 CUDA cores, 128 per SM")
		p.MemoryGBps = sheet(204, "[product] Jetson AGX Orin 64GB: 204.8 GB/s LPDDR5")
		p.NVLinkGBps = sheet(0, "[product] no NVLink")
		p.NVLinkGen = sheet(0, "[product] no NVLink")
	}),
	product("sm_86", "A10", ampere, func(p *Profile) {
		p.SMs = sheet(72, "[product] A10: 9216 CUDA cores, 128 per SM")
		p.MemoryGBps = sheet(600, "[product] A10: 600 GB/s GDDR6")
		p.NVLinkGBps = sheet(0, "[product] no NVLink")
		p.NVLinkGen = sheet(0, "[product] no NVLink")
	}),
	product("sm_80", "A100 SXM4 80GB", ampereDC, func(p *Profile) {
		p.SMs = sheet(108, "[product] A100: 108 SMs (6912 CUDA cores, 64 per SM)")
		p.MemoryGBps = sheet(2039, "[a100] A100 80GB SXM: 2039 GB/s HBM2e")
		p.NVLinkGBps = sheet(600, "[a100] A100: NVLink 3, 600 GB/s")
		p.NVLinkGen = sheet(3, "[a100] A100: NVLink 3")
	}),
	product("sm_80", "A100 SXM4 40GB", ampereDC, func(p *Profile) {
		p.SMs = sheet(108, "[product] A100: 108 SMs (6912 CUDA cores, 64 per SM)")
		p.MemoryGBps = sheet(1555, "[a100] A100 40GB SXM: 1555 GB/s HBM2")
		p.NVLinkGBps = sheet(600, "[a100] A100: NVLink 3, 600 GB/s")
		p.NVLinkGen = sheet(3, "[a100] A100: NVLink 3")
	}),
	product("sm_80", "A100 PCIe 80GB", ampereDC, func(p *Profile) {
		p.SMs = sheet(108, "[product] A100: 108 SMs (6912 CUDA cores, 64 per SM)")
		p.MemoryGBps = sheet(1935, "[a100] A100 80GB PCIe: 1935 GB/s HBM2e")
		p.NVLinkGBps = sheet(600, "[a100] A100: NVLink 3, 600 GB/s through an NVLink bridge")
		p.NVLinkGen = sheet(3, "[a100] A100: NVLink 3 through an NVLink bridge")
	}),
	product("sm_80", "A100 PCIe 40GB", ampereDC, func(p *Profile) {
		p.SMs = sheet(108, "[product] A100: 108 SMs (6912 CUDA cores, 64 per SM)")
		p.MemoryGBps = sheet(1555, "[a100] A100 40GB PCIe: 1555 GB/s HBM2")
		p.NVLinkGBps = sheet(600, "[a100] A100: NVLink 3, 600 GB/s through an NVLink bridge")
		p.NVLinkGen = sheet(3, "[a100] A100: NVLink 3 through an NVLink bridge")
	}),
	product("sm_75", "T4", turing, func(p *Profile) {
		p.SMs = sheet(40, "[product] T4: 2560 CUDA cores, 64 per SM")
		p.MemoryGBps = sheet(320, "[product] T4: 320 GB/s GDDR6")
		p.NVLinkGBps = sheet(0, "[product] no NVLink")
		p.NVLinkGen = sheet(0, "[product] no NVLink")
	}),
}

// deviceNames maps the name a device reports (cudaDeviceProp.name, as
// nvidia-smi prints it) to its product, for a product whose name is not a
// set of words of that name. The H100 SXM5 reports its memory, not its
// form factor; the PCIe and NVL parts name theirs.
var deviceNames = map[string]string{
	"nvidia h100 80gb hbm3": "H100 SXM",
	"gb20b":                 "GB10",
	"nvidia gb20b":          "GB10",
}

func product(target, name string, base Profile, set func(*Profile)) Profile {
	p := base
	p.Target, p.Product = target, name
	p.unrecord("not recorded for " + name)
	set(&p)
	return p
}
