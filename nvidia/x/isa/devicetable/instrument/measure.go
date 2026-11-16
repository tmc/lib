package instrument

import (
	"slices"
	"strings"
)

// Scope is what an instrument needs to run.
type Scope int

const (
	OneGPU        Scope = iota + 1 // one GPU of any host, such as a GB10
	TwoGPUs                        // two GPUs of one node
	Rack                           // the GPUs of an NVLink domain, or more than one node
	NotMeasurable                  // nothing in software reads it; Measure.Reason says why
)

func (s Scope) String() string {
	switch s {
	case OneGPU:
		return "one GPU"
	case TwoGPUs:
		return "two GPUs"
	case Rack:
		return "rack"
	case NotMeasurable:
		return "not measurable"
	}
	return "Scope(?)"
}

// Kind is how what an instrument reads relates to the figure the code holds.
type Kind int

const (
	// Reading means the instrument reports the value itself: a driver
	// attribute, an occupancy query, a link version.
	Reading Kind = iota + 1

	// Achieved means the instrument times a workload, and the rate it
	// gets is at most the cited peak. It is kept beside the peak,
	// labelled, never in its place.
	Achieved

	// Timed means the figure is itself a measurement, such as a copy rate
	// or a per-launch cost, and there is no datasheet peak to compare with.
	Timed
)

func (k Kind) String() string {
	switch k {
	case Reading:
		return "reading"
	case Achieved:
		return "achieved"
	case Timed:
		return "timed"
	}
	return "Kind(?)"
}

// A Measure says how one hardware value is measured.
type Measure struct {
	// Value names the value: "devicetable.Profile.SMs" for a field,
	// "nvl72.NVL72NVLink5GBps" for a constant.
	Value string

	Scope Scope
	Kind  Kind

	// Package is the instrument's directory below the nvidia module root,
	// such as "x/cmd/cudabin/internal/devicetablecmd", and Symbol the function, method
	// ("cudaMeter.StreamRead"), variable or test in it that measures.
	// A symbol of the form "file:name" is a shell function in file.
	// Both are empty when Scope is NotMeasurable or Missing is set.
	Package string
	Symbol  string

	// Run is the command that runs the instrument, from the module root.
	Run string

	// Reads says what the instrument reads, and how that compares with
	// the figure the code holds.
	Reads string

	// Missing is set when no instrument here measures the value, though
	// one could: Reason names the instrument it would take.
	Missing bool

	// Reason explains a NotMeasurable or Missing value.
	Reason string
}

// Commands that run the instruments, shared by several values.
const (
	runMeasure      = "cd x/cmd && go run ./cudabin devicetable -measure -o facts.json"
	runMeasurePeer  = "cd x/cmd && go run ./cudabin devicetable -measure -peer 1 -o facts.json"
	runMeasureNUMA  = "numactl --cpunodebind=N --membind=M cd x/cmd && go run ./cudabin devicetable -measure -host-locality remote -o facts.json, with M a node other than the GPU's"
	runDoctor       = "cd x/cmd && go run ./nvtelemetry doctor nvl72 -json -save-facts tray.json"
	runRunbook      = "sh x/isa/devicetable/instrument/runbook/measure-node.sh OUTDIR"
	runGEMM         = "go test -count=1 -run TestGEMMRate ./x/obs/diag/gemmrate/ -gemmrate.out=rates.jsonl"
	runLaunchFetch  = "go test -count=1 -v -run TestLaunchFetch ./x/obs/diag/icacheprobe/"
	runFeatureProbe = "cd x/cmd && go run ./cudabin devicetable -ptxas $(which ptxas) -update ../isa/devicetable/devices.json"
)

const (
	measureCmd = "x/cmd/cudabin/internal/devicetablecmd"
	doctorCmd  = "x/cmd/nvtelemetry/internal/nvl72doctorcmd"
	runbookDir = "x/isa/devicetable/instrument/runbook"
	gemmPkg    = "x/obs/diag/gemmrate"
)

// attribute returns the Measure of a Profile field that -measure reads as
// a driver attribute.
func attribute(field, attr string) Measure {
	return Measure{
		Value: "devicetable.Profile." + field, Scope: OneGPU, Kind: Reading,
		Package: measureCmd, Symbol: "probes", Run: runMeasure,
		Reads: "driver." + attr + ", the value the CUDA Programming Guide's tables state",
	}
}

// memorySize is the Measure of a per-GPU memory capacity.
func memorySize(value, figure string) Measure {
	return Measure{
		Value: value, Scope: OneGPU, Kind: Reading,
		Package: measureCmd, Symbol: "cudaMeter.Memory", Run: runMeasure,
		Reads: "cuDeviceTotalMem, the bytes the driver lets CUDA use; " + figure + ", and the driver's total is less than the marketed capacity (the GB300 Max-Q reports 284208 MiB against 288 GiB)",
	}
}

func streamRead(value, figure string) Measure {
	return Measure{
		Value: value, Scope: OneGPU, Kind: Achieved,
		Package: measureCmd, Symbol: "cudaMeter.StreamRead", Run: runMeasure,
		Reads: "the best full-device median of a streaming read of 4 GiB in 10 launch geometries, device time; " + figure,
	}
}

func gemm(value, precision, figure string) Measure {
	return Measure{
		Value: value, Scope: OneGPU, Kind: Achieved,
		Package: gemmPkg, Symbol: "Run", Run: runGEMM,
		Reads: "the median rate of 50 cuBLASLt " + precision + " 4096x4096x4096 GEMMs, each timed between CUDA events after a correctness gate; " + figure,
	}
}

func nccl(value, figure string) Measure {
	return Measure{
		Value: value, Scope: Rack, Kind: Achieved,
		Package: doctorCmd, Symbol: "runNCCL", Run: runDoctor,
		Reads: "NCCL all-reduce bus bandwidth over the node's GPUs, checked against a host oracle; " + figure + "; across trays the runbook's nccl_rack step runs it over the whole NVLink domain",
	}
}

func hostCopy(value, locality, figure string) Measure {
	run := runMeasure
	if locality == "remote" {
		run = runMeasureNUMA
	}
	return Measure{
		Value: value, Scope: OneGPU, Kind: Timed,
		Package: measureCmd, Symbol: "cudaMeter.HostToDevice", Run: run,
		Reads: "the median of timed cuMemcpyHtoDAsync copies of 1 GiB from pinned host memory the measurer states is " + locality + " to the GPU; " + figure,
	}
}

func missing(value string, scope Scope, kind Kind, reason string) Measure {
	return Measure{Value: value, Scope: scope, Kind: kind, Missing: true, Reason: reason}
}

// sfu returns the Measure of a cited SFU ratio between two devices.
func sfu(value, figure string) Measure {
	return Measure{
		Value: value, Scope: OneGPU, Kind: Achieved,
		Package: "x/obs/diag/sfuprobe", Symbol: "TestSFUThroughput", Run: "go test -count=1 -v -run TestSFUThroughput ./x/obs/diag/sfuprobe/ -sfuprobe.out=FILE",
		Reads: "MUFU.EX2, MUFU.TANH and MUFU.RCP lanes per SM per clock against FFMA, with the timed loop's SASS checked to hold the opcode; " + figure + ", so it is the quotient of two devices' runs, one side per run",
	}
}

const (
	nicReason = "the runbook's nic_rate step reads the port's link rate; an achieved rate needs two nodes and a perftest-style RDMA write test, which nothing here runs"
)

// all holds one Measure per value, in Value order within each group.
var all = []Measure{
	// devicetable.Profile
	attribute("SMs", "DevAttrMultiprocessorCount"),
	attribute("SharedPerBlock", "DevAttrMaxSharedMemoryPerBlock"),
	attribute("SharedPerBlockOptin", "DevAttrMaxSharedMemoryPerBlockOptin"),
	attribute("SharedPerSM", "DevAttrMaxSharedMemoryPerMultiprocessor"),
	attribute("ThreadsPerSM", "DevAttrMaxThreadsPerMultiprocessor"),
	attribute("BlocksPerSM", "DevAttrMaxBlocksPerMultiprocessor"),
	attribute("L2Bytes", "DevAttrL2CacheSize"),
	{
		Value: "devicetable.Profile.TMEMPerSM", Scope: OneGPU, Kind: Reading,
		Package: "x/isa/devicetable", Symbol: "ProbeFeature", Run: runFeatureProbe,
		Reads: "whether ptxas accepts tcgen05 for the target, which says whether there is Tensor Memory at all; the size is the PTX ISA's (128 lanes x 512 columns x 4 bytes), and since tcgen05.alloc takes at most 512 columns a kernel can show that much is allocatable but not that there is no more",
	},
	{
		Value: "devicetable.Profile.ClusterSize", Scope: OneGPU, Kind: Reading,
		Package: measureCmd, Symbol: "cudaMeter.ClusterSizes", Run: runMeasure,
		Reads: "cuOccupancyMaxPotentialClusterSize for an empty 32-thread kernel without the non-portable attribute",
	},
	{
		Value: "devicetable.Profile.ClusterSizeOptin", Scope: OneGPU, Kind: Reading,
		Package: measureCmd, Symbol: "cudaMeter.ClusterSizes", Run: runMeasure,
		Reads: "cuOccupancyMaxPotentialClusterSize for the same kernel with cudaFuncAttributeNonPortableClusterSizeAllowed set",
	},
	streamRead("devicetable.Profile.MemoryGBps", "the field is the cited interface peak and no measurement replaces it; the read rate fills MemoryReadGBps beside it, so a reading below the peak is the achievable fraction, not a disagreement"),
	streamRead("devicetable.Profile.MemoryReadGBps", "the field is this achieved rate: a supplied record's stream read fills it (Facts.overlay)"),
	memorySize("devicetable.Profile.MemoryBytes", "the field is defined as the driver's total, so the reading is the value"),
	{
		Value: "devicetable.Profile.NVLinkGBps", Scope: TwoGPUs, Kind: Achieved,
		Package: measureCmd, Symbol: "cudaMeter.PeerCopy", Run: runMeasurePeer,
		Reads: "one-way cuMemcpyPeerAsync rate between two GPUs, and nvl72doctor's NCCL bus bandwidth; the figure is the per-GPU link total of both directions (18 links on NVLink 5), which a one-way copy cannot reach",
	},
	{
		Value: "devicetable.Profile.NVLinkGen", Scope: OneGPU, Kind: Reading,
		Package: doctorCmd, Symbol: "probeLinks", Run: runDoctor,
		Reads: "nvmlDeviceGetNvLinkVersion of each active link (version code 7 is NVLink 5.0); a GPU without GPU-to-GPU NVLink, such as the GB10, reports no links",
	},
	{
		Value: "devicetable.Profile.ColdCodeL2Ns", Scope: OneGPU, Kind: Timed,
		Package: "x/obs/diag/icacheprobe", Symbol: "TestLaunchFetch", Run: runLaunchFetch,
		Reads: "the sm-cold launch's added gap over warm, in device ns from %globaltimer, at each kernel size from 1 to 64 KiB; the figure is the 16 KiB row",
	},
	{
		Value: "devicetable.Profile.ColdCodeMemoryNs", Scope: OneGPU, Kind: Timed,
		Package: "x/obs/diag/icacheprobe", Symbol: "TestLaunchFetch", Run: runLaunchFetch,
		Reads: "the l2-cold launch's added gap over warm (256 MB swept between launches), as ColdCodeL2Ns",
	},
	hostCopy("devicetable.Profile.HostToDeviceGBps", "local", "on a Grace system the copy crosses NVLink-C2C, on others PCIe"),
	hostCopy("devicetable.Profile.HostToDeviceRemoteGBps", "remote", "a single-node host such as the GB10 has no remote node"),
	{
		Value: "devicetable.Profile.PeerGBps", Scope: TwoGPUs, Kind: Timed,
		Package: measureCmd, Symbol: "cudaMeter.PeerCopy", Run: runMeasurePeer,
		Reads: "the median of timed one-way cuMemcpyPeerAsync copies of 1 GiB with peer access enabled both ways",
	},

	// tcgen05.GB300Spec
	memorySize("tcgen05.GB300Spec.HBMBytes", "the figure is the marketed 288 GiB"),
	{
		Value: "tcgen05.GB300Spec.RackHBMBytes", Scope: Rack, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:facts", Run: runRunbook,
		Reads: "the sum of every GPU's cuDeviceTotalMem over the rack's records; the figure is 72 x 288 GiB",
	},
	streamRead("tcgen05.GB300Spec.HBMBandwidthGBps", "the figure is the 8 TB/s interface peak"),
	missing("tcgen05.GB300Spec.DenseFP4TFLOPS", OneGPU, Achieved, "needs an NVFP4 block-scaled GEMM rate; gemmrate measures BF16 and FP8 only, and x/tcgen05's NVFP4 kernels have no timing harness"),
	gemm("tcgen05.GB300Spec.DenseFP8TFLOPS", "FP8", "the figure is the dense datasheet peak"),
	sfu("tcgen05.GB300Spec.AttentionSFUMultiplier", "the figure is the GB300's MUFU.EX2 rate over the B200's"),
	{
		Value: "tcgen05.GB300Spec.ScaleOutBandwidthGBps", Scope: Rack, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:nic_rate", Run: runRunbook,
		Reads: "the InfiniBand port rate from sysfs, the link rate the 800 Gb/s figure states; " + nicReason,
	},
	{
		Value: "tcgen05.GB300Spec.GraceLPDDR5XBytes", Scope: OneGPU, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:host_memory", Run: runRunbook,
		Reads: "MemTotal of each NUMA node in /sys/devices/system/node; the kernel's total is less than the installed capacity",
	},

	// nvl72 constants
	{
		Value: "nvl72.NVL72MaxRanks", Scope: Rack, Kind: Reading,
		Package: doctorCmd, Symbol: "probeNVML", Run: runDoctor,
		Reads: "the GPUs whose nvmlGpuFabricInfo reports the same cluster UUID and clique ID, counted over every tray's record",
	},
	{
		Value: "nvl72.NVL72NumTrays", Scope: Rack, Kind: Reading,
		Package: doctorCmd, Symbol: "imexDomain", Run: runDoctor,
		Reads: "the nodes nvidia-imex-ctl lists in the IMEX domain, one per compute tray",
	},
	{
		Value: "nvl72.NVL72GPUsPerTray", Scope: Rack, Kind: Reading,
		Package: doctorCmd, Symbol: "probeNVML", Run: runDoctor,
		Reads: "the GPUs NVML lists on one tray",
	},
	streamRead("nvl72.NVL72HBM3eGBps", "the figure is 16 TB/s per superchip halved"),
	nccl("nvl72.NVL72NVLink5GBps", "the figure is 1.8 TB/s per GPU with no direction, the link total"),
	hostCopy("nvl72.NVL72GraceC2CGBps", "local", "the figure is the superchip's 900 GB/s C2C with no direction, shared by two GPUs, so one GPU's one-way copy is not the figure; run on both GPUs of a superchip at once to load the link"),
	gemm("nvl72.NVL72BlackwellTensorTFLOPS", "BF16", "the figure is half the 10 PFLOPS sparse superchip figure, halved again for two GPUs"),
	memorySize("nvl72.GB200HBM3eCapGB", "the figure is 372 GB per superchip halved"),
	memorySize("nvl72.GB300HBM3eCapGB", "the figure is the rack's rounded 20 TB over 72"),
	{
		Value: "nvl72.ConnectX8NICGbps", Scope: Rack, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:nic_rate", Run: runRunbook,
		Reads: "the InfiniBand port rate from sysfs; " + nicReason,
	},
	{
		Value: "nvl72.ConnectX8GBps", Scope: Rack, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:nic_rate", Run: runRunbook,
		Reads: "ConnectX8NICGbps over 8; " + nicReason,
	},
	gemm("nvl72.GB200TensorTFLOPS", "BF16", "the figure is NVL72BlackwellTensorTFLOPS"),
	gemm("nvl72.GB300TensorTFLOPS", "BF16", "the figure is the rack's 360 PFLOPS sparse over 72, halved"),
	memorySize("nvl72.VeraRubinHBM4CapGB", "the figure is the product page's 288 GB per GPU"),
	{
		Value: "nvl72.VeraRubinRackHBM4TB", Scope: Rack, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:facts", Run: runRunbook,
		Reads: "the sum of every GPU's cuDeviceTotalMem over the rack's records",
	},
	hostCopy("nvl72.VeraRubinC2CGBps", "local", "the figure is the superchip's 1.8 TB/s NVLink-C2C with no direction, shared by two GPUs, so one GPU's one-way copy is not the figure"),
	{
		Value: "nvl72.VeraRubinScaleOutGbps", Scope: Rack, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:nic_rate", Run: runRunbook,
		Reads: "the InfiniBand port rate from sysfs; " + nicReason,
	},
	{
		Value: "nvl72.VeraRubinScaleOutGBps", Scope: Rack, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:nic_rate", Run: runRunbook,
		Reads: "VeraRubinScaleOutGbps over 8; " + nicReason,
	},
	gemm("nvl72.VeraRubinTensorTFLOPS", "BF16", "the figure is the product page's dense BF16 peak"),
	missing("nvl72.VeraRubinFP4DensePFLOPS", OneGPU, Achieved, "needs an NVFP4 block-scaled GEMM rate, as tcgen05.GB300Spec.DenseFP4TFLOPS"),

	// nvl72.NVLinkFabric
	nccl("nvl72.NVLinkFabric.LinkGBps", "the figure is NVL72NVLink5GBps"),
	{
		Value: "nvl72.NVLinkFabric.HopUs", Scope: TwoGPUs, Kind: Timed,
		Package: "x/obs/diag/peerprobe", Symbol: "TestPeerHop", Run: runRunbook + ", step peer_hop",
		Reads: "the median round trip of a flag written into a peer GPU's memory and answered, device ns from %globaltimer on the first GPU, with every received value checked; the one-way figure is half of it, an estimate; on a rack the GPUs of one tray are one NVLink hop apart",
	},
	streamRead("nvl72.NVLinkFabric.HBMGBps", "the figure is the datasheet peak (273 GB/s for the GB10)"),
	missing("nvl72.NVLinkFabric.HBMEfficiency", OneGPU, Achieved, "a ratio fitted to a decode step; it would be a decode GEMV's achieved rate over the stream read, and no instrument here times a decode GEMV alone"),
	gemm("nvl72.NVLinkFabric.TensorTFLOPS", "BF16", "the figure is the dense datasheet peak (100 TF for the GB10)"),
	{
		Value: "nvl72.NVLinkFabric.KernelGapUs", Scope: OneGPU, Kind: Timed,
		Package: "x/obs/diag/launchprobe", Symbol: "TestN9Device", Run: "go test -count=1 -v -run TestN9Device ./x/obs/diag/launchprobe/ -launchprobe.out=DIR",
		Reads: "the gap at a boundary of a chain of kernels replayed from one CUDA graph, device ns from %globaltimer",
	},
	{
		Value: "nvl72.NVLinkFabric.CollectiveUs", Scope: Rack, Kind: Timed,
		Package: runbookDir, Symbol: "measure-node.sh:collective_latency", Run: runRunbook,
		Reads: "the time of the smallest all-reduce over the NVLink domain (8 bytes to 8 KiB), which is the collective's fixed cost and nothing more; the figure models the saving of fusing the collective into a GEMM epilogue, which this bounds from above, not equals",
	},

	// nvl72.C2CHybridConfig
	{
		Value: "nvl72.C2CHybridConfig.ArmCores", Scope: OneGPU, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:host_memory", Run: runRunbook,
		Reads: "the CPUs of each NUMA node in /sys/devices/system/node",
	},
	{
		Value: "nvl72.C2CHybridConfig.LPDDR5XBandwidthGB", Scope: Rack, Kind: Achieved,
		Package: "x/cmd/hostmembw", Symbol: "Measure", Run: runRunbook + ", step host_stream",
		Reads: "the median of a CPU streaming read and copy of 4 GiB on every CPU of one NUMA node, bound there with numactl, the sum checked each pass; the figure is the Grace LPDDR5X peak, so this is an achieved rate kept beside it; Scope is Rack because only a Grace node has the memory the figure describes (the GB10's CPU is not a Grace)",
	},
	hostCopy("nvl72.C2CHybridConfig.C2CBandwidthGB", "local", "the figure is NVL72GraceC2CGBps"),
	{
		Value: "nvl72.C2CHybridConfig.DoorbellLatencyNs", Scope: OneGPU, Kind: Timed,
		Package: "x/fabric/nvl72", Symbol: "TestC2CDoorbellDevice", Run: "go test -count=1 -v -run '^TestC2CDoorbellDevice$' ./x/nvl72/ -args -c2c.out=FILE",
		Reads: "the GPU-to-CPU doorbell round trip of C2CDoorbellKernel served by a pinned host thread, 1000 rounds per variant, device ns from the kernel's %globaltimer stamps, every round's result checked; the test reads the link from the device first and skips unless it is NVLink-C2C",
	},
	{
		Value: "nvl72.C2CHybridConfig.ArmTFLOPS", Scope: Rack, Kind: Achieved,
		Package: runbookDir, Symbol: "measure-node.sh:host_flops", Run: runRunbook,
		Reads: "the median of ten float32 4096^3 numpy matrix products through whatever BLAS numpy reports, checked against float64; the figure is a Grace SVE2 FP8 or BF16 rate, so this is an FP32 achieved rate, a different precision, kept beside it; Scope is Rack because the GB10's CPU is not a Grace",
	},
	gemm("nvl72.C2CHybridConfig.GPUTFLOPS", "FP8", "the figure is the dense FP8 peak"),

	// nvl72.PodSpec
	memorySize("nvl72.PodSpec.HBMCapacityGB", "the figure is GB200HBM3eCapGB or GB300HBM3eCapGB"),
	{
		Value: "nvl72.PodSpec.RackHBMCapacityTB", Scope: Rack, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:facts", Run: runRunbook,
		Reads: "the sum of every GPU's cuDeviceTotalMem over the rack's records",
	},
	streamRead("nvl72.PodSpec.Tier1HBMGBps", "the figure is NVL72HBM3eGBps"),
	nccl("nvl72.PodSpec.Tier2NVLinkGBps", "the figure is NVL72NVLink5GBps"),
	hostCopy("nvl72.PodSpec.Tier3C2CGBps", "local", "the figure is NVL72GraceC2CGBps"),
	{
		Value: "nvl72.PodSpec.Tier4ScaleOutGbps", Scope: Rack, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:nic_rate", Run: runRunbook,
		Reads: "the InfiniBand port rate from sysfs; " + nicReason,
	},
	{
		Value: "nvl72.PodSpec.Tier4ScaleOutGBps", Scope: Rack, Kind: Reading,
		Package: runbookDir, Symbol: "measure-node.sh:nic_rate", Run: runRunbook,
		Reads: "Tier4ScaleOutGbps over 8; " + nicReason,
	},
	gemm("nvl72.PodSpec.TensorTFLOPS", "BF16", "the figure is GB200TensorTFLOPS or GB300TensorTFLOPS"),
	missing("nvl72.PodSpec.FP4DensePFLOPS", OneGPU, Achieved, "needs an NVFP4 block-scaled GEMM rate, as tcgen05.GB300Spec.DenseFP4TFLOPS"),
}

// All returns a Measure for every hardware value, sorted by Value.
func All() []Measure {
	out := slices.Clone(all)
	slices.SortFunc(out, func(a, b Measure) int { return strings.Compare(a.Value, b.Value) })
	return out
}

// Lookup returns the Measure of the named value.
func Lookup(value string) (Measure, bool) {
	for _, m := range all {
		if m.Value == value {
			return m, true
		}
	}
	return Measure{}, false
}
