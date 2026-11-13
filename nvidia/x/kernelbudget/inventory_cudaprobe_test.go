package kernelbudget

// cudaprobeSites are the kernel sites of the nvidia/x/cudaprobe probes.
var cudaprobeSites = map[string]site{
	"nvidia/x/cudaprobe/bwprobe/kernel.cu": {n: 2, skip: "test-only: probe: bw_copy and bw_fma are compiled only by bwprobe device_test.go (rig.module); Source has no non-test caller"},
}
