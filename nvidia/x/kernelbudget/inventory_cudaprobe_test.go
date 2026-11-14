package kernelbudget

// cudaprobeSites are the kernel sites of the nvidia/x/cudaprobe probes.
var cudaprobeSites = map[string]site{
	"nvidia/x/cudaprobe/bwprobe/kernel.cu": {n: 2, skip: "test-only: probe: bw_copy and bw_fma are compiled only by bwprobe device_test.go (rig.module); Source has no non-test caller"},
	"nvidia/x/cudaprobe/bwprobe/owned.cu":  {n: 2, skip: "test-only: probe: bw_owned and bw_owned_fill are compiled only by bwprobe owned_device_test.go (ownedModule); OwnedSource has no non-test caller"},
	"nvidia/x/cudaprobe/bwprobe/mix.cu":    {n: 2, skip: "test-only: probe: bw_stream and bw_dep are compiled only by bwprobe mix_device_test.go (mixModule); MixSource has no non-test caller"},
	"nvidia/x/cudaprobe/bwprobe/shape.cu":  {n: 2, skip: "test-only: probe: bw_shape_wide and bw_shape_narrow are compiled only by bwprobe shape_device_test.go (shapeFacts); ShapeSource has no non-test caller"},
	"nvidia/x/cudaprobe/bwprobe/wmix.cu":   {n: 2, skip: "test-only: probe: bw_wmix and bw_nonzero are compiled only by bwprobe wmix_device_test.go (wmixFacts); WMixSource has no non-test caller"},
}
