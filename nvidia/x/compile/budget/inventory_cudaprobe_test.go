package budget

// cudaprobeSites are the kernel sites of the nvidia/x/cudaprobe probes.
var cudaprobeSites = map[string]site{
	"nvidia/x/obs/diag/bwprobe/kernel.cu": {n: 2, skip: "test-only: probe: bw_copy and bw_fma are compiled only by bwprobe device_test.go (rig.module); Source has no non-test caller"},
	"nvidia/x/obs/diag/bwprobe/owned.cu":  {n: 2, skip: "test-only: probe: bw_owned and bw_owned_fill are compiled only by bwprobe owned_device_test.go (ownedModule); OwnedSource has no non-test caller"},
	"nvidia/x/obs/diag/bwprobe/mix.cu":    {n: 2, skip: "test-only: probe: bw_stream and bw_dep are compiled only by bwprobe mix_device_test.go (mixModule); MixSource has no non-test caller"},
	"nvidia/x/obs/diag/bwprobe/shape.cu":  {n: 2, skip: "test-only: probe: bw_shape_wide and bw_shape_narrow are compiled only by bwprobe shape_device_test.go (shapeFacts); ShapeSource has no non-test caller"},
	"nvidia/x/obs/diag/bwprobe/wmix.cu":   {n: 2, skip: "test-only: probe: bw_wmix and bw_nonzero are compiled only by bwprobe wmix_device_test.go (wmixFacts); WMixSource has no non-test caller"},

	"nvidia/x/obs/diag/sfuprobe/sfuprobe.go": {n: 1, skip: "test-only: probe: the sfu_<op> kernels are compiled only by sfuprobe device_test.go; Source has no non-test caller"},

	"nvidia/x/obs/diag/peerprobe/peerprobe.go": {n: 2, skip: "test-only: probe: peerprobe_ping and peerprobe_pong are compiled only by peerprobe device_test.go; Source has no non-test caller"},
}
