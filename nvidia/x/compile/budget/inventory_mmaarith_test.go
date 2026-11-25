package budget

import "github.com/tmc/lib/nvidia/x/compile/nvrtc"

// mmaarithProbeUnit models the single NVRTC program compiled by sm103probe.
func mmaarithProbeUnit() unit {
	const (
		src = "nvidia/x/tile/tcgen05/mmaarith/internal/probe"
		cmd = "nvidia/x/tile/tcgen05/mmaarith/cmd/sm103probe"
	)
	return unit{
		name:  "mmaarith/probe",
		archs: []string{sm100a, sm103a},
		source: func() (string, error) {
			base, err := goConst(src, "SM103ProbeKernelsCUDA")()
			if err != nil {
				return "", err
			}
			chain, err := goConst(src, "ChainProbeCUDA")()
			return base + chain, err
		},
		nvrtc: &nvrtcProgram{
			name:    "sm103_mmaarith_probe.cu",
			headers: func() (map[string]string, error) { return nil, nil },
			options: func(arch string) ([]nvrtc.Option, error) {
				return []nvrtc.Option{nvrtc.WithPhysicalArchTarget(arch), nvrtc.WithNoLineInfo()}, nil
			},
		},
		kernels: []kernel{
			{entry: "probe_f16_mma", block: 128, smem: 16384, declared: 16384, launcher: cmd + "/main.go launchF16"},
			{entry: "probe_mxf8_mma", block: 128, smem: 16384, declared: 16384, launcher: cmd + "/main.go launchMXF8"},
			{entry: "probe_lane5_desc_f16", block: 128, smem: 40960, declared: 40960, launcher: cmd + "/main.go launchLane5"},
			{entry: "probe_chain", block: 128, smem: 8192, declared: 8192, launcher: cmd + "/chains.go launchChains"},
		},
	}
}

var mmaarithSites = map[string]site{
	"nvidia/x/tile/tcgen05/mmaarith/internal/probe/chain_probe.go":      {n: 1, units: []string{"mmaarith/probe"}},
	"nvidia/x/tile/tcgen05/mmaarith/internal/probe/hw_probe_kernels.go": {n: 3, units: []string{"mmaarith/probe"}},
	"nvidia/x/tile/tcgen05/mmaarith/internal/probe/hostemu_kernels.go":  {n: 2, skip: "host-only: compared with device output by the sm103probe command through cudahostemu"},
}
