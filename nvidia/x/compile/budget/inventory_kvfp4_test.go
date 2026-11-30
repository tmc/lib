package budget

const fp4PagedDir = "nvidia/x/nn/kv"

func fp4PagedUnit() unit {
	const program = "fp4_paged.cu"
	const launcher = fp4PagedDir + "/fp4_paged.go (*FP4PagedKernels)."
	return unit{
		name: "kv/fp4-paged", archs: []string{sm121a},
		source: readFile(fp4PagedDir + "/" + program),
		nvrtc: &nvrtcProgram{
			name:    program,
			headers: func() (map[string]string, error) { return nil, nil },
			options: shippedOptions(&goPackage{dir: fp4PagedDir, goos: "linux"}, "fp4_paged.go", "NewFP4PagedKernels", program),
		},
		kernels: []kernel{
			{entry: "AppendPagedNVFP4", block: 128, launcher: launcher + "Append"},
			{entry: "AppendPagedMXFP4", block: 128, launcher: launcher + "Append"},
			{entry: "DecodePagedNVFP4", block: 128, launcher: launcher + "Decode"},
			{entry: "DecodePagedMXFP4", block: 128, launcher: launcher + "Decode"},
		},
	}
}
