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
			{entry: "DecodePagedNVFP4", block: 128, launcher: launcher + "decodeWithParts"},
			{entry: "DecodePagedMXFP4", block: 128, launcher: launcher + "decodeWithParts"},
			{entry: "DecodePartialPagedNVFP4", block: 128, launcher: launcher + "decodeWithParts"},
			{entry: "DecodePartialPagedMXFP4", block: 128, launcher: launcher + "decodeWithParts"},
			{entry: "MergePagedFP4", block: 128, launcher: launcher + "decodeWithParts"},
			{entry: "DecodeGatedNVFP4", block: 128, launcher: launcher + "DecodeGated"},
			{entry: "DecodeGatedMXFP4", block: 128, launcher: launcher + "DecodeGated"},
		},
	}
}

func qwen35KVQuantUnit() unit {
	const quantSource = "qwen35_kv_quant.cu"
	const kvFile = "kv_quant_cuda.go"
	return unit{
		name: "qwen35/kv-quant", archs: []string{sm121a},
		source:  goConst(qwen35Dir, "kvQuantSource"),
		kernels: []kernel{{entry: "qwen35_kv_quant_project", block: 256, launcher: qwen35Dir + "/" + kvFile + " launchQuantizedKVStore"}},
		nvrtc: &nvrtcProgram{
			name:    quantSource,
			headers: func() (map[string]string, error) { return nil, nil },
			options: shippedOptions(&goPackage{dir: qwen35Dir, goos: "linux"}, kvFile, "Engine.allocQuantizedKV", quantSource),
		},
	}
}
