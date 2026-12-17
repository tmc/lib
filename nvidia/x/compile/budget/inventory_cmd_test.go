package budget

import (
	"fmt"
	"go/ast"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	diag_streamread "github.com/tmc/lib/nvidia/x/obs/diag/streamread"
)

// The smoke kernels of the cudadoctor and cudaprof probes. Each is a
// package-level constant, which the unit reads from the probe's call of
// nvrtcx.Compile. The probe passes no name and no headers, so the program
// has nvrtcx's default name, and launches the kernel as one thread in one
// block with no dynamic shared memory.

var (
	cudadoctorPackage = &goPackage{dir: "nvidia/x/cmd/nvtelemetry/internal/cudadoctorcmd", goos: "linux"}
	cudaprofPackage   = &goPackage{dir: "nvidia/x/cmd/cudaprof", goos: "linux"}

	kernelrankdevicePackage = &goPackage{dir: "nvidia/internal/cmd/kernelrankdevice", goos: "linux"}
)

// jitProgram is the program name nvrtcx.Compile gives when the caller
// names none.
const jitProgram = "jit_program.cu"

// cudadoctorSmokeOptions returns the options smokeTest (probe.go) passes:
// --gpu-architecture= the -arch flag, a virtual target whose default is
// defaultSmokeArch, which the driver assembles for the device it loads
// on; PTX output; and no cache. shippedOptions cannot evaluate the
// target, a parameter, so this checks that smokeTest calls exactly these
// option constructors, in this order, and gives the default's value.
func cudadoctorSmokeOptions(string) ([]nvrtc.Option, error) {
	body, err := cudadoctorPackage.funcBody("probe.go", "smokeTest")
	if err != nil {
		return nil, err
	}
	var ctors []string
	ast.Inspect(body, func(n ast.Node) bool {
		if call, ok := n.(*ast.CallExpr); ok {
			if name, ok := selector(call.Fun, "nvrtcx"); ok {
				ctors = append(ctors, name)
			}
		}
		return true
	})
	if want := []string{"Compile", "WithFlag", "WithOutput", "WithNoCache"}; !slices.Equal(ctors, want) {
		return nil, fmt.Errorf("nvidia/x/cmd/nvtelemetry/internal/cudadoctorcmd/probe.go smokeTest calls nvrtcx.%q, the census models %q", ctors, want)
	}
	if err := cudadoctorPackage.load(); err != nil {
		return nil, err
	}
	arch, ok := cudadoctorPackage.evalString(ast.NewIdent("defaultSmokeArch"))
	if !ok {
		return nil, fmt.Errorf("no string constant defaultSmokeArch in %s", cudadoctorPackage.dir)
	}
	return []nvrtc.Option{nvrtc.WithFlag("--gpu-architecture=" + arch), nvrtc.WithOutput(nvrtc.OutputPTX), nvrtc.WithNoCache()}, nil
}

// kernelrankdeviceSource returns the text kernelrankdevice compiles at one
// unroll factor: unitSource (collect.go) replaces the loop pragma's
// UNROLL in the embedded kernels.cu with the factor. It checks that
// unitSource makes exactly that replacement and that the file has the
// pragma to replace.
func kernelrankdeviceSource(unroll int) func() (string, error) {
	const file, old, format = "collect.go", "#pragma unroll UNROLL", "#pragma unroll %d"
	p := kernelrankdevicePackage
	return func() (string, error) {
		body, err := p.funcBody(file, "unitSource")
		if err != nil {
			return "", err
		}
		var lits []string
		ast.Inspect(body, func(n ast.Node) bool {
			if lit, ok := n.(*ast.BasicLit); ok {
				if s, ok := p.evalString(lit); ok {
					lits = append(lits, s)
				}
			}
			return true
		})
		if want := []string{old, format}; !slices.Equal(lits, want) {
			return "", fmt.Errorf("%s/%s unitSource rewrites with %q, the census models %q", p.dir, file, lits, want)
		}
		files, err := p.embedFiles(file, "kernelSource")
		if err != nil {
			return "", err
		}
		if len(files) != 1 {
			return "", fmt.Errorf("%s/%s kernelSource embeds %q, want one file", p.dir, file, files)
		}
		src, err := readFile(p.dir + "/" + files[0])()
		if err != nil {
			return "", err
		}
		if !strings.Contains(src, old) {
			return "", fmt.Errorf("%s/%s has no %q", p.dir, files[0], old)
		}
		return strings.ReplaceAll(src, old, fmt.Sprintf(format, unroll)), nil
	}
}

// kernelrankdeviceUnits returns the modules rig.compile (collect.go)
// builds, one for each unroll factor an arm of the suite (suite.go)
// names; an arm that names none uses factor 1. Every module holds all
// four kernels, though only gemv is launched from the modules of
// factors 2, 4 and 8. No launch requests dynamic shared memory. The
// blocks are the largest an arm gives each kernel: 1024 threads for
// stream in the block-size experiment, 128 for spread, 256 for gather
// and gemv.
func kernelrankdeviceUnits(noHeaders func() (map[string]string, error)) []unit {
	const launcher = "nvidia/internal/cmd/kernelrankdevice/collect.go rig.run"
	var us []unit
	for _, unroll := range []int{1, 2, 4, 8} {
		us = append(us, unit{
			name:   fmt.Sprintf("kernelrankdevice/unroll%d", unroll),
			archs:  allArchs, // WithDeviceArch
			source: kernelrankdeviceSource(unroll),
			nvrtc:  &nvrtcProgram{name: jitProgram, headers: noHeaders, options: shippedOptions(kernelrankdevicePackage, "collect.go", "rig.compile", jitProgram)},
			kernels: []kernel{
				{entry: "stream", block: 1024, launcher: launcher},
				{entry: "spread", block: 128, launcher: launcher},
				{entry: "gather", block: 256, launcher: launcher},
				{entry: "gemv", block: 256, launcher: launcher},
			},
		})
	}
	return us
}

// cmdSites covers command kernels. See also miscSites.
var cmdSites = map[string]site{
	ceilingDir + "/ceiling.go":           {n: 7, units: []string{"cudaprof/ceiling"}},
	"nvidia/x/obs/cudacallgraph/cuda.go": {n: 2, skip: "not a kernel: CUDA declaration recognition"},
	"nvidia/internal/cmd/kernelrankdevice/kernels.cu": {n: 4, units: []string{
		"kernelrankdevice/unroll1", "kernelrankdevice/unroll2", "kernelrankdevice/unroll4", "kernelrankdevice/unroll8"}},
}

func cmdUnits() []unit {
	noHeaders := func() (map[string]string, error) { return nil, nil }
	return append(kernelrankdeviceUnits(noHeaders), []unit{
		{
			name:   "cudadoctor/smoke",
			archs:  allArchs,
			source: func() (string, error) { return cudadoctorPackage.compiledText("probe.go", "smokeTest", "") },
			nvrtc:  &nvrtcProgram{name: jitProgram, headers: noHeaders, options: cudadoctorSmokeOptions},
			kernels: []kernel{
				// Grid(1, 1, 1).Block(1, 1, 1).
				{entry: "doctor", block: 1, launcher: "nvidia/x/cmd/nvtelemetry/internal/cudadoctorcmd/probe.go smokeTest"},
			},
		},
		{
			name:   "cudaprof/probe",
			archs:  allArchs,
			source: func() (string, error) { return cudaprofPackage.compiledText("probe.go", "collectProbe", "") },
			nvrtc:  &nvrtcProgram{name: jitProgram, headers: noHeaders, options: shippedOptions(cudaprofPackage, "probe.go", "collectProbe", jitProgram)},
			kernels: []kernel{
				// cudalaunch.Kernel(fn).Launch(out): one thread.
				{entry: "cudaprof_probe", block: 1, launcher: "nvidia/x/cmd/cudaprof/probe.go collectProbe"},
			},
		},
		ceilingUnit(),
		cudadevicetableUnit(),
		cudadevicetableClusterProbeUnit(),
		cudadevicetableClusterLaunchUnit(),
	}...)
}

// cudadevicetableUnit is the module cudadevicetable's cudaMeter.compile
// (measure_cuda.go) builds: streamread.Source+sumSource, through
// nvrtcx.WithPhysicalArch with no other compile options. StreamRead
// sweeps the streamread kernels through streamread.Run over
// streamread.DefaultConfigs; readMapping launches facts_sum_u32 with
// 256 threads per block and no dynamic shared memory.
func cudadevicetableUnit() unit {
	sum := goConst("nvidia/x/cmd/cudabin/internal/devicetablecmd", "sumSource")
	var block int
	for _, c := range diag_streamread.DefaultConfigs() {
		block = max(block, c.Block)
	}
	var kernels []kernel
	for _, u := range diag_streamread.Unrolls {
		kernels = append(kernels, kernel{entry: diag_streamread.KernelName(u), block: block,
			launcher: "nvidia/x/obs/diag/streamread/measure.go measure"})
	}
	kernels = append(kernels, kernel{entry: "facts_sum_u32", block: 256,
		launcher: "nvidia/x/cmd/cudabin/internal/devicetablecmd/measure_cuda.go cudaMeter.readMapping"})
	return unit{
		name:  "cudadevicetable/measure",
		archs: allArchs, // WithPhysicalArch
		source: func() (string, error) {
			s, err := sum()
			return diag_streamread.Source + s, err
		},
		kernels: kernels,
	}
}

// cudadevicetableClusterProbeUnit is the empty kernel cudaMeter.ClusterSizes
// (measure_cuda.go) compiles from clusterSource through
// nvrtcx.WithPhysicalArch. Nothing launches it: ClusterSizes only asks
// cuOccupancyMaxPotentialClusterSize about it.
func cudadevicetableClusterProbeUnit() unit {
	return unit{
		name:   "cudadevicetable/clusterprobe",
		archs:  allArchs, // WithPhysicalArch
		source: goConst("nvidia/x/cmd/cudabin/internal/devicetablecmd", "clusterSource"),
		kernels: []kernel{
			{entry: "facts_cluster_probe", launcher: "none: nvidia/x/cmd/cudabin/internal/devicetablecmd/measure_cuda.go cudaMeter.ClusterSizes passes it only to cuOccupancyMaxPotentialClusterSize"},
		},
	}
}

// cudadevicetableClusterLaunchUnit is the kernel cudaMeter.LaunchCluster
// (cluster_launch.go) compiles from clusterLaunchSource through
// nvrtcx.WithPhysicalArch and launches with clusterBlock (32) threads per
// block and no dynamic shared memory.
func cudadevicetableClusterLaunchUnit() unit {
	return unit{
		name:   "cudadevicetable/clusterlaunch",
		archs:  allArchs, // WithPhysicalArch
		source: goConst("nvidia/x/cmd/cudabin/internal/devicetablecmd", "clusterLaunchSource"),
		kernels: []kernel{
			{entry: "facts_cluster_launch", block: 32,
				launcher: "nvidia/x/cmd/cudabin/internal/devicetablecmd/cluster_launch.go cudaMeter.LaunchCluster"},
		},
	}
}

const ceilingDir = "nvidia/x/cmd/cudaprof/internal/ceilingcmd"

func ceilingUnit() unit {
	const launch = ceilingDir + "/ceiling.go runCeiling"
	return unit{
		name:   "cudaprof/ceiling",
		archs:  physicalArchs,
		source: goConst(ceilingDir, "microbenchCUDA"),
		nvrtc: &nvrtcProgram{
			name:    "ceiling_bench.cu",
			headers: func() (map[string]string, error) { return nil, nil },
			options: func(arch string) ([]nvrtc.Option, error) {
				return []nvrtc.Option{nvrtc.WithPhysicalArchTarget(arch), nvrtc.WithNoCache()}, nil
			},
		},
		kernels: []kernel{
			{entry: "empty_kernel", block: 1, launcher: launch},
			{entry: "fp32_fma_kernel", block: 256, launcher: launch},
			{entry: "dram_read_f4", block: 256, launcher: launch},
			{entry: "dram_write_f4", block: 256, launcher: launch},
			{entry: "dram_copy_f4", block: 256, launcher: launch},
			{entry: "dram_triad_f4", block: 256, launcher: launch},
			{entry: "l2_read_f4", block: 256, launcher: launch},
		},
	}
}
