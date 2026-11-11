package kernelbudget

import (
	"os"
	"path/filepath"
	"strings"
)

// breakout is PufferLib's breakout environment, run on the device. Its
// cudabind-generated bindings compile vec.cu with NVRTC when New or NewOpt
// loads a module: refModule (breakout.cu.gen.go) includes breakout.cu, and
// optModule (breakout_opt.cu.gen.go), with BREAKOUT_OPT defined, includes
// breakout_opt.cu. The test reads the compiled text, the headers and the
// options from the generated code.
const breakout = "nvidia/x/puffernet/breakout"

var breakoutPackage = &goPackage{dir: breakout, goos: "linux"}

// breakoutModule returns the unit of the module that function compile,
// in file, compiles from the files embedded in variable files.
//
// compile passes nvrtcx.Compile the text of vec.cu followed by a string
// literal of ABI assertions and the caller's extra, which loadRefModule
// and loadOptModule pass as "". Its headers are each embedded file under
// its path (nvrtcx.WithHeadersFS of files), and each file under shim/
// again under its name there (nvrtcx.WithHeadersFS of fs.Sub(files,
// "shim")). Its name expressions are the kernels with C++ linkage.
func breakoutModule(name, file, compile, files string, kernels []kernel, exceptions map[string]exception) unit {
	read := func(path string) (string, error) {
		data, err := os.ReadFile(filepath.Join(root, breakout, path))
		return string(data), err
	}
	return unit{
		name:  name,
		archs: allArchs, // nvrtcx.WithDeviceArch: the device's nvrtcx.NativeTarget
		source: func() (string, error) {
			vec, err := read("vec.cu")
			if err != nil {
				return "", err
			}
			return breakoutPackage.compiledText(file, compile, vec)
		},
		nvrtc: &nvrtcProgram{
			name: "vec.cu",
			headers: func() (map[string]string, error) {
				paths, err := breakoutPackage.embedFiles(file, files)
				if err != nil {
					return nil, err
				}
				hs := make(map[string]string)
				for _, p := range paths {
					text, err := read(p)
					if err != nil {
						return nil, err
					}
					hs[p] = text
					if rest, ok := strings.CutPrefix(p, "shim/"); ok {
						hs[rest] = text
					}
				}
				return hs, nil
			},
			exprs:   []string{"gpu_breakout_reset_kernel", "gpu_breakout_step_kernel"},
			options: shippedOptions(breakoutPackage, file, compile, "vec.cu"),
		},
		kernels:    kernels,
		exceptions: exceptions,
	}
}

// breakoutTrigWhy is why the step kernels use a stack frame: the
// paddle bounce computes sinf(angle) and cosf(angle) without
// --use_fast_math, and their argument reduction for |x| >= 105615 stores
// the seven words of x times 2/pi to a local array and indexes it by x's
// exponent, a runtime-indexed local array in the CUDA math library. The
// SASS (nvdisasm -g) has its four STL and three LDL at each call, and no
// spills; breakout_opt.cu:18 notes the same frame.
func breakoutTrigWhy(at string) string {
	return "runtime-indexed local array: the slow-path argument reduction of sinf and cosf (" + at +
		") indexes a 28-byte local array by the exponent; no spills; PufferLib's code, not changed here"
}

func breakoutUnits() []unit {
	// Every launch is a block of refBreakoutBlock threads (breakout.go
	// block) but breakout_config's, which is one thread (Vec.configure).
	block := breakoutPackage.int("refBreakoutBlock")
	at := func(fn string) string { return breakout + "/breakout.go " + fn }
	const (
		refStep = "_Z24gpu_breakout_step_kernelP3EnvPKfP13__nv_bfloat16PfS5_ii"
		optStep = "_Z24gpu_breakout_step_kernelP3EnvP5uint4PKfP13__nv_bfloat16PfS7_i"
	)
	common := []kernel{
		{entry: "breakout_config", block: 1, launcher: at("Vec.configure")},
		{entry: "breakout_init", block: block, launcher: at("newVec")},
		{entry: "breakout_log", block: block, launcher: at("Vec.log")},
	}
	return []unit{
		breakoutModule("puffernet/breakout-ref", "breakout.cu.gen.go", "compileRefModule", "refModuleFiles", append([]kernel{
			{entry: "_Z25gpu_breakout_reset_kernelP3EnvP13__nv_bfloat16PfS3_i", block: block, launcher: at("Vec.Reset")},
			{entry: refStep, block: block, launcher: at("Vec.Step")},
		}, common...), exceptionsOn(allArchs, exception{frame: 32, why: breakoutTrigWhy("breakout.cu:380-381")}, refStep)),
		breakoutModule("puffernet/breakout-opt", "breakout_opt.cu.gen.go", "compileOptModule", "optModuleFiles", append([]kernel{
			{entry: "_Z25gpu_breakout_reset_kernelP3EnvP5uint4P13__nv_bfloat16PfS5_i", block: block, launcher: at("Vec.Reset")},
			{entry: optStep, block: block, launcher: at("Vec.Step")},
		}, common...), exceptionsOn(allArchs, exception{frame: 32, why: breakoutTrigWhy("breakout_opt.cu:373-374")}, optStep)),
	}
}

var breakoutSites = map[string]site{
	breakout + "/breakout.cu":     {n: 2, units: []string{"puffernet/breakout-ref"}},
	breakout + "/breakout_opt.cu": {n: 2, units: []string{"puffernet/breakout-opt"}},
	breakout + "/vec.cu":          {n: 3, units: []string{"puffernet/breakout-ref", "puffernet/breakout-opt"}},
}
