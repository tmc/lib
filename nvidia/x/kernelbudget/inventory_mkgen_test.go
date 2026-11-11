package kernelbudget

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
)

// mkGenDir holds the candidates mk generates at run time, pinned by
// examples/mk's TestCensusGolden (census_test.go), which keeps them equal
// to the generators' output: for each, name.cu is the translation unit and
// name.json the LaunchGeometry mk launches it with. A search_ file is a
// candidate of mk search -native, from GenerateCandidateCUDASource
// (search_space.go:766), whose geometry that function returns; a bench_
// file is one of mk bench -native, from synthesizeCandidateCUDASource
// (pipeline_unix.go:565), whose geometry is pipelineCandidateGeometry
// (native_exec.go). census_test.go says which candidates are pinned and
// why they cover the generators' branches.
const mkGenDir = mk + "/testdata/census"

// cudatestPackage is where both of mk's candidate compiles go:
// cudatest.CompileSource.
var cudatestPackage = &goPackage{dir: "nvidia/x/cudatest", goos: "linux"}

// mkGenArchs are the devices a candidate runs on. mk search -native
// (NativeCandidateRunner.PTXCompiler and compileCandidateModuleImage,
// native_exec.go) passes the device's compute capability to
// cudatest.CompileSource, whose nvrtcx.WithArch makes the target virtual,
// compute_XY: NVRTC emits PTX, and the driver assembles it for the device
// at ModuleLoadData, without the arch-specific features of sm_XYa. mk
// bench -native (CompileCUDASourceToPTXNative, native_exec.go:430) does
// the same for the candidate's -arch, sm_103a by default, which is the
// device's when the two agree; when NVRTC fails it falls back to
// nvcc --ptx, which the census does not model.
var mkGenArchs = []string{"sm_90", "sm_100", "sm_121"}

// mkGenLaunchers are the launchers of the search candidates' kernels, by
// entry, in native_exec.go. Each launches with the candidate's geometry,
// and LaunchCandidateDownResidualKernel with its BlockX and no dynamic
// shared memory.
var mkGenLaunchers = map[string]string{
	"mk_cand_gate_proj":                    "LaunchCandidateProjKernel",
	"mk_cand_up_proj":                      "LaunchCandidateProjKernel",
	"mk_cand_swiglu_mul":                   "LaunchCandidateSwiGLUMulKernel",
	"mk_cand_fused_gate_up_swiglu":         "LaunchCandidateFusedGateUpSwiGLUKernel",
	"mk_cand_fused_rmsnorm_gate_up_swiglu": "LaunchCandidateFusedRMSNormGateUpSwiGLUKernel",
	"mk_cand_down_residual":                "LaunchCandidateDownResidualKernel",
}

// mkGenEntryRE matches a candidate's entry function, in either
// generator's spelling: extern "C" __global__, __launch_bounds__ and
// void in either order, and the name at the start of the next line.
var mkGenEntryRE = regexp.MustCompile(`extern "C" __global__ (?:void )?__launch_bounds__\([^)]*\)\n(?:void )?(\w+)\(`)

// mkGenGeometry is the part of mk's LaunchGeometry the census uses; the
// decoder refuses a field that is not in LaunchGeometry.
type mkGenGeometry struct {
	GridX            int `json:"grid_x"`
	GridY            int `json:"grid_y"`
	GridZ            int `json:"grid_z"`
	BlockX           int `json:"block_x"`
	BlockY           int `json:"block_y"`
	BlockZ           int `json:"block_z"`
	DynamicSMEMBytes int `json:"dynamic_smem_bytes"`
	LaunchesPerStep  int `json:"launches_per_step"`
}

// mkGenUnits returns a unit for each candidate pinned in mkGenDir, by
// file name without extension, sorted.
var mkGenUnits = sync.OnceValues(func() ([]unit, error) {
	dir := filepath.Join(root, mkGenDir)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var units []unit
	for _, e := range entries {
		base, ok := strings.CutSuffix(e.Name(), ".cu")
		if !ok {
			continue
		}
		u, err := mkGenUnit(base)
		if err != nil {
			return nil, fmt.Errorf("%s/%s: %w", mkGenDir, e.Name(), err)
		}
		units = append(units, u)
	}
	if len(units) == 0 {
		return nil, fmt.Errorf("no candidates in %s", mkGenDir)
	}
	return units, nil
})

// mkGenUnit returns the unit for the candidate base.cu and base.json in
// mkGenDir: compiled as cudatest.CompileSource compiles it, each entry
// launched with the block and dynamic shared memory of base.json.
func mkGenUnit(base string) (unit, error) {
	path := filepath.Join(root, mkGenDir, base)
	src, err := os.ReadFile(path + ".cu")
	if err != nil {
		return unit{}, err
	}
	data, err := os.ReadFile(path + ".json")
	if err != nil {
		return unit{}, err
	}
	var g mkGenGeometry
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&g); err != nil {
		return unit{}, fmt.Errorf("%s.json: %w", base, err)
	}

	m := mkGenEntryRE.FindAllSubmatch(src, -1)
	if n := len(globalRE.FindAll(src, -1)); len(m) != n {
		return unit{}, fmt.Errorf("%d entry functions match the generators' spelling, %d __global__", len(m), n)
	}
	var ks []kernel
	for _, sub := range m {
		entry := string(sub[1])
		var launcher string
		switch {
		case strings.HasPrefix(base, "search_"):
			fn, ok := mkGenLaunchers[entry]
			if !ok {
				return unit{}, fmt.Errorf("search candidate entry %s has no launcher in mkGenLaunchers", entry)
			}
			launcher = mkLaunch("native_exec.go", fn)
		case strings.HasPrefix(base, "bench_"):
			launcher = mkLaunch("native_exec.go", "NativeExecutionSession.ExecuteAndTimePipelineCandidateNative")
		default:
			return unit{}, fmt.Errorf("candidate %s is neither search_ nor bench_", base)
		}
		// The candidates declare no dynamic shared memory; a launch
		// that requests some fails the census.
		ks = append(ks, kernel{entry: entry, block: g.BlockX * g.BlockY * g.BlockZ, smem: g.DynamicSMEMBytes, launcher: launcher})
	}
	return unit{
		name:   "mk/gen/" + base,
		archs:  mkGenArchs,
		source: text(string(src)),
		nvrtc: &nvrtcProgram{
			name:    "gate.cu",
			headers: func() (map[string]string, error) { return nil, nil },
			options: shippedOptions(cudatestPackage, "nvrtc.go", "CompileSource", "gate.cu"),
		},
		kernels: ks,
	}, nil
}

// mkGenInventory returns mkGenUnits, panicking if the pinned candidates
// cannot be read, which fails the test that asked.
func mkGenInventory() []unit {
	units, err := mkGenUnits()
	if err != nil {
		panic(fmt.Sprintf("read %s: %v", mkGenDir, err))
	}
	return units
}

// mkGenSites returns the sites of mk's two candidate generators, each
// covered by the units of its pinned candidates.
func mkGenSites() map[string]site {
	names := func(prefix string) []string {
		var ns []string
		for _, u := range mkGenInventory() {
			if strings.HasPrefix(u.name, "mk/gen/"+prefix) {
				ns = append(ns, u.name)
			}
		}
		return ns
	}
	return map[string]site{
		mk + "/search_space.go":  {n: 6, units: names("search_")},
		mk + "/pipeline_unix.go": {n: 1, units: names("bench_")},
	}
}
