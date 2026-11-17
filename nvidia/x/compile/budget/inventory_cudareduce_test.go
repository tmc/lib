package budget

import cudareduce "github.com/tmc/lib/nvidia/x/nn/train"

var cudareducePackage = &goPackage{dir: "nvidia/x/nn/train", goos: "linux"}

// sparseTeacherProgram is the NVRTC program name distillCompileSource
// gives.
const sparseTeacherProgram = "cudareduce_distill.cu"

// cudareduceUnits are the units of nvidia/x/cudareduce outside the
// reducer. CompileSparseTeacher (distill.go) compiles
// SparseTeacherSource for the device's plain sm_XY target, through
// CompileSparseTeacherArtifact and distillCompileSource, with
// "cudablock.cuh" the text of SparseTeacherHeader, which
// distillCompileSource itself calls, and the options shippedOptions reads
// from it. SparseTeacher.launch launches 32 threads per block and no
// dynamic shared memory, for every stage.
func cudareduceUnits() []unit {
	return []unit{{
		name:   "cudareduce/sparse-teacher",
		archs:  []string{"sm_90", "sm_100", "sm_121"}, // fmt.Sprintf("sm_%d%d", major, minor)
		source: text(cudareduce.SparseTeacherSource),
		nvrtc: &nvrtcProgram{
			name: sparseTeacherProgram,
			headers: func() (map[string]string, error) {
				h, err := cudareduce.SparseTeacherHeader()
				return map[string]string{"cudablock.cuh": h}, err
			},
			options: shippedOptions(cudareducePackage, "distill.go", "distillCompileSource", sparseTeacherProgram),
		},
		kernels: []kernel{
			{entry: "sparse_teacher", block: 32, launcher: "nvidia/x/cudareduce/distill.go SparseTeacher.launch"},
		},
	}}
}
