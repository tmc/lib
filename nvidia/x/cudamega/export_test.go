package cudamega

// CUDASourceBackend returns the rendering backend for p.
//
// It is exported to the package's external test only. The backend is not part
// of the package's API: a caller wanting the text calls [Program.Source],
// which is the same backend driven the same way. What the test needs and the
// API does not is a backend value to wrap, so that the driver's calls into it
// can be counted.
func CUDASourceBackend(p *Program) Backend { return &cudaSource{p: p} }

// RequireGIN is the capability check [LaunchPartitionedProgramNCCLGin]
// applies before compiling or launching anything.
var RequireGIN = requireGIN

// ServedTokenSteps returns, for each of served, the first train step k
// in 0..p.TrainSteps whose weights serve that token, as the serve role
// would after k steps, or -1 if none does. A launch's serve role reads
// the weights while the train role publishes them, so a read that
// crosses an update gives -1 too; a check that accepted such reads would
// accept almost any token.
func ServedTokenSteps(p *PartitionedProgram, initWeights []float32, dataTokens, promptTokens, served []int32) ([]int, error) {
	steps := make([]int, len(served))
	for i := range steps {
		steps[i] = -1
	}
	bf16 := make([]uint16, len(initWeights))
	for i, w := range initWeights {
		bf16[i] = encodeBF16RNE(w)
	}
	for k := 0; ; k++ {
		for t, tok := range served {
			if steps[t] < 0 && tok == computeServedToken(promptTokens[t%len(promptTokens)], t, bf16) {
				steps[t] = k
			}
		}
		if k == int(p.TrainSteps) {
			return steps, nil
		}
		q := *p
		q.TrainSteps = uint32(k + 1)
		r, err := q.SimulateCPU(initWeights, dataTokens, promptTokens)
		if err != nil {
			return nil, err
		}
		bf16 = r.WorkingBF16
	}
}

// RequireNative is requireNative, the package's native-test gate.
var RequireNative = requireNative

// BlockTimeKernels returns the kernel digest of every recorded block
// time, in order, with repeats.
func BlockTimeKernels() []string {
	ks := make([]string, len(blockTimes))
	for i, b := range blockTimes {
		ks[i] = b.Kernel
	}
	return ks
}
