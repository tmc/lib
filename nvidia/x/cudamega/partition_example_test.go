package cudamega_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func ExampleDefaultPartitionedProgram() {
	split := cudamega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, 16, 8, 6)
	if err != nil {
		panic(err)
	}
	_, entry, err := prog.KernelSource()
	if err != nil {
		panic(err)
	}

	initWeights := make([]float32, 64)
	for i := range initWeights {
		initWeights[i] = float32(i%9-4) * 0.1
	}
	dataTokens := []int32{3, 7, 11, 15, 19, 23, 27, 29}
	promptTokens := []int32{2, 5, 13, 17}

	receipt, err := prog.SimulateCPU(initWeights, dataTokens, promptTokens)
	if err != nil {
		panic(err)
	}
	fmt.Printf("entry=%s sm_total=%d launches=%d steps=%d tokens=%d frames=%d loss_reduced=%t\n",
		entry,
		prog.Split.TotalSMs(),
		receipt.KernelLaunches,
		receipt.TrainStepsDone,
		len(receipt.ServedTokens),
		receipt.SimFramesDone,
		receipt.FinalLoss < receipt.InitialLoss,
	)
	// Output:
	// entry=cudamega_partitioned_tri_worker sm_total=48 launches=1 steps=16 tokens=8 frames=6 loss_reduced=true
}

func ExamplePartitionedProgram_IKETDAG() {
	split := cudamega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, 4, 3, 2)
	if err != nil {
		panic(err)
	}
	dag, err := prog.IKETDAG()
	if err != nil {
		panic(err)
	}
	trace, err := prog.SimulateIKETTrace()
	if err != nil {
		panic(err)
	}
	fmt.Printf("dag=%s regions=%d edges=%d launches=%d ranges=%d markers=%d\n",
		dag.Name,
		len(dag.Regions),
		len(dag.Edges),
		len(trace.Launches),
		len(trace.Launches[0].Ranges),
		len(trace.Launches[0].Markers),
	)
	// Output:
	// dag=cudamega_partitioned regions=9 edges=7 launches=1 ranges=75 markers=9
}

func ExamplePartitionedProgram_TracedKernelSource() {
	split := cudamega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, 4, 3, 2)
	if err != nil {
		panic(err)
	}
	src, entry, err := prog.TracedKernelSource()
	if err != nil {
		panic(err)
	}
	fmt.Printf("entry=%s has_range=%t has_mark=%t\n",
		entry,
		strings.Contains(src, "cudaprofile_range_start"),
		strings.Contains(src, "cudaprofile_mark"),
	)
	// Output:
	// entry=cudamega_partitioned_tri_worker_iket has_range=true has_mark=true
}
