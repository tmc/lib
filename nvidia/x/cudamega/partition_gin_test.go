package cudamega_test

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

func TestPartitionedProgramGIN(t *testing.T) {
	validSpec := cudamega.GINCollectiveSpec{
		Desc: nccldev.GinDescriptor{
			WindowIndex:  0,
			Context:      0,
			Signal0:      0,
			SignalCount:  4,
			Counter0:     0,
			CounterCount: 2,
		},
		NRanks:           2,
		PeerRank:         1,
		DataWindowSlot:   0,
		SignalWindowSlot: 1,
	}
	if err := validSpec.Validate(); err != nil {
		t.Fatalf("validSpec.Validate() failed: %v", err)
	}

	invalidSpecs := []struct {
		name string
		spec cudamega.GINCollectiveSpec
	}{
		{
			name: "negative WindowIndex in Desc",
			spec: cudamega.GINCollectiveSpec{
				Desc:             nccldev.GinDescriptor{WindowIndex: -1, SignalCount: 2},
				DataWindowSlot:   0,
				SignalWindowSlot: 1,
			},
		},
		{
			name: "zero SignalCount in Desc",
			spec: cudamega.GINCollectiveSpec{
				Desc:             nccldev.GinDescriptor{WindowIndex: 0, SignalCount: 0},
				DataWindowSlot:   0,
				SignalWindowSlot: 1,
			},
		},
		{
			name: "PeerRank >= NRanks",
			spec: cudamega.GINCollectiveSpec{
				Desc:             nccldev.GinDescriptor{WindowIndex: 0, SignalCount: 4},
				NRanks:           2,
				PeerRank:         2,
				DataWindowSlot:   0,
				SignalWindowSlot: 1,
			},
		},
		{
			name: "PeerRank >= SignalCount when NRanks=0",
			spec: cudamega.GINCollectiveSpec{
				Desc:             nccldev.GinDescriptor{WindowIndex: 0, SignalCount: 2},
				PeerRank:         2,
				DataWindowSlot:   0,
				SignalWindowSlot: 1,
			},
		},
		{
			name: "DataWindowSlot out of range",
			spec: cudamega.GINCollectiveSpec{
				Desc:             nccldev.GinDescriptor{WindowIndex: 0, SignalCount: 2},
				DataWindowSlot:   16,
				SignalWindowSlot: 1,
			},
		},
		{
			name: "SignalWindowSlot out of range",
			spec: cudamega.GINCollectiveSpec{
				Desc:             nccldev.GinDescriptor{WindowIndex: 0, SignalCount: 2},
				DataWindowSlot:   0,
				SignalWindowSlot: 16,
			},
		},
		{
			name: "DataWindowSlot equals SignalWindowSlot",
			spec: cudamega.GINCollectiveSpec{
				Desc:             nccldev.GinDescriptor{WindowIndex: 0, SignalCount: 2},
				DataWindowSlot:   2,
				SignalWindowSlot: 2,
			},
		},
	}
	for _, tc := range invalidSpecs {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.spec.Validate(); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}

	split := cudamega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, 6, 4, 3)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram failed: %v", err)
	}

	names, err := prog.GINPhaseEventNames(validSpec)
	if err != nil {
		t.Fatalf("GINPhaseEventNames failed: %v", err)
	}
	if len(names) != 14 {
		t.Fatalf("len(names) = %d, want 14", len(names))
	}
	if got := names[180]; got != "train_GINGradSync" {
		t.Errorf("names[180] = %q, want \"train_GINGradSync\"", got)
	}
	if got := names[280]; got != "serve_GINExpertSync" {
		t.Errorf("names[280] = %q, want \"serve_GINExpertSync\"", got)
	}

	dag, err := prog.GINIKETDAG(validSpec)
	if err != nil {
		t.Fatalf("GINIKETDAG failed: %v", err)
	}
	if err := dag.Validate(); err != nil {
		t.Fatalf("dag.Validate failed: %v", err)
	}
	for _, reg := range []string{"train_GINGradSync", "serve_GINExpertSync"} {
		if !slices.Contains(dag.Regions, reg) {
			t.Errorf("dag.Regions missing %q: %v", reg, dag.Regions)
		}
	}
	if len(dag.Regions) != 11 {
		t.Errorf("len(dag.Regions) = %d, want 11", len(dag.Regions))
	}
	if len(dag.Edges) != 11 {
		t.Fatalf("len(dag.Edges) = %d, want 11", len(dag.Edges))
	}

	trace, err := prog.SimulateGINIKETTrace(validSpec)
	if err != nil {
		t.Fatalf("SimulateGINIKETTrace failed: %v", err)
	}
	if err := trace.Validate(); err != nil {
		t.Fatalf("trace.Validate failed: %v", err)
	}
	if len(trace.Launches) != 1 {
		t.Fatalf("len(trace.Launches) = %d, want 1", len(trace.Launches))
	}
	launch := trace.Launches[0]
	if launch.KernelName != "cudamega_partitioned_tri_worker_gin" {
		t.Errorf("KernelName = %q, want \"cudamega_partitioned_tri_worker_gin\"", launch.KernelName)
	}

	edgeSummaries, violations, err := dag.CheckTrace(trace)
	if err != nil {
		t.Fatalf("dag.CheckTrace failed: %v", err)
	}
	if len(violations) != 0 {
		t.Fatalf("dag.CheckTrace reported %d violations, want 0: %+v", len(violations), violations)
	}

	gradGINCount := 0
	expertGINCount := 0
	for _, es := range edgeSummaries {
		if es.Label == "grad_gin" {
			gradGINCount++
			if es.Count <= 0 || es.MinGapNs <= 0 {
				t.Errorf("grad_gin edge (%s -> %s) = %+v, want Count > 0 and MinGapNs > 0", es.Source, es.Target, es)
			}
		}
		if es.Label == "expert_gin" {
			expertGINCount++
			if es.Count <= 0 || es.MinGapNs <= 0 {
				t.Errorf("expert_gin edge (%s -> %s) = %+v, want Count > 0 and MinGapNs > 0", es.Source, es.Target, es)
			}
		}
	}
	if gradGINCount != 2 {
		t.Errorf("gradGINCount = %d, want 2", gradGINCount)
	}
	if expertGINCount != 2 {
		t.Errorf("expertGINCount = %d, want 2", expertGINCount)
	}

	ginSrc, ginEntry, err := prog.GINKernelSource(validSpec)
	if err != nil {
		t.Fatalf("GINKernelSource failed: %v", err)
	}
	if ginEntry != "cudamega_partitioned_tri_worker_gin" {
		t.Errorf("ginEntry = %q, want \"cudamega_partitioned_tri_worker_gin\"", ginEntry)
	}
	for _, forbidden := range []string{
		"struct nccldev_window_t",
		"struct nccldev_gin_desc_t",
		"window_table_dev_ptr",
	} {
		if strings.Contains(ginSrc, forbidden) {
			t.Errorf("GINKernelSource must not redefine %q; must use nccldev.TableSource ABI", forbidden)
		}
	}
	for _, snippet := range []string{
		"struct nccldevTable",
		"struct nccldevGinDesc",
		"ginLoopbackPutSignal",
		"ginLoopbackWaitSignal",
		"ginLoopbackFlush",
		"cudamega_partitioned_tri_worker_gin",
		"const unsigned char* __restrict__ win_table_bytes",
		"const unsigned char* __restrict__ gin_desc_bytes",
		"cudaprofile_range_start(180u)",
		"cudaprofile_range_start(280u)",
	} {
		if !strings.Contains(ginSrc, snippet) {
			t.Errorf("GINKernelSource missing snippet %q", snippet)
		}
	}

	var nilProg *cudamega.PartitionedProgram
	if _, err := nilProg.GINPhaseEventNames(validSpec); err == nil {
		t.Error("expected error on nilProg.GINPhaseEventNames")
	}
	if _, err := nilProg.GINIKETDAG(validSpec); err == nil {
		t.Error("expected error on nilProg.GINIKETDAG")
	}
	if _, err := nilProg.SimulateGINIKETTrace(validSpec); err == nil {
		t.Error("expected error on nilProg.SimulateGINIKETTrace")
	}
	if _, _, err := nilProg.GINKernelSource(validSpec); err == nil {
		t.Error("expected error on nilProg.GINKernelSource")
	}
	if _, err := cudamega.LaunchPartitionedProgramGIN(
		context.Background(),
		nil,
		nil,
		"sm_121a",
		prog,
		validSpec,
		cudaprofile.Config{},
		[]float32{1},
		[]int32{1},
		[]int32{1},
	); err == nil {
		t.Error("expected error on LaunchPartitionedProgramGIN with nil device")
	}
}

func TestGINDocsHonesty(t *testing.T) {
	const requiredPhrase = "compiled/linked; loopback-emulated; never executed over a network"
	files := []string{
		"doc.go",
		"../nccldev/doc.go",
		"../cudacollective/doc.go",
		"../cudacollective/gin_adaptive.go",
		"../moonep/gin_bridge.go",
		"../nvl72/gin_wide_ep.go",
		"../nvl72/gin_adaptive.go",
	}
	for _, rel := range files {
		data, err := os.ReadFile(rel)
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		if !strings.Contains(string(data), requiredPhrase) {
			t.Errorf("%s missing %q", rel, requiredPhrase)
		}
	}
}

func ExamplePartitionedProgram_GINIKETDAG() {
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
	spec := cudamega.GINCollectiveSpec{
		Desc: nccldev.GinDescriptor{
			WindowIndex: 0,
			Context:     0,
			SignalCount: 2,
		},
		NRanks:           2,
		PeerRank:         0,
		DataWindowSlot:   0,
		SignalWindowSlot: 1,
	}
	dag, err := prog.GINIKETDAG(spec)
	if err != nil {
		panic(err)
	}
	trace, err := prog.SimulateGINIKETTrace(spec)
	if err != nil {
		panic(err)
	}
	_, violations, err := dag.CheckTrace(trace)
	if err != nil {
		panic(err)
	}
	fmt.Printf("dag=%s regions=%d edges=%d ranges=%d markers=%d violations=%d\n",
		dag.Name,
		len(dag.Regions),
		len(dag.Edges),
		len(trace.Launches[0].Ranges),
		len(trace.Launches[0].Markers),
		len(violations),
	)
	// Output:
	// dag=cudamega_partitioned regions=11 edges=11 ranges=97 markers=9 violations=0
}

func TestPartitionNativeLaunchGIN(t *testing.T) {
	if os.Getenv("CUDA_MEGA_NATIVE") != "1" {
		t.Skip("native qualification opt-in: CUDA_MEGA_NATIVE=1")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("CUDA_MEGA_NATIVE=1 requires running under the GPU lock")
	}
	if err := driver.Load(""); err != nil {
		t.Fatalf("load cuda driver: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("load nvrtc: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("open device 0: %v", err)
	}
	defer func() {
		if err := dev.Close(); err != nil {
			t.Errorf("close device: %v", err)
		}
	}()

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("create stream: %v", err)
	}
	defer func() {
		if err := stream.Close(); err != nil {
			t.Errorf("close stream: %v", err)
		}
	}()

	split := cudamega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, 8, 6, 4)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram: %v", err)
	}
	spec := cudamega.GINCollectiveSpec{
		Desc: nccldev.GinDescriptor{
			WindowIndex:  0,
			Context:      0,
			Signal0:      0,
			SignalCount:  4,
			Counter0:     0,
			CounterCount: 2,
		},
		NRanks:           2,
		PeerRank:         0,
		DataWindowSlot:   0,
		SignalWindowSlot: 1,
	}

	initWeights := make([]float32, 64)
	for i := range initWeights {
		initWeights[i] = float32(math.Sin(float64(i+1)*0.23)) * 0.4
	}
	dataTokens := make([]int32, 32)
	for i := range dataTokens {
		dataTokens[i] = int32((i*7 + 5) % 31)
	}
	promptTokens := []int32{3, 11, 7, 19, 23, 5, 13, 29}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	target := partitionNativeTarget(t, dev)
	receipt, err := cudamega.LaunchPartitionedProgramGIN(
		ctx,
		dev,
		stream,
		target,
		prog,
		spec,
		cudaprofile.Config{Rings: 64, Capacity: 4096},
		initWeights,
		dataTokens,
		promptTokens,
	)
	if err != nil {
		t.Fatalf("LaunchPartitionedProgramGIN(%s): %v", target, err)
	}

	if !(receipt.Run.FinalLoss < receipt.Run.InitialLoss) {
		t.Errorf("FinalLoss (%f) not less than InitialLoss (%f)", receipt.Run.FinalLoss, receipt.Run.InitialLoss)
	}
	var trainGINRanges, serveGINRanges int
	for _, r := range receipt.Regions {
		switch r.Name {
		case "train_GINGradSync":
			trainGINRanges = r.Ranges
		case "serve_GINExpertSync":
			serveGINRanges = r.Ranges
		}
	}
	if trainGINRanges <= 0 {
		t.Errorf("train_GINGradSync ranges = %d, want > 0", trainGINRanges)
	}
	if serveGINRanges <= 0 {
		t.Errorf("serve_GINExpertSync ranges = %d, want > 0", serveGINRanges)
	}

	// Refusal control: colliding DataWindowSlot == SignalWindowSlot must be refused.
	badSpec := spec
	badSpec.SignalWindowSlot = badSpec.DataWindowSlot
	_, refusedErr := cudamega.LaunchPartitionedProgramGIN(
		ctx,
		dev,
		stream,
		target,
		prog,
		badSpec,
		cudaprofile.Config{Rings: 64, Capacity: 4096},
		initWeights,
		dataTokens,
		promptTokens,
	)

	// Planted mutant control: inverting train_Forward -> train_GINGradSync to
	// train_GINGradSync -> train_Forward must produce DAG violations.
	mutDAG := &iket.DAG{
		Name:    receipt.DAG.Name,
		Regions: append([]string(nil), receipt.DAG.Regions...),
		Edges:   append([]iket.DAGEdge(nil), receipt.DAG.Edges...),
	}
	for i := range mutDAG.Edges {
		if mutDAG.Edges[i].Source == "train_Forward" && mutDAG.Edges[i].Target == "train_GINGradSync" {
			mutDAG.Edges[i].Source = "train_GINGradSync"
			mutDAG.Edges[i].Target = "train_Forward"
		}
	}
	_, plantedViolations, checkErr := mutDAG.CheckTrace(receipt.IKET)
	if checkErr != nil {
		t.Fatalf("mutDAG.CheckTrace: %v", checkErr)
	}

	if err := cudaliveness.Assert(
		cudaliveness.Refused{
			Site:     "LaunchPartitionedProgramGIN with colliding window slots",
			Rejected: refusedErr != nil,
			Ran:      true,
		},
		cudaliveness.Planted{
			Site:     "inverted train_GINGradSync -> train_Forward DAG edge",
			Reported: len(plantedViolations),
			Ran:      true,
		},
	); err != nil {
		t.Fatal(err)
	}
	t.Logf("Native Partitioned GIN verified on %s: train_gin=%d serve_gin=%d planted_violations=%d",
		target, trainGINRanges, serveGINRanges, len(plantedViolations))
}
