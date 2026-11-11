package cudamega_test

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaliveness"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func partitionNativeTarget(t *testing.T, dev *cuda.Device) string {
	t.Helper()
	if target := os.Getenv("CUDA_MEGA_NATIVE_ARCH"); target != "" {
		return target
	}
	major, minor, err := dev.ComputeCapability()
	if err == nil && (major != 12 || minor != 1) {
		return fmt.Sprintf("sm_%d%d", major, minor)
	}
	return megaTarget()
}

func requirePartitionNativeGate(t *testing.T) {
	t.Helper()
	if os.Getenv("CUDA_MEGA_NATIVE") != "1" && os.Getenv("CUDAMEGA_NATIVE_TEST") != "1" {
		t.Skip("native qualification opt-in: CUDA_MEGA_NATIVE=1 or CUDAMEGA_NATIVE_TEST=1")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("CUDA_MEGA_NATIVE=1 / CUDAMEGA_NATIVE_TEST=1 requires running under the GPU lock")
	}
	if err := driver.Load(""); err != nil {
		t.Fatalf("load cuda driver: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("load nvrtc: %v", err)
	}
}

func TestPartitionNativeLaunch(t *testing.T) {
	requirePartitionNativeGate(t)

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
	prog, err := cudamega.DefaultPartitionedProgram(split, 24, 16, 12)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram: %v", err)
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

	cpuReceipt, err := prog.SimulateCPU(initWeights, dataTokens, promptTokens)
	if err != nil {
		t.Fatalf("SimulateCPU: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	target := partitionNativeTarget(t, dev)
	receipt, err := cudamega.LaunchPartitionedProgram(ctx, dev, stream, target, prog, initWeights, dataTokens, promptTokens)
	if err != nil {
		t.Fatalf("LaunchPartitionedProgram(%s): %v", target, err)
	}

	if receipt.KernelLaunches != 1 {
		t.Errorf("KernelLaunches = %d, want 1", receipt.KernelLaunches)
	}
	if !(receipt.FinalLoss < receipt.InitialLoss) {
		t.Errorf("FinalLoss (%f) not less than InitialLoss (%f)", receipt.FinalLoss, receipt.InitialLoss)
	}
	if receipt.TrainStepsDone != int(prog.TrainSteps) {
		t.Errorf("TrainStepsDone = %d, want %d", receipt.TrainStepsDone, prog.TrainSteps)
	}
	if receipt.ServeTasksDone <= 0 {
		t.Errorf("ServeTasksDone = %d, want > 0", receipt.ServeTasksDone)
	}
	if receipt.SimFramesDone != int(prog.SimFrames) {
		t.Errorf("SimFramesDone = %d, want %d", receipt.SimFramesDone, prog.SimFrames)
	}
	for i, csum := range receipt.FrameChecksums {
		if csum == 0 {
			t.Errorf("FrameChecksums[%d] = 0, want non-zero", i)
		}
		if csum != cpuReceipt.FrameChecksums[i] {
			t.Errorf("FrameChecksums[%d] = %#x, want CPU reference %#x", i, csum, cpuReceipt.FrameChecksums[i])
		}
	}
	if !bytes.Equal(receipt.LastFrameRGB, cpuReceipt.LastFrameRGB) {
		t.Error("LastFrameRGB differs between GPU and CPU reference")
	}
}

func TestNativePartitionedIKET(t *testing.T) {
	runPartitionNativeLaunchIKET(t)
}

func TestPartitionNativeLaunchIKET(t *testing.T) {
	runPartitionNativeLaunchIKET(t)
}

func runPartitionNativeLaunchIKET(t *testing.T) {
	t.Helper()
	requirePartitionNativeGate(t)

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
	receipt, err := cudamega.LaunchPartitionedProgramIKET(
		ctx,
		dev,
		stream,
		target,
		prog,
		cudaprofile.Config{Rings: 64, Capacity: 4096},
		initWeights,
		dataTokens,
		promptTokens,
	)
	if err != nil {
		t.Fatalf("LaunchPartitionedProgramIKET(%s): %v", target, err)
	}

	if !(receipt.Run.FinalLoss < receipt.Run.InitialLoss) {
		t.Errorf("FinalLoss (%f) not less than InitialLoss (%f)", receipt.Run.FinalLoss, receipt.Run.InitialLoss)
	}
	if len(receipt.IKET.Launches) != 1 {
		t.Fatalf("len(receipt.IKET.Launches) = %d, want 1", len(receipt.IKET.Launches))
	}
	launch := receipt.IKET.Launches[0]
	if len(launch.Ranges) <= 0 {
		t.Errorf("len(launch.Ranges) = %d, want > 0", len(launch.Ranges))
	}
	for i, r := range launch.Ranges {
		if r.PayloadType != iket.PayloadUI32 {
			t.Errorf("range[%d] (%s) PayloadType = %v, want %v (device step payload)", i, receipt.IKET.StringTable[r.RangeNameIdx], r.PayloadType, iket.PayloadUI32)
		}
	}
	wantMarkers := 8 + 6 + 4
	if len(launch.Markers) != wantMarkers {
		t.Errorf("len(launch.Markers) = %d, want %d", len(launch.Markers), wantMarkers)
	}
	for i, m := range launch.Markers {
		if m.PayloadType != iket.PayloadUI32 {
			t.Errorf("marker[%d] (%s) PayloadType = %v, want %v (device step payload)", i, receipt.IKET.StringTable[m.MarkerNameIdx], m.PayloadType, iket.PayloadUI32)
		}
	}
	if len(receipt.Regions) != 12 {
		t.Errorf("len(receipt.Regions) = %d, want 12", len(receipt.Regions))
	}

	// Refusal control: invalid cudaprofile.Config{Rings: -1} must be refused.
	_, refusedErr := cudamega.LaunchPartitionedProgramIKET(
		ctx,
		dev,
		stream,
		target,
		prog,
		cudaprofile.Config{Rings: -1},
		initWeights,
		dataTokens,
		promptTokens,
	)

	// Planted mutant control: inverting train_Forward -> train_Backward to
	// train_Backward -> train_Forward must produce DAG violations.
	mutDAG := &iket.DAG{
		Name:    receipt.DAG.Name,
		Regions: append([]string(nil), receipt.DAG.Regions...),
		Edges:   append([]iket.DAGEdge(nil), receipt.DAG.Edges...),
	}
	for i := range mutDAG.Edges {
		if mutDAG.Edges[i].Source == "train_Forward" && mutDAG.Edges[i].Target == "train_Backward" {
			mutDAG.Edges[i].Source = "train_Backward"
			mutDAG.Edges[i].Target = "train_Forward"
		}
	}
	_, plantedViolations, checkErr := mutDAG.CheckTrace(receipt.IKET)
	if checkErr != nil {
		t.Fatalf("mutDAG.CheckTrace: %v", checkErr)
	}

	if err := cudaliveness.Assert(
		cudaliveness.Refused{
			Site:     "LaunchPartitionedProgramIKET with Rings=-1",
			Rejected: refusedErr != nil,
			Ran:      true,
		},
		cudaliveness.Planted{
			Site:     "inverted train_Backward -> train_Forward DAG edge",
			Reported: len(plantedViolations),
			Ran:      true,
		},
	); err != nil {
		t.Fatal(err)
	}
	t.Logf("Native Partitioned IKET verified on %s: ranges=%d markers=%d regions=%d planted_violations=%d",
		target, len(launch.Ranges), len(launch.Markers), len(receipt.Regions), len(plantedViolations))
}

// TestPartitionNativeBackground runs the partitioned program with a
// background role. The foreground must match the CPU reference, and the
// background must have run and then yielded short of its budget: the
// grid is clamped to 12 CTAs, which gives the role one CTA.
func TestPartitionNativeBackground(t *testing.T) {
	requirePartitionNativeGate(t)

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("open device 0: %v", err)
	}
	defer dev.Close()
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("create stream: %v", err)
	}
	defer stream.Close()

	split := cudamega.RoleSplit{
		TrainSMs:      32,
		ServeSMs:      8,
		SimSMs:        4,
		BackgroundSMs: 4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, 24, 16, 12)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram: %v", err)
	}
	prog.Background = cudamega.BackgroundTile{Iters: 64, Budget: 1 << 20}

	initWeights := make([]float32, 64)
	for i := range initWeights {
		initWeights[i] = float32(math.Sin(float64(i+1)*0.23)) * 0.4
	}
	dataTokens := make([]int32, 32)
	for i := range dataTokens {
		dataTokens[i] = int32((i*7 + 5) % 31)
	}
	promptTokens := []int32{3, 11, 7, 19, 23, 5, 13, 29}
	cpu, err := prog.SimulateCPU(initWeights, dataTokens, promptTokens)
	if err != nil {
		t.Fatalf("SimulateCPU: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	target := partitionNativeTarget(t, dev)
	got, err := cudamega.LaunchPartitionedProgram(ctx, dev, stream, target, prog, initWeights, dataTokens, promptTokens)
	if err != nil {
		t.Fatalf("LaunchPartitionedProgram(%s): %v", target, err)
	}
	if got.TrainStepsDone != int(prog.TrainSteps) || got.SimFramesDone != int(prog.SimFrames) || got.ServeTasksDone != cpu.ServeTasksDone {
		t.Errorf("foreground did %d steps, %d frames, %d serve tasks; want %d, %d, %d",
			got.TrainStepsDone, got.SimFramesDone, got.ServeTasksDone, prog.TrainSteps, prog.SimFrames, cpu.ServeTasksDone)
	}
	if !slices.Equal(got.FrameChecksums, cpu.FrameChecksums) {
		t.Error("FrameChecksums differ from the CPU reference")
	}
	t.Logf("%s: background ran %d blocks", target, got.BackgroundBlocks)
	if got.BackgroundBlocks <= 0 || got.BackgroundBlocks >= int(prog.Background.Budget) {
		t.Errorf("BackgroundBlocks = %d, want in 1..%d: the role must run and then yield", got.BackgroundBlocks, prog.Background.Budget-1)
	}
}
