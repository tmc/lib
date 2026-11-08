// SPDX-License-Identifier: Apache-2.0

package cudamoe

import (
	"context"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudakernel"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

func TestMatrixEpilogueKernelSourcesAndSchemas(t *testing.T) {
	cases := []struct {
		name      string
		sourceFn  func() (string, string)
		wantEntry string
		schemaFn  func() (cudakernel.Schema, error)
		wantCount int
		compileFn func(string) (*cudakernel.Artifact, error)
	}{
		{
			name:      "shared_input_multiproj",
			sourceFn:  SharedInputMultiProjBF16Source,
			wantEntry: "cudamoe_shared_input_multiproj_bf16",
			schemaFn:  sharedInputMultiProjBF16Schema,
			wantCount: 9,
			compileFn: SharedInputMultiProjBF16Artifact,
		},
		{
			name:      "small_m_matmul",
			sourceFn:  SmallMMatMulBF16Source,
			wantEntry: "cudamoe_small_m_matmul_bf16",
			schemaFn:  smallMMatMulBF16Schema,
			wantCount: 6,
			compileFn: SmallMMatMulBF16Artifact,
		},
		{
			name:      "proj_argmax_epilogue",
			sourceFn:  ProjArgmaxEpilogueBF16Source,
			wantEntry: "cudamoe_proj_argmax_epilogue_bf16",
			schemaFn:  projArgmaxEpilogueBF16Schema,
			wantCount: 7,
			compileFn: ProjArgmaxEpilogueBF16Artifact,
		},
		{
			name:      "proj_topk_epilogue",
			sourceFn:  ProjTopKEpilogueBF16Source,
			wantEntry: "cudamoe_proj_topk_epilogue_bf16",
			schemaFn:  projTopKEpilogueBF16Schema,
			wantCount: 8,
			compileFn: ProjTopKEpilogueBF16Artifact,
		},
		{
			name:      "proj_spec_verify_epilogue",
			sourceFn:  ProjSpecVerifyEpilogueBF16Source,
			wantEntry: "cudamoe_proj_spec_verify_epilogue_bf16",
			schemaFn:  projSpecVerifyEpilogueBF16Schema,
			wantCount: 8,
			compileFn: ProjSpecVerifyEpilogueBF16Artifact,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			src, entry := tc.sourceFn()
			if entry != tc.wantEntry {
				t.Fatalf("entry = %q, want %q", entry, tc.wantEntry)
			}
			if !strings.Contains(src, "extern \"C\" __global__ void "+tc.wantEntry) {
				t.Fatalf("source missing entry declaration for %q", tc.wantEntry)
			}
			schema, err := tc.schemaFn()
			if err != nil {
				t.Fatalf("schema error: %v", err)
			}
			if len(schema.Params) != tc.wantCount {
				t.Fatalf("len(schema.Params) = %d, want %d", len(schema.Params), tc.wantCount)
			}
			for _, badTarget := range []string{"", "sm_80", "sm_100", "sm_121", "compute_121a"} {
				if _, err := tc.compileFn(badTarget); err == nil || !strings.Contains(err.Error(), "unsupported matrix epilogue target") {
					t.Fatalf("compile(%q) = %v, want unsupported matrix epilogue target error", badTarget, err)
				}
			}
		})
	}
}

func TestMatrixEpilogueLaunchersValidateBeforeHardware(t *testing.T) {
	ctx := context.Background()
	x := []uint16{EncodeBF16(1.0), EncodeBF16(2.0)}
	w := []uint16{EncodeBF16(0.5), EncodeBF16(0.25)}

	if _, err := LaunchSharedInputMultiProjBF16(ctx, nil, nil, "sm_121a", x, [][]uint16{w}, 1, 2, []int{1}); err == nil {
		t.Fatal("expected error for nil dev/stream in LaunchSharedInputMultiProjBF16")
	}
	if _, err := LaunchSmallMMatMulBF16(ctx, nil, nil, "sm_121a", x, w, 1, 1, 2); err == nil {
		t.Fatal("expected error for nil dev/stream in LaunchSmallMMatMulBF16")
	}
	if _, _, err := LaunchProjArgmaxEpilogueBF16(ctx, nil, nil, "sm_121a", x, w, 1, 1, 2); err == nil {
		t.Fatal("expected error for nil dev/stream in LaunchProjArgmaxEpilogueBF16")
	}
	if _, _, err := LaunchProjTopKEpilogueBF16(ctx, nil, nil, "sm_121a", x, w, 1, 1, 2, 1); err == nil {
		t.Fatal("expected error for nil dev/stream in LaunchProjTopKEpilogueBF16")
	}
	if _, _, _, err := LaunchProjSpecVerifyEpilogueBF16(ctx, nil, nil, "sm_121a", append(x, x...), w, []int32{0}, 1, 2); err == nil {
		t.Fatal("expected error for nil dev/stream in LaunchProjSpecVerifyEpilogueBF16")
	}
	if _, _, _, err := LaunchProjSpecVerifyEpilogueBF16(nil, nil, nil, "sm_121a", append(x, x...), w, []int32{0}, 1, 2); err == nil {
		t.Fatal("expected error for nil ctx/dev/stream in LaunchProjSpecVerifyEpilogueBF16")
	}
	if _, _, _, err := LaunchChainedStepPipelineBF16(ctx, nil, nil, "sm_121a", x, []uint16{EncodeBF16(1), 0, 0, EncodeBF16(1)}, w, 1, 2, 1); err == nil {
		t.Fatal("expected error for nil dev/stream in LaunchChainedStepPipelineBF16")
	}
	if _, _, _, err := LaunchChainedStepPipelineBF16(nil, nil, nil, "sm_121a", x, []uint16{EncodeBF16(1), 0, 0, EncodeBF16(1)}, w, 1, 2, 1); err == nil {
		t.Fatal("expected error for nil ctx/dev/stream in LaunchChainedStepPipelineBF16")
	}
}

func compareArgmaxEpilogue(gotIDs, wantIDs []int32, gotVals, wantVals []float32) error {
	if len(gotIDs) != len(wantIDs) || len(gotVals) != len(wantVals) {
		return fmt.Errorf("length mismatch ids=%d/%d vals=%d/%d", len(gotIDs), len(wantIDs), len(gotVals), len(wantVals))
	}
	for i := range wantIDs {
		if gotIDs[i] != wantIDs[i] {
			return fmt.Errorf("row %d id = %d, want %d", i, gotIDs[i], wantIDs[i])
		}
		if math.IsNaN(float64(gotVals[i])) || gotVals[i] != wantVals[i] {
			return fmt.Errorf("row %d val = %g, want %g", i, gotVals[i], wantVals[i])
		}
	}
	return nil
}

func TestNativeMatrixEpilogueReference(t *testing.T) {
	if os.Getenv("CUDAMOE_EPILOGUE_NATIVE") != "1" {
		t.Skip("native qualification pending: CUDAMOE_EPILOGUE_NATIVE=1 required")
	}
	target := os.Getenv("CUDAMOE_TARGET")
	if !validMatrixEpilogueTarget(target) {
		t.Fatal("CUDAMOE_TARGET must name sm_90, sm_90a, sm_100a, or sm_121a")
	}
	ordinal, err := strconv.Atoi(os.Getenv("CUDAMOE_DEVICE"))
	if err != nil || ordinal < 0 {
		t.Fatal("CUDAMOE_DEVICE must name an explicit ordinal")
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	lease, err := cudalock.Acquire(ctx, cudalock.WithLabel(t.Name()))
	if err != nil {
		t.Fatal(err)
	}
	var dev *cuda.Device
	var stream *cuda.Stream
	var rawMatMul, rawArgmax driver.Module
	var modMatMul, modArgmax *cuda.Module
	var u16Buffers []cudamem.Slice[uint16]
	var i32Buffers []cudamem.Slice[int32]
	var f32Buffers []cudamem.Slice[float32]
	t.Cleanup(func() {
		drainCtx, cancelDrain := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancelDrain()
		if stream != nil {
			if err := stream.Synchronize(drainCtx); err != nil {
				t.Errorf("retain after drain failure: %v", err)
				return
			}
		}
		for _, m := range []*cuda.Module{modArgmax, modMatMul} {
			if m != nil {
				if err := m.Close(); err != nil {
					t.Error(err)
					return
				}
			}
		}
		for _, r := range []*driver.Module{&rawArgmax, &rawMatMul} {
			if *r != 0 {
				if err := dev.WithContext(func() error {
					if err := r.Close(); err != nil {
						return err
					}
					*r = 0
					return nil
				}); err != nil {
					t.Error(err)
					return
				}
			}
		}
		if stream != nil {
			if err := stream.Close(); err != nil {
				t.Error(err)
				return
			}
		}
		for _, b := range u16Buffers {
			if err := b.Free(); err != nil {
				t.Error(err)
				return
			}
		}
		for _, b := range i32Buffers {
			if err := b.Free(); err != nil {
				t.Error(err)
				return
			}
		}
		for _, b := range f32Buffers {
			if err := b.Free(); err != nil {
				t.Error(err)
				return
			}
		}
		if dev != nil {
			if err := dev.Close(); err != nil {
				t.Error(err)
				return
			}
		}
		if err := lease.Release(); err != nil {
			t.Error(err)
		}
	})

	dev, err = cuda.NewDevice(ordinal)
	if err != nil {
		t.Fatal(err)
	}
	stream, err = dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	matmulArt, err := SmallMMatMulBF16Artifact(target)
	if err != nil {
		t.Fatal(err)
	}
	rawMatMul, err = matmulArt.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	modMatMul, err = cuda.OwnModule(dev, rawMatMul)
	if err != nil {
		t.Fatal(err)
	}
	rawMatMul = 0
	fnMatMul, err := modMatMul.Function(matmulArt.EntryPoint())
	if err != nil {
		t.Fatal(err)
	}

	argmaxArt, err := ProjArgmaxEpilogueBF16Artifact(target)
	if err != nil {
		t.Fatal(err)
	}
	rawArgmax, err = argmaxArt.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	modArgmax, err = cuda.OwnModule(dev, rawArgmax)
	if err != nil {
		t.Fatal(err)
	}
	rawArgmax = 0
	fnArgmax, err := modArgmax.Function(argmaxArt.EntryPoint())
	if err != nil {
		t.Fatal(err)
	}

	driverVersion, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}
	rtcMajor, rtcMinor, err := nvrtc.Version()
	if err != nil {
		t.Fatal(err)
	}
	uuid, err := dev.Raw().Uuid()
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device=%d uuid=%v target=%s driver=%d nvrtc=%d.%d matmul_digest=%s argmax_digest=%s lease=%+v",
		ordinal, uuid, target, driverVersion, rtcMajor, rtcMinor, matmulArt.Digest(), argmaxArt.Digest(), lease.Owner())

	const (
		m  = 4
		n  = 19
		k  = 23
		gN = 8
	)
	xHost := make([]uint16, m*k)
	wHost := make([]uint16, n*k)
	for i := range xHost {
		xHost[i] = EncodeBF16(float32((i%9)-4) * 0.25)
	}
	for i := range wHost {
		wHost[i] = EncodeBF16(float32(((i*3)%11)-5) * 0.125)
	}

	wantMatMul, err := SmallMMatMulBF16(xHost, wHost, m, n, k)
	if err != nil {
		t.Fatal(err)
	}
	wantIDs, wantVals, err := ProjArgmaxEpilogueBF16(xHost, wHost, m, n, k)
	if err != nil {
		t.Fatal(err)
	}

	xDev, err := cudamem.Alloc[uint16](dev, len(xHost))
	u16Buffers = append(u16Buffers, xDev)
	if err != nil {
		t.Fatal(err)
	}
	wDev, err := cudamem.Alloc[uint16](dev, len(wHost))
	u16Buffers = append(u16Buffers, wDev)
	if err != nil {
		t.Fatal(err)
	}
	if err := xDev.CopyFromHost(xHost); err != nil {
		t.Fatal(err)
	}
	if err := wDev.CopyFromHost(wHost); err != nil {
		t.Fatal(err)
	}

	yStorage, err := cudamem.Alloc[float32](dev, len(wantMatMul)+2*gN)
	f32Buffers = append(f32Buffers, yStorage)
	if err != nil {
		t.Fatal(err)
	}
	const guardF32 = float32(1234567)
	yInit := make([]float32, yStorage.Len())
	for i := range yInit {
		yInit[i] = float32(math.NaN())
	}
	for i := range gN {
		yInit[i] = guardF32
		yInit[len(yInit)-1-i] = guardF32
	}
	if err := yStorage.CopyFromHost(yInit); err != nil {
		t.Fatal(err)
	}
	yOut := yStorage.Slice(gN, gN+len(wantMatMul))

	runCtx, cancelRun := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancelRun()

	matmulArgs := []any{xDev, wDev, yOut, uint32(m), uint32(n), uint32(k)}
	if _, err := matmulArt.Schema().Pack(matmulArgs...); err != nil {
		t.Fatal(err)
	}
	if err := cudalaunch.OwnedKernel(fnMatMul).Grid(1, 1, 1).Block(64, 1, 1).On(stream).Launch(matmulArgs...); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(runCtx); err != nil {
		t.Fatal(err)
	}
	yReadback := make([]float32, yStorage.Len())
	if err := yStorage.CopyToHost(yReadback); err != nil {
		t.Fatal(err)
	}
	if err := comparePrefill(yReadback[gN:gN+len(wantMatMul)], wantMatMul); err != nil {
		t.Fatalf("SmallMMatMulBF16 native mismatch: %v", err)
	}
	for i := range gN {
		if yReadback[i] != guardF32 || yReadback[len(yReadback)-1-i] != guardF32 {
			t.Fatal("SmallMMatMulBF16 guard band overwritten")
		}
	}
	yReadback[gN+len(wantMatMul)-1] += 1.0
	if comparePrefill(yReadback[gN:gN+len(wantMatMul)], wantMatMul) == nil {
		t.Fatal("accepted corrupted SmallMMatMulBF16 readback")
	}

	idStorage, err := cudamem.Alloc[int32](dev, len(wantIDs)+2*gN)
	i32Buffers = append(i32Buffers, idStorage)
	if err != nil {
		t.Fatal(err)
	}
	valStorage, err := cudamem.Alloc[float32](dev, len(wantVals)+2*gN)
	f32Buffers = append(f32Buffers, valStorage)
	if err != nil {
		t.Fatal(err)
	}
	const guardI32 = int32(-999999)
	idInit := make([]int32, idStorage.Len())
	valInit := make([]float32, valStorage.Len())
	for i := range idInit {
		idInit[i] = -1
		valInit[i] = float32(math.NaN())
	}
	for i := range gN {
		idInit[i] = guardI32
		idInit[len(idInit)-1-i] = guardI32
		valInit[i] = guardF32
		valInit[len(valInit)-1-i] = guardF32
	}
	if err := idStorage.CopyFromHost(idInit); err != nil {
		t.Fatal(err)
	}
	if err := valStorage.CopyFromHost(valInit); err != nil {
		t.Fatal(err)
	}
	idOut := idStorage.Slice(gN, gN+len(wantIDs))
	valOut := valStorage.Slice(gN, gN+len(wantVals))

	argmaxArgs := []any{xDev, wDev, idOut, valOut, uint32(m), uint32(n), uint32(k)}
	if _, err := argmaxArt.Schema().Pack(argmaxArgs...); err != nil {
		t.Fatal(err)
	}
	if err := cudalaunch.OwnedKernel(fnArgmax).Grid(1, 1, 1).Block(32, 1, 1).On(stream).Launch(argmaxArgs...); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(runCtx); err != nil {
		t.Fatal(err)
	}
	idReadback := make([]int32, idStorage.Len())
	valReadback := make([]float32, valStorage.Len())
	if err := idStorage.CopyToHost(idReadback); err != nil {
		t.Fatal(err)
	}
	if err := valStorage.CopyToHost(valReadback); err != nil {
		t.Fatal(err)
	}
	if err := compareArgmaxEpilogue(idReadback[gN:gN+len(wantIDs)], wantIDs, valReadback[gN:gN+len(wantVals)], wantVals); err != nil {
		t.Fatalf("ProjArgmaxEpilogueBF16 native mismatch: %v", err)
	}
	for i := range gN {
		if idReadback[i] != guardI32 || idReadback[len(idReadback)-1-i] != guardI32 ||
			valReadback[i] != guardF32 || valReadback[len(valReadback)-1-i] != guardF32 {
			t.Fatal("ProjArgmaxEpilogueBF16 guard band overwritten")
		}
	}
	idReadback[gN]++
	if compareArgmaxEpilogue(idReadback[gN:gN+len(wantIDs)], wantIDs, valReadback[gN:gN+len(wantVals)], wantVals) == nil {
		t.Fatal("accepted corrupted ProjArgmaxEpilogueBF16 readback")
	}

	gotLaunchMatMul, err := LaunchSmallMMatMulBF16(runCtx, dev, stream, target, xHost, wHost, m, n, k)
	if err != nil {
		t.Fatal(err)
	}
	if err := comparePrefill(gotLaunchMatMul, wantMatMul); err != nil {
		t.Fatalf("LaunchSmallMMatMulBF16 mismatch: %v", err)
	}
	gotLaunchIDs, gotLaunchVals, err := LaunchProjArgmaxEpilogueBF16(runCtx, dev, stream, target, xHost, wHost, m, n, k)
	if err != nil {
		t.Fatal(err)
	}
	if err := compareArgmaxEpilogue(gotLaunchIDs, wantIDs, gotLaunchVals, wantVals); err != nil {
		t.Fatalf("LaunchProjArgmaxEpilogueBF16 mismatch: %v", err)
	}

	draftTokens := []int32{wantIDs[0], (wantIDs[1] + 1) % int32(n), wantIDs[2]}
	wantAccepted, wantBonus, wantTargetIDs, err := ProjSpecVerifyEpilogueBF16(xHost, wHost, draftTokens, n, k)
	if err != nil {
		t.Fatal(err)
	}
	gotAccepted, gotBonus, gotTargetIDs, err := LaunchProjSpecVerifyEpilogueBF16(runCtx, dev, stream, target, xHost, wHost, draftTokens, n, k)
	if err != nil {
		t.Fatal(err)
	}
	if gotAccepted != wantAccepted || gotBonus != wantBonus {
		t.Fatalf("LaunchProjSpecVerifyEpilogueBF16 summary=(%d, %d), want (%d, %d)", gotAccepted, gotBonus, wantAccepted, wantBonus)
	}
	for i := range wantTargetIDs {
		if gotTargetIDs[i] != wantTargetIDs[i] {
			t.Fatalf("LaunchProjSpecVerifyEpilogueBF16 targetTokens[%d]=%d, want %d", i, gotTargetIDs[i], wantTargetIDs[i])
		}
	}

	wProjHost := make([]uint16, k*k)
	for i := range wProjHost {
		wProjHost[i] = EncodeBF16(float32(((i*5)%7)-3) * 0.125)
	}
	wantProjF32, err := SmallMMatMulBF16(xHost, wProjHost, m, k, k)
	if err != nil {
		t.Fatal(err)
	}
	wantProjBF16 := make([]uint16, len(wantProjF32))
	for i, v := range wantProjF32 {
		wantProjBF16[i] = EncodeBF16(v)
	}
	wantChainIDs, wantChainVals, err := ProjArgmaxEpilogueBF16(wantProjBF16[(m-1)*k:m*k], wHost, 1, n, k)
	if err != nil {
		t.Fatal(err)
	}
	gotProjBF16, gotChainIDs, gotChainVals, err := LaunchChainedStepPipelineBF16(runCtx, dev, stream, target, xHost, wProjHost, wHost, m, k, n)
	if err != nil {
		t.Fatal(err)
	}
	for i := range wantProjBF16 {
		if gotProjBF16[i] != wantProjBF16[i] {
			t.Fatalf("LaunchChainedStepPipelineBF16 projBF16[%d]=0x%04x, want 0x%04x", i, gotProjBF16[i], wantProjBF16[i])
		}
	}
	if err := compareArgmaxEpilogue(gotChainIDs, wantChainIDs, gotChainVals, wantChainVals); err != nil {
		t.Fatalf("LaunchChainedStepPipelineBF16 argmax mismatch: %v", err)
	}
}
