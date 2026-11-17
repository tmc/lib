package layout_test

import (
	"errors"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/host/shape"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func mustShapeLaunch(t *testing.T, dims ...int) shape.Shape {
	t.Helper()
	s, err := shape.New(dims...)
	if err != nil {
		t.Fatalf("cudashape.New(%v): unexpected error %v", dims, err)
	}
	return s
}

func mustPartitionLaunch(t *testing.T, ptr driver.DevicePtr, tensorShape, partitionShape shape.Shape, elemBytes int, opts ...layout.PartitionOption) layout.Partition {
	t.Helper()
	p, err := layout.NewPartition(ptr, tensorShape, partitionShape, elemBytes, opts...)
	if err != nil {
		t.Fatalf("NewPartition: unexpected error %v", err)
	}
	return p
}

func mustPartitionMutLaunch(t *testing.T, ptr driver.DevicePtr, tensorShape, partitionShape shape.Shape, elemBytes int, opts ...layout.PartitionOption) layout.PartitionMut {
	t.Helper()
	p, err := layout.NewPartitionMut(ptr, tensorShape, partitionShape, elemBytes, opts...)
	if err != nil {
		t.Fatalf("NewPartitionMut: unexpected error %v", err)
	}
	return p
}

func TestLaunch_InferGrid_SinglePartition(t *testing.T) {
	t.Run("rank 1 partition", func(t *testing.T) {
		tShape := mustShapeLaunch(t, 1024)
		pShape := mustShapeLaunch(t, 128)
		p := mustPartitionLaunch(t, driver.DevicePtr(0x1000), tShape, pShape, 4)

		grid, err := layout.InferLaunchGrid(shape.Grid3D{}, []layout.Partition{p})
		if err != nil {
			t.Fatalf("InferLaunchGrid failed: %v", err)
		}
		want := shape.Grid3D{X: 8, Y: 1, Z: 1}
		if !grid.Equal(want) {
			t.Errorf("InferLaunchGrid = %v, want %v", grid, want)
		}
	})

	t.Run("rank 2 partition with matching explicit grid", func(t *testing.T) {
		tShape := mustShapeLaunch(t, 512, 1024)
		pShape := mustShapeLaunch(t, 32, 64)
		p := mustPartitionLaunch(t, driver.DevicePtr(0x1000), tShape, pShape, 4)

		explicit := shape.Grid3D{X: 16, Y: 16, Z: 1}
		grid, err := layout.InferLaunchGrid(explicit, []layout.Partition{p})
		if err != nil {
			t.Fatalf("InferLaunchGrid with matching explicit grid failed: %v", err)
		}
		if !grid.Equal(explicit) {
			t.Errorf("InferLaunchGrid = %v, want %v", grid, explicit)
		}
	})

	t.Run("explicit grid mismatch with partition grid", func(t *testing.T) {
		tShape := mustShapeLaunch(t, 512, 1024)
		pShape := mustShapeLaunch(t, 32, 64)
		p := mustPartitionLaunch(t, driver.DevicePtr(0x1000), tShape, pShape, 4)

		mismatchedExplicit := shape.Grid3D{X: 8, Y: 16, Z: 1}
		_, err := layout.InferLaunchGrid(mismatchedExplicit, []layout.Partition{p})
		if !errors.Is(err, layout.ErrGridMismatch) {
			t.Fatalf("expected ErrGridMismatch, got %v", err)
		}
	})

	t.Run("empty partitions with explicit grid", func(t *testing.T) {
		explicit := shape.Grid3D{X: 4, Y: 2, Z: 1}
		grid, err := layout.InferLaunchGrid(explicit, nil)
		if err != nil {
			t.Fatalf("InferLaunchGrid failed: %v", err)
		}
		if !grid.Equal(explicit) {
			t.Errorf("InferLaunchGrid = %v, want %v", grid, explicit)
		}
	})
}

func TestLaunch_InferGrid_MultiPartitionMatching(t *testing.T) {
	tShapeA := mustShapeLaunch(t, 1024, 2048)
	pShapeA := mustShapeLaunch(t, 64, 128)
	partA := mustPartitionLaunch(t, driver.DevicePtr(0x1000), tShapeA, pShapeA, 4)

	tShapeB := mustShapeLaunch(t, 1024, 2048)
	pShapeB := mustShapeLaunch(t, 64, 128)
	partB := mustPartitionLaunch(t, driver.DevicePtr(0x2000), tShapeB, pShapeB, 4)

	t.Run("infer across multiple matching partitions", func(t *testing.T) {
		grid, err := layout.InferLaunchGrid(shape.Grid3D{}, []layout.Partition{partA, partB})
		if err != nil {
			t.Fatalf("InferLaunchGrid multi-partition failed: %v", err)
		}
		want := shape.Grid3D{X: 16, Y: 16, Z: 1}
		if !grid.Equal(want) {
			t.Errorf("InferLaunchGrid = %v, want %v", grid, want)
		}
	})

	t.Run("Config.AutoGrid integration", func(t *testing.T) {
		var cfg cuda.Config
		if err := cfg.AutoGrid(partA, partB); err != nil {
			t.Fatalf("cfg.AutoGrid failed: %v", err)
		}
		want := shape.Grid3D{X: 16, Y: 16, Z: 1}
		if !cfg.Grid.Equal(want) {
			t.Errorf("cfg.Grid = %v, want %v", cfg.Grid, want)
		}
	})

	t.Run("NewConfig integration", func(t *testing.T) {
		cfg, err := cuda.NewConfig(partA, partB)
		if err != nil {
			t.Fatalf("NewConfig failed: %v", err)
		}
		want := shape.Grid3D{X: 16, Y: 16, Z: 1}
		if !cfg.Grid.Equal(want) {
			t.Errorf("cfg.Grid = %v, want %v", cfg.Grid, want)
		}

		l := cuda.RawKernel(0x10).Config(cfg)
		desc, err := l.Describe()
		if err != nil {
			t.Fatalf("l.Describe failed: %v", err)
		}
		if desc.Grid != (driver.Dim3{X: 16, Y: 16, Z: 1}) {
			t.Errorf("desc.Grid = %v, want {16, 16, 1}", desc.Grid)
		}
	})
}

func TestLaunch_InferGrid_MultiPartitionMismatch_Error(t *testing.T) {
	// Partition 1 has grid (4, 4, 1): shape (64, 64) with tile (16, 16)
	tShape1 := mustShapeLaunch(t, 64, 64)
	pShape1 := mustShapeLaunch(t, 16, 16)
	part1 := mustPartitionLaunch(t, driver.DevicePtr(0x1000), tShape1, pShape1, 4)

	// Partition 2 has grid (8, 2, 1): shape (64, 64) with tile (8, 32)
	tShape2 := mustShapeLaunch(t, 64, 64)
	pShape2 := mustShapeLaunch(t, 8, 32)
	part2 := mustPartitionLaunch(t, driver.DevicePtr(0x2000), tShape2, pShape2, 4)

	// Mismatched partition grids must be rejected with ErrGridMismatch
	_, err := layout.InferLaunchGrid(shape.Grid3D{}, []layout.Partition{part1, part2})
	if err == nil {
		t.Fatalf("expected error for mismatched partition grids (4, 4, 1) vs (8, 2, 1), got nil")
	}
	if !errors.Is(err, layout.ErrGridMismatch) {
		t.Fatalf("expected ErrGridMismatch, got %v", err)
	}

	// Also verify that Config.AutoGrid rejects mismatched partitions
	var cfg cuda.Config
	if err := cfg.AutoGrid(part1, part2); !errors.Is(err, layout.ErrGridMismatch) {
		t.Fatalf("cfg.AutoGrid: expected ErrGridMismatch, got %v", err)
	}
}

func TestLaunch_RejectsOverlappingPartitions(t *testing.T) {
	tShape := mustShapeLaunch(t, 100, 100)
	pShape := mustShapeLaunch(t, 10, 10)
	strides := layout.WithPartitionStrides([]int{50, 1})
	part := mustPartitionLaunch(t, 1, tShape, pShape, 4, strides)
	partMut := mustPartitionMutLaunch(t, 2, tShape, pShape, 4, strides)

	t.Run("InferLaunchGrid immutable partition", func(t *testing.T) {
		if _, err := layout.InferLaunchGrid(shape.Grid3D{}, []layout.Partition{part}); !errors.Is(err, layout.ErrOverlappingPartition) {
			t.Fatalf("InferLaunchGrid error = %v, want ErrOverlappingPartition", err)
		}
	})
	t.Run("ResolveArgs mutable partition", func(t *testing.T) {
		if _, err := cuda.RawKernel(1).ResolveArgs(partMut); !errors.Is(err, layout.ErrOverlappingPartition) {
			t.Fatalf("ResolveArgs error = %v, want ErrOverlappingPartition", err)
		}
	})

	t.Run("validate every partition", func(t *testing.T) {
		tensor := mustShapeLaunch(t, 100, 100)
		tile := mustShapeLaunch(t, 10, 10)
		valid := mustPartitionLaunch(t, 1, tensor, tile, 4,
			layout.WithPartitionStrides([]int{100, 1}))
		overlapping := mustPartitionLaunch(t, 2, tensor, tile, 4,
			layout.WithPartitionStrides([]int{50, 1}))
		if _, err := layout.InferLaunchGrid(shape.Grid3D{}, []layout.Partition{valid, overlapping}); !errors.Is(err, layout.ErrOverlappingPartition) {
			t.Fatalf("InferLaunchGrid error = %v, want ErrOverlappingPartition from second partition", err)
		}
		if _, err := cuda.RawKernel(1).ResolveArgs(valid, overlapping); !errors.Is(err, layout.ErrOverlappingPartition) {
			t.Fatalf("ResolveArgs error = %v, want ErrOverlappingPartition from second partition", err)
		}
	})
}

func TestLaunch_BindPartitionArguments(t *testing.T) {
	tShape := mustShapeLaunch(t, 64, 64)
	pShape := mustShapeLaunch(t, 16, 16)
	ptrA := driver.DevicePtr(0x1000)
	ptrB := driver.DevicePtr(0x2000)

	partIn := mustPartitionLaunch(t, ptrA, tShape, pShape, 4, layout.WithPartitionStrides([]int{64, 1}))
	partOut := mustPartitionMutLaunch(t, ptrB, tShape, pShape, 4, layout.WithPartitionStrides([]int{64, 1}))

	t.Run("BindPartitionArgs helper", func(t *testing.T) {
		args := layout.BindPartitionArgs(partIn)
		if len(args) != 4 {
			t.Fatalf("expected pointer, row stride, and tile shape, got %d args", len(args))
		}
		if p, ok := args[0].(driver.DevicePtr); !ok || p != ptrA {
			t.Errorf("args[0] = %v, want %v", args[0], ptrA)
		}
		if s, ok := args[1].(int); !ok || s != 64 {
			t.Errorf("args[1] = %v, want 64", args[1])
		}
	})

	t.Run("BindPartitionArgs32 helper", func(t *testing.T) {
		args, err := layout.BindPartitionArgs32(partIn)
		if err != nil {
			t.Fatal(err)
		}
		if len(args) != 4 {
			t.Fatalf("expected pointer, row stride, and tile shape, got %d args", len(args))
		}
		if p, ok := args[0].(driver.DevicePtr); !ok || p != ptrA {
			t.Errorf("args[0] = %v, want %v", args[0], ptrA)
		}
		if s, ok := args[1].(int32); !ok || s != 64 {
			t.Errorf("args[1] = %v, want 64 (int32)", args[1])
		}
	})

	t.Run("PackArgs auto-unpacking partitions into kernel parameters", func(t *testing.T) {
		extraScalar := int32(42)
		params, err := cuda.PackArgs(partIn, partOut, extraScalar)
		if err != nil {
			t.Fatalf("PackArgs failed: %v", err)
		}
		// Each rank-2 partition binds its pointer, non-unit stride, and tile extents.
		// extraScalar is 1 param
		// Total: 9 params.
		if len(params) != 9 {
			t.Fatalf("expected 9 packed params, got %d", len(params))
		}

		// Verify param 0: ptrA
		gotPtrA := *(*driver.DevicePtr)(params[0])
		if gotPtrA != ptrA {
			t.Errorf("param 0 ptr = %v, want %v", gotPtrA, ptrA)
		}

		// Verify param 1: strideA
		gotStrideA := *(*int64)(params[1])
		if gotStrideA != 64 {
			t.Errorf("param 1 stride = %v, want 64", gotStrideA)
		}

		// Verify param 4: ptrB (after partIn's bound tile shape).
		gotPtrB := *(*driver.DevicePtr)(params[4])
		if gotPtrB != ptrB {
			t.Errorf("param 4 ptr = %v, want %v", gotPtrB, ptrB)
		}

		// Verify param 5: strideB
		gotStrideB := *(*int64)(params[5])
		if gotStrideB != 64 {
			t.Errorf("param 5 stride = %v, want 64", gotStrideB)
		}

		// Verify param 8: extraScalar
		gotScalar := *(*int32)(params[8])
		if gotScalar != 42 {
			t.Errorf("param 8 scalar = %v, want 42", gotScalar)
		}
	})

	t.Run("column-major binding omits physical inner stride", func(t *testing.T) {
		columnMajor := mustPartitionLaunch(t, ptrA, mustShapeLaunch(t, 16, 8), mustShapeLaunch(t, 4, 4), 4,
			layout.WithPartitionStrides([]int{1, 16}))
		want := []any{ptrA, 16, 4, 4}
		if got := layout.BindPartitionArgs(columnMajor); !reflect.DeepEqual(got, want) {
			t.Fatalf("BindPartitionArgs() = %v, want %v", got, want)
		}
	})

	t.Run("rank-3 column-major strides keep axis order", func(t *testing.T) {
		columnMajor := mustPartitionLaunch(t, ptrA, mustShapeLaunch(t, 16, 16, 16), mustShapeLaunch(t, 4, 4, 4), 4,
			layout.WithPartitionStrides([]int{1, 16, 256}))
		want := []any{ptrA, 16, 256, 4, 4, 4}
		if got := layout.BindPartitionArgs(columnMajor); !reflect.DeepEqual(got, want) {
			t.Fatalf("BindPartitionArgs() = %v, want %v", got, want)
		}
	})

	t.Run("mutable bind helpers match immutable helpers", func(t *testing.T) {
		if got, want := layout.BindPartitionMutArgs(partOut), layout.BindPartitionArgs(partOut.Partition); !reflect.DeepEqual(got, want) {
			t.Fatalf("BindPartitionMutArgs() = %v, want %v", got, want)
		}
		got, err := layout.BindPartitionMutArgs32(partOut)
		if err != nil {
			t.Fatal(err)
		}
		want, err := layout.BindPartitionArgs32(partOut.Partition)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("BindPartitionMutArgs32() = %v, want %v", got, want)
		}
	})
}

func TestLaunch_BindRank3PartitionAndRejectInt32Overflow(t *testing.T) {
	p := mustPartitionLaunch(t, 1, mustShapeLaunch(t, 16, 32, 64), mustShapeLaunch(t, 2, 4, 8), 4,
		layout.WithPartitionStrides([]int{2048, 64, 1}))
	args := layout.BindPartitionArgs(p)
	if len(args) != 6 {
		t.Fatalf("args = %v, want ptr, S0, S1, and three tile extents", args)
	}
	if args[1] != 2048 || args[2] != 64 {
		t.Fatalf("bound strides = %v, want [2048 64]", args[1:3])
	}
	args, err := layout.BindPartitionArgs32(p)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := layout.BindPartitionArgs32(mustPartitionLaunch(t, 1, mustShapeLaunch(t, 4, 4), mustShapeLaunch(t, 2, 2), 4,
		layout.WithPartitionStrides([]int{1 << 32, 1}))); err == nil {
		t.Fatal("expected int32 overflow error")
	}
	if _, err := layout.BindPartitionArgs32(mustPartitionLaunch(t, 1, mustShapeLaunch(t, 2, 2), mustShapeLaunch(t, 1, 1), 4,
		layout.WithPartitionStrides([]int{1 << 31, 1}))); err == nil {
		t.Fatal("expected int32 error for stride 1<<31")
	}
	maxStrideArgs, err := layout.BindPartitionArgs32(mustPartitionLaunch(t, 1, mustShapeLaunch(t, 2, 2), mustShapeLaunch(t, 1, 1), 4,
		layout.WithPartitionStrides([]int{(1 << 31) - 1, 1})))
	if err != nil {
		t.Fatalf("BindPartitionArgs32() at max int32 stride: %v", err)
	}
	if got, want := maxStrideArgs[1], int32((1<<31)-1); got != want {
		t.Fatalf("stride at max int32 = %v, want %v", got, want)
	}
	if _, err := layout.BindPartitionArgs32(mustPartitionLaunch(t, 1, mustShapeLaunch(t, 1<<31), mustShapeLaunch(t, 1<<31), 4)); err == nil {
		t.Fatal("expected int32 extent overflow error")
	}
}

func TestLaunch_NewPartitionFromTileAndMutableBinders(t *testing.T) {
	tile, err := layout.NewTile(8, 8, 4, layout.WithStride(16))
	if err != nil {
		t.Fatal(err)
	}
	p, err := layout.NewPartitionFromTile(1, tile, 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := p.Strides(), []int{tile.StrideElements(), 1}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Strides() = %v, want %v", got, want)
	}
	grid, err := p.Grid()
	if err != nil {
		t.Fatal(err)
	}
	if want := (shape.Grid3D{X: 2, Y: 2, Z: 1}); !grid.Equal(want) {
		t.Fatalf("Grid() = %v, want %v", grid, want)
	}
	mut, err := layout.NewPartitionMut(1, p.TensorShape(), p.PartitionShape(), p.ElementBytes(),
		layout.WithPartitionStrides(p.Strides()))
	if err != nil {
		t.Fatal(err)
	}
	if got, want := layout.BindPartitionMutArgs(mut), layout.BindPartitionArgs(p); !reflect.DeepEqual(got, want) {
		t.Fatalf("BindPartitionMutArgs() = %v, want %v", got, want)
	}
	got, err := layout.BindPartitionMutArgs32(mut)
	if err != nil {
		t.Fatal(err)
	}
	want, err := layout.BindPartitionArgs32(p)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("BindPartitionMutArgs32() = %v, want %v", got, want)
	}
}

func TestLaunch_PhysicalHardwareExecution_PendingOrPass(t *testing.T) {
	dev := cudatest.Require(t)
	if dev == nil {
		t.Fatal("cudatest.Require returned nil without skipping")
	}
	defer dev.Close()

	const kernelSrc = `
extern "C" __global__ void tile_scale_copy(const float* in, long long in_stride, int tile_rows, int tile_cols, float* out, long long out_stride, int out_tile_rows, int out_tile_cols, int rows, int cols) {
    int r = blockIdx.x * 16 + threadIdx.x;
    int c = blockIdx.y * 16 + threadIdx.y;
    if (r < rows && c < cols) {
        out[r * out_stride + c] = in[r * in_stride + c] * 3.0f;
    }
}
`
	cm, err := nvrtc.Compile(kernelSrc, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache())
	if err != nil {
		t.Fatalf("nvrtcx.Compile failed: %v", err)
	}

	mod, _, err := cm.LoadOwnedOutput(dev, nvrtc.OutputCUBIN)
	if err != nil {
		t.Fatalf("LoadOwnedOutput failed: %v", err)
	}
	defer mod.Close()

	fn, err := mod.Function("tile_scale_copy")
	if err != nil {
		t.Fatalf("mod.Function failed: %v", err)
	}

	const rows = 48
	const cols = 32
	const count = rows * cols

	hostIn := make([]float32, count)
	for i := range hostIn {
		hostIn[i] = float32(i + 1)
	}

	dIn, err := cuda.Alloc[float32](dev, count)
	if err != nil {
		t.Fatalf("cuda.Alloc dIn failed: %v", err)
	}
	defer dIn.Close()

	dOut, err := cuda.Alloc[float32](dev, count)
	if err != nil {
		t.Fatalf("cuda.Alloc dOut failed: %v", err)
	}
	defer dOut.Close()

	if err := dIn.CopyFromHost(hostIn); err != nil {
		t.Fatalf("dIn.CopyFromHost failed: %v", err)
	}

	tShape := mustShapeLaunch(t, rows, cols)
	pShape := mustShapeLaunch(t, 16, 16)
	inPart := mustPartitionLaunch(t, dIn.Ptr(), tShape, pShape, 4)
	outPart := mustPartitionMutLaunch(t, dOut.Ptr(), tShape, pShape, 4)

	// Launch automatically infers Grid(3, 2, 1) and binds pointers, strides, and tile shapes.
	launcher := cuda.RawKernel(fn.Raw()).Block(16, 16, 1)
	if err := dev.WithContext(func() error {
		return launcher.Launch(inPart, outPart, int32(rows), int32(cols))
	}); err != nil {
		t.Fatalf("launcher.Launch failed: %v", err)
	}

	if err := dev.WithContext(driver.CtxSynchronize); err != nil {
		t.Fatalf("CtxSynchronize failed: %v", err)
	}

	hostOut := make([]float32, count)
	if err := dOut.CopyToHost(hostOut); err != nil {
		t.Fatalf("dOut.CopyToHost failed: %v", err)
	}

	for i := range hostOut {
		want := hostIn[i] * 3.0
		if hostOut[i] != want {
			t.Fatalf("output mismatch at index %d: got %f, want %f", i, hostOut[i], want)
		}
	}
}
