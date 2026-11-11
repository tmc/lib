package tileir_test

import (
	"bytes"
	"context"
	"errors"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"

	"github.com/tmc/lib/nvidia/x/cuda/lock"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// driverJITEnv names the driver a physical Load test expects:
// "compat" for cuda-compat 13.5 (LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat),
// "580" for the system driver.
const driverJITEnv = "TILEIRAS_DRIVER_JIT"

// addOneModule adds one to 16 floats at %p.
const addOneModule = `cuda_tile.module @m {
  cuda_tile.entry @add_one(%p: !cuda_tile.tile<!cuda_tile.ptr<f32>>) {
    %t0 = cuda_tile.make_token : !cuda_tile.token
    %i = cuda_tile.iota : !cuda_tile.tile<16xi64>
    %p1 = cuda_tile.reshape %p : !cuda_tile.tile<1x!cuda_tile.ptr<f32>>
    %pn = cuda_tile.broadcast %p1 : !cuda_tile.tile<16x!cuda_tile.ptr<f32>>
    %q = cuda_tile.offset %pn, %i : !cuda_tile.tile<16x!cuda_tile.ptr<f32>>
    %v, %t1 = cuda_tile.load_ptr_tko %q, %t0, {memory_ordering_semantics = weak} : () -> (!cuda_tile.tile<16xf32>, !cuda_tile.token)
    %one = cuda_tile.constant {value = 1.0} : !cuda_tile.tile<16xf32>
    %w = cuda_tile.addf %v, %one, {rounding_mode = nearest_even} : !cuda_tile.tile<16xf32>
    %t2 = cuda_tile.store_ptr_tko %q, %w, %t1, {memory_ordering_semantics = weak} : !cuda_tile.token
    cuda_tile.return
  }
}
`

// TestLoadNative loads a Tile IR kernel through the driver on a GPU. With
// TILEIRAS_DRIVER_JIT=compat the driver must report version 13050 or
// later, compile the kernel, and the kernel must add one to each input;
// truncated bytecode must be refused before the driver sees it, and
// bytecode of a version the driver does not read must fail with a
// nonempty error log, neither as ErrDriverCannotJITTileIR. With
// TILEIRAS_DRIVER_JIT=580 Load and Probe must return
// ErrDriverCannotJITTileIR with the driver version. Run it under gpu-lock.
func TestLoadNative(t *testing.T) {
	mode := os.Getenv(driverJITEnv)
	switch mode {
	case "":
		t.Skipf("%s is unset", driverJITEnv)
	case "compat", "580":
	default:
		t.Fatalf("%s=%q, want compat or 580", driverJITEnv, mode)
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("run under gpu-lock: %v", err)
	}
	mod, err := tileir.ParseString(addOneModule)
	if err != nil {
		t.Fatal(err)
	}
	bc, err := mod.EncodeBytecode()
	if err != nil {
		t.Fatal(err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.Close() })

	res, err := tileir.Load(dev, bc)
	t.Logf("driver %d, err %v\ninfo log: %s\nerror log: %s", res.DriverVersion, err, res.InfoLog, res.ErrorLog)
	if mode == "580" {
		var je *tileir.DriverJITError
		if !errors.As(err, &je) || !errors.Is(err, tileir.ErrDriverCannotJITTileIR) {
			t.Fatalf("Load = %v, want a DriverJITError", err)
		}
		if je.DriverVersion == 0 || je.DriverVersion >= 13050 {
			t.Errorf("DriverJITError.DriverVersion = %d, want the 580 driver's", je.DriverVersion)
		}
		if err := tileir.Probe(dev); !errors.Is(err, tileir.ErrDriverCannotJITTileIR) {
			t.Errorf("Probe = %v, want ErrDriverCannotJITTileIR", err)
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	if res.DriverVersion < 13050 {
		t.Errorf("driver version %d, want cuda-compat 13.5's 13050 or later", res.DriverVersion)
	}
	owned, err := cuda.OwnModule(dev, res.Module)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { owned.Close() })
	k, err := owned.Function("add_one")
	if err != nil {
		t.Fatal(err)
	}
	buf, err := cuda.Alloc[float32](dev, 16)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { buf.Close() })
	in := make([]float32, 16)
	for i := range in {
		in[i] = float32(i) / 4
	}
	if err := dev.WithContext(func() error { return buf.CopyFromHost(in) }); err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { stream.Close() })
	// A Tile IR kernel sets its own block size; launch one thread per
	// tile block, as tileir's native tests do.
	if err := cuda.RawKernel(k.Raw()).Grid(1, 1, 1).Block(1, 1, 1).On(stream).Launch(buf); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	out := make([]float32, 16)
	if err := dev.WithContext(func() error { return buf.CopyToHost(out) }); err != nil {
		t.Fatal(err)
	}
	for i := range out {
		if out[i] != in[i]+1 {
			t.Fatalf("out[%d] = %v, want %v", i, out[i], in[i]+1)
		}
	}

	if err := tileir.Probe(dev); err != nil {
		t.Errorf("Probe = %v, want nil", err)
	}

	// The driver is given no length: cut short in place, the module would
	// load, because the driver reads the 8 bytes after the slice.
	cut, err := tileir.Load(dev, bc[:len(bc)-8])
	if !errors.Is(err, tileir.ErrMalformedBytecode) || cut != nil {
		t.Errorf("Load of truncated bytecode = %v, %v; want it refused before the driver", cut, err)
	}

	// Of a module of a version it does not read this driver says
	// CUDA_ERROR_JIT_COMPILER_NOT_FOUND, as if it had no compiler.
	newer := bytes.Clone(bc)
	newer[9] = 9 // bytecode version 13.9
	bad, err := tileir.Load(dev, newer)
	t.Logf("version 13.9: err %v\nerror log: %s", err, bad.ErrorLog)
	if bad.Module != 0 {
		if m, err := cuda.OwnModule(dev, bad.Module); err == nil {
			m.Close()
		}
	}
	switch {
	case err == nil:
		t.Fatal("Load accepted bytecode of version 13.9")
	case errors.Is(err, tileir.ErrDriverCannotJITTileIR):
		t.Fatalf("bytecode of version 13.9 reported as ErrDriverCannotJITTileIR: %v", err)
	case bad.ErrorLog == "":
		t.Errorf("bytecode of version 13.9 failed with an empty error log: %v", err)
	}

	again, err := tileir.Load(dev, bc)
	if err != nil {
		t.Fatalf("Load after a rejected module: %v", err)
	}
	if m, err := cuda.OwnModule(dev, again.Module); err == nil {
		m.Close()
	}
}
