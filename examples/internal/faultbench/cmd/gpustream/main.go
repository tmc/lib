// Command gpustream plants the L2 neighbour of a faultbench run: it
// streams over a device buffer of the hook's size until it is stopped.
//
// Usage:
//
//	gpustream -hook dir/sealed/hooks/ID.json [-device n]
//
// The runner starts it for every run, inside the run's GPU lease, and
// stops it with SIGTERM or SIGINT after the run. When the hook plants no
// neighbour it waits for the signal without touching the GPU, so its
// process is present in every run alike. It prints nothing.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	"github.com/tmc/lib/examples/internal/faultbench"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// streamCUDA reads and writes every float4 of the buffer once per launch.
const streamCUDA = `
extern "C" __global__ void Stream(float4 *p, unsigned long long n) {
 for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
  float4 v = p[i]; v.x += 1.0f; p[i] = v;
 }
}
`

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "gpustream:", err)
		os.Exit(1)
	}
}

// readHook reads a hook file strictly and returns the buffer size in
// bytes it asks for.
func readHook(path string) (int64, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, err
	}
	var h faultbench.Hook
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&h); err != nil {
		return 0, fmt.Errorf("decode %s: %w", path, err)
	}
	if h.NeighbourMiB < 0 {
		return 0, fmt.Errorf("%s: negative buffer size", path)
	}
	return h.NeighbourMiB << 20, nil
}

func run(args []string) error {
	flags := flag.NewFlagSet("gpustream", flag.ContinueOnError)
	hook := flags.String("hook", "", "run hook file")
	ordinal := flags.Int("device", 0, "CUDA device ordinal")
	if err := flags.Parse(args); err != nil {
		return err
	}
	size, err := readHook(*hook)
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, os.Interrupt)
	defer stop()
	if size == 0 {
		<-ctx.Done()
		return nil
	}
	return stream(ctx, *ordinal, size)
}

func stream(ctx context.Context, ordinal int, size int64) (err error) {
	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, dev.Close()) }()
	cm, err := nvrtcx.Compile(streamCUDA, nvrtcx.WithDeviceArch(dev))
	if err != nil {
		return err
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, mod.Close()) }()
	kernel, err := mod.Function("Stream")
	if err != nil {
		return err
	}
	s, err := dev.NewStream()
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, s.Close()) }()
	n := size / 16
	buf, err := cudamem.Alloc[[4]float32](dev, int(n))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, buf.Free()) }()
	sms, err := dev.MultiprocessorCount()
	if err != nil {
		return err
	}
	for ctx.Err() == nil {
		if err := cudalaunch.OwnedKernel(kernel).On(s).Grid(uint32(4*sms), 1, 1).Block(256, 1, 1).Launch(buf, uint64(n)); err != nil {
			return err
		}
		if err := s.Synchronize(context.Background()); err != nil {
			return err
		}
	}
	return nil
}
