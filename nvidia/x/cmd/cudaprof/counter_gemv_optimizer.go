package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"debug/elf"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/cuda/nvtx"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

func runCounterGEMVOptimizer(o counterGEMVOptions, out io.Writer) (err error) {
	if o.oracle {
		_, _, expected := counterGEMVInputs(o.rows, o.cols)
		_, err := io.WriteString(out, optimizerGEMVOutput(o, counterGEMVFloatHash(expected)))
		return err
	}
	lease, err := lock.Ensure(context.Background(), lock.WithLabel("cudaprof-counter-gemv"))
	if err != nil {
		return fmt.Errorf("counter-gemv optimizer: %w", err)
	}
	defer lease.Close()
	owner := lease.Owner()
	checkLease := func() error {
		if lock.Disabled(os.Getenv) {
			return nil
		}
		current, err := lock.Inherited(os.Getenv)
		if err != nil {
			return fmt.Errorf("counter-gemv optimizer: %w", err)
		}
		if current.String() != owner.String() {
			return errors.New("counter-gemv optimizer: GPU lock owner changed")
		}
		return nil
	}
	image, err := readOptimizerGEMVCubin(o.cubin, o.artifactSHA256s)
	if err != nil {
		return err
	}
	marker := os.Getenv(captureCompletionEnv)
	finalize := os.Getenv("CUDAPROF_FINALIZE")
	if marker != "" && (marker != completionMarker(os.Getenv("CUDAPROF_SESSION"), executableDigest()) ||
		finalize != "exit-group" && finalize != "profiler-stop" || !nvtx.Enabled()) {
		return errors.New("counter-gemv optimizer: completion requires the current executable's NVTX marker and Go-compatible capture finalization")
	}

	if err := checkLease(); err != nil {
		return err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev, err := cuda.NewDevice(o.device)
	if err != nil {
		return err
	}
	var terminal bool
	defer func() {
		if !terminal {
			err = errors.Join(err, dev.Close())
		}
	}()
	w, err := newCounterGEMV(dev, o, image)
	if err != nil {
		return err
	}
	err = func() error {
		for token := 0; token < o.iterations; token++ {
			if err := w.prepare(); err != nil {
				return err
			}
			if _, err := w.run(counterGEMVIdentity(o, token)); err != nil {
				return err
			}
		}
		return nil
	}()
	if err := errors.Join(err, w.close()); err != nil {
		return err
	}
	if err := checkLease(); err != nil {
		return err
	}
	if marker != "" {
		if err := finishOptimizerGEMV(dev, marker, finalize); err != nil {
			return err
		}
		terminal = true
	}
	if err := checkLease(); err != nil {
		return err
	}
	line := optimizerGEMVOutput(o, w.expectedSHA)
	if err := writeOptimizerGEMVDigest(o.outputDigest, line); err != nil {
		return err
	}
	_, err = io.WriteString(out, line)
	return err
}

func optimizerGEMVOutput(o counterGEMVOptions, outputSHA256 string) string {
	return fmt.Sprintf("gemv-ok rows=%d cols=%d iterations=%d output_sha256=%s\n", o.rows, o.cols, o.iterations, outputSHA256)
}

func readOptimizerGEMVCubin(path, allow string) ([]byte, error) {
	digests := strings.Split(allow, ",")
	if len(digests) != 2 || !trialDigest(digests[0]) || !trialDigest(digests[1]) {
		return nil, errors.New("counter-gemv optimizer: supply both lowercase artifact SHA256 digests")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	const limit = 64 << 20
	image, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, err
	}
	if len(image) > limit {
		return nil, errors.New("counter-gemv optimizer: cubin exceeds 64 MiB")
	}
	digest := fmt.Sprintf("%x", sha256.Sum256(image))
	if digest != digests[0] && digest != digests[1] {
		return nil, errors.New("counter-gemv optimizer: cubin bytes do not match either audited digest")
	}
	e, err := elfinspect.OpenCubin(bytes.NewReader(image))
	if err != nil {
		return nil, fmt.Errorf("read CUDA ELF: %w", err)
	}
	defer e.Close()
	if e.Machine != elf.EM_CUDA || e.Type != elf.ET_EXEC || e.Class != elf.ELFCLASS64 {
		return nil, errors.New("counter-gemv optimizer: expected a native 64-bit CUDA executable image")
	}
	return image, nil
}

func executableDigest() string {
	path, err := os.Executable()
	if err != nil {
		return ""
	}
	return identifyExecutable(path).SHA256
}

func writeOptimizerGEMVDigest(path, output string) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".gemv-output-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, err = fmt.Fprintf(f, "%x\n", sha256.Sum256([]byte(output)))
	if err := errors.Join(err, f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

// finishOptimizerGEMV is the last CUDA operation of the optimizer workload.
// Keep this context current on the caller's locked thread until process
// shutdown; context popping or releasing would follow the completion marker.
func finishOptimizerGEMV(dev *cuda.Device, marker, finalize string) error {
	ctx, err := dev.PrimaryContext()
	if err != nil {
		return err
	}
	if err := ctx.Raw().SetCurrent(); err != nil {
		return errors.Join(err, ctx.Close())
	}
	if err := emitOptimizerGEMVCompletion(marker, driver.CtxSynchronize, nvtx.Mark); err != nil {
		return errors.Join(err, ctx.Close())
	}
	if finalize == "profiler-stop" {
		return driver.ProfilerStop()
	}
	return nil
}

func emitOptimizerGEMVCompletion(marker string, sync func() error, mark func(string)) error {
	if err := sync(); err != nil {
		return fmt.Errorf("final CUDA context synchronize: %w", err)
	}
	mark(marker)
	return nil
}
