package shapesweepcmd

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/ir/rank"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// cudaEval compiles a configuration with nvcc, loads it on one device and
// times launches with CUDA events.
type cudaEval struct {
	spec  *spec
	dev   *cuda.Device
	lease *lock.Handle
	nvcc  string
	arch  string
	minOf int

	names   []string // output names, in digest order
	inputs  map[string]cuda.Slice[byte]
	outputs map[string]cuda.Slice[byte]
	poison  map[string][]byte // what each output holds before a launch

	def          string // the default configuration's Key
	inputChecked bool   // the default was shown to leave its inputs alone
}

// newCUDAEval opens device, allocates a device buffer for each of s's
// buffers and outputs, and uploads the inputs.
func newCUDAEval(s *spec, device int, nvcc string, minOf int) (*cudaEval, error) {
	lease, err := lock.Ensure(context.Background(), lock.WithLabel("shapesweep"))
	if err != nil {
		return nil, fmt.Errorf("shapesweep: acquire gpu lock: %w", err)
	}
	if minOf <= 0 {
		_ = lease.Close()
		return nil, fmt.Errorf("shapesweep: min-of %d is not positive", minOf)
	}
	dev, err := cuda.NewDevice(device)
	if err != nil {
		_ = lease.Close()
		return nil, fmt.Errorf("shapesweep: open device %d: %w", device, err)
	}
	e := &cudaEval{
		spec:    s,
		dev:     dev,
		lease:   lease,
		nvcc:    nvcc,
		arch:    s.Arch,
		minOf:   minOf,
		names:   s.outputNames(),
		inputs:  make(map[string]cuda.Slice[byte]),
		outputs: make(map[string]cuda.Slice[byte]),
		poison:  make(map[string][]byte),
		def:     s.defaultConfig().Key(),
	}
	if err := e.open(); err != nil {
		return nil, errors.Join(fmt.Errorf("shapesweep: device %d: %w", device, err), e.Close())
	}
	return e, nil
}

func (e *cudaEval) open() error {
	if e.arch == "" {
		sm, err := e.dev.SM()
		if err != nil {
			return err
		}
		e.arch = sm.ArchAccelerated().Target()
	}
	for name, data := range e.spec.inputs {
		buf, err := cuda.Alloc[byte](e.dev, len(data))
		if err != nil {
			return fmt.Errorf("allocate buffer %s: %w", name, err)
		}
		e.inputs[name] = buf
		if err := buf.CopyFromHost(data); err != nil {
			return fmt.Errorf("upload buffer %s: %w", name, err)
		}
	}
	for name, ref := range e.spec.refs {
		buf, err := cuda.Alloc[byte](e.dev, len(ref))
		if err != nil {
			return fmt.Errorf("allocate output %s: %w", name, err)
		}
		e.outputs[name] = buf
		e.poison[name] = poison(ref)
	}
	return nil
}

// poison returns len(ref) bytes of a pattern that differs from ref, so a
// kernel that writes nothing cannot reproduce the reference.
func poison(ref []byte) []byte {
	fill := byte(0xA5)
	if bytes.Count(ref, []byte{fill}) == len(ref) {
		fill = 0x5A
	}
	return bytes.Repeat([]byte{fill}, len(ref))
}

// Close frees the device buffers, releases the device, and releases the GPU lock.
func (e *cudaEval) Close() error {
	var errs []error
	for _, buf := range e.inputs {
		errs = append(errs, buf.Close())
	}
	for _, buf := range e.outputs {
		errs = append(errs, buf.Close())
	}
	errs = append(errs, e.dev.Close())
	if e.lease != nil {
		errs = append(errs, e.lease.Close())
	}
	return errors.Join(errs...)
}

// args returns the kernel's argument list for configuration c.
func (e *cudaEval) args(c rank.Config) ([]any, error) {
	var out []any
	for _, a := range e.spec.Args {
		switch {
		case a.Buffer != "":
			out = append(out, e.inputs[a.Buffer])
		case a.Output != "":
			out = append(out, e.outputs[a.Output])
		case a.Int32 != nil:
			out = append(out, *a.Int32)
		case a.Uint32 != nil:
			out = append(out, *a.Uint32)
		case a.Int64 != nil:
			out = append(out, *a.Int64)
		default:
			v, err := scalar(a.Type, c[a.Knob])
			if err != nil {
				return nil, fmt.Errorf("knob %s: %w", a.Knob, err)
			}
			out = append(out, v)
		}
	}
	return out, nil
}

// compile builds src for e's arch and returns the cubin and ptxas's
// report.
func (e *cudaEval) compile(ctx context.Context, src rank.Sources) ([]byte, *ptx.Report, error) {
	dir, err := os.MkdirTemp("", "shapesweep-")
	if err != nil {
		return nil, nil, err
	}
	defer os.RemoveAll(dir)
	if err := src.WriteDir(dir); err != nil {
		return nil, nil, err
	}
	cubin := filepath.Join(dir, "k.cubin")
	cmd := exec.CommandContext(ctx, e.nvcc, "-cubin", "-arch="+e.arch, "-O3", "-Xptxas", "-v", "-o", cubin, filepath.Join(dir, filepath.Base(e.spec.Source)))
	var log bytes.Buffer
	cmd.Stdout, cmd.Stderr = &log, &log
	if err := cmd.Run(); err != nil {
		return nil, nil, fmt.Errorf("nvcc: %w\n%s", err, log.Bytes())
	}
	rep, err := ptx.ParsePTXASInfo(&log)
	if err != nil {
		return nil, nil, fmt.Errorf("parse ptxas log: %w", err)
	}
	image, err := os.ReadFile(cubin)
	if err != nil {
		return nil, nil, err
	}
	return image, rep, nil
}

// Build compiles and loads configuration c. The build's output digest
// comes from one launch over poisoned output buffers, and its arm repeats
// that check after every timed sample.
func (e *cudaEval) Build(ctx context.Context, c rank.Config, src rank.Sources) (*rank.Build, error) {
	key := c.Key()
	block, grid, err := e.spec.shape(c)
	if err != nil {
		return nil, err
	}
	args, err := e.args(c)
	if err != nil {
		return nil, fmt.Errorf("shape %s: %w", key, err)
	}
	image, rep, err := e.compile(ctx, src)
	if err != nil {
		return nil, fmt.Errorf("shape %s: %w", key, err)
	}

	var mod driver.Module
	var fn driver.Function
	var start, end driver.Event
	err = e.dev.WithContext(func() error {
		var err error
		if mod, err = driver.ModuleLoadData(image); err != nil {
			return err
		}
		if fn, err = mod.Function(e.spec.Entry); err != nil {
			return err
		}
		if start, err = driver.NewEvent(driver.EventDefault); err != nil {
			return err
		}
		end, err = driver.NewEvent(driver.EventDefault)
		return err
	})
	closeAll := func() error {
		return e.dev.WithContext(func() error {
			return errors.Join(start.Close(), end.Close(), mod.Close())
		})
	}
	if err != nil {
		return nil, errors.Join(fmt.Errorf("shape %s: load: %w", key, err), closeAll())
	}
	launch := func() error {
		return cuda.RawKernel(fn).Grid(grid, 1, 1).Block(block, 1, 1).Launch(args...)
	}

	// check poisons the outputs, launches once and digests what the
	// kernel wrote. It is never timed.
	check := func() (string, error) {
		got := make(map[string][]byte, len(e.names))
		err := e.dev.WithContext(func() error {
			for _, name := range e.names {
				if err := e.outputs[name].CopyFromHost(e.poison[name]); err != nil {
					return err
				}
			}
			if err := launch(); err != nil {
				return err
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			for _, name := range e.names {
				got[name] = make([]byte, len(e.poison[name]))
				if err := e.outputs[name].CopyToHost(got[name]); err != nil {
					return err
				}
			}
			return nil
		})
		if err != nil {
			return "", err
		}
		return digest(e.names, got), nil
	}

	output, err := check()
	if err == nil && key == e.def && !e.inputChecked {
		err = e.checkInputs()
		e.inputChecked = err == nil
	}
	if err != nil {
		return nil, errors.Join(fmt.Errorf("shape %s: check launch: %w", key, err), closeAll())
	}

	arm := armFunc(func(ctx context.Context) (float64, error) {
		best := float32(-1)
		err := e.dev.WithContext(func() error {
			for range e.minOf {
				if err := ctx.Err(); err != nil {
					return err
				}
				if err := start.Record(0); err != nil {
					return err
				}
				if err := launch(); err != nil {
					return err
				}
				if err := end.Record(0); err != nil {
					return err
				}
				if err := end.Synchronize(); err != nil {
					return err
				}
				ms, err := start.ElapsedTime(end)
				if err != nil {
					return err
				}
				if best < 0 || ms < best {
					best = ms
				}
			}
			return nil
		})
		if err != nil {
			return 0, fmt.Errorf("shape %s: %w", key, err)
		}
		got, err := check()
		if err != nil {
			return 0, fmt.Errorf("shape %s: check launch: %w", key, err)
		}
		if got != output {
			return 0, fmt.Errorf("shape %s: %w: a later launch wrote %s, the first wrote %s", key, rank.ErrOutputMismatch, got, output)
		}
		return float64(best) * 1e6, nil // CUDA events report milliseconds
	})
	return &rank.Build{
		Compiled: rank.Compiled{Report: rep, Threads: map[string]int{e.spec.Entry: int(block)}},
		Output:   output,
		Arms:     map[string]timing.PairedArm{bench: arm},
		Close:    closeAll,
	}, nil
}

// checkInputs returns an error if a device input buffer no longer holds
// the bytes uploaded to it.
func (e *cudaEval) checkInputs() error {
	return e.dev.WithContext(func() error {
		for name, want := range e.spec.inputs {
			got := make([]byte, len(want))
			if err := e.inputs[name].CopyToHost(got); err != nil {
				return err
			}
			if !bytes.Equal(got, want) {
				return fmt.Errorf("kernel writes input buffer %q; in-place kernels are not supported", name)
			}
		}
		return nil
	})
}

type armFunc func(ctx context.Context) (float64, error)

func (f armFunc) Time(ctx context.Context) (float64, error) { return f(ctx) }
