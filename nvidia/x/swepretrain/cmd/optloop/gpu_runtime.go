package main

import (
	"context"
	"errors"
	"fmt"
	"sort"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/ptxcubin"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/host/shape"
)

// cudaEvaluator runs swiglu_f32 on a real CUDA device (optionally restricted
// to a green-context SM partition) and times launches with CUDA events.
type cudaEvaluator struct {
	dev     *cuda.Device
	stream  *cuda.Stream
	parts   *graph.Partitions
	actDev  cuda.Slice[float32]
	gateDev cuda.Slice[float32]
	upDev   cuda.Slice[float32]
	startEv *cuda.Event
	stopEv  *cuda.Event
	want    []float32
	zero    []float32
	got     []float32
	n       int
	grid    int
	block   int
}

func newCUDAEvaluator(dev *cuda.Device, cfg Config) (*cudaEvaluator, error) {
	stream, parts, err := openStreamForSMLimit(dev, cfg.SMLimit)
	if err != nil {
		return nil, err
	}
	e := &cudaEvaluator{
		dev:    dev,
		stream: stream,
		parts:  parts,
		n:      cfg.Elements,
		grid:   cfg.GridBlocks,
		block:  cfg.BlockThreads,
	}
	ok := false
	defer func() {
		if !ok {
			_ = e.Close()
		}
	}()

	gateHost, upHost, want := SwigluReference(cfg.Elements)
	e.want = want
	e.zero = make([]float32, cfg.Elements)
	e.got = make([]float32, cfg.Elements)

	if e.actDev, err = cuda.Alloc[float32](dev, cfg.Elements); err != nil {
		return nil, fmt.Errorf("alloc act: %w", err)
	}
	if e.gateDev, err = cuda.Alloc[float32](dev, cfg.Elements); err != nil {
		return nil, fmt.Errorf("alloc gate: %w", err)
	}
	if e.upDev, err = cuda.Alloc[float32](dev, cfg.Elements); err != nil {
		return nil, fmt.Errorf("alloc up: %w", err)
	}
	if err := e.gateDev.CopyFromHost(gateHost); err != nil {
		return nil, fmt.Errorf("copy gate: %w", err)
	}
	if err := e.upDev.CopyFromHost(upHost); err != nil {
		return nil, fmt.Errorf("copy up: %w", err)
	}
	if e.startEv, err = dev.NewEvent(); err != nil {
		return nil, fmt.Errorf("create start event: %w", err)
	}
	if e.stopEv, err = dev.NewEvent(); err != nil {
		return nil, fmt.Errorf("create stop event: %w", err)
	}
	ok = true
	return e, nil
}

func (e *cudaEvaluator) Close() error {
	var errs []error
	if e.stopEv != nil {
		errs = append(errs, e.stopEv.Close())
	}
	if e.startEv != nil {
		errs = append(errs, e.startEv.Close())
	}
	if e.upDev.Ptr() != 0 {
		errs = append(errs, e.upDev.Close())
	}
	if e.gateDev.Ptr() != 0 {
		errs = append(errs, e.gateDev.Close())
	}
	if e.actDev.Ptr() != 0 {
		errs = append(errs, e.actDev.Close())
	}
	if e.stream != nil {
		errs = append(errs, e.stream.Close())
	}
	if e.parts != nil {
		errs = append(errs, e.parts.Close())
	}
	return errors.Join(errs...)
}

func (e *cudaEvaluator) launchConfig() cuda.Config {
	return cuda.Config{
		Grid:   shape.Grid3D{X: uint32(e.grid), Y: 1, Z: 1},
		Block:  driver.Dims(uint32(e.block), 1, 1),
		Stream: e.stream,
	}
}

func (e *cudaEvaluator) CheckParity(ctx context.Context, svc *hotswap.Service, slot string) (float64, error) {
	if err := e.actDev.CopyFromHost(e.zero); err != nil {
		return 0, fmt.Errorf("zero act: %w", err)
	}
	pending, err := svc.Launch(ctx, slot, e.launchConfig(), e.actDev.Ptr(), e.gateDev.Ptr(), e.upDev.Ptr(), uint32(e.n))
	if err != nil {
		return 0, fmt.Errorf("parity launch: %w", err)
	}
	if err := pending.Wait(ctx); err != nil {
		return 0, fmt.Errorf("parity wait: %w", err)
	}
	if err := e.actDev.CopyToHost(e.got); err != nil {
		return 0, fmt.Errorf("copy act to host: %w", err)
	}
	return MaxAbsDiff(e.got, e.want)
}

func (e *cudaEvaluator) MeasureUS(ctx context.Context, svc *hotswap.Service, slot string, warmup, iters int) (float64, error) {
	cfg := e.launchConfig()
	for range warmup {
		pending, err := svc.Launch(ctx, slot, cfg, e.actDev.Ptr(), e.gateDev.Ptr(), e.upDev.Ptr(), uint32(e.n))
		if err != nil {
			return 0, fmt.Errorf("warmup launch: %w", err)
		}
		if err := pending.Wait(ctx); err != nil {
			return 0, fmt.Errorf("warmup wait: %w", err)
		}
	}

	samples := make([]float64, 0, iters)
	for range iters {
		if err := e.startEv.Record(e.stream); err != nil {
			return 0, fmt.Errorf("record start event: %w", err)
		}
		pending, err := svc.Launch(ctx, slot, cfg, e.actDev.Ptr(), e.gateDev.Ptr(), e.upDev.Ptr(), uint32(e.n))
		if err != nil {
			return 0, fmt.Errorf("timed launch: %w", err)
		}
		if err := e.stopEv.Record(e.stream); err != nil {
			_ = pending.Wait(ctx)
			return 0, fmt.Errorf("record stop event: %w", err)
		}
		if err := pending.Wait(ctx); err != nil {
			return 0, fmt.Errorf("timed wait: %w", err)
		}
		if err := e.stopEv.Synchronize(nil); err != nil {
			return 0, fmt.Errorf("sync stop event: %w", err)
		}
		dur, err := e.stopEv.ElapsedSince(e.startEv)
		if err != nil {
			return 0, fmt.Errorf("elapsed: %w", err)
		}
		samples = append(samples, float64(dur.Nanoseconds())/1000.0)
	}
	sort.Float64s(samples)
	return samples[len(samples)/2], nil
}

// runLive initializes CUDA, green context (--sm-limit), hotswap.Service,
// NVML clock reader, and runs the full autonomous loop.
func runLive(ctx context.Context, cfg Config) (*RunSummary, error) {
	cfg = cfg.withDefaults()

	dev, err := cuda.NewDevice(0)
	if err != nil {
		return nil, fmt.Errorf("cuda.NewDevice(0): %w", err)
	}
	defer dev.Close()

	devName, _ := dev.Name()
	sm, err := dev.SM()
	if err != nil {
		return nil, fmt.Errorf("device SM: %w", err)
	}
	if cfg.Arch == "" {
		cfg.Arch = sm.ArchAccelerated().Target()
	}
	computeCap := sm.Base()

	cache := newArtifactCache()
	loader, err := hotswap.NewPTXLoader(dev, ptxcubin.Options{
		Arch: cfg.Arch,
		Tool: ptxcubin.PTXAS,
	})
	if err != nil {
		return nil, fmt.Errorf("NewPTXLoader: %w", err)
	}
	loader.WithCompiler(cache)

	svc, err := hotswap.NewService(loader)
	if err != nil {
		return nil, fmt.Errorf("hotswap.NewService: %w", err)
	}
	hotswap.ConfigureCubinVet(svc, hotswap.CubinVetConfig{Skip: true})
	defer svc.Close(context.Background())

	eval, err := newCUDAEvaluator(dev, cfg)
	if err != nil {
		return nil, fmt.Errorf("newCUDAEvaluator: %w", err)
	}
	defer eval.Close()

	clk := NewNVMLClockReader(0)
	defer clk.Close()

	runner := &Runner{
		Config:   cfg,
		Compiler: &LocalToolchain{PTXAS: cfg.PTXAS, NVDisasm: cfg.NVDisasm},
		Cache:    cache,
		Service:  svc,
		Eval:     eval,
		Clock:    clk,
		Device:   devName,
		Compute:  computeCap,
	}
	return runner.Run(ctx, ProposeSwigluCandidates(cfg.Arch))
}
