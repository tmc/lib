//go:build !darwin && !tpu

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func openTPGPUVisPublisher(dir, configPath string, source *serveTPGPUVisSource) (*serveTPGPUVisPublisherConfig, error) {
	if pc, set := os.LookupEnv("CUDAPROF_PCSAMPLING"); set && pc != "0" && pc != "off" {
		return nil, errors.New("TP GPUVis publisher requires stock PC sampling disabled")
	}
	if pm := os.Getenv("CUDAPROF_PM_SAMPLING"); pm != "" && pm != "0" && pm != "off" && pm != "false" {
		return nil, errors.New("TP GPUVis publisher requires stock PM sampling disabled")
	}
	if os.Getenv("CUDAPROF_GRAPH_LIFECYCLE") == "1" {
		return nil, errors.New("TP GPUVis publisher requires stock graph lifecycle callbacks disabled")
	}
	if _, err := os.Lstat(filepath.Join(dir, "acquisition.json")); !errors.Is(err, os.ErrNotExist) {
		return nil, errors.New("TP GPUVis publisher requires an unused acquisition path")
	}
	if configPath == "" {
		configPath = filepath.Join(dir, "publisher.json")
	}
	data, err := readTPProfileFile(configPath)
	if err != nil {
		return nil, err
	}
	var cfg serveTPGPUVisPublisherConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("decode TP GPUVis publisher configuration: %w", err)
	}
	if err := cfg.validateBinding(source); err != nil {
		return nil, err
	}
	metrics := os.Getenv("CUDAPROF_METRICS")
	metricsOn := metrics != "" && metrics != "0" && metrics != "off"
	if cfg.CounterOnly && !metricsOn {
		return nil, errors.New("counter-only TP GPUVis requires native injected metrics")
	}
	if !cfg.CounterOnly && metricsOn {
		return nil, errors.New("PC sampling publisher requires native injected metrics disabled")
	}
	if cfg.CounterOnly {
		var err error
		cfg.metricsDir = metrics
		cfg.rangePlan, err = readTPGPUVisRangePlan(metrics, cfg.Session)
		if err != nil {
			return nil, fmt.Errorf("verify TP GPUVis prepared counter plan: %w", err)
		}
	}
	return &cfg, nil
}

// captureProfile runs on rank 0's pinned CUDA context. The launch may fail or
// CUPTI may reject serialized mode and coexistence with the activity injector.
// The one allowed attempt never repeats the inference launch.
func (r *serveTPGPUVisRuntime) captureProfile(ctx context.Context, stream *cuda.Stream, launch func() error) error {
	version, err := cupti.GetVersion()
	if err != nil || version != r.publisher.Inventory.CUPTIVersion || cuptix.SessionRuns() != 0 {
		r.profile.fail(errors.Join(errors.New("TP GPUVis publisher requires a matching, unused CUPTI 13.x PC sampling session"), err))
		return r.markProfileLaunch(launch)
	}
	devCtx, err := driver.CtxGetCurrent()
	if err != nil || devCtx == 0 {
		r.profile.fail(errors.Join(errors.New("TP GPUVis publisher requires rank 0's CUDA context"), err))
		return r.markProfileLaunch(launch)
	}
	cfg := r.publisher
	const maxBatches = 4
	conf := cuptix.PhaseConfig{
		Config: cuptix.PCSamplingConfig{
			Period: cfg.Period, WorkerSleepMS: 10, CollectionMode: cupti.PcSamplingCollectionModeKernelSerialized,
			AllowSerialization: true, ReasonIDs: cfg.ReasonIDs, MaxReasons: 128,
			ScratchBytes: 16 << 20, HardwareBytes: 16 << 20, MaxNativeBytes: 32 << 20,
			PCsPerBuffer: 4096, MaxOutputBytes: 16 << 20, MaxReads: maxBatches,
			MaxNames: 8224, MaxNameBytes: 2048, MaxTotalNameBytes: 17 << 20,
		},
		Limits: cuptix.PhaseLimits{MaxBatches: maxBatches, DrainTimeout: time.Second},
	}
	var launched bool
	var launchErr error
	start := time.Now()
	report, err := cuptix.CapturePhase(ctx, devCtx, conf, func() error {
		return stream.Synchronize(context.Background())
	}, func(context.Context) error {
		launched = true
		launchErr = r.markProfileLaunch(launch)
		return launchErr
	})
	if session := report.PendingCleanup; session != nil {
		blocked := r.sampler.quarantine(err, func() (bool, error) {
			closeErr := r.devices[0].WithContext(session.Close)
			return session.Info().Closed, closeErr
		})
		r.profile.fail(blocked)
		return errors.Join(launchErr, blocked)
	}
	if err == nil {
		err = r.profile.sealReportedPhase(*cfg, cuptix.PhaseRequest{Period: cfg.Period, MaxBatches: maxBatches}, report, start, time.Now())
	}
	if err != nil {
		r.profile.fail(fmt.Errorf("TP GPUVis serialized acquisition unavailable: %w", err))
	}
	if !launched {
		return r.markProfileLaunch(launch)
	}
	return launchErr
}
