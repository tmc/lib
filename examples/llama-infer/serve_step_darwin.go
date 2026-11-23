//go:build darwin && !tpu

package main

import (
	_ "embed"
	"errors"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/nn/kv"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

//go:embed serve.cu
var serveKernelsCUDA string

const (
	serveAttentionThreads = 128
	serveSplitBlocks      = 512
	serveMaxSplits        = 16
)

type serveLayer struct{}

// serveShared on darwin holds the fields of the CUDA build's serveShared
// that the shared code reads.
type serveShared struct {
	cfg           ModelConfig
	layers        []serveLayer
	nvfp4KV       bool
	prefillKernel string
}

// serveStep on darwin holds only the fields that the IKET, request trace
// and flight recorder code shared with the CUDA build reads, so that code
// builds and its tests run here. Darwin serves on Metal and never builds
// one; loadCUDAProgram always fails.
type serveStep struct {
	serveShared

	iketNoSubStages                              bool
	telemetry                                    *gpuMonitor
	runtimeSnapshot                              *servesettings.Snapshot
	graphFallback                                bool
	tracePhase                                   string
	traceStepID                                  uint64
	traceDecodeRows, tracePromptRows             int
	traceTTFTStart, traceITLStart                time.Time
	traceFailed                                  bool
	traceBudget                                  serveTraceBudget
	traceSelectionGeneration, traceSelectionStep uint64
	traceSelectionValid, traceSelectionKeep      bool
	traceSampleRate                              int
	traceReason                                  string
	kernelResources                              map[string]serveKernelResource
	rooflineCeiling                              *cudaprof.RooflineCeiling
	rooflineErrors                               uint64
	rooflineUnavailable                          string // why rooflineCeiling is nil
	dev                                          *cuda.Device
	stream                                       *cuda.Stream
	mod                                          *cuda.Module
	arena                                        *cuda.Arena
	fp8                                          bool
	scaleLogits                                  bool
	eager                                        bool
	kvLayout                                     kv.Layout
	graphs                                       map[serveCaptureKey]*graph.Exec
	iket                                         *serveIKET
	reqTrace                                     *serveRequestTrace
	lastWave                                     continuousbatch.Wave
	lastHasWave                                  bool
	lastStepLabel                                string
	lastExternalID                               uint64
	lastHostStartNs                              uint64
	lastHostLaunchEndNs                          uint64
	lastHostEndNs                                uint64
	lastHostEnd                                  iket.HostInstant
	stepPlan                                     *serveStepPlan
}

func (s *serveStep) attentionSplits(m int) int {
	if s.fp8 {
		return 1
	}
	return min(serveMaxSplits, max(1, serveSplitBlocks/(s.cfg.NumKeyValueHeads*m)))
}

func loadCUDAProgram(dev *cuda.Device, compiled *nvrtc.CompiledModule) (*cuda.Module, error) {
	return nil, errors.New("CUDA unavailable on darwin")
}

// logprobsOn reports false: the Metal serve step records no logprobs.
func (s *serveStep) logprobsOn() bool { return false }
