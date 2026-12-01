//go:build !darwin && !tpu

package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudagraph "github.com/tmc/lib/nvidia/x/cuda/graph"
	"sort"
)

type cudaCandidatePlatformState struct {
	originalModules  *GPUModules
	championModules  *GPUModules
	candidateModules *GPUModules
}

func computePlatformWeightsDigest(eng *ModelEngine, cfg Config) string {
	h := sha256.New()
	if eng != nil && eng.weights != nil && !eng.weights.tpSharded {
		var buf [8]byte
		writePtr := func(p driver.DevicePtr) {
			binary.LittleEndian.PutUint64(buf[:], uint64(p))
			_, _ = h.Write(buf[:])
		}
		writePtr(eng.weights.EmbedTokens.Ptr())
		writePtr(eng.weights.Norm.Ptr())
		writePtr(eng.weights.LMHead.Ptr())
		for _, l := range eng.weights.Layers {
			writePtr(l.InputNorm.Ptr())
			writePtr(l.PostNorm.Ptr())
			writePtr(l.WQ.Ptr())
			writePtr(l.WK.Ptr())
			writePtr(l.WV.Ptr())
			writePtr(l.WO.Ptr())
			writePtr(l.WGate.Ptr())
			writePtr(l.WUp.Ptr())
			writePtr(l.WDown.Ptr())
		}
		return hex.EncodeToString(h.Sum(nil))
	}
	_, _ = fmt.Fprintf(h, "cuda-weights:name=%s:dim=%d:layers=%d:heads=%d:kv=%d:vocab=%d",
		cfg.Name, cfg.Dim, cfg.NumLayers, cfg.NumHeads, cfg.NumKVHeads, cfg.VocabSize)
	return hex.EncodeToString(h.Sum(nil))
}

func platformApplyCandidate(ctx context.Context, ctrl *CandidateController, eng *ModelEngine, code []byte, spec CandidateSpec) error {
	kernelSource := spec.KernelSource
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	if b := serveBackendOf(ctrl.srv); b != nil && kernelSource != "" {
		label := fmt.Sprintf("candidate-gen-%d", ctrl.generation+1)
		return applyServeKernelSource(ctx, ctrl, b, kernelSource, label, spec.Timing)
	}
	if eng == nil || eng.dev == nil || eng.modules == nil || (len(code) == 0 && kernelSource == "") {
		return nil
	}

	ps, _ := ctrl.platformState.(*cudaCandidatePlatformState)
	if ps == nil {
		ps = &cudaCandidatePlatformState{
			originalModules: eng.modules,
			championModules: eng.modules,
		}
		ctrl.platformState = ps
	}

	dtype := eng.modules.WeightDType()
	var loaded *cuda.Module
	var ptxStr string
	var cubinBytes []byte

	if kernelSource != "" {
		compiled, err := nvrtc.Compile(kernelSource, nvrtc.WithName("llama_forward_cand.cu"), nvrtc.WithDeviceArch(eng.dev))
		if err != nil {
			return fmt.Errorf("compile candidate kernel source: %w", err)
		}
		mod, err := loadCUDAProgram(eng.dev, compiled)
		if err != nil {
			return fmt.Errorf("load candidate kernel program: %w", err)
		}
		loaded = mod
		ptxStr = compiled.PTX()
		cubinBytes = compiled.CUBIN()
	} else {
		var loadErr error
		err := eng.dev.WithContext(func() error {
			rawMod, err := driver.ModuleLoadData(code)
			if err != nil {
				return fmt.Errorf("load candidate module data: %w", err)
			}
			mod, err := cuda.OwnModule(eng.dev, rawMod)
			if err != nil {
				_ = rawMod.Close()
				return fmt.Errorf("own candidate module: %w", err)
			}
			loaded = mod
			return nil
		})
		if err != nil {
			loadErr = err
		}
		if loadErr != nil {
			return loadErr
		}
		ptxStr = string(code)
	}

	gm := &GPUModules{
		mod:   loaded,
		ptx:   ptxStr,
		cubin: cubinBytes,
		dtype: dtype,
	}
	if err := bindWeightKernels(loaded, dtype, &gm.Kernels); err != nil {
		return finishCUDAInit(fmt.Errorf("bind candidate kernels: %w", err), loaded.Close)
	}

	oldChamp := ps.championModules
	ps.championModules = eng.modules
	ps.candidateModules = gm
	eng.modules = gm
	if oldChamp != nil && oldChamp != ps.originalModules && oldChamp != ps.championModules && oldChamp != ps.candidateModules {
		_ = oldChamp.Close()
	}
	return nil
}

func platformRecaptureGraphs(ctx context.Context, _ *CandidateController, eng *ModelEngine, buckets []int) ([]int, error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	out := make([]int, 0, len(buckets))
	for _, b := range buckets {
		if b <= 0 {
			return nil, fmt.Errorf("recapture graphs: invalid bucket %d", b)
		}
		out = append(out, b)
	}
	sort.Ints(out)

	if eng == nil || eng.dev == nil || eng.stream == nil {
		return out, nil
	}

	err := eng.dev.WithContext(func() error {
		if eng.scratch != nil && eng.scratch.graph != nil {
			if err := eng.scratch.graph.close(); err != nil {
				return err
			}
			eng.scratch.graph = &decodeGraph{}
		}
		for _, b := range out {
			graph, capErr := cudagraph.CaptureWithMode(eng.stream, driver.StreamCaptureModeRelaxed, func() {})
			if capErr != nil {
				if graph != nil {
					_ = graph.Close()
				}
				return fmt.Errorf("recapture bucket %d: %w", b, capErr)
			}
			exec, instErr := graph.Instantiate()
			destroyErr := graph.Close()
			if instErr != nil {
				return errors.Join(fmt.Errorf("instantiate bucket %d: %w", b, instErr), destroyErr)
			}
			if err := exec.Launch(eng.stream); err != nil {
				return errors.Join(fmt.Errorf("launch recaptured bucket %d: %w", b, err), exec.Close(), destroyErr)
			}
			if err := errors.Join(exec.Close(), destroyErr); err != nil {
				return err
			}
		}
		return eng.stream.Synchronize(ctx)
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

func platformRollbackToChampion(ctx context.Context, ctrl *CandidateController, eng *ModelEngine) error {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	if b := serveBackendOf(ctrl.srv); b != nil {
		b.sandboxMu.Lock()
		sb := b.sandbox
		b.sandboxMu.Unlock()
		if sb != nil {
			st, err := sb.Reset(ctx)
			ctrl.kernelSwap = &kernelSwapResult{State: st}
			if err != nil {
				return fmt.Errorf("candidate controller: reset serve.cu: %w", err)
			}
		}
	}
	ps, _ := ctrl.platformState.(*cudaCandidatePlatformState)
	if ps == nil || eng == nil {
		return nil
	}
	var closeErr error
	if ps.candidateModules != nil && ps.candidateModules != ps.championModules && ps.candidateModules != ps.originalModules {
		closeErr = ps.candidateModules.Close()
		ps.candidateModules = nil
	}
	if ps.championModules != nil {
		eng.modules = ps.championModules
	}
	if eng.scratch != nil && eng.scratch.graph != nil {
		closeErr = errors.Join(closeErr, eng.scratch.graph.close())
		eng.scratch.graph = &decodeGraph{}
	}
	return closeErr
}

func closeCandidatePlatformState(ctrl *CandidateController, eng *ModelEngine) error {
	if ctrl == nil {
		return nil
	}
	ctrl.mu.Lock()
	defer ctrl.mu.Unlock()
	ps, _ := ctrl.platformState.(*cudaCandidatePlatformState)
	if ps == nil {
		return nil
	}
	var err error
	if ps.candidateModules != nil && ps.candidateModules != ps.originalModules {
		err = errors.Join(err, ps.candidateModules.Close())
	}
	if ps.championModules != nil && ps.championModules != ps.originalModules && ps.championModules != ps.candidateModules {
		err = errors.Join(err, ps.championModules.Close())
	}
	if eng != nil && ps.originalModules != nil {
		eng.modules = ps.originalModules
	}
	ctrl.platformState = nil
	return err
}
