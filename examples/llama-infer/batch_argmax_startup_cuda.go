//go:build !darwin && !tpu

package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"runtime"
	"strings"

	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

const batchArgmaxSlot = "llama-batch-argmax"

func init() { batchArgmaxCUDAAvailable = runtime.GOOS == "linux" }

func batchArgmaxServingSource(code string) hotswap.Source {
	return hotswap.Source{Code: code, Filename: "llama_forward.cu", Entry: argmaxEntry}
}

func startBatchArgmax(ctx context.Context, eng *ModelEngine, cfg Config) (_ *batchArgmaxControl, retErr error) {
	if eng == nil {
		return nil, errors.New("BatchArgmax deployment requires a CUDA engine")
	}
	eng.generateMu.Lock()
	defer eng.generateMu.Unlock()
	if err := eng.checkOpen(); err != nil {
		return nil, err
	}
	if !batchArgmaxCUDAAvailable || cfg.BatchArgmaxStage != nil || !cfg.ServeMode || eng.dev == nil ||
		eng.stream == nil || eng.scratch == nil || eng.scratch.graph != nil ||
		eng.weights == nil || eng.weights.DType() == WeightBF16 || eng.modules == nil || len(eng.modules.CUBIN()) == 0 {
		return nil, errors.New("BatchArgmax deployment requires generic eager CUDA serving with retained baseline CUBIN")
	}
	if eng.batchArgmaxControl != nil && !eng.batchArgmaxControl.released() {
		return nil, errors.New("BatchArgmax engine already owns a stage service")
	}

	token := cfg.AdminToken
	if cfg.Settings != nil {
		settings := cfg.Settings.Snapshot()
		token = settings.Server.AdminToken
		if settings.Model.TensorParallel > 1 || servePDEnabled(settings) || settings.Model.SpecNgram > 0 || cfg.SpecDraftPath != "" {
			return nil, errors.New("BatchArgmax deployment does not support tensor parallelism, prefill/decode disaggregation or speculation")
		}
	}
	if token == "" {
		return nil, errors.New("BatchArgmax deployment requires the serving admin token")
	}
	d, err := readBatchArgmaxDeployment(cfg.batchArgmaxManifest, cfg.batchArgmaxManifestSHA)
	if err != nil {
		return nil, err
	}
	if d.VocabSize != eng.mCfg.VocabSize {
		return nil, errors.New("BatchArgmax deployment vocabulary differs from the model")
	}
	r, err := receipt.Parse(d.KernelReceipt)
	if err != nil {
		return nil, err
	}
	if err := checkBatchArgmaxOptimizer(ctx, d, cfg.batchArgmaxOptimizer, r, func() (string, error) {
		id, err := eng.dev.Raw().Uuid()
		if err != nil {
			return "", fmt.Errorf("get serving GPU UUID: %w", err)
		}
		return formatBatchArgmaxGPUUUID(id.Bytes), nil
	}); err != nil {
		return nil, err
	}
	deviceName, err := eng.dev.Name()
	if err != nil {
		return nil, err
	}
	if err := nvml.Init(); err != nil {
		return nil, err
	}
	driverVersion, driverErr := nvml.SystemGetDriverVersion()
	if err := errors.Join(driverErr, nvml.Shutdown()); err != nil {
		return nil, err
	}
	image := eng.modules.CUBIN()
	target, err := sass.ReadTarget(bytes.NewReader(image))
	if err != nil || r.Extensions.NVIDIA == nil || r.Extensions.NVIDIA.SMTarget != target.String() {
		return nil, errors.New("BatchArgmax receipt differs from the actual CUDA target")
	}
	baseline := receipt.DigestBytes(image)
	if err := checkBatchArgmaxReceipt(r, d.VocabSize, baseline, deviceName, driverVersion); err != nil {
		return nil, err
	}
	canonical, err := r.MarshalIndent()
	if err != nil {
		return nil, err
	}
	reviewedSHA := receipt.DigestBytes(canonical)
	gate := httpapi.AdmissionGate{
		LaunchContract: func(context.Context, hotswap.State) (receipt.LaunchContract, error) {
			return batchArgmaxLaunchContract(), nil
		},
		Authorize: func(_ context.Context, digest string) error {
			if digest != reviewedSHA {
				return errors.New("receipt is absent from the pinned deployment")
			}
			return nil
		},
	}
	admit, err := gate.Candidate(ctx, argmaxEntry, d.KernelReceipt)
	if err != nil {
		return nil, err
	}
	loader, err := hotswap.NewNVRTCLoader(eng.dev)
	if err != nil {
		return nil, err
	}
	service, err := hotswap.NewService(loader)
	if err != nil {
		return nil, err
	}
	control := &batchArgmaxControl{service: service, token: token}
	// The HTTP server is a borrower. Leave the owner on the engine even
	// when server shutdown or partial startup could not close the service.
	eng.batchArgmaxControl = control
	defer func() {
		if retErr != nil {
			retErr = errors.Join(retErr, releaseBatchArgmaxControl(&eng.batchArgmaxControl))
		}
	}()

	stock := batchArgmaxServingSource(ForwardKernelsCUDA)
	control.kernels[0], err = service.Register(ctx, batchArgmaxSlot, stock, "baseline")
	if err != nil {
		return nil, err
	}
	if control.kernels[0].CUBINSHA256 != baseline {
		return nil, errors.New("recompiled baseline differs from the engine's loaded CUBIN")
	}
	builder, err := stage.NewBuilder(d.BuildDir, d.Compiler)
	if err != nil {
		return nil, err
	}
	source := batchArgmaxStageSource(d.VocabSize, d.Toolkit)
	schema := hotswap.StageSpec{
		Buffers:   []hotswap.StageBuffer{{Name: "logits", Bytes: 4 * d.VocabSize}, {Name: "tokens", Bytes: 4}},
		Functions: []hotswap.StageFunction{{Name: "argmax", Kernel: batchArgmaxSlot}},
	}
	register := func(name string, kernel hotswap.State) (hotswap.State, error) {
		return service.RegisterQualifiedStage(ctx, name, builder, source, schema, name,
			strings.TrimPrefix(d.StageSHA256, "sha256:"), hotswap.StageKernelArtifact{
				Function: "argmax", Entry: argmaxEntry, CUBINSHA256: kernel.CUBINSHA256,
			})
	}
	control.stages[0], err = register("argmax-baseline", control.kernels[0])
	if err != nil {
		return nil, err
	}
	if _, err := service.SetCheck(batchArgmaxSlot, hotswap.CheckConfig{
		Checker: func(_ context.Context, selected hotswap.State) error {
			if selected.CUBINSHA256 != r.Candidate.SHA256 || selected.Entry != argmaxEntry || selected.ReceiptSHA256 != reviewedSHA {
				return errors.New("selected kernel is not the reviewed candidate")
			}
			return nil
		},
	}, "verify selected receipt and CUBIN"); err != nil {
		return nil, err
	}
	pushed, err := service.PushWithAdmission(ctx, batchArgmaxSlot, batchArgmaxServingSource(d.CandidateSource), "candidate", admit)
	if err != nil {
		return nil, err
	}
	control.kernels[1] = pushed.Selected
	control.stages[1], err = register("argmax-candidate", control.kernels[1])
	if err != nil {
		return nil, err
	}
	control.binding = &BatchArgmaxStageBinding{VocabSize: d.VocabSize, Run: control.run, Observe: control.observe}
	return control, nil
}
