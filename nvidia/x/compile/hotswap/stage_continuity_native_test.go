//go:build linux && native

package hotswap

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/nativereceipt"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type continuityObservation struct {
	Phase         string
	State         State
	StagePath     string
	KernelVersion uint64
	CUBINSHA256   string
	Entry         string
	Function      uint64
	OutputSHA256  string
	First, Last   uint32
}

// TestNativeQualifiedStageContinuity exercises real library and kernel owners
// on a dedicated device. See the inherited-lease dispatch gate.
func TestNativeQualifiedStageContinuity(t *testing.T) {
	if os.Getenv("HOTSWAP_QUALIFIED_CONTINUITY") != "1" {
		t.Skip("qualified continuity requires reviewed native dispatch")
	}
	root := publicNativeRequire(t)
	compiler, toolkit := os.Getenv("HOTSWAP_STAGE_CC"), os.Getenv("CUDA_PATH")
	if !filepath.IsAbs(compiler) || !filepath.IsAbs(toolkit) {
		t.Fatal("absolute HOTSWAP_STAGE_CC and CUDA_PATH are required")
	}
	dir := filepath.Join(root, "qualified-continuity")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
	defer cancel()
	const n = 256
	f := publicNativeFrameNew(t, filepath.Join(dir, "frame"), n)
	svc := f.service
	recorder := svc.loader.(*publicRecordingLoader)
	proof, err := nativereceipt.New()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := proof.Close(); err != nil {
			t.Error(err)
		}
	})
	builder, err := stage.NewBuilder(filepath.Join(dir, "stages"), compiler)
	if err != nil {
		t.Fatal(err)
	}
	kernel := func(offset int) Source {
		return Source{Filename: "continuity.cu", Entry: "write_values", Code: fmt.Sprintf(`extern "C" __global__ void write_values(unsigned *out) {
 unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
 if (i < 256) out[i] = i + blockDim.x + %d;
}`, offset)}
	}
	stageSource := func(block int) stage.Source {
		return stage.Source{Flags: []string{"-g0", "-I" + filepath.Join(toolkit, "include"), "-L" + filepath.Join(toolkit, "lib64", "stubs"), "-lcuda"}, Code: fmt.Sprintf(`#include <cuda.h>
int stage(struct stage_ctx *ctx) {
 if (ctx->buffer_count != 1 || ctx->function_count != 1) return -1;
 CUdeviceptr out = ctx->buffers[0].pointer;
 void *args[] = {&out};
 return (int)cuLaunchKernel((CUfunction)ctx->functions[0].handle,
      %d, 1, 1, %d, 1, 1, 0, (CUstream)ctx->stream, args, 0);
}`, n/block, block)}
	}
	type approval struct {
		source   stage.Source
		artifact *stage.Artifact
	}
	qualify := func(block int) approval {
		t.Helper()
		src := stageSource(block)
		a, err := builder.Build(ctx, src)
		if err != nil {
			t.Fatal(err)
		}
		return approval{src, a}
	}
	baseline, candidate := qualify(64), qualify(128)
	if baseline.artifact.SHA256() == candidate.artifact.SHA256() {
		t.Fatal("stage approvals must have distinct outputs")
	}
	spec := StageSpec{Buffers: []StageBuffer{{Name: "out", Bytes: 4 * n}}, Functions: []StageFunction{{Name: "compute", Kernel: "kernel"}}}
	currentKernel := func() (*generation, StageKernelArtifact) {
		svc.table.mu.RLock()
		defer svc.table.mu.RUnlock()
		e := svc.table.entries["kernel"]
		if e == nil || e.current.Load() == nil {
			t.Fatal("missing selected kernel generation")
		}
		g := e.current.Load()
		k, ok := g.owner.(*nativeKernel)
		if !ok || k.cubinSHA256 == "" || k.entry != "write_values" || g.function == 0 {
			t.Fatal("missing loaded kernel identity")
		}
		return g, StageKernelArtifact{Function: "compute", CUBINSHA256: k.cubinSHA256, Entry: k.entry}
	}
	if _, err := svc.Register(ctx, "kernel", kernel(1000), "initial kernel"); err != nil {
		t.Fatal(err)
	}
	oldKernel, oldPin := currentKernel()
	svc.loader = recorder.base
	initial, err := svc.RegisterQualifiedStage(ctx, "stage", builder, baseline.source, spec, "initial pair", baseline.artifact.SHA256(), oldPin)
	if err != nil {
		t.Fatal(err)
	}
	var observations []continuityObservation
	submit := func(i int) (*PendingStage, error) {
		return svc.RunStage(ctx, "stage", StageLaunch{Buffers: []cuda.Slice[byte]{f.buffers[i]}, Stream: f.stream})
	}
	observe := func(phase string, p *PendingStage, i int, a approval, g *generation, want uint32) error {
		v := p.call.version
		if v.dependencies == nil || len(v.dependencies.pins) != 1 || v.dependencies.pins[0].gen != g {
			return errors.New("request did not retain exact kernel owner")
		}
		loaded, err := replayPacketFile(v.artifact.Path(), 64<<20)
		if err != nil {
			return err
		}
		if actual := fmt.Sprintf("%x", sha256.Sum256(loaded)); actual != a.artifact.SHA256() ||
			actual != v.state.ArtifactSHA256 || v.artifact.Path() == a.artifact.Path() {
			return errors.New("actual rebuilt library differs from approved bytes or lacks a new path")
		}
		if err := proof.Capture(phase, v.state.SourceDigest, v.state.ArtifactSHA256); err != nil {
			return err
		}
		if err := p.Wait(ctx); err != nil {
			return err
		}
		data := make([]byte, 4*n)
		if err := f.buffers[i].CopyToHost(data); err != nil {
			return err
		}
		for j := range n {
			if got := binary.LittleEndian.Uint32(data[4*j:]); got != want+uint32(j) {
				return fmt.Errorf("%s element %d: got %d, want %d", phase, j, got, want+uint32(j))
			}
		}
		if err := os.WriteFile(filepath.Join(dir, phase+".u32le"), data, 0600); err != nil {
			return err
		}
		k := g.owner.(*nativeKernel)
		observations = append(observations, continuityObservation{
			Phase: phase, State: v.state, StagePath: v.artifact.Path(), KernelVersion: g.version,
			CUBINSHA256: k.cubinSHA256, Entry: k.entry, Function: uint64(g.function),
			OutputSHA256: fmt.Sprintf("%x", sha256.Sum256(data)), First: want, Last: want + n - 1,
		})
		return nil
	}
	run := func(phase string, i int, a approval, g *generation, want uint32) error {
		p, err := submit(i)
		if err != nil {
			return err
		}
		return observe(phase, p, i, a, g, want)
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	must(run("before-update", 0, baseline, oldKernel, 1064))
	svc.loader = recorder
	_, err = svc.SetCheck("kernel", CheckConfig{Checker: func(context.Context, State) error { return nil }}, "kernel update")
	must(err)
	updated, err := svc.Push(ctx, "kernel", kernel(2000), "new kernel without stage update")
	must(err)
	if updated == nil || !updated.Published {
		t.Fatal("replacement kernel was not published")
	}
	newKernel, newPin := currentKernel()
	if oldKernel == newKernel || oldPin.CUBINSHA256 == newPin.CUBINSHA256 {
		t.Fatal("replacement kernel identity did not change")
	}
	svc.loader = recorder.base
	must(run("after-independent-kernel-update", 0, baseline, oldKernel, 1064))
	held, err := submit(0)
	must(err)
	if held.complete || held.call.pin == nil || oldKernel.pins.Load() == 0 {
		t.Fatal("previous request lost its pending library pin")
	}
	_, err = svc.SetCheck("stage", CheckConfig{Checker: func(_ context.Context, selected State) error {
		if held.complete || selected.Version == initial.Version {
			return errors.New("candidate not published while prior request owner is pending")
		}
		return run("during-selected-publication", 1, candidate, newKernel, 2128)
	}}, "observe candidate")
	must(err)
	result, err := svc.PushQualifiedStage(ctx, "stage", candidate.source, spec, "approved replacement", candidate.artifact.SHA256(), newPin)
	must(err)
	if result == nil || !result.Published || result.RolledBack {
		t.Fatal("approved replacement was not selected")
	}
	must(observe("prior-request-drained-after-publication", held, 0, baseline, oldKernel, 1064))
	if !held.complete || held.call.pin != nil || held.cleanup.lease != nil {
		t.Fatal("prior request did not release its call pin and lease after completion")
	}
	must(run("after-publication", 1, candidate, newKernel, 2128))

	refusal := errors.New("deliberate checker rollback")
	_, err = svc.SetCheck("stage", CheckConfig{Checker: func(context.Context, State) error {
		if err := run("rollback-candidate", 2, baseline, newKernel, 2064); err != nil {
			return err
		}
		return refusal
	}}, "reject candidate")
	must(err)
	rollback, err := svc.PushQualifiedStage(ctx, "stage", baseline.source, spec, "force rollback", baseline.artifact.SHA256(), newPin)
	if !errors.Is(err, refusal) || rollback == nil || !rollback.Published || !rollback.RolledBack ||
		rollback.Selected.Version != result.Selected.Version {
		t.Fatalf("rollback failed: %+v, %v", rollback, err)
	}
	must(run("after-rollback", 1, candidate, newKernel, 2128))
	reverted, err := svc.RevertStage(ctx, "stage", "original pair")
	must(err)
	if reverted.Version != initial.Version {
		t.Fatal("revert did not select the initial stage version")
	}
	must(run("after-revert", 0, baseline, oldKernel, 1064))
	mappingsPath := filepath.Join(dir, "stage-library-mappings.json")
	must(proof.Write(mappingsPath))
	must(proof.Close())
	mappings, err := nativereceipt.Read(mappingsPath)
	must(err)
	var mapped stageNativeReceipt
	mapped.Process = f.process
	for _, o := range observations {
		mapped.Observations = append(mapped.Observations, stageNativeObservation{
			Artifact: o.StagePath, ArtifactSHA256: o.State.ArtifactSHA256, SourceSHA256: o.State.SourceDigest,
		})
	}
	must(validateStageNativeMappings(mapped, mappings))
	must(f.close())
	must(publicWriteJSON(filepath.Join(dir, "continuity.json"), struct {
		Scope                           string
		ApprovedStages                  map[string]string
		Observations                    []continuityObservation
		Published, RolledBack, Reverted State
		Cleanup                         bool
	}{"real-cuda stage requests and retained owners", map[string]string{
		baseline.artifact.Path(): baseline.artifact.SHA256(), candidate.artifact.Path(): candidate.artifact.SHA256(),
	}, observations, result.Selected, rollback.Selected, reverted, true}))
}
