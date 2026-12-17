package main

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestBatchArgmaxDeploymentManifestPin(t *testing.T) {
	path := filepath.Join(t.TempDir(), "deployment.json")
	raw := []byte(`{
		"format":"llama-batch-argmax/v1","vocab_size":32,
		"candidate_source":"local fixture source","kernel_receipt":{},
		"stage_sha256":"sha256:1111111111111111111111111111111111111111111111111111111111111111",
		"stage_compiler":"/path/cc","stage_build_directory":"/path/output","cuda_toolkit":"/path/cuda"
	}`)
	if err := os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	if d, err := readBatchArgmaxDeployment(path, receipt.DigestBytes(raw)); err != nil || d.VocabSize != 32 {
		t.Fatalf("read deployment = %+v, %v", d, err)
	}
	if _, err := readBatchArgmaxDeployment(path, receipt.DigestBytes(append(raw, '\n'))); err == nil {
		t.Fatal("read unpinned deployment")
	}
}

func TestBatchArgmaxReviewedLaunch(t *testing.T) {
	const vocab = 32
	base := receipt.DigestBytes([]byte("baseline"))
	contract := batchArgmaxLaunchContract()
	r := &receipt.Receipt{
		Baseline:  receipt.KernelArtifact{Kernel: argmaxEntry, SHA256: base, Launch: contract},
		Candidate: receipt.KernelArtifact{Kernel: argmaxEntry, Launch: contract},
		Correctness: &receipt.Correctness{Input: receipt.InputSpec{N: vocab, DType: "f32"},
			Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact}},
		Timing: &receipt.Timing{N: vocab, DeviceName: "device", DriverVersion: "driver"},
	}
	check := func() error { return checkBatchArgmaxReceipt(r, vocab, base, "device", "driver") }
	if err := check(); err != nil {
		t.Fatal(err)
	}
	r.Candidate.Launch.Grid = receipt.FixedGrid(2, 1, 1)
	if err := check(); err == nil {
		t.Fatal("accepted grid substitution")
	}
	r.Candidate.Launch = contract
	r.Correctness.Tolerance.Mode = receipt.ToleranceULP
	if err := check(); err == nil {
		t.Fatal("accepted nonexact token parity")
	}
	r.Correctness.Tolerance.Mode = receipt.ToleranceBitExact
	r.Timing.DriverVersion = "different"
	if err := check(); err == nil {
		t.Fatal("accepted different driver")
	}
}

func TestBatchArgmaxStageCallsExactCUDAABIOnHost(t *testing.T) {
	cc, err := exec.LookPath("cc")
	if err != nil {
		t.Skip("cc unavailable")
	}
	dir := t.TempDir()
	const vocab = 32
	// This stub observes the arguments the actual serving wrapper passes.
	// No CUDA runtime, compiler, device or buffers are used by this control.
	header := []byte(`#include <stdint.h>
typedef uint64_t CUdeviceptr;
typedef void *CUfunction;
typedef void *CUstream;
static inline int cuLaunchKernel(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
    unsigned bx, unsigned by, unsigned bz, unsigned smem, CUstream stream, void **args, void **extra) {
  if ((uintptr_t)fn != 11 || (uintptr_t)stream != 12 || extra ||
      gx != 1 || gy != 1 || gz != 1 || bx != 256 || by != 1 || bz != 1 || smem) return 93;
  if (*(CUdeviceptr *)args[0] != 21 || *(CUdeviceptr *)args[1] != 22 ||
      *(int *)args[2] != 32 || *(int *)args[3] != 1) return 94;
  return 0;
}`)
	if err := os.WriteFile(filepath.Join(dir, "cuda.h"), header, 0600); err != nil {
		t.Fatal(err)
	}
	builder, err := stage.NewBuilder(filepath.Join(dir, "build"), cc)
	if err != nil {
		t.Fatal(err)
	}
	source := batchArgmaxStageSource(vocab, "")
	source.Flags = []string{"-I" + dir}
	artifact, err := builder.Build(t.Context(), source)
	if err != nil {
		t.Fatal(err)
	}
	lib, err := stage.Load(artifact)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := lib.Close(); err != nil {
			t.Error(err)
		}
	}()
	pin, err := lib.Pin()
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := pin.Release(); err != nil {
			t.Error(err)
		}
	}()
	names := [3][]byte{[]byte("logits\x00"), []byte("tokens\x00"), []byte("argmax\x00")}
	buffers := []stage.Buffer{{Name: &names[0][0], Pointer: 21, Bytes: 4 * vocab}, {Name: &names[1][0], Pointer: 22, Bytes: 4}}
	functions := []stage.Function{{Name: &names[2][0], Handle: 11}}
	c, err := stage.NewContext(buffers, 12, functions)
	if err != nil {
		t.Fatal(err)
	}
	if err := pin.Call(c); err != nil {
		t.Fatal(err)
	}
	buffers[0].Bytes--
	c, err = stage.NewContext(buffers, 12, functions)
	if err != nil {
		t.Fatal(err)
	}
	if err := pin.Call(c); err == nil {
		t.Fatal("stage accepted wrong input extent")
	}
}

type batchArgmaxCloseRuntime struct {
	batchArgmaxRuntime
	err   error
	calls int
}

func (s *batchArgmaxCloseRuntime) Close(context.Context) error {
	s.calls++
	return s.err
}
