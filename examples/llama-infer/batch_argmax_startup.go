package main

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/stage"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

const argmaxEntry = "BatchArgmax"

var batchArgmaxCUDAAvailable bool

type batchArgmaxDeployment struct {
	Format          string                        `json:"format"`
	VocabSize       int                           `json:"vocab_size"`
	CandidateSource string                        `json:"candidate_source"`
	KernelReceipt   json.RawMessage               `json:"kernel_receipt"`
	StageSHA256     string                        `json:"stage_sha256"`
	Compiler        string                        `json:"stage_compiler"`
	BuildDir        string                        `json:"stage_build_directory"`
	Toolkit         string                        `json:"cuda_toolkit"`
	Optimizer       *batchArgmaxOptimizerIdentity `json:"optimizer,omitempty"`
}

const maxBatchArgmaxManifest = 2 << 20

func readBatchArgmaxDeployment(path, pin string) (batchArgmaxDeployment, error) {
	var d batchArgmaxDeployment
	if !receipt.ValidDigest(pin) {
		return d, errors.New("BatchArgmax deployment requires a sha256: manifest pin")
	}
	f, err := os.Open(path)
	if err != nil {
		return d, err
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, maxBatchArgmaxManifest+1))
	if err != nil {
		return d, err
	}
	if len(raw) > maxBatchArgmaxManifest || receipt.DigestBytes(raw) != pin {
		return d, errors.New("BatchArgmax deployment manifest differs from the trusted pin or exceeds the size limit")
	}
	return decodeBatchArgmaxDeployment(raw)
}

func decodeBatchArgmaxDeployment(raw []byte) (batchArgmaxDeployment, error) {
	var d batchArgmaxDeployment
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&d); err != nil {
		return d, err
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return d, errors.New("BatchArgmax deployment contains trailing data")
	}
	if d.VocabSize <= 0 || d.VocabSize > math.MaxInt32 ||
		d.CandidateSource == "" || len(d.KernelReceipt) == 0 || !receipt.ValidDigest(d.StageSHA256) ||
		!filepath.IsAbs(d.Compiler) || !filepath.IsAbs(d.BuildDir) || !filepath.IsAbs(d.Toolkit) {
		return d, errors.New("BatchArgmax deployment requires reviewed stage and kernel assets and absolute tool paths")
	}
	if err := d.checkOptimizerFormat(); err != nil {
		return d, err
	}
	return d, nil
}

// The serving application owns the launch geometry and scalar ABI. The
// reviewed deployment pins the compiler output of this exact wrapper.
func batchArgmaxStageSource(vocab int, toolkit string) stage.Source {
	return stage.Source{
		Code: fmt.Sprintf(`#include <cuda.h>
int stage(struct stage_ctx *ctx) {
  if (!ctx || ctx->buffer_count != 2 || ctx->function_count != 1 ||
      ctx->buffers[0].bytes != %dULL || ctx->buffers[1].bytes != 4 ||
      !ctx->stream || !ctx->functions[0].handle) return 92;
  CUdeviceptr logits = ctx->buffers[0].pointer;
  CUdeviceptr tokens = ctx->buffers[1].pointer;
  int vocab = %d, batch = 1;
  void *args[] = {&logits, &tokens, &vocab, &batch};
  return (int)cuLaunchKernel((CUfunction)ctx->functions[0].handle,
      1, 1, 1, 256, 1, 1, 0, (CUstream)ctx->stream, args, 0);
}`, uint64(vocab)*4, vocab),
		Flags: []string{"-g0", "-I" + filepath.Join(toolkit, "include"), "-L" + filepath.Join(toolkit, "lib64", "stubs"), "-lcuda"},
	}
}

func batchArgmaxLaunchContract() receipt.LaunchContract {
	return receipt.LaunchContract{
		Grid: receipt.FixedGrid(1, 1, 1), Block: [3]uint32{256, 1, 1},
		Args: []receipt.ArgSpec{
			{Name: "logits", Kind: receipt.ArgGlobalPtr, DType: "f32", SizeBytes: 8, AlignBytes: 8},
			{Name: "tokens", Kind: receipt.ArgGlobalPtr, DType: "i32", SizeBytes: 8, AlignBytes: 8},
			{Name: "vocab", Kind: receipt.ArgScalar, DType: "i32", SizeBytes: 4, AlignBytes: 4},
			{Name: "batch", Kind: receipt.ArgScalar, DType: "i32", SizeBytes: 4, AlignBytes: 4},
		},
	}
}

func checkBatchArgmaxReceipt(r *receipt.Receipt, vocab int, baseline, device, driver string) error {
	contract := batchArgmaxLaunchContract()
	if r == nil || r.Baseline.Kernel != argmaxEntry || r.Candidate.Kernel != argmaxEntry ||
		r.Baseline.SHA256 != baseline || !reflect.DeepEqual(r.Baseline.Launch, contract) ||
		!reflect.DeepEqual(r.Candidate.Launch, contract) {
		return errors.New("BatchArgmax receipt does not match the loaded baseline and serving launch ABI")
	}
	if c := r.Correctness; c == nil || c.Input.N != int64(vocab) || c.Input.DType != "f32" ||
		c.Tolerance.Mode != receipt.ToleranceBitExact || c.Mismatches != 0 {
		return errors.New("BatchArgmax receipt lacks exact token parity at the serving vocabulary")
	}
	if t := r.Timing; t == nil || t.N != int64(vocab) || t.DeviceName != device || t.DriverVersion != driver {
		return errors.New("BatchArgmax receipt differs from the serving timing dimensions or device stack")
	}
	return nil
}

type batchArgmaxRuntime interface {
	RunStage(context.Context, string, hotswap.StageLaunch) (*hotswap.PendingStage, error)
	Close(context.Context) error
}

type batchArgmaxControl struct {
	service batchArgmaxRuntime
	binding *BatchArgmaxStageBinding
	token   string

	mu      sync.Mutex
	stages  [2]hotswap.State
	kernels [2]hotswap.State
	active  int
	closed  bool
	last    *hotswap.StageLaunchIdentity
}

func (c *batchArgmaxControl) run(ctx context.Context, launch hotswap.StageLaunch) (*hotswap.PendingStage, error) {
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil, errors.New("BatchArgmax control is closed")
	}
	service := c.service
	selected, kernel := c.stages[c.active], c.kernels[c.active]
	c.mu.Unlock()
	p, err := service.RunStage(ctx, selected.Name, launch)
	if p == nil {
		return nil, err
	}
	id, invoked := p.Identity()
	if checkErr := checkBatchArgmaxStageIdentity(id, invoked); checkErr != nil {
		return p, errors.Join(err, checkErr)
	}
	if id.Stage.Name != selected.Name || id.Stage.Generation != selected.Generation ||
		id.Stage.Version != selected.Version || id.ArtifactSHA256 != selected.ArtifactSHA256 ||
		id.Functions[0].Kernel != kernel.Name || id.Functions[0].Version != kernel.Version ||
		"sha256:"+id.Functions[0].CUBINSHA256 != kernel.CUBINSHA256 {
		err = errors.Join(err, errors.New("BatchArgmax invocation differs from the approved selection"))
	}
	return p, err
}

func (c *batchArgmaxControl) observe(id hotswap.StageLaunchIdentity) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.last = &id
}

func (c *batchArgmaxControl) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if c.token == "" || subtle.ConstantTimeCompare([]byte(r.Header.Get("X-Llama-Admin-Token")), []byte(c.token)) != 1 {
		http.Error(w, "forbidden", http.StatusForbidden)
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		http.Error(w, "BatchArgmax control closed", http.StatusServiceUnavailable)
		return
	}
	switch r.Method {
	case http.MethodGet:
	case http.MethodPut:
		c.active = 1
	case http.MethodDelete:
		c.active = 0
	default:
		w.Header().Set("Allow", strings.Join([]string{http.MethodGet, http.MethodPut, http.MethodDelete}, ", "))
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(struct {
		Stage         hotswap.State                `json:"stage"`
		Kernel        hotswap.State                `json:"kernel"`
		LastCompleted *hotswap.StageLaunchIdentity `json:"last_completed,omitempty"`
	}{c.stages[c.active], c.kernels[c.active], c.last})
}

func (c *batchArgmaxControl) close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closed = true
	if c.service == nil {
		return nil
	}
	if err := c.service.Close(context.Background()); err != nil {
		return fmt.Errorf("close BatchArgmax service: %w", err)
	}
	c.service = nil
	return nil
}

func (c *batchArgmaxControl) released() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.closed && c.service == nil
}

// releaseBatchArgmaxControl drops the engine's owner only after successful
// service cleanup. Callers serialize access through the engine lock.
func releaseBatchArgmaxControl(owner **batchArgmaxControl) error {
	if *owner == nil {
		return nil
	}
	if err := (*owner).close(); err != nil {
		return err
	}
	*owner = nil
	return nil
}
