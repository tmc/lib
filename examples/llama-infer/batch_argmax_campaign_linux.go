//go:build linux && !tpu

package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/cuda/nvtx"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func init() { batchArgmaxCampaignNative = runBatchArgmaxCampaignCUDA }

func runBatchArgmaxCampaignCUDA(o batchArgmaxCampaignOptions, out io.Writer) (err error) {
	owner, err := batchArgmaxCampaignLease()
	if err != nil {
		return fmt.Errorf("BatchArgmax campaign: %w", err)
	}
	checkLease := func() error {
		current, err := batchArgmaxCampaignLease()
		if err != nil {
			return err
		}
		if current.String() != owner.String() {
			return errors.New("BatchArgmax campaign GPU lock owner changed")
		}
		return nil
	}
	visible := os.Getenv("CUDA_VISIBLE_DEVICES")
	if !batchArgmaxGPUUUID.MatchString(visible) || visible == formatBatchArgmaxGPUUUID([16]byte{}) {
		return errors.New("BatchArgmax campaign requires one visible physical CUDA UUID")
	}
	marker, finalize := os.Getenv(cudaprof.CompletionMarkerEnv), os.Getenv("CUDAPROF_FINALIZE")
	if marker != "" {
		if o.prepare != "" || (finalize != "exit-group" && finalize != "profiler-stop") || !nvtx.Enabled() {
			return errors.New("BatchArgmax completion requires captured execution with NVTX and compatible finalization")
		}
		binary, err := batchArgmaxExecutableDigest()
		if err != nil {
			return err
		}
		if cudaprof.CompletionMarker(os.Getenv("CUDAPROF_SESSION"), binary) != marker {
			return errors.New("BatchArgmax completion marker differs from the workload identity")
		}
	}
	var image, candidate []byte
	if o.prepare == "" {
		image, err = readBatchArgmaxCampaignImage(o.cubin, o.digests, o.pilotSHA)
	} else if !o.baselineOnly {
		candidate, err = readBatchArgmaxCampaignFile(o.source, 2<<20)
	}
	if err != nil {
		return err
	}
	if err := checkLease(); err != nil {
		return err
	}
	runtime.LockOSThread()
	var preserveContext bool
	defer func() {
		if !preserveContext {
			runtime.UnlockOSThread()
		}
	}()
	n, err := cuda.DeviceCount()
	if err != nil {
		return err
	}
	if n != 1 {
		return errors.New("BatchArgmax campaign requires exactly one CUDA device")
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return err
	}
	terminal := false
	defer func() {
		if !terminal {
			err = errors.Join(err, dev.Close())
		}
	}()
	id, err := dev.Raw().Uuid()
	if err != nil {
		return err
	}
	if formatBatchArgmaxGPUUUID(id.Bytes) != visible {
		return errors.New("BatchArgmax campaign device differs from the requested UUID")
	}
	if o.prepare != "" {
		return compileBatchArgmaxCampaign(dev, visible, o, candidate, checkLease, func() error {
			if err := dev.Close(); err != nil {
				return err
			}
			terminal = true
			return nil
		}, out)
	}
	var got [2]int32
	if err := dev.WithContext(func() error {
		return launchBatchArgmaxCampaign(dev, image, o.vocab, &got)
	}); err != nil {
		return err
	}
	if err := checkLease(); err != nil {
		return err
	}
	if marker != "" {
		ctx, err := dev.PrimaryContext()
		if err != nil {
			return err
		}
		if err := ctx.Raw().SetCurrent(); err != nil {
			return errors.Join(err, ctx.Close())
		}
		if err := driver.CtxSynchronize(); err != nil {
			return errors.Join(err, ctx.Close())
		}
		nvtx.Mark(marker)
		// CUDA context release would appear after the completion boundary.
		terminal = true
		preserveContext = true
		if finalize == "profiler-stop" {
			if err := driver.ProfilerStop(); err != nil {
				return err
			}
		}
	}
	if !terminal {
		if err := dev.Close(); err != nil {
			return err
		}
		terminal = true
	}
	if err := checkLease(); err != nil {
		return err
	}
	line := batchArgmaxCampaignLine(o.vocab, got)
	if err := writeBatchArgmaxCampaignDigest(o.output, line); err != nil {
		return err
	}
	_, err = io.WriteString(out, line)
	return err
}

func batchArgmaxCampaignLease() (lock.Owner, error) {
	owner, err := lock.Inherited(os.Getenv)
	if err != nil {
		return lock.Owner{}, err
	}
	pgid, err := syscall.Getpgid(0)
	if err != nil || pgid <= 0 || owner.PGID != pgid {
		return lock.Owner{}, errors.New("GPU lease group differs from the BatchArgmax campaign")
	}
	if !batchArgmaxLeaseAncestor(os.Getppid(), owner.PID, batchArgmaxParentPID) {
		return lock.Owner{}, errors.New("GPU lease holder is not an ancestor of the BatchArgmax campaign")
	}
	return owner, nil
}

func batchArgmaxLeaseAncestor(parent, holder int, next func(int) int) bool {
	for range 128 {
		if parent <= 1 {
			return false
		}
		if parent == holder {
			return true
		}
		parent = next(parent)
	}
	return false
}

func batchArgmaxParentPID(pid int) int {
	data, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "status"))
	if err != nil {
		return 0
	}
	for line := range strings.Lines(string(data)) {
		if field, ok := strings.CutPrefix(line, "PPid:"); ok {
			parent, _ := strconv.Atoi(strings.TrimSpace(field))
			return parent
		}
	}
	return 0
}

func batchArgmaxExecutableDigest() (string, error) {
	f, err := os.Open("/proc/self/exe")
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}

func launchBatchArgmaxCampaign(dev *cuda.Device, image []byte, vocab int, tokens *[2]int32) (err error) {
	module, err := driver.ModuleLoadData(image)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, module.Close()) }()
	fn, err := module.Function(argmaxEntry)
	if err != nil {
		return err
	}
	input, err := cuda.Alloc[float32](dev, vocab)
	if input.Ptr() != 0 {
		defer func() { err = errors.Join(err, input.Close()) }()
	}
	if err != nil {
		return err
	}
	result, err := cuda.Alloc[int32](dev, 1)
	if result.Ptr() != 0 {
		defer func() { err = errors.Join(err, result.Close()) }()
	}
	if err != nil {
		return err
	}

	launch := batchArgmaxLaunchContract()
	a := make([]float32, vocab)
	want := batchArgmaxCampaignExpected(vocab)
	layer, cache, no, dtype := 0, 0, false, "f32"
	for i := range tokens {
		batchArgmaxCampaignLogits(a, i)
		if err := input.CopyFromHost(a); err != nil {
			return err
		}
		if err := result.CopyFromHost([]int32{-1}); err != nil {
			return err
		}
		marker, err := cudaprof.Encode(cudaprof.Metadata{
			Phase: "decode", Token: &i, Layer: &layer, Operation: fmt.Sprintf("controlled_batch_argmax_%d", vocab),
			DType: &dtype, CacheLength: &cache, Lookahead: &no, Materialization: &no,
		})
		if err != nil {
			return err
		}
		nvtx.RangePush(marker)
		err = cuda.RawKernel(fn).Grid(launch.Grid.Dims[0], launch.Grid.Dims[1], launch.Grid.Dims[2]).
			Block(launch.Block[0], launch.Block[1], launch.Block[2]).Launch(input, result, int32(vocab), int32(1))
		nvtx.RangePop()
		if err != nil {
			return err
		}
		if err := driver.CtxSynchronize(); err != nil {
			return err
		}
		if err := result.CopyToHost(tokens[i : i+1]); err != nil {
			return err
		}
		if tokens[i] != want[i] {
			return fmt.Errorf("BatchArgmax trial %d returned token %d, want %d", i, tokens[i], want[i])
		}
	}
	return nil
}

func compileBatchArgmaxCampaign(dev *cuda.Device, uuid string, o batchArgmaxCampaignOptions, candidate []byte, checkLease, closeDevice func() error, out io.Writer) error {
	loader, err := hotswap.NewNVRTCLoader(dev)
	if err != nil {
		return err
	}
	if err := nvrtc.Load(""); err != nil {
		return err
	}
	major, minor, err := nvrtc.Version()
	if err != nil {
		return err
	}
	drv, err := driver.DriverGetVersion()
	if err != nil {
		return err
	}
	type artifact struct {
		Role   string `json:"role"`
		Source string `json:"source_sha256"`
		PTX    string `json:"ptx_sha256"`
		CUBIN  string `json:"cubin_sha256"`
		Target string `json:"target"`
		Key    string `json:"nvrtc_cache_key"`
	}
	r := struct {
		Schema    string     `json:"schema"`
		GPU       string     `json:"gpu_uuid"`
		NVRTC     string     `json:"nvrtc_version"`
		Driver    int        `json:"cuda_driver_version"`
		Entry     string     `json:"entry"`
		Filename  string     `json:"source_filename"`
		Vocab     int        `json:"vocab"`
		Artifacts []artifact `json:"artifacts"`
	}{
		Schema: "llama-batch-argmax-campaign/v1", GPU: uuid, NVRTC: fmt.Sprintf("%d.%d", major, minor),
		Driver: drv, Entry: argmaxEntry, Filename: batchArgmaxServingSource("").Filename, Vocab: o.vocab,
	}
	if err := os.Mkdir(o.prepare, 0700); err != nil {
		return err
	}
	sources := []string{ForwardKernelsCUDA}
	if candidate != nil {
		sources = append(sources, string(candidate))
	}
	for i, source := range sources {
		if err := checkLease(); err != nil {
			return err
		}
		compiled, err := loader.Compile(context.Background(), batchArgmaxServingSource(source))
		if err != nil {
			return err
		}
		image, err := compiled.CUBIN()
		if err != nil {
			return err
		}
		target, err := sass.ReadTarget(bytes.NewReader(image))
		if err != nil {
			return err
		}
		role := [2]string{"base", "target"}[i]
		ptx := []byte(compiled.PTX)
		r.Artifacts = append(r.Artifacts, artifact{role, receipt.DigestBytes([]byte(source)), receipt.DigestBytes(ptx),
			receipt.DigestBytes(image), target.String(), compiled.Key})
		for ext, data := range map[string][]byte{".cu": []byte(source), ".ptx": ptx, ".cubin": image} {
			if err := os.WriteFile(filepath.Join(o.prepare, role+ext), data, 0600); err != nil {
				return err
			}
		}
	}
	if len(r.Artifacts) == 2 && (r.Artifacts[0].CUBIN == r.Artifacts[1].CUBIN || r.Artifacts[0].Target != r.Artifacts[1].Target) {
		return errors.New("BatchArgmax campaign compilation requires distinct CUBINs for one exact target")
	}
	if err := checkLease(); err != nil {
		return err
	}
	if err := closeDevice(); err != nil {
		return err
	}
	if err := checkLease(); err != nil {
		return err
	}
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := os.WriteFile(filepath.Join(o.prepare, "receipt.json"), data, 0600); err != nil {
		return err
	}
	_, err = out.Write(data)
	return err
}
