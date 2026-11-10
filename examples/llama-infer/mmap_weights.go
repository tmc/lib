package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"unsafe"

	"github.com/tmc/lib/nvidia/x/cudammap"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

// mmapWeightAlign is the device-address alignment a weight needs to be read
// in place. cuMemAlloc returns 256-byte aligned memory, and the GEMM plans and
// vectorized kernels are chosen assuming at least that much, so a mapped
// weight must start where an allocated one would.
const mmapWeightAlign = 256

// A mappedCheckpoint is a checkpoint whose shard files are mapped read-only.
// It is the tensor source of a retained model whose Raw bytes alias the
// mappings, so loading it reads no tensor data into the Go heap.
type mappedCheckpoint struct {
	files map[string]*cudammap.MappedFile // by shard name
	shard map[string]string               // tensor name to shard name
	// byData finds the tensor a retained Raw slice aliases.
	byData map[*byte]mappedTensor
}

// A mappedTensor locates one tensor in a mapped shard.
type mappedTensor struct {
	file   *cudammap.MappedFile
	name   string
	offset int64 // absolute file offset, which is also the device offset
	bytes  int64
}

// openMappedCheckpoint maps every shard of the checkpoint in dir.
func openMappedCheckpoint(dir string, shard map[string]string) (_ *mappedCheckpoint, err error) {
	mc := &mappedCheckpoint{
		files:  make(map[string]*cudammap.MappedFile),
		shard:  shard,
		byData: make(map[*byte]mappedTensor),
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, mc.Close())
		}
	}()
	for _, file := range shard {
		if mc.files[file] != nil {
			continue
		}
		mf, err := cudammap.MapReadOnly(filepath.Join(dir, file))
		if err != nil {
			return nil, err
		}
		mc.files[file] = mf
	}
	return mc, nil
}

// Tensor returns the named tensor with Data aliasing the mapping.
func (mc *mappedCheckpoint) Tensor(name string) (safetensors.Tensor, error) {
	mf := mc.files[mc.shard[name]]
	if mf == nil {
		return safetensors.Tensor{}, fmt.Errorf("no mapped tensor %q", name)
	}
	data, span, err := mf.TensorBytes(name)
	if err != nil {
		return safetensors.Tensor{}, err
	}
	if len(data) > 0 {
		mc.byData[unsafe.SliceData(data)] = mappedTensor{file: mf, name: name, offset: span.FileOffset, bytes: span.ByteLen}
	}
	return safetensors.Tensor{Name: name, Dtype: safetensors.Dtype(span.DType), Shape: span.Shape, Data: data}, nil
}

// placement reports where t can be read in place for device dtype d. A
// tensor maps only when its bytes are already the device's bytes (its dtype is
// d's) and start on a mmapWeightAlign boundary; any other tensor is uploaded.
func (mc *mappedCheckpoint) placement(t *RetainedTensor, d WeightDType) (mappedTensor, bool) {
	if mc == nil || t == nil || len(t.Raw) == 0 || t.DType != d.CheckpointDType() {
		return mappedTensor{}, false
	}
	mt, ok := mc.byData[unsafe.SliceData(t.Raw)]
	if !ok || mt.bytes != int64(len(t.Raw)) || mt.offset%mmapWeightAlign != 0 {
		return mappedTensor{}, false
	}
	return mt, true
}

// Close unmaps every shard. Device registrations are released first.
func (mc *mappedCheckpoint) Close() error {
	if mc == nil {
		return nil
	}
	var errs []error
	for _, mf := range mc.files {
		errs = append(errs, mf.Close())
	}
	mc.files = nil
	mc.byData = nil
	return errors.Join(errs...)
}

// loadMappedRetainedModel is LoadRetainedModel with every tensor's Raw bytes
// aliasing a read-only mapping of the checkpoint instead of a heap copy. The
// returned checkpoint owns the mappings; the model is invalid once it closes.
func loadMappedRetainedModel(dir string) (_ *RetainedModel, _ *ModelConfig, _ *mappedCheckpoint, err error) {
	cfg, err := LoadModelConfig(dir)
	if err != nil {
		return nil, nil, nil, err
	}
	sw, err := safetensors.OpenSharded(dir)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("open safetensors: %w", err)
	}
	defer func() { err = errors.Join(err, sw.Close()) }()
	mc, err := openMappedCheckpoint(dir, sw.Shard)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("map safetensors: %w", err)
	}
	m, err := retainedModelFrom(sw, mc, cfg)
	if err != nil {
		return nil, nil, nil, errors.Join(err, mc.Close())
	}
	return m, cfg, mc, nil
}

// An mmapReceipt accounts for where a mapped model's weights live.
type mmapReceipt struct {
	Mapped, Copied           int
	MappedBytes, CopiedBytes int64
}

func (r mmapReceipt) String() string {
	return fmt.Sprintf("%d of %d tensors mapped in place (%.2f GiB), %d uploaded (%.2f GiB)",
		r.Mapped, r.Mapped+r.Copied, float64(r.MappedBytes)/(1<<30), r.Copied, float64(r.CopiedBytes)/(1<<30))
}

// mmapPackFiles are the files beside the weights that a checkpoint directory
// needs to load. writeAlignedCheckpoint copies the ones present.
var mmapPackFiles = []string{
	"config.json", "generation_config.json", "tokenizer.json",
	"tokenizer_config.json", "special_tokens_map.json",
}

// writeAlignedCheckpoint rewrites the checkpoint in srcDir as one
// model.safetensors in dstDir whose tensors can be read in place, using
// cudammap.WriteAlignedSafetensors, and copies the files beside it. A stock
// Hugging Face checkpoint pads its header only to 8 bytes, so none of its
// tensors is mmapWeightAlign-aligned. Tensor bytes and dtypes are unchanged.
func writeAlignedCheckpoint(srcDir, dstDir string) (err error) {
	sw, err := safetensors.OpenSharded(srcDir)
	if err != nil {
		return fmt.Errorf("open safetensors: %w", err)
	}
	defer func() { err = errors.Join(err, sw.Close()) }()
	if err := os.MkdirAll(dstDir, 0o755); err != nil {
		return err
	}
	for _, name := range mmapPackFiles {
		if err := copyFile(filepath.Join(srcDir, name), filepath.Join(dstDir, name)); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	f, err := os.CreateTemp(dstDir, ".model.safetensors.tmp*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			f.Close()
			os.Remove(f.Name())
		}
	}()
	if err := cudammap.WriteAlignedSafetensors(f, sw, map[string]string{"format": "pt"}, mmapWeightAlign); err != nil {
		return err
	}
	if err := f.Chmod(0o644); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), filepath.Join(dstDir, "model.safetensors"))
}

func copyFile(src, dst string) error {
	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	return os.WriteFile(dst, data, 0o644)
}

// boolFlag reports the value of the registry bool flag name in fs, or false
// when fs does not define it.
func boolFlag(fs *flag.FlagSet, name string) (bool, error) {
	f := fs.Lookup(name)
	if f == nil {
		return false, nil
	}
	v, err := strconv.ParseBool(f.Value.String())
	if err != nil {
		return false, fmt.Errorf("invalid -%s %q: %w", name, f.Value.String(), err)
	}
	return v, nil
}
