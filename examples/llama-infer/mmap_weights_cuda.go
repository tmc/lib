//go:build !darwin && !tpu

package main

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// uploadMappedRetainedModel places m on dev with every tensor that mc can
// serve in place read through mc's registered mappings, and the rest uploaded
// as UploadRetainedModelToGPUAs would. It takes ownership of mc: the returned
// weights close it in Free, and an error closes it.
//
// Registration refuses a device without coherent unified memory, and a
// checkpoint none of whose tensors can be read in place is refused rather than
// uploaded in full, since that would be an ordinary load under another name.
func uploadMappedRetainedModel(dev *cuda.Device, tracker *cuda.Tracker, m *RetainedModel, cfg *ModelConfig, mc *mappedCheckpoint, d WeightDType) (_ *GPUModelWeights, err error) {
	defer func() {
		if err != nil && mc != nil {
			err = errors.Join(err, mc.Close())
		}
	}()
	if err := d.check(); err != nil {
		return nil, err
	}
	if d == WeightF32 {
		return nil, errors.New("mmap weights: f32 storage widens every weight; select the checkpoint's bf16 or f16 precision")
	}
	// Refuse a checkpoint that would map nothing before registering it: the
	// refusal names the remedy, and registration can fail for other reasons
	// on a stock checkpoint.
	aligned := false
	m.each(func(_ string, t *RetainedTensor) {
		if _, ok := mc.placement(t, d); ok {
			aligned = true
		}
	})
	if !aligned {
		return nil, fmt.Errorf("mmap weights: no tensor is %d-byte aligned in its file; repack the checkpoint with -mmap-pack", mmapWeightAlign)
	}
	if err := checkRetainedQKNorm(m, cfg, d, "mapped upload"); err != nil {
		return nil, err
	}
	for name, mf := range mc.files {
		if err := mf.Register(dev); err != nil {
			return nil, fmt.Errorf("mmap weights: register %s: %w", name, err)
		}
	}
	var r mmapReceipt
	seen := make(map[*RetainedTensor]bool)
	place := func(t *RetainedTensor) (WeightSlice, bool, error) {
		count := t != nil && !seen[t]
		if t != nil {
			seen[t] = true
		}
		mt, ok := mc.placement(t, d)
		if !ok {
			if count && t.Elems() > 0 {
				r.Copied++
				r.CopiedBytes += int64(len(t.Raw))
			}
			return WeightSlice{}, false, nil
		}
		raw, err := mt.file.DeviceSlice(mt.name)
		if err != nil {
			return WeightSlice{}, false, err
		}
		half, err := cuda.Reinterpret[uint16](raw)
		if err != nil {
			return WeightSlice{}, false, err
		}
		if count {
			r.Mapped++
			r.MappedBytes += mt.bytes
		}
		return WeightSlice{dtype: d, elems: t.Elems(), half: half}, true, nil
	}
	w, err := uploadRetainedModel(dev, tracker, m, cfg, d, place)
	if err != nil {
		return nil, err
	}
	if r.Mapped == 0 {
		w.Free()
		return nil, fmt.Errorf("mmap weights: no tensor is %d-byte aligned in its file (%s); repack the checkpoint with -mmap-pack", mmapWeightAlign, r)
	}
	w.mapped, w.mmap = mc, r
	return w, nil
}
