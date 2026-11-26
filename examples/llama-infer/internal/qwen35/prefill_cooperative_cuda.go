//go:build !darwin && !tpu

package qwen35

import (
	"crypto/sha256"
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

const cooperativePrefillDigest = "98e851054f912bec5b2fe4b0e79d8a2f3ef09878bf1a248cfb8d9291bfe8ebc1"

type cooperativePrefill struct {
	module *cuda.Module
	kernel *cuda.Kernel
	x      *driver.TensorMap
	weight map[driver.DevicePtr]*driver.TensorMap
}

func verifyCooperativePrefill(image []byte) error {
	got := fmt.Sprintf("%x", sha256.Sum256(image))
	if got != cooperativePrefillDigest {
		return fmt.Errorf("cooperative prefill cubin SHA256 %s, want %s", got, cooperativePrefillDigest)
	}
	return nil
}

func cooperativeWeight(w *GPUWeight) bool {
	key, ok := tileShape(w)
	return ok && key == (tileProjection{17408, 5120})
}

func cooperativeTensorMap(ptr driver.DevicePtr, rows uint64) (*driver.TensorMap, error) {
	if ptr == 0 || uint64(ptr)%16 != 0 {
		return nil, fmt.Errorf("unaligned cooperative prefill tensor base")
	}
	m := driver.NewTensorMap()
	dims := [2]uint64{5120, rows}
	stride := uint64(5120)
	box, step := [2]uint32{128, 64}, [2]uint32{1, 1}
	if err := driver.TensorMapEncodeTiled(m, driver.TensorMapDataTypeUint8, 2, ptr,
		&dims[0], &stride, &box[0], &step[0],
		driver.TensorMapInterleaveNone, driver.TensorMapSwizzle128B,
		driver.TensorMapL2PromotionNone, driver.TensorMapFloatOobFillNone); err != nil {
		return nil, err
	}
	return m, nil
}

func (e *Engine) prepareCooperativePrefill() error {
	path := e.opts.PrefillFP8CooperativeCubin
	image, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read cooperative prefill cubin: %w", err)
	}
	if err := verifyCooperativePrefill(image); err != nil {
		return err
	}
	p := &e.cooperativePrefill
	p.module, err = cuda.LoadModule(e.dev, image)
	if err != nil {
		return fmt.Errorf("load cooperative prefill cubin: %w", err)
	}
	p.kernel, err = p.module.Function("cooperative_fp8_prefill")
	if err != nil {
		return fmt.Errorf("find cooperative prefill entry: %w", err)
	}
	return e.dev.WithContext(func() error {
		residency, err := p.kernel.Raw().MaxActiveBlocksPerMultiprocessor(256, 0)
		if err != nil {
			return fmt.Errorf("query cooperative prefill occupancy: %w", err)
		}
		if residency < 1 {
			return fmt.Errorf("cooperative prefill admits no resident CTA")
		}
		if e.dPrefillXFP8.Len() < panelPrefillTokens*5120 {
			return fmt.Errorf("cooperative prefill activation scratch is too small")
		}
		p.x, err = cooperativeTensorMap(e.dPrefillXFP8.Ptr(), panelPrefillTokens)
		if err != nil {
			return fmt.Errorf("encode cooperative prefill activation map: %w", err)
		}
		p.weight = make(map[driver.DevicePtr]*driver.TensorMap)
		for i := range e.weights.Layers {
			l := &e.weights.Layers[i]
			for _, w := range []*GPUWeight{&l.GateProj, &l.UpProj} {
				if !cooperativeWeight(w) {
					continue
				}
				if w.Data.Len() < w.Rows*w.Cols || w.BlockScales.Len() < (w.Rows/128)*w.ScaleCols {
					return fmt.Errorf("cooperative prefill layer %d weight buffers are too small", i)
				}
				ptr := w.Data.Ptr()
				if p.weight[ptr] != nil {
					continue
				}
				m, err := cooperativeTensorMap(ptr, uint64(w.Rows))
				if err != nil {
					return fmt.Errorf("encode cooperative prefill layer %d weight map: %w", i, err)
				}
				p.weight[ptr] = m
			}
		}
		log.Printf("qwen35: cooperative prefill ready for %d weights, %d CTAs/SM, cubin %s",
			len(p.weight), residency, cooperativePrefillDigest)
		return nil
	})
}

func (p *cooperativePrefill) weightMap(w *GPUWeight, tokens int) *driver.TensorMap {
	if p.kernel == nil || tokens != panelPrefillTokens || !cooperativeWeight(w) {
		return nil
	}
	return p.weight[w.Data.Ptr()]
}
