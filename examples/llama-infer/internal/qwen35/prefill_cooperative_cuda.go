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

const (
	cooperativeFencedInputDigest  = "05c2463829b00051a72960feabed64b70f5f4b5cf480bdfb615792bf19f59843"
	cooperativeFencedOutputDigest = "63f00259e5f3d12be4dd226f30b6817201f3d98c324c3fe054ee66328b85d8da"
	cooperativeFencedQKVDigest    = "8d08c3a1756e155a2b033dd29125abc9f04fc40d135f9346fd01a380d1c7e64b"
	cooperativeFencedDownDigest   = "d0b2c8f24b14e1c1f2454c3e25917592e0933f784c058e188a07d84384d6b16d"
	cooperativeFencedGateDigest   = "c721db617244baa4f1cd8e1c3ea085168c6378bf98790a11e3ec3de654f28968"
	cooperativePrefillDigest      = "98e851054f912bec5b2fe4b0e79d8a2f3ef09878bf1a248cfb8d9291bfe8ebc1"
	cooperativeQKVDigest          = "a6cc0497ba7c05388e8f112d70ff9b4160e4f1b684e1e19182cb9d7e552f9381"
	cooperativeDownDigest         = "2c8880223c3ed630eda0b5212d5a5c5b4d6562bfe3aea6420d998dabfce96c89"
)

var (
	cooperativeInputShape  = tileProjection{0, 5120}
	cooperativeOutputShape = tileProjection{5120, 6144}
	cooperativeQKVShape    = tileProjection{10240, 5120}
	cooperativeGateShape   = tileProjection{17408, 5120}
	cooperativeDownShape   = tileProjection{5120, 17408}
)

type cooperativePrefill struct {
	shape  tileProjection
	module *cuda.Module
	kernel *cuda.Kernel
	x      *driver.TensorMap
	weight map[driver.DevicePtr]*driver.TensorMap
}

func verifyCooperativePrefill(image []byte, digest string) error {
	got := fmt.Sprintf("%x", sha256.Sum256(image))
	if got != digest {
		return fmt.Errorf("cooperative prefill cubin SHA256 %s, want %s", got, digest)
	}
	return nil
}

func cooperativeWeight(w *GPUWeight, shape tileProjection) bool {
	key, ok := tileShape(w)
	if !ok {
		return false
	}
	if shape == cooperativeInputShape {
		return key.cols == shape.cols && (key.rows == 6144 || key.rows == 12288 || key.rows == 1024)
	}
	return key == shape
}

func cooperativeTensorMap(ptr driver.DevicePtr, rows, depth uint64) (*driver.TensorMap, error) {
	if ptr == 0 || uint64(ptr)%16 != 0 {
		return nil, fmt.Errorf("unaligned cooperative prefill tensor base")
	}
	m := driver.NewTensorMap()
	dims := [2]uint64{depth, rows}
	box, step := [2]uint32{128, 64}, [2]uint32{1, 1}
	if err := driver.TensorMapEncodeTiled(m, driver.TensorMapDataTypeUint8, 2, ptr,
		&dims[0], &depth, &box[0], &step[0],
		driver.TensorMapInterleaveNone, driver.TensorMapSwizzle128B,
		driver.TensorMapL2PromotionNone, driver.TensorMapFloatOobFillNone); err != nil {
		return nil, err
	}
	return m, nil
}

func (e *Engine) prepareCooperativePrefill(p *cooperativePrefill, path, digest string, shape tileProjection) error {
	p.shape = shape
	image, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("read cooperative prefill cubin: %w", err)
	}
	if err := verifyCooperativePrefill(image, digest); err != nil {
		return err
	}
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
		if e.dPrefillXFP8.Len() < panelPrefillTokens*shape.cols {
			return fmt.Errorf("cooperative prefill activation scratch is too small")
		}
		p.x, err = cooperativeTensorMap(e.dPrefillXFP8.Ptr(), panelPrefillTokens, uint64(shape.cols))
		if err != nil {
			return fmt.Errorf("encode cooperative prefill activation map: %w", err)
		}
		p.weight = make(map[driver.DevicePtr]*driver.TensorMap)
		for i := range e.weights.Layers {
			l := &e.weights.Layers[i]
			layers := []*GPUWeight{&l.GateProj, &l.UpProj}
			switch shape {
			case cooperativeInputShape:
				if l.IsLinear {
					layers = []*GPUWeight{&l.InProjZ}
				} else {
					layers = []*GPUWeight{&l.QProj, &l.KProj, &l.VProj}
				}
			case cooperativeDownShape:
				layers = []*GPUWeight{&l.DownProj}
			case cooperativeQKVShape:
				layers = []*GPUWeight{&l.InProjQKV}
			case cooperativeOutputShape:
				if l.IsLinear {
					layers = []*GPUWeight{&l.OutProj}
				} else {
					layers = []*GPUWeight{&l.OProj}
				}
			}
			for _, w := range layers {
				if !cooperativeWeight(w, shape) {
					continue
				}
				if w.Data.Len() < w.Rows*w.Cols || w.BlockScales.Len() < (w.Rows/128)*w.ScaleCols {
					return fmt.Errorf("cooperative prefill layer %d weight buffers are too small", i)
				}
				ptr := w.Data.Ptr()
				if p.weight[ptr] != nil {
					continue
				}
				m, err := cooperativeTensorMap(ptr, uint64(w.Rows), uint64(w.Cols))
				if err != nil {
					return fmt.Errorf("encode cooperative prefill layer %d weight map: %w", i, err)
				}
				p.weight[ptr] = m
			}
		}
		log.Printf("qwen35: cooperative prefill ready for %d weights at %dx%d, %d CTAs/SM, cubin %s",
			len(p.weight), shape.rows, shape.cols, residency, digest)
		return nil
	})
}

func (p *cooperativePrefill) weightMap(w *GPUWeight, tokens int) *driver.TensorMap {
	if p.kernel == nil || tokens != panelPrefillTokens || !cooperativeWeight(w, p.shape) {
		return nil
	}
	return p.weight[w.Data.Ptr()]
}
