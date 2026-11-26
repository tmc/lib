package afmoe

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// ModelConfig contains the HF model dimensions used by AFMoE.
type ModelConfig struct {
	ModelType         string  `json:"model_type"`
	HiddenSize        int     `json:"hidden_size"`
	IntermediateSize  int     `json:"intermediate_size"`
	NumHiddenLayers   int     `json:"num_hidden_layers"`
	NumAttentionHeads int     `json:"num_attention_heads"`
	NumKeyValueHeads  int     `json:"num_key_value_heads"`
	ExplicitHeadDim   int     `json:"head_dim"`
	VocabSize         int     `json:"vocab_size"`
	RmsNormEps        float32 `json:"rms_norm_eps"`
	RopeTheta         float32 `json:"rope_theta"`
	MaxSeqLen         int     `json:"max_position_embeddings"`
	TieWordEmbeddings bool    `json:"tie_word_embeddings"`
}

// HeadDim returns the dimension per attention head.
func (cfg *ModelConfig) HeadDim() int {
	if cfg.ExplicitHeadDim > 0 {
		return cfg.ExplicitHeadDim
	}
	if cfg.NumAttentionHeads == 0 {
		return 16
	}
	return cfg.HiddenSize / cfg.NumAttentionHeads
}

// A weightDType is the device storage type of the matrix weights: the
// projections, the embedding table and lm_head. Norms, biases, activations
// and accumulation are float32 in every mode.
type weightDType string

const (
	weightF32  weightDType = "f32"
	weightBF16 weightDType = "bf16"
	weightFP8  weightDType = "fp8"
)

// A deviceBuffer is device memory a weight refers to. cudamem.Slice
// satisfies it.
type deviceBuffer interface {
	Ptr() driver.DevicePtr
	Close() error
}

// A deviceWeight owns one matrix or vector uploaded to CUDA.
type deviceWeight struct {
	buf   deviceBuffer
	dtype weightDType
}

// Ptr makes a weight usable as a kernel argument.
func (w deviceWeight) Ptr() driver.DevicePtr {
	if w.buf == nil {
		return 0
	}
	return w.buf.Ptr()
}

func (w *deviceWeight) release() error {
	if w.buf == nil {
		return nil
	}
	if err := w.buf.Close(); err != nil {
		return err
	}
	*w = deviceWeight{}
	return nil
}

// A checkpoint reads a model's tensors by name. *safetensors.Sharded and
// *safetensors.File satisfy it.
type checkpoint interface {
	Info(name string) (safetensors.TensorInfo, bool)
	TensorReader(name string) (*io.SectionReader, error)
	Close() error
}

// streamChunk is the most checkpoint bytes streamModel holds on the host at
// once: Llama-3-8B's 1 GB embedding table goes to the GPU in 16 pieces.
const streamChunk = 64 << 20

// allocWeight allocates a matrix weight of n elements of dtype on dev. As
// with uploadWeight, the weight returned with an error holds any memory
// allocated, for the caller to release.
func allocWeight(dev *cuda.Device, n int, dtype weightDType) (deviceWeight, error) {
	switch dtype {
	case weightF32:
		return allocAs(dtype, n, func(n int) (cuda.Slice[float32], error) { return cuda.Alloc[float32](dev, n) })
	case weightBF16:
		return allocAs(dtype, n, func(n int) (cuda.Slice[uint16], error) { return cuda.Alloc[uint16](dev, n) })
	case weightFP8:
		return allocAs(dtype, n, func(n int) (cuda.Slice[uint8], error) { return cuda.Alloc[uint8](dev, n) })
	}
	return deviceWeight{}, fmt.Errorf("unknown weight dtype %q", dtype)
}

// allocAs allocates n elements with alloc. Like uploadAs, it returns any
// nonzero allocation, whatever the error.
func allocAs[S deviceBuffer](dtype weightDType, n int, alloc func(n int) (S, error)) (deviceWeight, error) {
	s, err := alloc(n)
	if err != nil && s.Ptr() == 0 {
		return deviceWeight{}, err
	}
	return deviceWeight{buf: s, dtype: dtype}, err
}

// writeDevice copies b to dst, a cudamem.Slice of uint16 or float32,
// starting off bytes in.
func writeDevice(dst deviceBuffer, off int, b []byte) error {
	var s cuda.Slice[byte]
	var err error
	switch d := dst.(type) {
	case cuda.Slice[uint8]:
		s = d
	case cuda.Slice[uint16]:
		s, err = cuda.Reinterpret[byte](d)
	case cuda.Slice[float32]:
		s, err = cuda.Reinterpret[byte](d)
	default:
		return fmt.Errorf("write to %T", dst)
	}
	if err != nil {
		return err
	}
	if off < 0 || off+len(b) > s.Len() {
		return fmt.Errorf("write of %d bytes at %d overflows %d-byte buffer", len(b), off, s.Len())
	}
	return s.Slice(off, off+len(b)).CopyFromHost(b)
}

// streamTensor reads the elements of dtype from in r, converts them to the
// device dtype to with encodeAs, and hands the converted bytes to write a
// piece at a time, with each piece's byte offset in the converted tensor.
// It reads through buf, at most len(buf) bytes at a time.
func streamTensor(r io.Reader, from safetensors.Dtype, to weightDType, buf []byte, write func(off int, b []byte) error) error {
	esize := from.Size()
	if esize == 0 {
		return fmt.Errorf("unsupported dtype %q", from)
	}
	chunk := buf[:len(buf)/esize*esize]
	if len(chunk) == 0 {
		return fmt.Errorf("buffer of %d bytes holds no %s element", len(buf), from)
	}
	var conv []byte
	for off := 0; ; {
		n, err := io.ReadFull(r, chunk)
		if n > 0 {
			b, cerr := encodeAs(conv, chunk[:n], from, to)
			if cerr != nil {
				return cerr
			}
			if &b[0] != &chunk[0] {
				conv = b
			}
			if werr := write(off, b); werr != nil {
				return werr
			}
			off += len(b)
		}
		switch err {
		case nil:
		case io.EOF, io.ErrUnexpectedEOF:
			return nil
		default:
			return err
		}
	}
}

// encodeAs returns src, whole elements of the checkpoint dtype from, as the
// bytes of the device dtype to, reusing dst's storage when it can. BF16 to
// bf16 and F32 to f32 return src itself. Otherwise each element is widened
// to float32 as LoadModel widens it, and, for bf16, rounded as roundBF16
// rounds it, so a streamed weight has the bytes uploadWeight gives it.
func encodeAs(dst, src []byte, from safetensors.Dtype, to weightDType) ([]byte, error) {
	if from == safetensors.BF16 && to == weightBF16 || from == safetensors.F32 && to == weightF32 {
		return src, nil
	}
	f, err := safetensors.DecodeFloat32(from, src)
	if err != nil {
		return nil, err
	}
	switch to {
	case weightBF16:
		dst = grow(dst, 2*len(f))
		for i, v := range f {
			binary.LittleEndian.PutUint16(dst[2*i:], safetensors.Float32ToBFloat16(v))
		}
	case weightF32:
		dst = grow(dst, 4*len(f))
		for i, v := range f {
			binary.LittleEndian.PutUint32(dst[4*i:], math.Float32bits(v))
		}
	default:
		return nil, fmt.Errorf("unknown weight dtype %q", to)
	}
	return dst, nil
}

// grow returns b resliced to n bytes, reallocated if its capacity is less.
func grow(b []byte, n int) []byte {
	if cap(b) < n {
		return make([]byte, n)
	}
	return b[:n]
}

func freeOwned[S interface{ Close() error }](s *S) error {
	if err := (*s).Close(); err != nil {
		return err
	}
	var zero S
	*s = zero
	return nil
}

func releaseErrorOwner(err error) error {
	var c io.Closer
	if err == nil || !errors.As(err, &c) {
		return err
	}
	if cerr := c.Close(); cerr != nil {
		return errors.Join(err, fmt.Errorf("release resources held by failed call: %w", cerr))
	}
	return err
}

func closeInto(errp *error, c io.Closer, what string) {
	if err := c.Close(); err != nil {
		*errp = errors.Join(*errp, fmt.Errorf("%s: %w", what, err))
	}
}

var errReleasesHeld = errors.New("releases held for undrained work")
