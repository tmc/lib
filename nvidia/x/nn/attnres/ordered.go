package attnres

import (
	_ "embed"
	"errors"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
)

//go:embed ordered.cu
var orderedSource string

// Ordered2304Width is the width of every row in the ordered CUDA mix.
const Ordered2304Width = 2304

// Ordered2304Entry is the entry point in [Ordered2304Source].
const Ordered2304Entry = "attnres_ordered_2304"

const orderedThreads = 256

// Ordered2304Source returns CUDA C++ source for the single-token ordered mix.
// With a grid of [queryCount, 1, 1] and blocks of [256, 1, 1], the entry takes:
//
//	stack, last, addend, queries, norm, fp32_out, bf16_out,
//	num_stack (uint32), epsilon (float32), norm_epsilon (float32)
//
// See [Ordered2304] for element types, layouts and arithmetic.
func Ordered2304Source() string { return orderedSource }

// Ordered2304 contains device operands for the ordered, single-token mix.
// All rows are contiguous with width [Ordered2304Width]. The source list
// contains zero to four BF16 Stack rows followed by one required BF16 Last
// row. Optional BF16 Addend is added to Last in FP32 before scoring and
// mixing. Each FP32 Queries row already includes the caller's score scale.
//
// Exactly one output is required, sized like Queries. With FP32 output,
// Norm is empty. With BF16 output, Norm contains a BF16 RMS scale row per
// query, and NormEpsilon is used for the output normalization.
//
// The kernel uses FP32 with an ordered 2048+256 column reduction,
// approximate reciprocal square root, max-shifted exponential weights,
// a padded tree for the softmax denominator and fused weighted accumulation.
// BF16 output applies the row RMS scales and rounds once to nearest even.
type Ordered2304 struct {
	Stack, Last, Addend cuda.Slice[uint16]
	Queries             cuda.Slice[float32]
	Norm                cuda.Slice[uint16]
	FP32                cuda.Slice[float32]
	BF16                cuda.Slice[uint16]
	Epsilon             float32
	NormEpsilon         float32
}

func orderedShape(stack, last, addend, queries, norm, fp32, bf16 int, eps, normEps float32) (uint32, uint32, error) {
	const width = Ordered2304Width
	if stack < 0 || stack%width != 0 || stack/width > 4 || last != width || addend != 0 && addend != width {
		return 0, 0, errors.New("invalid ordered source shapes")
	}
	if queries <= 0 || queries%width != 0 || uint64(queries) > uint64(math.MaxUint32)+1 {
		return 0, 0, errors.New("invalid ordered query shape")
	}
	if !finite(float64(eps)) || eps <= 0 {
		return 0, 0, errors.New("epsilon must be finite and positive")
	}
	switch {
	case fp32 == queries && bf16 == 0 && norm == 0:
	case bf16 == queries && fp32 == 0 && norm == queries:
		if !finite(float64(normEps)) || normEps <= 0 {
			return 0, 0, errors.New("norm epsilon must be finite and positive")
		}
	default:
		return 0, 0, errors.New("invalid ordered output shapes")
	}
	return uint32(queries / width), uint32(stack / width), nil
}

// Launch enqueues the kernel on stream. Kernel must be the entry from
// [Ordered2304Source]. Buffers must belong to stream's device, and the output
// must not overlap any input. The caller must keep the module and buffers
// alive through completion and supply finite device values.
func (m Ordered2304) Launch(kernel *cuda.Kernel, stream *cuda.Stream) error {
	rows, stack, err := orderedShape(m.Stack.Len(), m.Last.Len(), m.Addend.Len(),
		m.Queries.Len(), m.Norm.Len(), m.FP32.Len(), m.BF16.Len(), m.Epsilon, m.NormEpsilon)
	if err != nil {
		return err
	}
	if stream == nil || kernel == nil || kernel.Device() == nil || kernel.Device() != stream.Device() {
		return errors.New("ordered mix requires a kernel and stream on the same device")
	}
	type operand interface {
		Device() *cuda.Device
		Len() int
	}
	for _, arg := range []operand{m.Stack, m.Last, m.Addend, m.Queries, m.Norm, m.FP32, m.BF16} {
		if arg.Len() != 0 && arg.Device() != stream.Device() {
			return errors.New("ordered mix operand is not on the stream device")
		}
	}
	return cuda.OwnedKernel(kernel).On(stream).Grid(rows, 1, 1).Block(orderedThreads, 1, 1).
		Launch(m.Stack, m.Last, m.Addend, m.Queries, m.Norm, m.FP32, m.BF16, stack, m.Epsilon, m.NormEpsilon)
}
