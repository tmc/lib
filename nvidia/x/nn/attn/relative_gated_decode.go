package attn

import (
	_ "embed"
	"fmt"
	"math"
	"strconv"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

//go:embed relative_gated_decode.cu
var relativeGatedDecodeSource string

const (
	relativeGatedDim       = 128
	relativeGatedMaxSplits = 16
)

// RelativeGatedDecode configures single-token causal BF16 attention with
// grouped query heads of width 128. Window is the key/value ring capacity
// and includes the current key. It must be between 1 and 1921. Scale is a
// positive finite multiplier on the query-key dot product.
type RelativeGatedDecode struct {
	NumHeads, KVHeads int
	Window            int
	Scale             float32
}

// RelativeGatedLaunch describes one launch in the two-kernel decode.
// Entry is the symbol name in the source from [RelativeGatedDecode.CUDA].
type RelativeGatedLaunch struct {
	Entry    string
	Geometry kernel.LaunchGeometry
}

// RelativeGatedPlan describes the launches in order and the number of
// float32 elements in each scratch buffer.
type RelativeGatedPlan struct {
	Partial, Merge                  RelativeGatedLaunch
	PartialElements, LogSumElements int
}

func (a RelativeGatedDecode) splits() (int, error) {
	if a.Window < 1 || a.Window > (relativeGatedMaxSplits-1)*relativeGatedDim+1 {
		return 0, fmt.Errorf("attn: relative gated decode window %d outside 1..1921", a.Window)
	}
	// The first visible key need not align with a tile boundary.
	splits := (a.Window+relativeGatedDim-2)/relativeGatedDim + 1
	if a.KVHeads < 1 || a.NumHeads < a.KVHeads || a.NumHeads%a.KVHeads != 0 {
		return 0, fmt.Errorf("attn: invalid relative gated decode heads %d/%d", a.NumHeads, a.KVHeads)
	}
	if a.NumHeads > math.MaxInt32/(splits*relativeGatedDim) ||
		a.KVHeads > math.MaxInt32/(a.Window*relativeGatedDim) {
		return 0, fmt.Errorf("attn: relative gated decode heads %d/%d exceed index range", a.NumHeads, a.KVHeads)
	}
	if !(a.Scale > 0 && float64(a.Scale)*float64(float32(1.4426950408889634)) <= math.MaxFloat32) {
		return 0, fmt.Errorf("attn: invalid relative gated decode scale %v", a.Scale)
	}
	return splits, nil
}

// Plan returns the two launches and float32 scratch sizes. Both kernels
// must run in order on the same stream, or with an equivalent dependency.
func (a RelativeGatedDecode) Plan() (RelativeGatedPlan, error) {
	splits, err := a.splits()
	if err != nil {
		return RelativeGatedPlan{}, err
	}
	block := [3]uint32{relativeGatedDim, 1, 1}
	return RelativeGatedPlan{
		Partial: RelativeGatedLaunch{
			Entry: "relative_gated_partial_bf16",
			Geometry: kernel.LaunchGeometry{
				Grid: [3]uint32{uint32(a.NumHeads), uint32(splits), 1}, Block: block,
			},
		},
		Merge: RelativeGatedLaunch{
			Entry: "relative_gated_merge_bf16",
			Geometry: kernel.LaunchGeometry{
				Grid: [3]uint32{uint32(a.NumHeads), 1, 1}, Block: block,
			},
		},
		PartialElements: splits * a.NumHeads * relativeGatedDim,
		LogSumElements:  splits * a.NumHeads,
	}, nil
}

// CUDA returns self-contained source for sm_80 or newer. Compile with
// floating-point contraction disabled to preserve the explicit rounding
// order. The two entries
// have these arguments, in order:
//
//	partial(q, k, v, relative, partials, logsum, position)
//	merge(partials, logsum, gate, sink, output)
//
// All buffers except partials and logsum contain BF16. The buffers use
// row-major layout and must not overlap. q, gate, and output have shape
// [NumHeads, 128]. k and v have shape [Window, KVHeads, 128], with each
// absolute key position stored modulo Window, including the current key.
// sink has shape [NumHeads] and contributes only to the denominator.
//
// position is a nonnegative int32 no greater than 2³¹−256. relative has
// shape [NumHeads, min(position+1, Window)]. Each row is ordered from the
// oldest visible key to the current key. The caller supplies precomputed
// additive relative logits in natural-log units. For a distance-indexed
// table, relative[h, j] is the bias at distance visible−1−j from head h.
// Inputs and scaled logits must be finite.
//
// The partial kernel applies the scale and relative term after the
// BF16 MMA dot product. It accumulates the softmax denominator in
// float32 and rounds the unnormalized probabilities to BF16 for the
// value MMA. Merge applies the channel gate and the sink sigmoid to
// the merged output, in that order, before rounding to BF16.
//
// The launch and scratch contracts are returned by [RelativeGatedDecode.Plan].
// Scratch layouts are [splits, NumHeads, 128] and [splits, NumHeads].
func (a RelativeGatedDecode) CUDA() (string, error) {
	splits, err := a.splits()
	if err != nil {
		return "", err
	}
	scale := strconv.FormatFloat(float64(a.Scale), 'e', -1, 32)
	return fmt.Sprintf(`namespace relative_gated_config {
constexpr int dim = %d, heads = %d, kv_heads = %d;
constexpr int window = %d, splits = %d;
constexpr float scale = %sf;
}
`, relativeGatedDim, a.NumHeads, a.KVHeads, a.Window, splits, scale) + relativeGatedDecodeSource, nil
}
