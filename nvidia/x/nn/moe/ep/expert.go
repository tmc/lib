// SPDX-License-Identifier: Apache-2.0

package ep

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/nn/moe"
)

const (
	expertBinMagic   = "EXPW"
	expertBinVersion = 1
	expertBinHeader  = 20 // 4B magic + 4B version + 4B logicalID + 4B hiddenDim + 4B interDim
)

// ExpertWeights holds one sharded SwiGLU MLP expert:
//
//	h = silu(WGate * x) * (WUp * x)
//	y = WDown * h
//
// WGate and WUp have row-major shape [InterDim, HiddenDim]; WDown has
// row-major shape [HiddenDim, InterDim].
type ExpertWeights struct {
	LogicalID int
	HiddenDim int
	InterDim  int
	WGate     []float32
	WUp       []float32
	WDown     []float32
}

// Validate checks that dimensions and weight slice lengths are consistent.
func (e ExpertWeights) Validate() error {
	if e.LogicalID < 0 {
		return fmt.Errorf("ep: expert LogicalID %d must be >= 0", e.LogicalID)
	}
	if e.HiddenDim <= 0 || e.InterDim <= 0 {
		return fmt.Errorf("ep: expert %d dimensions hidden=%d inter=%d must be positive", e.LogicalID, e.HiddenDim, e.InterDim)
	}
	if e.InterDim > math.MaxInt/e.HiddenDim {
		return fmt.Errorf("ep: expert %d dimensions overflow int", e.LogicalID)
	}
	want := e.HiddenDim * e.InterDim
	if len(e.WGate) != want {
		return fmt.Errorf("ep: expert %d WGate len %d != %d", e.LogicalID, len(e.WGate), want)
	}
	if len(e.WUp) != want {
		return fmt.Errorf("ep: expert %d WUp len %d != %d", e.LogicalID, len(e.WUp), want)
	}
	if len(e.WDown) != want {
		return fmt.Errorf("ep: expert %d WDown len %d != %d", e.LogicalID, len(e.WDown), want)
	}
	return nil
}

// Clone returns a deep copy of e with independent backing slices.
func (e ExpertWeights) Clone() ExpertWeights {
	return ExpertWeights{
		LogicalID: e.LogicalID,
		HiddenDim: e.HiddenDim,
		InterDim:  e.InterDim,
		WGate:     append([]float32(nil), e.WGate...),
		WUp:       append([]float32(nil), e.WUp...),
		WDown:     append([]float32(nil), e.WDown...),
	}
}

// Eval evaluates the SwiGLU MLP on input hidden vector x of length HiddenDim.
func (e ExpertWeights) Eval(x []float32) ([]float32, error) {
	if err := e.Validate(); err != nil {
		return nil, err
	}
	if len(x) != e.HiddenDim {
		return nil, fmt.Errorf("ep: expert %d input len %d != HiddenDim %d", e.LogicalID, len(x), e.HiddenDim)
	}

	h := make([]float32, e.InterDim)
	for j := 0; j < e.InterDim; j++ {
		off := j * e.HiddenDim
		var gateSum, upSum float32
		for d := 0; d < e.HiddenDim; d++ {
			xv := x[d]
			gateSum += e.WGate[off+d] * xv
			upSum += e.WUp[off+d] * xv
		}
		silu := gateSum / float32(1.0+math.Exp(float64(-gateSum)))
		h[j] = silu * upSum
	}

	out := make([]float32, e.HiddenDim)
	for i := 0; i < e.HiddenDim; i++ {
		off := i * e.InterDim
		var acc float32
		for j := 0; j < e.InterDim; j++ {
			acc += e.WDown[off+j] * h[j]
		}
		out[i] = acc
	}
	return out, nil
}

// MarshalBinary encodes e into a compact little-endian binary representation
// suitable for live P2P weight shuffling across ranks.
func (e ExpertWeights) MarshalBinary() ([]byte, error) {
	if err := e.Validate(); err != nil {
		return nil, err
	}
	n := e.HiddenDim * e.InterDim
	if n > (math.MaxInt-expertBinHeader)/12 {
		return nil, fmt.Errorf("ep: expert %d binary payload overflows int", e.LogicalID)
	}
	buf := make([]byte, expertBinHeader+n*12)
	copy(buf[0:4], expertBinMagic)
	binary.LittleEndian.PutUint32(buf[4:8], expertBinVersion)
	binary.LittleEndian.PutUint32(buf[8:12], uint32(e.LogicalID))
	binary.LittleEndian.PutUint32(buf[12:16], uint32(e.HiddenDim))
	binary.LittleEndian.PutUint32(buf[16:20], uint32(e.InterDim))

	off := expertBinHeader
	for _, slice := range [][]float32{e.WGate, e.WUp, e.WDown} {
		for _, v := range slice {
			binary.LittleEndian.PutUint32(buf[off:off+4], math.Float32bits(v))
			off += 4
		}
	}
	return buf, nil
}

// UnmarshalBinary decodes binary bytes produced by [ExpertWeights.MarshalBinary].
func (e *ExpertWeights) UnmarshalBinary(data []byte) error {
	if len(data) < expertBinHeader {
		return fmt.Errorf("ep: expert binary too short (%d bytes)", len(data))
	}
	if string(data[0:4]) != expertBinMagic {
		return fmt.Errorf("ep: bad expert binary magic %q", data[0:4])
	}
	ver := binary.LittleEndian.Uint32(data[4:8])
	if ver != expertBinVersion {
		return fmt.Errorf("ep: unsupported expert binary version %d", ver)
	}
	logicalID := int(int32(binary.LittleEndian.Uint32(data[8:12])))
	hiddenDim := int(int32(binary.LittleEndian.Uint32(data[12:16])))
	interDim := int(int32(binary.LittleEndian.Uint32(data[16:20])))
	if logicalID < 0 || hiddenDim <= 0 || interDim <= 0 {
		return fmt.Errorf("ep: invalid expert header logical=%d hidden=%d inter=%d", logicalID, hiddenDim, interDim)
	}
	if interDim > math.MaxInt/hiddenDim {
		return fmt.Errorf("ep: expert header dimensions overflow int")
	}
	n := hiddenDim * interDim
	if n > (math.MaxInt-expertBinHeader)/12 {
		return fmt.Errorf("ep: expert binary size overflows int")
	}
	wantLen := expertBinHeader + n*12
	if len(data) != wantLen {
		return fmt.Errorf("ep: expert binary len %d != expected %d", len(data), wantLen)
	}

	readFloats := func(off int) ([]float32, int) {
		out := make([]float32, n)
		for i := 0; i < n; i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[off : off+4]))
			off += 4
		}
		return out, off
	}
	off := expertBinHeader
	wGate, off := readFloats(off)
	wUp, off := readFloats(off)
	wDown, _ := readFloats(off)

	*e = ExpertWeights{
		LogicalID: logicalID,
		HiddenDim: hiddenDim,
		InterDim:  interDim,
		WGate:     wGate,
		WUp:       wUp,
		WDown:     wDown,
	}
	return e.Validate()
}

// MonolithicForward computes the exact single-process EP=1 reference MoE
// forward pass using [moe.GroupedTopKRouter] and all experts in experts.
func MonolithicForward(
	tokens [][]float32,
	routerLogits [][]float32,
	topK int,
	experts map[int]ExpertWeights,
	bias []float32,
) ([][]float32, error) {
	if len(tokens) != len(routerLogits) {
		return nil, fmt.Errorf("ep: len(tokens) %d != len(routerLogits) %d", len(tokens), len(routerLogits))
	}
	if len(tokens) == 0 {
		return nil, nil
	}
	hiddenDim := len(tokens[0])
	if hiddenDim <= 0 {
		return nil, fmt.Errorf("ep: hidden dimension must be positive")
	}
	numExperts := len(routerLogits[0])
	if numExperts <= 0 {
		return nil, fmt.Errorf("ep: router logits must be non-empty")
	}
	router, err := moe.NewGroupedTopKRouter(moe.MoEConfig{
		NumRoutedExperts: numExperts,
		TopK:             topK,
		HiddenDim:        hiddenDim,
	})
	if err != nil {
		return nil, err
	}
	if len(bias) > 0 {
		if err := router.SetBiases(bias); err != nil {
			return nil, err
		}
	}

	out := make([][]float32, len(tokens))
	for t := range tokens {
		if len(tokens[t]) != hiddenDim {
			return nil, fmt.Errorf("ep: token %d len %d != %d", t, len(tokens[t]), hiddenDim)
		}
		dec, err := router.Route(routerLogits[t])
		if err != nil {
			return nil, fmt.Errorf("ep: route token %d: %w", t, err)
		}
		acc := make([]float32, hiddenDim)
		for k, expertID := range dec.SelectedExperts {
			ew, ok := experts[expertID]
			if !ok {
				return nil, fmt.Errorf("ep: missing expert %d for token %d", expertID, t)
			}
			y, err := ew.Eval(tokens[t])
			if err != nil {
				return nil, fmt.Errorf("ep: eval expert %d: %w", expertID, err)
			}
			w := dec.Weights[k]
			for d := 0; d < hiddenDim; d++ {
				acc[d] += w * y[d]
			}
		}
		out[t] = acc
	}
	return out, nil
}
