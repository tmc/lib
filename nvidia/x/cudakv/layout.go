package cudakv

import (
	"fmt"
	"math"
)

// A Codec is the encoding of one element of a KV cache.
type Codec uint8

const (
	FP32    Codec = iota + 1 // IEEE binary32
	BF16                     // bfloat16
	FP8E4M3                  // OCP FP8 E4M3, read back as code times a float32 scale
)

// Size returns the bytes one element takes, or 0 if c is not a known codec.
func (c Codec) Size() int {
	switch c {
	case FP32:
		return 4
	case BF16:
		return 2
	case FP8E4M3:
		return 1
	}
	return 0
}

func (c Codec) String() string {
	switch c {
	case FP32:
		return "fp32"
	case BF16:
		return "bf16"
	case FP8E4M3:
		return "fp8e4m3"
	}
	return fmt.Sprintf("Codec(%d)", uint8(c))
}

// A Granularity says which elements of a KV buffer share one float32 scale.
type Granularity uint8

const (
	NoScale           Granularity = iota // elements are stored as they are read
	ScalePerTensor                       // one scale for the whole buffer
	ScalePerLayerHead                    // one per slot, layer and head, across tokens
	ScalePerToken                        // one per slot, layer and token, across heads
	ScalePerTokenHead                    // one per slot, layer, token and head
)

func (g Granularity) String() string {
	switch g {
	case NoScale:
		return "none"
	case ScalePerTensor:
		return "tensor"
	case ScalePerLayerHead:
		return "layer-head"
	case ScalePerToken:
		return "token"
	case ScalePerTokenHead:
		return "token-head"
	}
	return fmt.Sprintf("Granularity(%d)", uint8(g))
}

// A Layout describes one KV buffer (the K buffer, the V buffer, or one part
// of an MLA latent cache) as a dense row-major array indexed by slot, layer,
// token, head and element within the head, outermost first. A paged pool is
// a layout whose tokens are blocks times the block size.
//
// Scales, when the codec has them, are a separate float32 array indexed by
// the coordinates the granularity keeps, in the same order: slot, layer,
// token, head. See [Layout.ScaleIndex].
type Layout struct {
	Codec Codec
	Scale Granularity

	Slots, Layers, Tokens, Heads, HeadDim int
}

// Check reports whether l is usable: a known codec, a scale granularity the
// codec allows (FP8 needs scales, the others take none), positive extents,
// and a byte size that fits in an int.
func (l Layout) Check() error {
	if l.Codec.Size() == 0 {
		return fmt.Errorf("%s: kv layout: unknown codec %v", pkgName, l.Codec)
	}
	if l.Scale > ScalePerTokenHead {
		return fmt.Errorf("%s: kv layout: unknown scale granularity %v", pkgName, l.Scale)
	}
	if (l.Codec == FP8E4M3) != (l.Scale != NoScale) {
		return fmt.Errorf("%s: kv layout: codec %v with scale granularity %v", pkgName, l.Codec, l.Scale)
	}
	n := int64(l.Codec.Size())
	for _, d := range []struct {
		name string
		n    int
	}{{"slots", l.Slots}, {"layers", l.Layers}, {"tokens", l.Tokens}, {"heads", l.Heads}, {"head dim", l.HeadDim}} {
		if d.n <= 0 {
			return fmt.Errorf("%s: kv layout: %s %d is not positive", pkgName, d.name, d.n)
		}
		if n > math.MaxInt/int64(d.n) {
			return fmt.Errorf("%s: kv layout: size overflows int", pkgName)
		}
		n *= int64(d.n)
	}
	if l.Scale != NoScale && l.Scales() > (math.MaxInt-n)/4 {
		return fmt.Errorf("%s: kv layout: size overflows int", pkgName)
	}
	return nil
}

// Strides returns the distance in elements between consecutive slots,
// layers, tokens and heads.
func (l Layout) Strides() (slot, layer, token, head int64) {
	head = int64(l.HeadDim)
	token = head * int64(l.Heads)
	layer = token * int64(l.Tokens)
	slot = layer * int64(l.Layers)
	return slot, layer, token, head
}

// Elements returns the number of elements in the buffer.
func (l Layout) Elements() int64 {
	slot, _, _, _ := l.Strides()
	return slot * int64(l.Slots)
}

// DataBytes returns the size of the buffer's elements in bytes.
func (l Layout) DataBytes() int64 {
	return l.Elements() * int64(l.Codec.Size())
}

// Scales returns the number of float32 scales the buffer has.
func (l Layout) Scales() int64 {
	sl := int64(l.Slots) * int64(l.Layers)
	switch l.Scale {
	case ScalePerTensor:
		return 1
	case ScalePerLayerHead:
		return sl * int64(l.Heads)
	case ScalePerToken:
		return sl * int64(l.Tokens)
	case ScalePerTokenHead:
		return sl * int64(l.Tokens) * int64(l.Heads)
	}
	return 0
}

// ScaleBytes returns the size of the buffer's scales in bytes.
func (l Layout) ScaleBytes() int64 {
	return l.Scales() * 4
}

// Bytes returns DataBytes plus ScaleBytes.
func (l Layout) Bytes() int64 {
	return l.DataBytes() + l.ScaleBytes()
}

// Index returns the index of the first element of the given head, which
// must lie within l.
func (l Layout) Index(slot, layer, token, head int) (int64, error) {
	if err := l.inside(slot, layer, token, head); err != nil {
		return 0, err
	}
	ss, ls, ts, hs := l.Strides()
	return int64(slot)*ss + int64(layer)*ls + int64(token)*ts + int64(head)*hs, nil
}

// ScaleIndex returns the index in the scale array of the scale for the
// given head, which must lie within l. It is an error if l has no scales.
func (l Layout) ScaleIndex(slot, layer, token, head int) (int64, error) {
	if err := l.inside(slot, layer, token, head); err != nil {
		return 0, err
	}
	sl := int64(slot)*int64(l.Layers) + int64(layer)
	switch l.Scale {
	case ScalePerTensor:
		return 0, nil
	case ScalePerLayerHead:
		return sl*int64(l.Heads) + int64(head), nil
	case ScalePerToken:
		return sl*int64(l.Tokens) + int64(token), nil
	case ScalePerTokenHead:
		return (sl*int64(l.Tokens)+int64(token))*int64(l.Heads) + int64(head), nil
	}
	return 0, fmt.Errorf("%s: kv layout: %v has no scales", pkgName, l.Codec)
}

func (l Layout) inside(slot, layer, token, head int) error {
	if slot < 0 || slot >= l.Slots || layer < 0 || layer >= l.Layers || token < 0 || token >= l.Tokens || head < 0 || head >= l.Heads {
		return fmt.Errorf("%s: kv layout: slot %d, layer %d, token %d, head %d outside %d x %d x %d x %d",
			pkgName, slot, layer, token, head, l.Slots, l.Layers, l.Tokens, l.Heads)
	}
	return nil
}

// A LatentLayout is the shape of an MLA (multi-head latent attention) cache
// entry: one compressed latent vector c_kv of LatentDim elements and one
// decoupled RoPE key k_pe of RopeDim elements per token, shared by every
// query head. There is no separate V: attention reads values from c_kv.
type LatentLayout struct {
	LatentDim, RopeDim int
}

// Layouts returns the layouts of the c_kv and k_pe buffers, each a single
// head per token, for the given codec, scale granularity and extents.
// The scale granularity applies to each buffer on its own.
func (m LatentLayout) Layouts(codec Codec, scale Granularity, slots, layers, tokens int) (latent, rope Layout, err error) {
	latent = Layout{Codec: codec, Scale: scale, Slots: slots, Layers: layers, Tokens: tokens, Heads: 1, HeadDim: m.LatentDim}
	rope = latent
	rope.HeadDim = m.RopeDim
	if err := latent.Check(); err != nil {
		return Layout{}, Layout{}, fmt.Errorf("c_kv: %w", err)
	}
	if err := rope.Check(); err != nil {
		return Layout{}, Layout{}, fmt.Errorf("k_pe: %w", err)
	}
	return latent, rope, nil
}
