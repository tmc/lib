// Package weighttransfer transfers independently pinned safetensors weights.
package weighttransfer

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

const transferChunk = 64 << 10

// Checkpoint holds verified checkpoint shards open. Construct it with Open.
type Checkpoint struct {
	shards *safetensors.Sharded
}

// Open checks the supplied index bytes and opens every shard under its
// expected SHA-256 digest. Obtain both pins from a trusted manifest.
// Shards must be immutable until Close.
func Open(dir string, index []byte, indexSHA [sha256.Size]byte, shardSHA map[string][sha256.Size]byte) (*Checkpoint, error) {
	if got := sha256.Sum256(index); got != indexSHA {
		return nil, fmt.Errorf("weighttransfer: index SHA-256 mismatch: got %x, want %x", got, indexSHA)
	}
	shards, err := safetensors.OpenVerifiedShardedIndex(dir, index, shardSHA)
	if err != nil {
		return nil, err
	}
	return &Checkpoint{shards: shards}, nil
}

// Close releases the retained shard descriptors. It must not race Transfer.
func (c *Checkpoint) Close() error {
	return c.shards.Close()
}

// Tensor describes an exact tensor extent from the reviewed checkpoint
// inventory. Offset is relative to the shard's data section.
type Tensor struct {
	Name, Shard string
	DType       safetensors.Dtype
	Shape       []int
	Offset      int64
	Size        int64
}

// Weight describes one destination buffer and the reviewed source tensors
// in transfer order. For one tensor the shape must match DestinationShape.
// Several tensors must provide all slices of the first axis in order.
// Encoding is one of "bf16", "f32", "widen_bf16", or "widen_f16".
type Weight struct {
	Encoding         string
	DestinationDType safetensors.Dtype
	DestinationShape []int
	Tensors          []Tensor
}

// Transfer writes a bound weight to dst in little-endian order. It checks
// every source binding before writing and uses bounded scratch space.
// On an I/O error or cancellation, n counts the bytes already written.
// The caller must discard a partially populated destination on error.
func (c *Checkpoint) Transfer(ctx context.Context, dst io.Writer, w Weight) (n int64, err error) {
	if c == nil || c.shards == nil || dst == nil {
		return 0, fmt.Errorf("weighttransfer: missing checkpoint or destination")
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	source, _, err := c.checkWeight(w)
	if err != nil {
		return 0, err
	}

	return c.transfer(ctx, dst, w, source)
}

func (c *Checkpoint) transfer(ctx context.Context, dst io.Writer, w Weight, source safetensors.Dtype) (n int64, err error) {
	buffer := make([]byte, transferChunk)
	widen := source != w.DestinationDType
	decode := safetensors.BFloat16ToFloat32
	if source == safetensors.F16 {
		decode = safetensors.Float16ToFloat32
	}
	var output []byte
	if widen {
		output = make([]byte, 2*transferChunk)
	}
	for _, t := range w.Tensors {
		reader, err := c.shards.TensorReader(t.Name)
		if err != nil {
			return n, err
		}
		for remaining := reader.Size(); remaining > 0; {
			if err := ctx.Err(); err != nil {
				return n, err
			}
			input := buffer[:min(int64(len(buffer)), remaining)]
			if _, err := io.ReadFull(reader, input); err != nil {
				return n, fmt.Errorf("weighttransfer: read tensor %q: %w", t.Name, err)
			}
			data := input
			if widen {
				data = output[:2*len(input)]
				for i := 0; i < len(input)/2; i++ {
					bits := binary.LittleEndian.Uint16(input[2*i:])
					binary.LittleEndian.PutUint32(data[4*i:], math.Float32bits(decode(bits)))
				}
			}
			wrote, err := dst.Write(data)
			if wrote < 0 || wrote > len(data) {
				return n, fmt.Errorf("weighttransfer: destination reported invalid write count %d", wrote)
			}
			n += int64(wrote)
			if err != nil {
				return n, fmt.Errorf("weighttransfer: write tensor %q: %w", t.Name, err)
			}
			if wrote != len(data) {
				return n, fmt.Errorf("weighttransfer: write tensor %q: %w", t.Name, io.ErrShortWrite)
			}
			remaining -= int64(len(input))
		}
	}
	return n, nil
}

// ValidateWeight checks a weight's exact metadata against the open
// verified shards and returns its decoded byte length. It does not
// read tensor payloads, decode values or allocate a destination.
func (c *Checkpoint) ValidateWeight(w Weight) (int64, error) {
	if c == nil || c.shards == nil {
		return 0, fmt.Errorf("weighttransfer: missing checkpoint")
	}
	_, size, err := c.checkWeight(w)
	return size, err
}

func (c *Checkpoint) checkWeight(w Weight) (source safetensors.Dtype, size int64, err error) {
	var src, dst safetensors.Dtype
	switch w.Encoding {
	case "bf16":
		src, dst = safetensors.BF16, safetensors.BF16
	case "f32":
		src, dst = safetensors.F32, safetensors.F32
	case "widen_bf16":
		src, dst = safetensors.BF16, safetensors.F32
	case "widen_f16":
		src, dst = safetensors.F16, safetensors.F32
	default:
		return "", 0, fmt.Errorf("weighttransfer: unsupported weight encoding %q", w.Encoding)
	}
	if w.DestinationDType != dst || len(w.DestinationShape) == 0 || len(w.Tensors) == 0 {
		return "", 0, fmt.Errorf("weighttransfer: incompatible destination dtype or shape")
	}
	bytes := int64(dst.Size())
	for _, extent := range w.DestinationShape {
		if extent <= 0 || bytes > math.MaxInt64/int64(extent) {
			return "", 0, fmt.Errorf("weighttransfer: invalid destination extent")
		}
		bytes *= int64(extent)
	}
	shape := w.DestinationShape
	if len(w.Tensors) > 1 {
		if len(shape) < 2 || len(w.Tensors) != shape[0] {
			return "", 0, fmt.Errorf("weighttransfer: expected one tensor or all first-axis slices")
		}
		shape = shape[1:]
	}
	seen := make(map[string]bool, len(w.Tensors))
	for _, t := range w.Tensors {
		if seen[t.Name] {
			return "", 0, fmt.Errorf("weighttransfer: repeated tensor %q", t.Name)
		}
		seen[t.Name] = true
		info, ok := c.shards.Info(t.Name)
		if !ok || c.shards.Shard[t.Name] != t.Shard || src != t.DType || src != info.Dtype ||
			!slices.Equal(shape, t.Shape) || !slices.Equal(shape, info.Shape) ||
			t.Offset != info.Offset || t.Size != info.Size {
			return "", 0, fmt.Errorf("weighttransfer: tensor %q does not match declared binding", t.Name)
		}
	}
	return src, bytes, nil
}
