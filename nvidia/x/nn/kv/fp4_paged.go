// SPDX-License-Identifier: Apache-2.0

package kv

import (
	_ "embed"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/kvquant"
)

//go:embed fp4_paged.cu
var fp4PagedSource string

const fp4HeadDim = 128

// FP4PagedLayout describes a fixed-size physical FP4 page pool. Each page
// holds PageSize rows for one attention head of dimension 128. Each row
// stores packed keys then packed values, with corresponding per-block scale
// bytes in a separate allocation.
type FP4PagedLayout struct {
	Format    kvquant.Format
	PageSize  int
	PageCount int
}

// Bytes returns the exact payload and scale allocation sizes in bytes.
func (l FP4PagedLayout) Bytes() (packed, scales int, err error) {
	block := l.Format.BlockSize()
	if block == 0 {
		return 0, 0, fmt.Errorf("kv: invalid FP4 format %v", l.Format)
	}
	maxRows := min(math.MaxInt32, math.MaxInt/fp4HeadDim)
	if l.PageSize <= 0 || l.PageCount <= 0 || l.PageSize > maxRows/l.PageCount {
		return 0, 0, fmt.Errorf("kv: invalid FP4 page pool %d × %d", l.PageCount, l.PageSize)
	}
	rows := l.PageCount * l.PageSize
	return rows * fp4HeadDim, rows * (2 * fp4HeadDim / block), nil
}

// FP4PagedKernels binds append and decode kernels to a Blackwell (sm_100+)
// device and layout. A caller owns the cache and sequencing of reads and writes.
type FP4PagedKernels struct {
	layout  FP4PagedLayout
	module  *cuda.Module
	append  *cuda.Kernel
	decode  *cuda.Kernel
	partial *cuda.Kernel
	merge   *cuda.Kernel
	gated   *cuda.Kernel
}

// NewFP4PagedKernels compiles the native kernel pair using NVRTC.
func NewFP4PagedKernels(dev *cuda.Device, l FP4PagedLayout) (*FP4PagedKernels, error) {
	if _, _, err := l.Bytes(); err != nil {
		return nil, err
	}
	if dev == nil {
		return nil, errors.New("kv: missing FP4 device")
	}
	sm, err := dev.SM()
	if err != nil {
		return nil, fmt.Errorf("kv: query FP4 device: %w", err)
	}
	target, err := fp4PagedTarget(sm)
	if err != nil {
		return nil, err
	}
	program, err := nvrtc.Compile(fp4PagedSource, nvrtc.WithName("fp4_paged.cu"), nvrtc.WithPhysicalArchTarget(target))
	if err != nil {
		return nil, fmt.Errorf("kv: compile paged FP4: %w", err)
	}
	module, err := program.LoadModule(dev)
	if err != nil {
		return nil, fmt.Errorf("kv: load paged FP4: %w", err)
	}
	suffix := "NVFP4"
	if l.Format == kvquant.MXFP4 {
		suffix = "MXFP4"
	}
	k := &FP4PagedKernels{layout: l, module: module}
	k.append, err = module.Function("AppendPaged" + suffix)
	if err == nil {
		k.decode, err = module.Function("DecodePaged" + suffix)
	}
	if err == nil {
		k.partial, err = module.Function("DecodePartialPaged" + suffix)
	}
	if err == nil {
		k.merge, err = module.Function("MergePagedFP4")
	}
	if err == nil {
		k.gated, err = module.Function("DecodeGated" + suffix)
	}
	if err != nil {
		if closeErr := module.Close(); closeErr != nil {
			// Retain the module owner so callers can retry cleanup.
			return k, errors.Join(err, closeErr)
		}
		return nil, err
	}
	return k, nil
}

// fp4PagedTarget validates sm for the Blackwell FP4 conversion instructions
// (cvt.rn.satfinite.e2m1x2.f32) used by fp4_paged.cu and returns the
// architecture-accelerated NVRTC physical target.
func fp4PagedTarget(sm cuda.SM) (string, error) {
	if !sm.AtLeast(10, 0) {
		return "", fmt.Errorf("kv: paged FP4 requires sm_100a or newer, got %s: %w", sm, cuda.ErrUnsupported)
	}
	return sm.ArchAccelerated().Target(), nil
}

// Close releases the kernel module. The caller must finish work using the
// module before closing it.
func (k *FP4PagedKernels) Close() error {
	if k == nil || k.module == nil {
		return nil
	}
	return k.module.Close()
}

func (l FP4PagedLayout) checkCache(packed, scales cuda.Slice[byte]) error {
	packedBytes, scaleBytes, err := l.Bytes()
	if err != nil {
		return err
	}
	if packed.Len() != packedBytes || scales.Len() != scaleBytes || packed.Ptr()%16 != 0 {
		return fmt.Errorf("kv: FP4 cache requires %d packed bytes (16-byte aligned) and %d scale bytes", packedBytes, scaleBytes)
	}
	return nil
}

// Append quantizes and stores finite [row, key/value, 128] source values.
// rows names distinct, in-range physical rows in the pool. The GPU does
// not write entries for invalid row IDs. Source and destinations must be
// disjoint. The launch is asynchronous.
func (k *FP4PagedKernels) Append(stream *cuda.Stream, packed, scales cuda.Slice[byte], rows cuda.Slice[int32], source cuda.Slice[float32]) error {
	if k == nil || k.append == nil {
		return errors.New("kv: missing paged FP4 append kernel")
	}
	if err := k.layout.checkCache(packed, scales); err != nil {
		return err
	}
	n := rows.Len()
	if n <= 0 || n > min(math.MaxInt32/2, math.MaxInt/(2*fp4HeadDim)) || source.Len() != n*2*fp4HeadDim {
		return fmt.Errorf("kv: invalid FP4 append shape for %d rows", n)
	}
	capacity := k.layout.PageCount * k.layout.PageSize
	return k.append.Grid(uint32(2*n), 1, 1).Block(128, 1, 1).On(stream).
		Launch(source, rows, packed, scales, int32(n), int32(capacity))
}

// Decode runs one query per head. Queries and output are flattened
// [query, 128] slices. pages contains [query, ceil(tokens/PageSize)] physical
// page IDs. An invalid page ID produces NaNs for the affected query. The
// cache must have been initialized by Append, or with equivalent finite
// FP4 blocks, and output must not overlap the inputs. The launch is
// asynchronous.
func (k *FP4PagedKernels) Decode(stream *cuda.Stream, packed, scales cuda.Slice[byte], pages cuda.Slice[int32], queries, output cuda.Slice[float32], tokens int) error {
	return k.decodeWithParts(stream, packed, scales, pages, queries, output, cuda.Slice[float32]{}, tokens, 1)
}

// DecodeSplit partitions each query across independent CUDA blocks and merges
// their softmax states. scratch must be disjoint from all inputs and output.
// See FP4DecodeScratch for the workspace size.
func (k *FP4PagedKernels) DecodeSplit(stream *cuda.Stream, packed, scales cuda.Slice[byte], pages cuda.Slice[int32], queries, output, scratch cuda.Slice[float32], tokens, parts int) error {
	return k.decodeWithParts(stream, packed, scales, pages, queries, output, scratch, tokens, parts)
}

// FP4DecodeScratch returns the required float32 workspace for split decode.
func FP4DecodeScratch(queries, parts int) (int, error) {
	if queries <= 0 || parts < 1 || parts > 16 || queries > math.MaxInt/(parts*(fp4HeadDim+2)) {
		return 0, fmt.Errorf("kv: invalid FP4 split shape %d × %d", queries, parts)
	}
	if parts == 1 {
		return 0, nil
	}
	return queries * parts * (fp4HeadDim + 2), nil
}

func (k *FP4PagedKernels) decodeWithParts(stream *cuda.Stream, packed, scales cuda.Slice[byte], pages cuda.Slice[int32], queries, output, scratch cuda.Slice[float32], tokens, parts int) error {
	if k == nil || k.decode == nil {
		return errors.New("kv: missing paged FP4 decode kernel")
	}
	if err := k.layout.checkCache(packed, scales); err != nil {
		return err
	}
	pageSize := k.layout.PageSize
	if tokens <= 0 || tokens > k.layout.PageCount*pageSize {
		return fmt.Errorf("kv: invalid FP4 context length %d", tokens)
	}
	n := queries.Len() / fp4HeadDim
	pagesPerQuery := 1 + (tokens-1)/pageSize
	if n <= 0 || n > math.MaxInt32 || n > math.MaxInt/pagesPerQuery ||
		queries.Len()%fp4HeadDim != 0 || output.Len() != queries.Len() || pages.Len() != n*pagesPerQuery {
		return fmt.Errorf("kv: invalid FP4 decode shape for %d queries and %d tokens", n, tokens)
	}
	workspace, err := FP4DecodeScratch(n, parts)
	if err != nil {
		return err
	}
	if parts > pagesPerQuery || scratch.Len() != workspace {
		return fmt.Errorf("kv: FP4 split requires at least %d pages and %d scratch elements", parts, workspace)
	}
	if parts == 1 {
		return k.decode.Grid(uint32(n), 1, 1).Block(128, 1, 1).On(stream).
			Launch(queries, packed, scales, pages, output, int32(tokens), int32(pageSize), int32(pagesPerQuery), int32(k.layout.PageCount))
	}
	if err := k.partial.Grid(uint32(n), uint32(parts), 1).Block(128, 1, 1).On(stream).
		Launch(queries, packed, scales, pages, scratch, int32(tokens), int32(pageSize), int32(pagesPerQuery), int32(k.layout.PageCount)); err != nil {
		return err
	}
	return k.merge.Grid(uint32(n), 1, 1).Block(128, 1, 1).On(stream).Launch(scratch, output, int32(parts))
}

// FP4GatedView describes the contiguous 256-wide KV serving view. A page
// consists of two 128-wide rows for one token and KV head. Pages are ordered
// by slot, attention layer, KV head, then token.
type FP4GatedView struct {
	Slots, Layers, KVHeads, MaxSequence int
}

// Layout returns the two-row physical page layout for the serving view.
func (v FP4GatedView) Layout(format kvquant.Format) (FP4PagedLayout, error) {
	pages := 1
	for _, n := range []int{v.Slots, v.Layers, v.KVHeads, v.MaxSequence} {
		if n <= 0 || n > math.MaxInt32/pages/2 {
			return FP4PagedLayout{}, errors.New("kv: invalid FP4 serving cache shape")
		}
		pages *= n
	}
	layout := FP4PagedLayout{Format: format, PageSize: 2, PageCount: pages}
	_, _, err := layout.Bytes()
	return layout, err
}

// DecodeGated runs one 256-wide query per attention head and applies sigmoid
// gating. The caller supplies nonaliasing contiguous inputs and output.
// Slots and positions must identify populated prefixes within the view.
// Out-of-range entries write NaNs for the affected queries.
func (k *FP4PagedKernels) DecodeGated(stream *cuda.Stream, packed, scales cuda.Slice[byte],
	slots, positions cuda.Slice[int32], query, gate, output cuda.Slice[float32],
	v FP4GatedView, layer, queryHeads int) error {
	if k == nil || k.gated == nil {
		return errors.New("kv: missing gated FP4 kernel")
	}
	layout, err := v.Layout(k.layout.Format)
	if err != nil || layout != k.layout {
		return errors.New("kv: FP4 kernel does not match serving cache layout")
	}
	if err := k.layout.checkCache(packed, scales); err != nil {
		return err
	}
	batch := slots.Len()
	if batch == 0 || batch > min(v.Slots, 65535) || positions.Len() != batch ||
		layer < 0 || layer >= v.Layers || queryHeads <= 0 || queryHeads%v.KVHeads != 0 ||
		queryHeads > min(math.MaxInt32, math.MaxInt/batch/256) ||
		query.Len() != batch*queryHeads*256 || gate.Len() != query.Len() || output.Len() != query.Len() {
		return errors.New("kv: invalid gated FP4 decode shape")
	}
	return k.gated.Grid(uint32(queryHeads), uint32(batch), 1).Block(128, 1, 1).On(stream).
		Launch(query, gate, packed, scales, slots, positions, output,
			int32(queryHeads), int32(v.KVHeads), int32(v.Layers), int32(layer), int32(v.MaxSequence), int32(v.Slots))
}
