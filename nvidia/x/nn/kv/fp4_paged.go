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

// FP4PagedKernels binds append and decode kernels to an sm_121a device and
// layout. A caller owns the cache and sequencing of reads and writes.
type FP4PagedKernels struct {
	layout FP4PagedLayout
	module *cuda.Module
	append *cuda.Kernel
	decode *cuda.Kernel
}

// NewFP4PagedKernels compiles the native kernel pair using NVRTC.
func NewFP4PagedKernels(dev *cuda.Device, l FP4PagedLayout) (*FP4PagedKernels, error) {
	if _, _, err := l.Bytes(); err != nil {
		return nil, err
	}
	if dev == nil {
		return nil, errors.New("kv: missing FP4 device")
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("kv: query FP4 device: %w", err)
	}
	if major != 12 || minor != 1 {
		return nil, fmt.Errorf("kv: paged FP4 requires sm_121a, got %d.%d", major, minor)
	}
	program, err := nvrtc.Compile(fp4PagedSource, nvrtc.WithName("fp4_paged.cu"), nvrtc.WithPhysicalArchTarget("sm_121a"))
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
	if err != nil {
		if closeErr := module.Close(); closeErr != nil {
			// Retain the module owner so callers can retry cleanup.
			return k, errors.Join(err, closeErr)
		}
		return nil, err
	}
	return k, nil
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
	return k.decode.Grid(uint32(n), 1, 1).Block(128, 1, 1).On(stream).
		Launch(queries, packed, scales, pages, output, int32(tokens), int32(pageSize), int32(pagesPerQuery), int32(k.layout.PageCount))
}
