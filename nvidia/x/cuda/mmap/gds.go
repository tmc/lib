package mmap

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// BatchRead describes one file-to-device transfer in a [BatchFileDevice] submit.
type BatchRead struct {
	File DeviceFile
	Off  int64
	Len  int64
	Dst  int64
}

// BatchFileDevice is an optional [FileDevice] extension backed by
// cuFileBatchIOSetUp and BatchHandle.IOSubmit on Linux.
type BatchFileDevice interface {
	FileDevice
	ReadBatch(ctx context.Context, ops []BatchRead) error
}

// ProbeGDS inspects cuFile driver properties and P2P flags without moving data.
// It returns [cuda.ErrUnsupported] on non-Linux or when cuFile reports no direct
// GDS path, and [cuda.ErrHardwarePending] when libcufile cannot be opened or
// queried on Linux.
func ProbeGDS() (Transport, error) {
	return probeGDS()
}

func probeGDSResult(t Transport, openErr error) (Transport, error) {
	if openErr != nil {
		return t, fmt.Errorf("mmap: probe cuFile GDS: %v: %w", openErr, cuda.ErrHardwarePending)
	}
	if !t.DirectPossible {
		return t, fmt.Errorf("mmap: cuFile reports no direct GDS path (%s): %w", t.Detail, cuda.ErrUnsupported)
	}
	return t, nil
}

func loadCuFileBatch(ctx context.Context, bfd BatchFileDevice, ranges []Range, opt Options, files map[string]DeviceFile) error {
	left := make([]int64, len(ranges))
	for i, r := range ranges {
		left[i] = r.Len
	}
	nextProgress := 0
	reportProgress := func() {
		for nextProgress < len(ranges) && left[nextProgress] == 0 {
			if opt.Progress != nil {
				opt.Progress(nextProgress, ranges[nextProgress])
			}
			nextProgress++
		}
	}
	reportProgress()

	type pendingOp struct {
		ri int
		op BatchRead
	}
	batch := make([]BatchRead, 0, opt.BatchSize)
	pending := make([]pendingOp, 0, opt.BatchSize)

	flush := func() error {
		if len(batch) == 0 {
			return nil
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := bfd.ReadBatch(ctx, batch); err != nil {
			return err
		}
		for _, p := range pending {
			left[p.ri] -= p.op.Len
		}
		reportProgress()
		batch = batch[:0]
		pending = pending[:0]
		return nil
	}

	chunkLimit := int64(cuFileChunk)
	if opt.Chunk > 0 && int64(opt.Chunk) < chunkLimit {
		chunkLimit = int64(opt.Chunk)
	}

	for i, r := range ranges {
		if r.Len == 0 {
			continue
		}
		f := files[r.File]
		if f == nil {
			var err error
			f, err = bfd.OpenFile(r.File)
			if err != nil {
				return fmt.Errorf("%s: open %s: %w", label(i, r), r.File, err)
			}
			files[r.File] = f
		}
		for done := int64(0); done < r.Len; {
			if err := ctx.Err(); err != nil {
				return err
			}
			want := min(r.Len-done, chunkLimit)
			op := BatchRead{
				File: f,
				Off:  r.Offset + done,
				Len:  want,
				Dst:  r.Dst + done,
			}
			batch = append(batch, op)
			pending = append(pending, pendingOp{ri: i, op: op})
			done += want
			if len(batch) >= opt.BatchSize {
				if err := flush(); err != nil {
					return err
				}
			}
		}
	}
	return flush()
}
