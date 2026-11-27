package weighttransfer

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// UploadCleanup retains the pinned staging buffer and any pending copy when
// Upload could not confirm cleanup. Retry Close before releasing the stream
// or destination. Its methods must be called serially.
type UploadCleanup struct {
	completion uploadCompletion
	drain      func(context.Context) error
	free       func() error
}

type uploadCompletion interface {
	Wait(context.Context) error
	Close() error
}

// Close drains the pending copy before freeing staging. An error leaves the
// unconfirmed resources owned by this handle. A successful close is final.
func (u *UploadCleanup) Close() error {
	if u == nil {
		return nil
	}
	if u.completion != nil {
		if err := u.completion.Close(); err != nil {
			return fmt.Errorf("weighttransfer: drain upload: %w", err)
		}
		u.completion = nil
	}
	if u.drain != nil {
		if err := u.drain(nil); err != nil {
			return fmt.Errorf("weighttransfer: drain upload stream: %w", err)
		}
		u.drain = nil
	}
	if u.free != nil {
		if err := u.free(); err != nil {
			return fmt.Errorf("weighttransfer: free upload staging: %w", err)
		}
		u.free = nil
	}
	return nil
}

// Upload transfers a weight into an exact-length CUDA byte slice using one
// pinned staging allocation. Each copy completes before staging is reused.
// The stream must be live and outside graph capture. The caller owns dst
// and stream and must serialize their use and destruction with the upload.
// On error discard the destination; n counts only chunks confirmed by
// the transfer wait. Cancellation stops copying new chunks, then cleanup
// deliberately waits without cancellation to drain submitted work. Retain
// any returned cleanup handle and retry Close.
func (c *Checkpoint) Upload(ctx context.Context, dst cuda.Slice[byte], stream *cuda.Stream, w Weight) (n int64, cleanup *UploadCleanup, err error) {
	if stream == nil || stream.Device() == nil || dst.Ptr() == 0 {
		return 0, nil, fmt.Errorf("weighttransfer: missing CUDA stream or destination")
	}
	dev := stream.Device()
	return c.upload(ctx, int64(dst.Len()), w, stream.Synchronize, func(capacity int) ([]byte, uploadEnqueue, func() error, error) {
		host, free, err := allocUploadHost(dev, capacity)
		if err != nil {
			return nil, nil, free, err
		}
		return host.Slice(), enqueueUpload(dst, host, stream), free, nil
	})
}

func allocUploadHost(dev *cuda.Device, capacity int) (cuda.HostAllocation[byte], func() error, error) {
	var host cuda.HostAllocation[byte]
	err := dev.WithContext(func() (err error) {
		host, err = cuda.AllocHost[byte](capacity)
		return err
	})
	if host.Ptr() == 0 {
		return host, nil, err
	}
	// The allocation may succeed before restoring the previous context
	// fails. Return cleanup ownership even in that case.
	return host, func() error { return dev.WithContext(host.Close) }, err
}

func enqueueUpload(dst cuda.Slice[byte], host cuda.HostAllocation[byte], stream *cuda.Stream) uploadEnqueue {
	return func(offset, count int) (uploadCompletion, error) {
		completion, err := dst.Slice(offset, offset+count).CopyPrefixFromPinnedAsync(host, count, stream)
		if completion == nil {
			return nil, err
		}
		return completion, err
	}
}

type uploadEnqueue func(offset, count int) (uploadCompletion, error)

func (c *Checkpoint) upload(ctx context.Context, capacity int64, w Weight, drain func(context.Context) error,
	stage func(int) ([]byte, uploadEnqueue, func() error, error)) (n int64, cleanup *UploadCleanup, err error) {
	if c == nil || c.shards == nil {
		return 0, nil, fmt.Errorf("weighttransfer: missing checkpoint")
	}
	if err := ctx.Err(); err != nil {
		return 0, nil, err
	}
	src, size, err := c.checkWeight(w)
	if err != nil {
		return 0, nil, err
	}
	if capacity != size {
		return 0, nil, fmt.Errorf("weighttransfer: CUDA destination has %d bytes, weight requires %d", capacity, size)
	}
	chunk := int64(transferChunk)
	if src != w.DestinationDType {
		chunk *= 2
	}
	staging, enqueue, free, err := stage(int(min(chunk, size)))
	owner := &UploadCleanup{free: free}
	if err == nil {
		writer := &uploadWriter{ctx: ctx, staging: staging, enqueue: enqueue, drain: drain, owner: owner}
		n, err = c.transfer(ctx, writer, w, src)
	} else {
		err = fmt.Errorf("weighttransfer: allocate upload staging: %w", err)
	}
	if closeErr := owner.Close(); closeErr != nil {
		return n, owner, errors.Join(err, closeErr)
	}
	return n, nil, err
}

// CopyPrefixFromPinnedAsync registers stream cleanup until synchronization,
// even after the completion event is closed. Bound those registrations.
const uploadDrainChunks = 16

type uploadWriter struct {
	ctx     context.Context
	staging []byte
	enqueue uploadEnqueue
	drain   func(context.Context) error
	owner   *UploadCleanup
	offset  int
	queued  int
}

func (u *uploadWriter) Write(p []byte) (int, error) {
	n, err := u.writeAt(p, u.offset, u.enqueue)
	u.offset += n
	return n, err
}

func (u *uploadWriter) writeAt(p []byte, offset int, enqueue uploadEnqueue) (int, error) {
	if len(p) > len(u.staging) || u.owner.completion != nil {
		return 0, fmt.Errorf("weighttransfer: staging unavailable for %d bytes", len(p))
	}
	copy(u.staging, p)
	completion, err := enqueue(offset, len(p))
	u.owner.completion = completion
	if completion != nil {
		u.owner.drain = u.drain
	}
	if err != nil {
		return 0, err
	}
	if completion == nil {
		return 0, fmt.Errorf("weighttransfer: copy returned no completion")
	}
	if err := completion.Wait(u.ctx); err != nil {
		return 0, err
	}
	u.owner.completion = nil
	u.queued++
	if u.queued == uploadDrainChunks {
		if err := u.drain(u.ctx); err != nil {
			return len(p), fmt.Errorf("weighttransfer: drain upload stream: %w", err)
		}
		u.queued = 0
		u.owner.drain = nil
	}
	return len(p), nil
}
