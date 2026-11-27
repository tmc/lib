package weighttransfer

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// UploadConverted copies converted weights into exact-length disjoint CUDA
// byte slices using one bounded pinned staging allocation. convert receives
// equally ordered writers. It may interleave writes serially, and must not
// use the writers after returning. It must return errors normally so this
// call can drain pending copies and report any cleanup owner. It must not
// panic or terminate the goroutine. Each successful destination must have
// exactly its declared length written.
//
// The caller owns dst and stream. The stream must be live, outside graph
// capture and serialized against external work for the duration of this
// call and any cleanup retry. On any error discard the destinations.
// Pending copies are drained without cancellation. If cleanup fails,
// retain the returned owner and retry Close before releasing the stream
// or destinations.
func UploadConverted(ctx context.Context, dst []cuda.Slice[byte], stream *cuda.Stream, convert func([]io.Writer) error) (*UploadCleanup, error) {
	if ctx == nil || stream == nil || stream.Device() == nil || len(dst) == 0 || convert == nil {
		return nil, fmt.Errorf("weighttransfer: missing context, CUDA stream, destination, or converter")
	}
	sizes, err := convertedDestinations(dst)
	if err != nil {
		return nil, err
	}
	return uploadConverted(ctx, sizes, convert, stream.Synchronize, func(capacity int) ([]byte, []uploadEnqueue, func() error, error) {
		host, free, err := allocUploadHost(stream.Device(), capacity)
		if err != nil {
			return nil, nil, free, err
		}
		enqueue := make([]uploadEnqueue, len(dst))
		for i, d := range dst {
			enqueue[i] = enqueueUpload(d, host, stream)
		}
		return host.Slice(), enqueue, free, nil
	})
}

func convertedDestinations(dst []cuda.Slice[byte]) ([]int, error) {
	type span struct{ start, end uint64 }
	spans := make([]span, len(dst))
	sizes := make([]int, len(dst))
	for i, d := range dst {
		ptr, n := uint64(d.Ptr()), d.Len()
		if ptr == 0 || n <= 0 || ptr+uint64(n) < ptr {
			return nil, fmt.Errorf("weighttransfer: invalid CUDA destination %d", i)
		}
		spans[i] = span{ptr, ptr + uint64(n)}
		sizes[i] = n
	}
	slices.SortFunc(spans, func(a, b span) int {
		switch {
		case a.start < b.start:
			return -1
		case a.start > b.start:
			return 1
		default:
			return 0
		}
	})
	for i := 1; i < len(spans); i++ {
		if spans[i-1].end > spans[i].start {
			return nil, fmt.Errorf("weighttransfer: CUDA conversion destinations overlap")
		}
	}
	return sizes, nil
}

func uploadConverted(ctx context.Context, sizes []int, convert func([]io.Writer) error, drain func(context.Context) error,
	stage func(int) ([]byte, []uploadEnqueue, func() error, error)) (*UploadCleanup, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	capacity := min(slices.Max(sizes), 2*transferChunk)
	staging, enqueues, free, err := stage(capacity)
	owner := &UploadCleanup{free: free}
	if err == nil {
		if len(staging) != capacity || len(enqueues) != len(sizes) || free == nil {
			err = fmt.Errorf("weighttransfer: incomplete CUDA conversion staging")
		} else {
			err = runConvertedUpload(ctx, sizes, convert, staging, enqueues, drain, owner)
		}
	} else {
		err = fmt.Errorf("weighttransfer: allocate conversion staging: %w", err)
	}
	if closeErr := owner.Close(); closeErr != nil {
		return owner, errors.Join(err, closeErr)
	}
	return nil, err
}

func runConvertedUpload(ctx context.Context, sizes []int, convert func([]io.Writer) error, staging []byte, enqueues []uploadEnqueue,
	drain func(context.Context) error, owner *UploadCleanup) error {
	u := uploadWriter{ctx: ctx, staging: staging, drain: drain, owner: owner}
	state := convertedUpload{writer: &u}
	writers := make([]io.Writer, len(sizes))
	internal := make([]convertedWriter, len(sizes))
	for i, n := range sizes {
		internal[i] = convertedWriter{state: &state, size: n, index: i, enqueue: enqueues[i]}
		writers[i] = &internal[i]
	}
	err := convert(writers)
	state.closed = true
	if err = errors.Join(err, state.err, ctx.Err()); err != nil {
		return err
	}
	for i, w := range internal {
		if w.offset != w.size {
			return fmt.Errorf("weighttransfer: CUDA conversion destination %d received %d of %d bytes", i, w.offset, w.size)
		}
	}
	return nil
}

type convertedUpload struct {
	writer *uploadWriter
	closed bool
	err    error
}

type convertedWriter struct {
	state               *convertedUpload
	size, index, offset int
	enqueue             uploadEnqueue
}

func (w *convertedWriter) Write(p []byte) (int, error) {
	s := w.state
	if s.closed {
		return 0, fmt.Errorf("weighttransfer: CUDA conversion writer is closed")
	}
	if s.err != nil {
		return 0, s.err
	}
	if len(p) > w.size-w.offset {
		s.err = fmt.Errorf("weighttransfer: CUDA conversion destination %d exceeds its %d-byte extent", w.index, w.size)
		return 0, s.err
	}
	var confirmed int
	for len(p) != 0 {
		if err := s.writer.ctx.Err(); err != nil {
			s.err = err
			return confirmed, err
		}
		chunk := min(len(p), len(s.writer.staging))
		n, err := s.writer.writeAt(p[:chunk], w.offset, w.enqueue)
		w.offset += n
		confirmed += n
		if err != nil {
			s.err = err
			return confirmed, err
		}
		p = p[chunk:]
	}
	return confirmed, nil
}
