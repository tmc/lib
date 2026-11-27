package weighttransfer

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestUploadConvertedInterleavesAndBounds(t *testing.T) {
	const size = 2*transferChunk + 5
	data := []byte("scale payload")
	want := bytes.Repeat([]byte{0x5a}, size)
	dst := [][]byte{make([]byte, size), make([]byte, len(data))}
	allocs, drains, frees := 0, 0, 0
	var retained io.Writer
	cleanup, err := uploadConverted(t.Context(), []int{size, len(data)}, func(ws []io.Writer) error {
		retained = ws[0]
		if _, err := ws[0].Write(want[:2]); err != nil {
			return err
		}
		if _, err := ws[1].Write(data); err != nil {
			return err
		}
		_, err := ws[0].Write(want[2:])
		return err
	}, func(ctx context.Context) error {
		drains++
		if ctx != nil {
			t.Fatal("expected only a final drain")
		}
		return nil
	}, func(n int) ([]byte, []uploadEnqueue, func() error, error) {
		allocs++
		if n != 2*transferChunk {
			t.Fatalf("staging capacity = %d", n)
		}
		stage := make([]byte, n)
		var enqueues []uploadEnqueue
		for _, d := range dst {
			enqueues = append(enqueues, func(off, count int) (uploadCompletion, error) {
				return uploadTestCompletion{wait: func(context.Context) error {
					copy(d[off:off+count], stage[:count])
					return nil
				}}, nil
			})
		}
		return stage, enqueues, func() error {
			frees++
			if drains != 1 {
				t.Fatal("freed staging before final drain")
			}
			return nil
		}, nil
	})
	if cleanup != nil || err != nil || allocs != 1 || drains != 1 || frees != 1 || !bytes.Equal(dst[0], want) || !bytes.Equal(dst[1], data) {
		t.Fatalf("cleanup=%v err=%v allocs=%d drains=%d frees=%d", cleanup, err, allocs, drains, frees)
	}
	if _, err := retained.Write([]byte{1}); err == nil {
		t.Fatal("retained converter writer remained usable")
	}
}

func TestUploadConvertedRequiresExactExtents(t *testing.T) {
	for _, length := range []int{3, 5} {
		t.Run(fmt.Sprint(length), func(t *testing.T) {
			copies := 0
			cleanup, err := uploadConverted(t.Context(), []int{4}, func(ws []io.Writer) error {
				// Deliberately ignore the writer error. A converter cannot
				// hide an overrun by returning success.
				_, _ = ws[0].Write(make([]byte, length))
				return nil
			}, func(context.Context) error { return nil }, func(n int) ([]byte, []uploadEnqueue, func() error, error) {
				enq := func(_, _ int) (uploadCompletion, error) {
					copies++
					return uploadTestCompletion{wait: func(context.Context) error { return nil }}, nil
				}
				return make([]byte, n), []uploadEnqueue{enq}, func() error { return nil }, nil
			})
			if cleanup != nil || err == nil || length > 4 && copies != 0 || length < 4 && copies != 1 {
				t.Fatalf("cleanup=%v err=%v copies=%d", cleanup, err, copies)
			}
		})
	}
}

func TestUploadConvertedPreservesFailedCopy(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	unconfirmed := errors.New("failed to drain")
	var calls []string
	cleanup, err := uploadConverted(ctx, []int{1, 2}, func(ws []io.Writer) error {
		if _, err := ws[0].Write([]byte{42}); err != nil {
			return err
		}
		_, err := ws[1].Write([]byte{43, 44})
		return err
	}, func(ctx context.Context) error {
		if ctx != nil {
			t.Fatal("cleanup tried to use canceled context")
		}
		calls = append(calls, "stream")
		return nil
	}, func(n int) ([]byte, []uploadEnqueue, func() error, error) {
		wait := func(context.Context) error { calls = append(calls, "first"); return nil }
		first := func(int, int) (uploadCompletion, error) { return uploadTestCompletion{wait: wait}, nil }
		retried := false
		second := func(int, int) (uploadCompletion, error) {
			return uploadTestCompletion{wait: func(ctx context.Context) error { cancel(); return ctx.Err() },
				close: func() error {
					calls = append(calls, "pending")
					if !retried {
						retried = true
						return unconfirmed
					}
					return nil
				}}, nil
		}
		return make([]byte, n), []uploadEnqueue{first, second}, func() error { calls = append(calls, "free"); return nil }, nil
	})
	if cleanup == nil || !errors.Is(err, context.Canceled) || !errors.Is(err, unconfirmed) || fmt.Sprint(calls) != "[first pending]" {
		t.Fatalf("cleanup=%v err=%v calls=%v", cleanup, err, calls)
	}
	if err := cleanup.Close(); err != nil || fmt.Sprint(calls) != "[first pending pending stream free]" {
		t.Fatalf("cleanup retry err=%v calls=%v", err, calls)
	}
}

func ExampleUploadConverted() {
	_, err := UploadConverted(context.Background(), []cuda.Slice[byte]{}, nil, nil)
	fmt.Println(err)
	// Output: weighttransfer: missing context, CUDA stream, destination, or converter
}
