package weighttransfer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

type uploadTestCompletion struct {
	wait  func(context.Context) error
	close func() error
}

func (c uploadTestCompletion) Wait(ctx context.Context) error { return c.wait(ctx) }
func (c uploadTestCompletion) Close() error                   { return c.close() }

func TestUploadOrderedStaging(t *testing.T) {
	dir, index, shards, x := fixture(t)
	c, err := Open(dir, index, sha256.Sum256(index), shards)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	w := Weight{"widen_bf16", safetensors.F32, []int{2, 32769}, []Tensor{x["bf"]}}
	var want bytes.Buffer
	size, err := c.Transfer(t.Context(), &want, w)
	if err != nil {
		t.Fatal(err)
	}

	dst := make([]byte, size)
	count, allocations, frees := 0, 0, 0
	pending := false
	stage := func(n int) ([]byte, uploadEnqueue, func() error, error) {
		allocations++
		if n != 128<<10 {
			t.Fatalf("staging allocated %d bytes", n)
		}
		staging := make([]byte, n)
		enqueue := func(offset, length int) (uploadCompletion, error) {
			if pending || offset != count || length > n || length <= 0 {
				t.Fatalf("unsafe staged range offset=%d length=%d while offset=%d pending=%v", offset, length, count, pending)
			}
			pending = true
			return uploadTestCompletion{
				wait: func(context.Context) error {
					copy(dst[offset:offset+length], staging[:length])
					pending = false
					count += length
					return nil
				},
				close: func() error {
					t.Fatal("completed upload still owned a copy")
					return nil
				},
			}, nil
		}
		return staging, enqueue, func() error {
			if pending {
				t.Fatal("staging freed before copy completed")
			}
			frees++
			return nil
		}, nil
	}
	if n, owner, err := c.upload(t.Context(), size-1, w, stage); n != 0 || owner != nil || err == nil || allocations != 0 {
		t.Fatalf("wrong extent: n=%d owner=%v err=%v allocations=%d", n, owner, err, allocations)
	}
	if n, owner, err := c.upload(t.Context(), size, w, stage); n != size || owner != nil || err != nil {
		t.Fatalf("upload n=%d owner=%v err=%v", n, owner, err)
	}
	if allocations != 1 || frees != 1 || count != int(size) || !bytes.Equal(dst, want.Bytes()) {
		t.Fatalf("bad upload: allocations=%d frees=%d bytes=%d", allocations, frees, count)
	}
}

func TestUploadRetainsOnUnconfirmedDrain(t *testing.T) {
	dir, index, shards, x := fixture(t)
	c, err := Open(dir, index, sha256.Sum256(index), shards)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	w := Weight{"widen_bf16", safetensors.F32, []int{2, 32769}, []Tensor{x["bf"]}}

	enqueueErr := errors.New("enqueue failed after possible submission")
	drainErr := errors.New("drain unconfirmed")
	freeErr := errors.New("free unconfirmed")
	for _, failWait := range []bool{false, true} {
		t.Run(fmt.Sprintf("wait_failure=%t", failWait), func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			copies, drains, frees := 0, 0, 0
			stage := func(n int) ([]byte, uploadEnqueue, func() error, error) {
				enqueue := func(off, _ int) (uploadCompletion, error) {
					copies++
					c := uploadTestCompletion{
						wait: func(ctx context.Context) error {
							if off != 0 {
								return ctx.Err()
							}
							return nil
						},
						close: func() error {
							drains++
							if drains == 1 {
								return drainErr
							}
							return nil
						},
					}
					if off != 0 {
						if failWait {
							cancel()
							return c, nil
						}
						return c, enqueueErr
					}
					return c, nil
				}
				return make([]byte, n), enqueue, func() error {
					frees++
					if frees == 1 {
						return freeErr
					}
					return nil
				}, nil
			}
			n, owner, err := c.upload(ctx, 4*65538, w, stage)
			cause := enqueueErr
			if failWait {
				cause = context.Canceled
			}
			if n != 128<<10 || owner == nil || !errors.Is(err, cause) || !errors.Is(err, drainErr) ||
				copies != 2 || drains != 1 || frees != 0 {
				t.Fatalf("partial upload: n=%d owner=%v err=%v copies=%d drains=%d frees=%d", n, owner, err, copies, drains, frees)
			}
			if err := owner.Close(); !errors.Is(err, freeErr) || drains != 2 || frees != 1 {
				t.Fatalf("retry: err=%v drains=%d frees=%d", err, drains, frees)
			}
			if err := owner.Close(); err != nil || drains != 2 || frees != 2 {
				t.Fatalf("second retry: err=%v drains=%d frees=%d", err, drains, frees)
			}
			if err := owner.Close(); err != nil || drains != 2 || frees != 2 {
				t.Fatalf("final close: err=%v drains=%d frees=%d", err, drains, frees)
			}
		})
	}
}

func ExampleCheckpoint_Upload() {
	var c Checkpoint
	var dst cuda.Slice[byte]
	_, _, err := c.Upload(context.Background(), dst, nil, Weight{})
	fmt.Println(err)
	// Output: weighttransfer: missing CUDA stream or destination
}

func ExampleUploadCleanup_Close() {
	var owner *UploadCleanup
	fmt.Println(owner.Close())
	// Output: <nil>
}
