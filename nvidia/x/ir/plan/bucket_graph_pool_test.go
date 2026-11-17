package plan_test

import (
	"errors"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
	"reflect"
	"sync"
	"testing"
)

func TestBucketGraphSpecValidate(t *testing.T) {
	tests := []struct {
		name    string
		spec    cudaplan.BucketGraphSpec
		wantErr bool
	}{
		{
			name: "valid spec",
			spec: cudaplan.BucketGraphSpec{
				Bucket:         "decode_1",
				ArtifactDigest: "sha256:abc123",
				MaxTokens:      1,
				HiddenDim:      2048,
				VocabSize:      128256,
			},
			wantErr: false,
		},
		{
			name: "empty bucket",
			spec: cudaplan.BucketGraphSpec{
				Bucket:         "   ",
				ArtifactDigest: "sha256:abc123",
				MaxTokens:      1,
				HiddenDim:      2048,
				VocabSize:      128256,
			},
			wantErr: true,
		},
		{
			name: "empty digest",
			spec: cudaplan.BucketGraphSpec{
				Bucket:         "decode_1",
				ArtifactDigest: "",
				MaxTokens:      1,
				HiddenDim:      2048,
				VocabSize:      128256,
			},
			wantErr: true,
		},
		{
			name: "non-positive max tokens",
			spec: cudaplan.BucketGraphSpec{
				Bucket:         "decode_1",
				ArtifactDigest: "sha256:abc123",
				MaxTokens:      0,
				HiddenDim:      2048,
				VocabSize:      128256,
			},
			wantErr: true,
		},
		{
			name: "non-positive hidden dim",
			spec: cudaplan.BucketGraphSpec{
				Bucket:         "decode_1",
				ArtifactDigest: "sha256:abc123",
				MaxTokens:      1,
				HiddenDim:      -1,
				VocabSize:      128256,
			},
			wantErr: true,
		},
		{
			name: "non-positive vocab size",
			spec: cudaplan.BucketGraphSpec{
				Bucket:         "decode_1",
				ArtifactDigest: "sha256:abc123",
				MaxTokens:      1,
				HiddenDim:      2048,
				VocabSize:      0,
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.spec.Validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("Validate() error = %v, wantErr %v", err, tc.wantErr)
			}
		})
	}
}

func TestBucketGraphPoolCaptureAndReplayLifecycle(t *testing.T) {
	buckets := []string{"decode_1", "decode_2_4", "decode_5_16", "prefill_17_64", "prefill_65_plus"}
	pool, err := cudaplan.NewBucketGraphPool(buckets)
	if err != nil {
		t.Fatalf("NewBucketGraphPool: %v", err)
	}
	defer func() {
		if closeErr := pool.Close(); closeErr != nil {
			t.Errorf("Close: %v", closeErr)
		}
	}()

	if _, ok := pool.Stats("decode_1"); ok {
		t.Fatalf("expected decode_1 to be unobserved before execution")
	}

	spec := cudaplan.BucketGraphSpec{
		Bucket:         "decode_1",
		ArtifactDigest: "digest-v1",
		MaxTokens:      1,
		HiddenDim:      2048,
		VocabSize:      128256,
	}

	captures := 0
	replays := 0
	cleanups := 0

	// First step: capture.
	replayed, err := pool.ExecuteOrReplay(spec, func() error {
		captures++
		return pool.RegisterCleanup(spec.Bucket, func() error {
			cleanups++
			return nil
		})
	}, func() error {
		replays++
		return nil
	})
	if err != nil {
		t.Fatalf("first ExecuteOrReplay: %v", err)
	}
	if replayed {
		t.Fatalf("first ExecuteOrReplay replayed = true, want false")
	}

	st, ok := pool.Stats("decode_1")
	if !ok {
		t.Fatalf("Stats(decode_1) ok = false, want true")
	}
	if want := (cudaplan.BucketGraphStats{Captures: 1, Replays: 0, Invalidations: 0}); st != want {
		t.Fatalf("Stats(decode_1) = %+v, want %+v", st, want)
	}

	// Next N steps: replay without re-capturing.
	const replaySteps = 5
	for step := 1; step <= replaySteps; step++ {
		replayed, err := pool.ExecuteOrReplay(spec, func() error {
			captures++
			return nil
		}, func() error {
			replays++
			return nil
		})
		if err != nil {
			t.Fatalf("step %d ExecuteOrReplay: %v", step, err)
		}
		if !replayed {
			t.Fatalf("step %d replayed = false, want true", step)
		}
		st, _ = pool.Stats("decode_1")
		if want := (cudaplan.BucketGraphStats{Captures: 1, Replays: step, Invalidations: 0}); st != want {
			t.Fatalf("step %d Stats(decode_1) = %+v, want %+v", step, st, want)
		}
	}

	if captures != 1 || replays != replaySteps || cleanups != 0 {
		t.Fatalf("callbacks captures=%d replays=%d cleanups=%d, want 1/%d/0", captures, replays, cleanups, replaySteps)
	}
}

func TestBucketGraphPoolInvalidationOnSpecChange(t *testing.T) {
	baseSpec := cudaplan.BucketGraphSpec{
		Bucket:         "decode_2_4",
		ArtifactDigest: "digest-v1",
		MaxTokens:      4,
		HiddenDim:      2048,
		VocabSize:      128256,
	}

	tests := []struct {
		name    string
		mutated cudaplan.BucketGraphSpec
	}{
		{
			name: "artifact digest change",
			mutated: cudaplan.BucketGraphSpec{
				Bucket:         "decode_2_4",
				ArtifactDigest: "digest-v2",
				MaxTokens:      4,
				HiddenDim:      2048,
				VocabSize:      128256,
			},
		},
		{
			name: "max tokens change",
			mutated: cudaplan.BucketGraphSpec{
				Bucket:         "decode_2_4",
				ArtifactDigest: "digest-v1",
				MaxTokens:      8,
				HiddenDim:      2048,
				VocabSize:      128256,
			},
		},
		{
			name: "hidden dim change",
			mutated: cudaplan.BucketGraphSpec{
				Bucket:         "decode_2_4",
				ArtifactDigest: "digest-v1",
				MaxTokens:      4,
				HiddenDim:      4096,
				VocabSize:      128256,
			},
		},
		{
			name: "vocab size change",
			mutated: cudaplan.BucketGraphSpec{
				Bucket:         "decode_2_4",
				ArtifactDigest: "digest-v1",
				MaxTokens:      4,
				HiddenDim:      2048,
				VocabSize:      64000,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pool, err := cudaplan.NewBucketGraphPool([]string{"decode_2_4"})
			if err != nil {
				t.Fatalf("NewBucketGraphPool: %v", err)
			}

			cleanups := 0
			replayed, err := pool.ExecuteOrReplay(baseSpec, func() error {
				return nil
			}, nil)
			if err != nil || replayed {
				t.Fatalf("initial capture replayed=%v err=%v", replayed, err)
			}
			if err := pool.RegisterCleanup("decode_2_4", func() error {
				cleanups++
				return nil
			}); err != nil {
				t.Fatalf("RegisterCleanup: %v", err)
			}

			// Replay once with identical spec.
			replayed, err = pool.ExecuteOrReplay(baseSpec, func() error { return nil }, func() error { return nil })
			if err != nil || !replayed {
				t.Fatalf("replay replayed=%v err=%v", replayed, err)
			}

			// Execute with mutated spec: must invalidate, run cleanup once, and re-capture.
			replayed, err = pool.ExecuteOrReplay(tc.mutated, func() error {
				return pool.RegisterCleanup("decode_2_4", func() error {
					cleanups++
					return nil
				})
			}, func() error {
				return nil
			})
			if err != nil {
				t.Fatalf("mutated ExecuteOrReplay: %v", err)
			}
			if replayed {
				t.Fatalf("mutated ExecuteOrReplay replayed = true, want false")
			}
			if cleanups != 1 {
				t.Fatalf("cleanups after spec change = %d, want 1", cleanups)
			}

			st, ok := pool.Stats("decode_2_4")
			if !ok {
				t.Fatalf("expected decode_2_4 stats")
			}
			want := cudaplan.BucketGraphStats{Captures: 2, Replays: 1, Invalidations: 1}
			if st != want {
				t.Fatalf("Stats = %+v, want %+v", st, want)
			}

			if err := pool.Close(); err != nil {
				t.Fatalf("Close: %v", err)
			}
			if cleanups != 2 {
				t.Fatalf("cleanups after Close = %d, want 2", cleanups)
			}
		})
	}
}

func TestBucketGraphPoolFailedCaptureDoesNotCacheBrokenGraph(t *testing.T) {
	pool, err := cudaplan.NewBucketGraphPool([]string{"decode_1"})
	if err != nil {
		t.Fatalf("NewBucketGraphPool: %v", err)
	}
	defer func() { _ = pool.Close() }()

	spec := cudaplan.BucketGraphSpec{
		Bucket:         "decode_1",
		ArtifactDigest: "digest-v1",
		MaxTokens:      1,
		HiddenDim:      2048,
		VocabSize:      128256,
	}

	boom := errors.New("capture failed")
	cleanedOnFailure := 0
	replayed, err := pool.ExecuteOrReplay(spec, func() error {
		_ = pool.RegisterCleanup("decode_1", func() error {
			cleanedOnFailure++
			return nil
		})
		return boom
	}, func() error {
		t.Fatal("replay should not be called after failed capture")
		return nil
	})
	if !errors.Is(err, boom) {
		t.Fatalf("ExecuteOrReplay error = %v, want %v", err, boom)
	}
	if replayed {
		t.Fatalf("replayed = true on failed capture")
	}
	if cleanedOnFailure != 1 {
		t.Fatalf("cleanedOnFailure = %d, want 1", cleanedOnFailure)
	}

	st, ok := pool.Stats("decode_1")
	if !ok || st.Captures != 0 || st.Replays != 0 {
		t.Fatalf("Stats after failed capture = %+v (ok=%v), want 0 captures/replays", st, ok)
	}

	// Next call must retry capture rather than replaying a broken graph.
	replayed, err = pool.ExecuteOrReplay(spec, func() error {
		return nil
	}, func() error {
		t.Fatal("should capture, not replay")
		return nil
	})
	if err != nil || replayed {
		t.Fatalf("retry ExecuteOrReplay replayed=%v err=%v, want false, nil", replayed, err)
	}

	// Subsequent call now replays.
	replayed, err = pool.ExecuteOrReplay(spec, func() error {
		t.Fatal("should replay, not capture")
		return nil
	}, func() error {
		return nil
	})
	if err != nil || !replayed {
		t.Fatalf("subsequent ExecuteOrReplay replayed=%v err=%v, want true, nil", replayed, err)
	}
}

func TestBucketGraphPoolInvalidateAndCloseIdempotency(t *testing.T) {
	buckets := []string{"decode_1", "decode_2_4", "prefill_17_64"}
	pool, err := cudaplan.NewBucketGraphPool(buckets)
	if err != nil {
		t.Fatalf("NewBucketGraphPool: %v", err)
	}

	var closedOrder []string
	// Populate out of configured order to verify Close uses deterministic bucket order.
	for _, b := range []string{"prefill_17_64", "decode_1", "decode_2_4"} {
		spec := cudaplan.BucketGraphSpec{
			Bucket:         b,
			ArtifactDigest: "digest-v1",
			MaxTokens:      4,
			HiddenDim:      2048,
			VocabSize:      128256,
		}
		bucketName := b
		replayed, err := pool.ExecuteOrReplay(spec, func() error {
			return pool.RegisterCleanup(bucketName, func() error {
				closedOrder = append(closedOrder, bucketName)
				return nil
			})
		}, nil)
		if err != nil || replayed {
			t.Fatalf("capture %s: replayed=%v err=%v", b, replayed, err)
		}
	}

	// Explicitly invalidate decode_2_4.
	if err := pool.Invalidate("decode_2_4"); err != nil {
		t.Fatalf("Invalidate(decode_2_4): %v", err)
	}
	// Second Invalidate on an already-invalidated bucket is a no-op and does not double-increment.
	if err := pool.Invalidate("decode_2_4"); err != nil {
		t.Fatalf("second Invalidate(decode_2_4): %v", err)
	}
	if !reflect.DeepEqual(closedOrder, []string{"decode_2_4"}) {
		t.Fatalf("closedOrder after Invalidate = %v, want [decode_2_4]", closedOrder)
	}
	st, _ := pool.Stats("decode_2_4")
	if st.Invalidations != 1 {
		t.Fatalf("decode_2_4 Invalidations = %d, want 1", st.Invalidations)
	}

	all := pool.AllBucketStats()
	if len(all) != 3 {
		t.Fatalf("len(AllBucketStats) = %d, want 3", len(all))
	}
	total := pool.TotalStats()
	if want := (cudaplan.BucketGraphStats{Captures: 3, Replays: 0, Invalidations: 1}); total != want {
		t.Fatalf("TotalStats = %+v, want %+v", total, want)
	}

	closedOrder = nil
	if err := pool.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if want := []string{"decode_1", "prefill_17_64"}; !reflect.DeepEqual(closedOrder, want) {
		t.Fatalf("Close cleanup order = %v, want %v", closedOrder, want)
	}

	// Second Close is idempotent and does not re-run cleanup callbacks.
	if err := pool.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if len(closedOrder) != 2 {
		t.Fatalf("Close re-ran callbacks: %v", closedOrder)
	}

	// Operations after Close return ErrClosed.
	spec := cudaplan.BucketGraphSpec{
		Bucket:         "decode_1",
		ArtifactDigest: "digest-v1",
		MaxTokens:      1,
		HiddenDim:      2048,
		VocabSize:      128256,
	}
	if _, err := pool.ExecuteOrReplay(spec, func() error { return nil }, nil); !errors.Is(err, cudaplan.ErrClosed) {
		t.Fatalf("ExecuteOrReplay after Close = %v, want ErrClosed", err)
	}
	if err := pool.RegisterCleanup("decode_1", func() error { return nil }); !errors.Is(err, cudaplan.ErrClosed) {
		t.Fatalf("RegisterCleanup after Close = %v, want ErrClosed", err)
	}
	if err := pool.Invalidate("decode_1"); !errors.Is(err, cudaplan.ErrClosed) {
		t.Fatalf("Invalidate after Close = %v, want ErrClosed", err)
	}
}

func TestBucketGraphPoolConcurrentAccess(t *testing.T) {
	pool, err := cudaplan.NewBucketGraphPool(nil)
	if err != nil {
		t.Fatalf("NewBucketGraphPool: %v", err)
	}
	defer func() { _ = pool.Close() }()

	spec := cudaplan.BucketGraphSpec{
		Bucket:         "decode_1",
		ArtifactDigest: "digest-concurrent",
		MaxTokens:      1,
		HiddenDim:      2048,
		VocabSize:      128256,
	}

	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 10 {
				_, err := pool.ExecuteOrReplay(spec, func() error {
					return nil
				}, func() error {
					return nil
				})
				if err != nil {
					t.Errorf("concurrent ExecuteOrReplay: %v", err)
				}
				_ = pool.TotalStats()
			}
		})
	}
	wg.Wait()

	total := pool.TotalStats()
	if total.Captures != 1 || total.Replays != 79 {
		t.Fatalf("TotalStats = %+v, want Captures=1 Replays=79", total)
	}
}
