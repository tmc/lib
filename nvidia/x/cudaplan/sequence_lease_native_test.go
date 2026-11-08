package cudaplan_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaplan"
)

func float32SliceToBytes(vals []float32) []byte {
	out := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(v))
	}
	return out
}

func bytesToFloat32Slice(buf []byte) []float32 {
	out := make([]float32, len(buf)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*i:]))
	}
	return out
}

func TestNativeSequenceLeaseCommitAndRollback(t *testing.T) {
	if os.Getenv("CUDA_PLAN_NATIVE") != "1" {
		t.Skip("native qualification pending: CUDA_PLAN_NATIVE=1 required")
	}

	dev, owners := requireNativePlanDevice(t)
	err := cudaplan.WithBoundContext(dev, func(d *cuda.Device) error {
		slice, allocErr := cudamem.Alloc[float32](d, 64)
		if slice.Ptr() != 0 {
			owners.add(workflowBuffer, "sequence lease buffer", slice.Free)
		}
		if allocErr != nil {
			return allocErr
		}
		defer func() {
			if freeErr := slice.Free(); freeErr != nil {
				t.Errorf("free device slice: %v", freeErr)
			}
		}()

		initial := make([]float32, 64)
		for i := range initial {
			initial[i] = float32(i + 1)
		}
		if err := slice.CopyFromHost(initial); err != nil {
			return fmt.Errorf("copy initial host slice: %w", err)
		}

		scope, err := cudaplan.NewSequencePlanScope("native-seq-1", 1)
		if err != nil {
			return err
		}
		defer func() {
			if closeErr := scope.Close(); closeErr != nil {
				t.Errorf("close sequence scope: %v", closeErr)
			}
		}()

		if err := scope.RegisterBuffer("kv_state", cudaplan.RoleReadWriteTransactional, float32SliceToBytes(initial), slice.Free); err != nil {
			return err
		}

		// Step 1: committed mutation.
		tx1, err := scope.BeginStep()
		if err != nil {
			return err
		}
		committedVals := make([]float32, 64)
		for i := range committedVals {
			committedVals[i] = float32((i + 1) * 10)
		}
		if err := scope.MutateBuffer("kv_state", 0, float32SliceToBytes(committedVals)); err != nil {
			return err
		}
		if err := slice.CopyFromHost(committedVals); err != nil {
			return err
		}
		if err := tx1.Commit(); err != nil {
			return err
		}
		if scope.CommittedSteps() != 1 {
			return fmt.Errorf("committed steps = %d, want 1", scope.CommittedSteps())
		}

		// Step 2: faulted mutation followed by rollback.
		tx2, err := scope.BeginStep()
		if err != nil {
			return err
		}
		faultedVals := make([]float32, 64)
		for i := range faultedVals {
			faultedVals[i] = -999.0
		}
		if err := scope.MutateBuffer("kv_state", 0, float32SliceToBytes(faultedVals)); err != nil {
			return err
		}
		if err := slice.CopyFromHost(faultedVals); err != nil {
			return err
		}
		if err := tx2.Rollback(); err != nil {
			return err
		}

		restoredBytes, ok := scope.BufferBytes("kv_state")
		if !ok {
			return fmt.Errorf("kv_state buffer missing after rollback")
		}
		restoredFloats := bytesToFloat32Slice(restoredBytes)
		if err := slice.CopyFromHost(restoredFloats); err != nil {
			return err
		}
		readback := make([]float32, 64)
		if err := slice.CopyToHost(readback); err != nil {
			return err
		}
		for i := range readback {
			if readback[i] != committedVals[i] {
				return fmt.Errorf("readback[%d] = %v, want %v", i, readback[i], committedVals[i])
			}
		}

		if err := scope.Close(); err != nil {
			return err
		}
		return slice.Free()
	})
	retainNativePlanError(owners, err)
	if err != nil {
		t.Fatal(err)
	}
}

func TestNativeBucketGraphPoolStreamExecution(t *testing.T) {
	if os.Getenv("CUDA_PLAN_NATIVE") != "1" {
		t.Skip("native qualification pending: CUDA_PLAN_NATIVE=1 required")
	}

	dev, owners := requireNativePlanDevice(t)
	err := cudaplan.WithBoundContext(dev, func(d *cuda.Device) error {
		stream, streamErr := d.NewStream()
		if stream != nil {
			owners.ownStream(stream)
		}
		if streamErr != nil {
			return streamErr
		}

		slice, allocErr := cudamem.Alloc[float32](d, 16)
		if slice.Ptr() != 0 {
			owners.add(workflowBuffer, "bucket graph pool buffer", slice.Free)
		}
		if allocErr != nil {
			return allocErr
		}

		pool, err := cudaplan.NewBucketGraphPool([]string{"decode_1", "decode_2_4"})
		if err != nil {
			return err
		}
		defer func() {
			if closeErr := pool.Close(); closeErr != nil {
				t.Errorf("close bucket graph pool: %v", closeErr)
			}
		}()

		specV1 := cudaplan.BucketGraphSpec{
			Bucket:         "decode_1",
			ArtifactDigest: "native-digest-v1",
			MaxTokens:      1,
			HiddenDim:      64,
			VocabSize:      256,
		}

		cleaned := 0
		for step := 1; step <= 3; step++ {
			stepVal := float32(step * 10)
			replayed, err := pool.ExecuteOrReplay(specV1, func() error {
				vals := make([]float32, 16)
				for i := range vals {
					vals[i] = stepVal
				}
				if err := slice.CopyFromHost(vals); err != nil {
					return err
				}
				if err := stream.Synchronize(context.Background()); err != nil {
					return err
				}
				return pool.RegisterCleanup(specV1.Bucket, func() error {
					cleaned++
					return nil
				})
			}, func() error {
				vals := make([]float32, 16)
				for i := range vals {
					vals[i] = stepVal
				}
				if err := slice.CopyFromHost(vals); err != nil {
					return err
				}
				return stream.Synchronize(context.Background())
			})
			if err != nil {
				return err
			}
			wantReplayed := step > 1
			if replayed != wantReplayed {
				return fmt.Errorf("step %d replayed = %v, want %v", step, replayed, wantReplayed)
			}
		}

		specV2 := specV1
		specV2.ArtifactDigest = "native-digest-v2"
		replayed, err := pool.ExecuteOrReplay(specV2, func() error {
			return stream.Synchronize(context.Background())
		}, nil)
		if err != nil {
			return err
		}
		if replayed {
			return fmt.Errorf("expected re-capture on digest change, got replay")
		}
		if cleaned != 1 {
			return fmt.Errorf("cleaned = %d after digest change, want 1", cleaned)
		}

		st, ok := pool.Stats("decode_1")
		if !ok {
			return fmt.Errorf("missing stats for decode_1")
		}
		wantStats := cudaplan.BucketGraphStats{Captures: 2, Replays: 2, Invalidations: 1}
		if st != wantStats {
			return fmt.Errorf("stats = %+v, want %+v", st, wantStats)
		}
		return pool.Close()
	})
	retainNativePlanError(owners, err)
	if err != nil {
		t.Fatal(err)
	}
}
