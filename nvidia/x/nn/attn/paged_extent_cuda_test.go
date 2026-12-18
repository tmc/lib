package attn_test

import (
	"context"
	"math"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	nnattn "github.com/tmc/lib/nvidia/x/nn/attn"
)

// TestBatchedPagedAttentionDecodeTableExtent is the block-table extent
// oracle (TensorLean parity, class of FlashAttention-2 issue 3246): a
// sequence longer than its block-table row covers must be reported, not
// served from the next sequence's row. The kernel already reports an
// out-of-range page index through status and NaN; an extent it cannot
// cover is the same error.
func TestBatchedPagedAttentionDecodeTableExtent(t *testing.T) {
	// seq_len 9 with block size 4 needs three table columns; the table
	// has two, and max_seq_len (16) admits the length. Token 8 needs
	// column 2, which is row 1's column 0.
	checkTableExtent(t, "BatchedPagedAttentionDecode", 9, 16)
}

// TestBatchedPagedAttentionDecodeTableExtentWrap checks the extent guard
// near 2^31: with seq_len = INT_MAX - block_size + 2, the rounding
// seq_len + block_size - 1 wraps int32 to a negative column count, which
// a guard written that way accepts. max_seq_len is INT_MAX so only the
// extent check can reject the sequence. Shared memory is sized for 16
// keys, so a kernel that passes the guard faults or misreports here; it
// runs in its own test because such a fault poisons the context.
func TestBatchedPagedAttentionDecodeTableExtentWrap(t *testing.T) {
	const blockSize = 4
	checkTableExtent(t, "BatchedPagedAttentionDecode", math.MaxInt32-blockSize+2, math.MaxInt32)
}

func TestBatchedPagedAttentionCausalTableExtent(t *testing.T) {
	checkTableExtent(t, "BatchedPagedAttentionCausal", 9, 16)
}

func TestBatchedPagedAttentionCausalTableExtentWrap(t *testing.T) {
	checkTableExtent(t, "BatchedPagedAttentionCausal", math.MaxInt32-2, math.MaxInt32)
}

func checkTableExtent(t *testing.T, kernel string, seqLen0, maxSeqLen int32) {
	t.Helper()
	dev := cudatest.Require(t)
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := nnattn.CompilePaged(major, minor)
	if err != nil {
		t.Fatalf("CompilePaged: %v", err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer mod.Close()
	attention, err := mod.Function(kernel)
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()

	const (
		seqs, qHeads, kvHeads, headDim = 2, 1, 1, 4
		blockSize, maxBlocks           = 4, 2
		totalBlocks, sharedKeys        = 4, 16
		threads                        = 32
	)
	// Row 0 maps to pages 0,1; row 1 to pages 2,3.
	table := []int32{0, 1, 2, 3}
	lens := []int32{seqLen0, 4}
	q := make([]float32, seqs*qHeads*headDim)
	for i := range q {
		q[i] = 0.25
	}
	kv := make([]float32, totalBlocks*blockSize*kvHeads*headDim)
	for i := range kv {
		kv[i] = float32(i%7) / 7
	}
	dq := deviceSlice(t, dev, q)
	dk := deviceSlice(t, dev, kv)
	dv := deviceSlice(t, dev, kv)
	dtable := deviceSlice(t, dev, table)
	dlens := deviceSlice(t, dev, lens)
	dout := deviceZeros[float32](t, dev, len(q))
	dstatus := deviceZeros[int32](t, dev, seqs)
	for _, s := range []interface{ Close() error }{dq, dk, dv, dtable, dlens, dout, dstatus} {
		defer s.Close()
	}
	shared, err := nnattn.PagedSharedMemoryBytes(sharedKeys, threads)
	if err != nil {
		t.Fatal(err)
	}
	launch := cuda.RawKernel(attention).Grid(qHeads, seqs, 1).Block(threads, 1, 1).SharedMem(uint32(shared)).On(stream)
	if kernel == "BatchedPagedAttentionCausal" {
		gens := deviceSlice(t, dev, []uint64{1, 2})
		defer gens.Close()
		rows := deviceSlice(t, dev, []int32{0, 1})
		defer rows.Close()
		positions := deviceSlice(t, dev, []int32{seqLen0 - 1, 3})
		defer positions.Close()
		err = launch.Launch(dq, dk, dv, dtable, dlens, gens, rows, positions, dlens, gens, dout,
			int32(maxBlocks), int32(blockSize), int32(qHeads), int32(kvHeads), int32(headDim),
			float32(0.5), int32(seqs), int32(seqs), int32(totalBlocks), maxSeqLen, dstatus)
	} else {
		err = launch.Launch(dq, dk, dv, dtable, dlens, dout,
			int32(maxBlocks), int32(blockSize), int32(qHeads), int32(kvHeads), int32(headDim),
			float32(0.5), int32(seqs), int32(totalBlocks), maxSeqLen, dstatus)
	}
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("seq_len %d: kernel accepted a sequence its table row cannot cover: %v", seqLen0, err)
	}
	status := make([]int32, seqs)
	out := make([]float32, len(q))
	if err := dev.WithContext(func() error {
		if err := dstatus.CopyToHost(status); err != nil {
			return err
		}
		return dout.CopyToHost(out)
	}); err != nil {
		t.Fatal(err)
	}
	if status[0] != 1 || !math.IsNaN(float64(out[0])) {
		t.Errorf("seq_len %d over a %d-column table row: status = %d, out[0] = %g; want status 1 and NaN",
			seqLen0, maxBlocks, status[0], out[0])
	}
	if status[1] != 0 || !(out[headDim] > 0 && out[headDim] < 1) {
		t.Errorf("valid neighbor: status = %d, output = %g", status[1], out[headDim])
	}
}
