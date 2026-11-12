package nvl72

import (
	"errors"
	"fmt"
	"slices"
	"testing"
)

// worstCaseRoutes returns topk IDs that send every route of every rank to
// the experts of rank 0, alternating between its first two experts.
func worstCaseRoutes(ranks, tokens, topK int) []int32 {
	ids := make([]int32, ranks*tokens*topK)
	for i := range ids {
		ids[i] = int32(i % 2)
	}
	return ids
}

// TestNVL72WideEPWorstCaseRecv checks that MaxSlotsPerRank is reached:
// with every route sent to rank 0, rank 0 fills every one of its rows and
// the other ranks receive nothing.
func TestNVL72WideEPWorstCaseRecv(t *testing.T) {
	const R, S, H, K, E = 4, 3, 2, 2, 8
	plan := NVL72WideEPPlan{TokensPerRank: S, TopK: K, TotalExperts: E, Ranks: R}
	disp := NVL72WideEPDispatch{TokensPerRank: S, HiddenSize: H, TopK: K, TotalExperts: E, Ranks: R}
	if got, want := plan.MaxSlotsPerRank(), R*S*K; got != want {
		t.Fatalf("plan MaxSlotsPerRank = %d, want R*S*K = %d", got, want)
	}
	if got, want := disp.MaxSlotsPerRank(), plan.MaxSlotsPerRank(); got != want {
		t.Fatalf("dispatch MaxSlotsPerRank = %d, plan says %d", got, want)
	}
	ids := worstCaseRoutes(R, S, K)
	_, offsets, slots, err := plan.Reference(ids)
	if err != nil {
		t.Fatal(err)
	}
	epn := E / R
	if got := int(offsets[epn]); got != plan.MaxSlotsPerRank() {
		t.Errorf("rank 0 receives %d rows, want the worst case %d", got, plan.MaxSlotsPerRank())
	}
	if got := int(slices.Max(slots)); got != plan.MaxSlotsPerRank()-1 {
		t.Errorf("largest destination slot %d, want %d", got, plan.MaxSlotsPerRank()-1)
	}

	x := make([]float64, R*S*H)
	for i := range x {
		x[i] = float64(i + 1)
	}
	weights := make([]float32, R*S*K)
	_, srcInfo, _, err := disp.Reference(x, ids, weights, slots)
	if err != nil {
		t.Fatal(err)
	}
	maxSlots := disp.MaxSlotsPerRank()
	for r := range R {
		filled := 0
		for _, v := range srcInfo[r*maxSlots : (r+1)*maxSlots] {
			if v >= 0 {
				filled++
			}
		}
		want := 0
		if r == 0 {
			want = maxSlots
		}
		if filled != want {
			t.Errorf("rank %d: %d rows filled, want %d", r, filled, want)
		}
	}
}

// TestNVL72WideEPRecvCapacity checks that ReferenceInto takes buffers of
// exactly the worst-case size, rejects every buffer one row short with
// ErrRecvBufferTooSmall before writing anything, and rejects longer ones
// with a different error. The routes used would fit in the short buffers:
// the check is against the worst case, not the routes at hand.
func TestNVL72WideEPRecvCapacity(t *testing.T) {
	const R, S, H, K, E = 2, 2, 4, 2, 4
	disp := NVL72WideEPDispatch{TokensPerRank: S, HiddenSize: H, TopK: K, TotalExperts: E, Ranks: R}
	plan := NVL72WideEPPlan{TokensPerRank: S, TopK: K, TotalExperts: E, Ranks: R}
	ids := []int32{0, 2, 1, 3, 2, 0, 3, 1} // two routes to each expert
	_, _, slots, err := plan.Reference(ids)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float64, R*S*H)
	for i := range x {
		x[i] = float64(i)
	}
	weights := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	wantX, wantSrc, wantW, err := disp.Reference(x, ids, weights, slots)
	if err != nil {
		t.Fatal(err)
	}

	rows := R * disp.MaxSlotsPerRank()
	exact := func() NVL72WideEPRecv {
		recv := NVL72WideEPRecv{
			X:       make([]float64, rows*H),
			SrcInfo: make([]int32, rows),
			Weights: make([]float32, rows),
		}
		for i := range recv.X {
			recv.X[i] = -7
		}
		for i := range recv.SrcInfo {
			recv.SrcInfo[i] = -7
			recv.Weights[i] = -7
		}
		return recv
	}

	t.Run("exact", func(t *testing.T) {
		recv := exact()
		if err := disp.ReferenceInto(recv, x, ids, weights, slots); err != nil {
			t.Fatalf("exact capacity rejected: %v", err)
		}
		if !slices.Equal(recv.X, wantX) || !slices.Equal(recv.SrcInfo, wantSrc) || !slices.Equal(recv.Weights, wantW) {
			t.Error("ReferenceInto differs from Reference")
		}
	})

	tests := []struct {
		name  string
		edit  func(*NVL72WideEPRecv)
		small bool
	}{
		{"x minus one row", func(r *NVL72WideEPRecv) { r.X = r.X[:len(r.X)-H] }, true},
		{"x minus one element", func(r *NVL72WideEPRecv) { r.X = r.X[:len(r.X)-1] }, true},
		{"src_info minus one row", func(r *NVL72WideEPRecv) { r.SrcInfo = r.SrcInfo[:len(r.SrcInfo)-1] }, true},
		{"weights minus one row", func(r *NVL72WideEPRecv) { r.Weights = r.Weights[:len(r.Weights)-1] }, true},
		{"nil", func(r *NVL72WideEPRecv) { *r = NVL72WideEPRecv{} }, true},
		{"x plus one row", func(r *NVL72WideEPRecv) { r.X = append(r.X, make([]float64, H)...) }, false},
		{"weights plus one row", func(r *NVL72WideEPRecv) { r.Weights = append(r.Weights, 0) }, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			recv := exact()
			tt.edit(&recv)
			err := disp.ReferenceInto(recv, x, ids, weights, slots)
			if err == nil {
				t.Fatal("accepted")
			}
			if got := errors.Is(err, ErrRecvBufferTooSmall); got != tt.small {
				t.Errorf("errors.Is(%v, ErrRecvBufferTooSmall) = %v, want %v", err, got, tt.small)
			}
			for _, v := range recv.SrcInfo {
				if v != -7 {
					t.Fatal("rejected buffer was written")
				}
			}
		})
	}
}

func ExampleNVL72WideEPPlan_MaxSlotsPerRank() {
	plan := NVL72WideEPPlan{Ranks: 72, TokensPerRank: 128, TopK: 8, TotalExperts: 288}
	rows := plan.MaxSlotsPerRank()
	const hidden, bf16 = 4096, 2
	fmt.Printf("%d receive rows per GPU, %d MiB of BF16 activations\n", rows, rows*hidden*bf16>>20)
	// Output: 73728 receive rows per GPU, 576 MiB of BF16 activations
}
