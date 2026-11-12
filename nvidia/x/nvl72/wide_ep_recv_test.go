package nvl72

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/moonep"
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

// TestNVL72WideEPRecvOverflowReference sends every route to rank 0 and
// checks that the reference accepts receive rows at the worst case and
// rejects one fewer with ErrRecvOverflow, writing nothing.
func TestNVL72WideEPRecvOverflowReference(t *testing.T) {
	const R, S, H, K, E = 4, 3, 2, 2, 8
	plan := NVL72WideEPPlan{TokensPerRank: S, TopK: K, TotalExperts: E, Ranks: R}
	ids := worstCaseRoutes(R, S, K)
	_, _, slots, err := plan.Reference(ids)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float64, R*S*H)
	weights := make([]float32, R*S*K)
	worst := plan.MaxSlotsPerRank()
	for _, tt := range []struct {
		slots int
		want  error
	}{
		{worst, nil},
		{worst - 1, ErrRecvOverflow},
		{S * K, ErrRecvOverflow}, // the balanced size a moonep.Layout uses
	} {
		disp := NVL72WideEPDispatch{TokensPerRank: S, HiddenSize: H, TopK: K, TotalExperts: E, Ranks: R, RecvSlots: tt.slots}
		recv := NVL72WideEPRecv{X: make([]float64, R*tt.slots*H), SrcInfo: make([]int32, R*tt.slots), Weights: make([]float32, R*tt.slots)}
		for i := range recv.SrcInfo {
			recv.SrcInfo[i] = -7
		}
		err := disp.ReferenceInto(recv, x, ids, weights, slots)
		if !errors.Is(err, tt.want) {
			t.Errorf("RecvSlots %d: err = %v, want %v", tt.slots, err, tt.want)
		}
		if err != nil && slices.ContainsFunc(recv.SrcInfo, func(v int32) bool { return v != -7 }) {
			t.Errorf("RecvSlots %d: rejected dispatch wrote the buffer", tt.slots)
		}
		// Slots folded into range: the routing still overflows, and the
		// reference must say so from the expert counts, not the slots.
		folded := make([]int32, len(slots))
		for i, v := range slots {
			folded[i] = v % int32(tt.slots)
		}
		if err := disp.ReferenceInto(recv, x, ids, weights, folded); !errors.Is(err, tt.want) {
			t.Errorf("RecvSlots %d, folded slots: err = %v, want %v", tt.slots, err, tt.want)
		}
		comb := NVL72WideEPCombine{TokensPerRank: S, HiddenSize: H, TopK: K, TotalExperts: E, Ranks: R, RecvSlots: tt.slots}
		_, _, err = comb.Reference(make([]float64, R*tt.slots*H), nil, nil, ids, weights, slots, x, make([]float64, H))
		if !errors.Is(err, tt.want) {
			t.Errorf("RecvSlots %d: combine err = %v, want %v", tt.slots, err, tt.want)
		}
	}
}

// TestNVL72WideEPRecvOverflowEmulated runs the plan and dispatch kernels
// on the host emulator with every route sent to rank 0. At the worst-case
// size the kernel fills every row of rank 0 and records no overflow. One
// row short, it records exactly one overflowed route, leaves rank 1's
// rows and a guard row past the buffer untouched, and the reference,
// which counts routes from topk IDs rather than checking slots, rejects
// the same routing.
func TestNVL72WideEPRecvOverflowEmulated(t *testing.T) {
	const R, S, H, K, E = 2, 2, 8, 2, 4
	ids := worstCaseRoutes(R, S, K)
	worst := moonep.WorstCaseRecvRows(R, S, K)
	for _, tt := range []struct {
		name     string
		slots    int
		overflow uint32
	}{
		{"at capacity", worst, 0},
		{"capacity minus one", worst - 1, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			w := NVL72WideEP{Name: "ovf", TokensPerRank: S, HiddenSize: H, TopK: K, TotalExperts: E, Ranks: R,
				DType: cudadtype.F32, RecvSlots: tt.slots}
			src, err := w.Source()
			if err != nil {
				t.Fatal(err)
			}
			_, disp, _, _, err := w.Stages()
			if err != nil {
				t.Fatal(err)
			}
			x := make([]float32, R*S*H)
			xF64 := make([]float64, len(x))
			for i := range x {
				x[i] = float32(i + 1)
				xF64[i] = float64(x[i])
			}
			weights := make([]float32, R*S*K)
			rows := R*tt.slots + 1 // one guard row past the buffer
			srcInit := make([]int32, rows)
			for i := range srcInit {
				srcInit[i] = -7
			}
			res, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
				Source: src,
				Launch: `
    ovf_plan_launch(topk_ids, tokens_per_expert, expert_offsets, dest_slots, mc_barrier, 0u, nullptr);
    ovf_dispatch_launch(x, topk_ids, topk_weights, dest_slots, sym_recv_x, src_info, recv_weights, recv_overflow, mc_barrier, 3u, nullptr);
`,
				Buffers: []cudahostemu.Buffer{
					{Name: "x", CType: "float", Data: f32Bytes(x)},
					{Name: "topk_ids", CType: "int32_t", Data: i32Bytes(ids)},
					{Name: "topk_weights", CType: "float", Data: f32Bytes(weights)},
					{Name: "tokens_per_expert", CType: "int32_t", Data: cudahostemu.Poison(R * E * 4)},
					{Name: "expert_offsets", CType: "int32_t", Data: cudahostemu.Poison(R * (E/R + 1) * 4)},
					{Name: "dest_slots", CType: "int32_t", Data: cudahostemu.Poison(R * S * K * 4)},
					{Name: "sym_recv_x", CType: "float", Data: cudahostemu.Poison(rows * H * 4)},
					{Name: "src_info", CType: "int32_t", Data: i32Bytes(srcInit)},
					{Name: "recv_weights", CType: "float", Data: cudahostemu.Poison(rows * 4)},
					{Name: "recv_overflow", CType: "uint32_t", Data: u32Bytes(make([]uint32, R))},
					{Name: "mc_barrier", CType: "uint32_t", Data: u32Bytes(make([]uint32, R))},
				},
			})
			if errors.Is(err, cudahostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatalf("cudahostemu.Run: %v", err)
			}
			var overflow uint32
			for _, n := range bytesU32(res["recv_overflow"]) {
				overflow += n
			}
			if overflow != tt.overflow {
				t.Errorf("recv_overflow total %d, want %d", overflow, tt.overflow)
			}
			gotSrc := bytesI32(res["src_info"])
			for i, v := range gotSrc {
				filled := v != -7
				if wantFilled := i < tt.slots && i < worst-int(tt.overflow); filled != wantFilled {
					t.Errorf("src_info row %d = %d; filled %v, want %v", i, v, filled, wantFilled)
				}
			}
			guard := cudahostemu.Poison(rows * H * 4)[(rows-1)*H*4:]
			if got := res["sym_recv_x"][(rows-1)*H*4:]; !bytes.Equal(got, guard) {
				t.Error("dispatch wrote the guard row past the receive buffer")
			}

			_, _, slots, err := (NVL72WideEPPlan{TokensPerRank: S, TopK: K, TotalExperts: E, Ranks: R}).Reference(ids)
			if err != nil {
				t.Fatal(err)
			}
			wantSrc, refErr := []int32(nil), error(nil)
			_, wantSrc, _, refErr = disp.Reference(xF64, ids, weights, slots)
			if tt.overflow == 0 {
				if refErr != nil {
					t.Fatalf("reference at capacity: %v", refErr)
				}
				for i, w := range wantSrc {
					if gotSrc[i] != w && !(w == -1 && gotSrc[i] == -7) {
						t.Errorf("src_info[%d] = %d, reference %d", i, gotSrc[i], w)
					}
				}
			} else if !errors.Is(refErr, ErrRecvOverflow) {
				t.Errorf("reference one row short: err = %v, want ErrRecvOverflow", refErr)
			}
		})
	}
}
