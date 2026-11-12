package nvl72

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/moonep"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

func TestGINPlanMultiRackEP(t *testing.T) {
	cases := []struct {
		name     string
		gen      RackGeneration
		numRacks int
		wantGPUs int
		wantBW   float64
	}{
		{name: "GB200_2Racks", gen: GenGB200, numRacks: 2, wantGPUs: 144, wantBW: 50.0},
		{name: "GB200_4Racks", gen: GenGB200, numRacks: 4, wantGPUs: 288, wantBW: 50.0},
		{name: "GB300_2Racks", gen: GenGB300, numRacks: 2, wantGPUs: 144, wantBW: 100.0},
		{name: "GB300_4Racks", gen: GenGB300, numRacks: 4, wantGPUs: 288, wantBW: 100.0},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			plan, err := PlanGINMultiRackEP(tc.gen, tc.numRacks, 64, 4096, 8, 288)
			if err != nil {
				t.Fatalf("PlanGINMultiRackEP: %v", err)
			}
			if plan.Pod.TotalGPUs != tc.wantGPUs {
				t.Fatalf("Pod.TotalGPUs = %d, want %d", plan.Pod.TotalGPUs, tc.wantGPUs)
			}
			if plan.Pod.Tier4RDMAUniGBps != tc.wantBW {
				t.Fatalf("Pod.Tier4RDMAUniGBps = %v, want %v", plan.Pod.Tier4RDMAUniGBps, tc.wantBW)
			}
			if plan.DispatchWinBytes == 0 || plan.DispatchWinBytes%256 != 0 {
				t.Fatalf("DispatchWinBytes = %d, want positive multiple of 256", plan.DispatchWinBytes)
			}
			if plan.CombineWinBytes == 0 || plan.CombineWinBytes%256 != 0 {
				t.Fatalf("CombineWinBytes = %d, want positive multiple of 256", plan.CombineWinBytes)
			}
			if plan.GinContexts != 4 || plan.Requirements.GinContexts != 4 {
				t.Fatalf("GinContexts = %d/%d, want 4", plan.GinContexts, plan.Requirements.GinContexts)
			}
			if plan.Requirements.GinConnection != nccl.GinConnectionRail {
				t.Fatalf("GinConnection = %v, want %v", plan.Requirements.GinConnection, nccl.GinConnectionRail)
			}
			if !plan.Requirements.Multimem || !plan.Requirements.GinForceEnable {
				t.Fatalf("unexpected Requirements flags: %+v", plan.Requirements)
			}
			if plan.Requirements.GinSignals != tc.numRacks*2 || plan.Requirements.GinCounters != tc.numRacks {
				t.Fatalf("unexpected GIN signal/counter counts: %+v", plan.Requirements)
			}
			if plan.Requirements.RailGinBarriers != 2 || plan.Requirements.Barriers != 2 || plan.Requirements.LsaBarriers != 2 {
				t.Fatalf("unexpected barrier counts: %+v", plan.Requirements)
			}

			enc, err := plan.RailDescriptor.Bytes()
			if err != nil {
				t.Fatalf("RailDescriptor.Bytes: %v", err)
			}
			dec, err := nccldev.DecodeGinDescriptor(enc)
			if err != nil {
				t.Fatalf("DecodeGinDescriptor: %v", err)
			}
			if dec != plan.RailDescriptor {
				t.Fatalf("decoded descriptor = %+v, want %+v", dec, plan.RailDescriptor)
			}
		})
	}

	if _, err := PlanGINMultiRackEP("H100", 2, 64, 4096, 8, 288); err == nil {
		t.Fatal("expected error for unsupported generation")
	}
	if _, err := PlanGINMultiRackEP(GenGB300, 0, 64, 4096, 8, 288); err == nil {
		t.Fatal("expected error for numRacks < 1")
	}
}

func TestGINHybridWideEPDispatchHostEmu(t *testing.T) {
	const (
		tokensPerRank = 3
		hiddenDim     = 16
		topK          = 2
		ranksPerRack  = 2
		numRacks      = 2
		totalRanks    = ranksPerRack * numRacks
		routesPerRank = tokensPerRank * topK
		maxSlots      = routesPerRank * totalRanks
	)

	src, err := GINHybridWideEPDispatch(tokensPerRank, hiddenDim, topK, ranksPerRack, numRacks)
	if err != nil {
		t.Fatalf("GINHybridWideEPDispatch: %v", err)
	}
	for _, sub := range []string{
		"nvl72_gin_hybrid_dispatch",
		"lsa_sym_recv",
		"gin_rail_recv",
		"rail_put_count",
		"rail_sig_arrived",
	} {
		if !strings.Contains(src, sub) {
			t.Fatalf("source missing %q", sub)
		}
	}

	allX := make([]float32, totalRanks*tokensPerRank*hiddenDim)
	for r := 0; r < totalRanks; r++ {
		for tok := 0; tok < tokensPerRank; tok++ {
			for c := 0; c < hiddenDim; c++ {
				allX[(r*tokensPerRank+tok)*hiddenDim+c] = float32((r+1)*100 + (tok+1)*10 + c)
			}
		}
	}

	// Route k=0 to an intra-rack peer (same rack) and k=1 to an inter-rack peer (other rack).
	allDstRanks := make([]int32, totalRanks*routesPerRank)
	allDstSlots := make([]int32, totalRanks*routesPerRank)
	wantLsaStores := make([]uint32, totalRanks)
	wantRailPuts := make([]uint32, numRacks*numRacks)
	wantRailSigs := make([]uint32, totalRanks)
	nextSlot := make([]int32, totalRanks)

	for srcRank := 0; srcRank < totalRanks; srcRank++ {
		srcRack := srcRank / ranksPerRack
		intraPeer := srcRack*ranksPerRack + ((srcRank + 1) % ranksPerRack)
		otherRack := (srcRack + 1) % numRacks
		interPeer := otherRack*ranksPerRack + (srcRank % ranksPerRack)

		for tok := 0; tok < tokensPerRank; tok++ {
			idx0 := srcRank*routesPerRank + tok*topK + 0
			slot0 := nextSlot[intraPeer]
			nextSlot[intraPeer]++
			allDstRanks[idx0] = int32(intraPeer)
			allDstSlots[idx0] = slot0
			wantLsaStores[intraPeer]++

			idx1 := srcRank*routesPerRank + tok*topK + 1
			slot1 := nextSlot[interPeer]
			nextSlot[interPeer]++
			allDstRanks[idx1] = int32(interPeer)
			allDstSlots[idx1] = slot1
			wantRailPuts[srcRack*numRacks+otherRack]++
			wantRailSigs[interPeer]++
		}
	}

	var launchBuilder strings.Builder
	for srcRank := 0; srcRank < totalRanks; srcRank++ {
		fmt.Fprintf(&launchBuilder, `
    EG_LAUNCH(nvl72_gin_hybrid_dispatch, dim3(%d), dim3(16), 0, nullptr,
        %d,
        all_x + %d,
        all_dst_ranks + %d,
        all_dst_slots + %d,
        lsa_sym_recv,
        gin_rail_recv,
        lsa_store_count,
        rail_put_count,
        rail_sig_arrived,
        hybrid_barrier_epoch,
        recv_overflow);
`, routesPerRank, srcRank, srcRank*tokensPerRank*hiddenDim, srcRank*routesPerRank, srcRank*routesPerRank)
	}

	recvElems := totalRanks * maxSlots * hiddenDim
	res, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: launchBuilder.String(),
		Buffers: []cudahostemu.Buffer{
			{Name: "all_x", CType: "float", Data: f32Bytes(allX)},
			{Name: "all_dst_ranks", CType: "int32_t", Data: i32Bytes(allDstRanks)},
			{Name: "all_dst_slots", CType: "int32_t", Data: i32Bytes(allDstSlots)},
			{Name: "lsa_sym_recv", CType: "float", Data: make([]byte, recvElems*4)},
			{Name: "gin_rail_recv", CType: "float", Data: make([]byte, recvElems*4)},
			{Name: "lsa_store_count", CType: "uint32_t", Data: make([]byte, totalRanks*4)},
			{Name: "rail_put_count", CType: "uint32_t", Data: make([]byte, numRacks*numRacks*4)},
			{Name: "rail_sig_arrived", CType: "uint32_t", Data: make([]byte, totalRanks*4)},
			{Name: "hybrid_barrier_epoch", CType: "uint32_t", Data: make([]byte, totalRanks*4)},
			{Name: "recv_overflow", CType: "uint32_t", Data: make([]byte, totalRanks*4)},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("cudahostemu.Run: %v", err)
	}

	gotLsaRecv := bytesF32(res["lsa_sym_recv"])
	gotGinRecv := bytesF32(res["gin_rail_recv"])
	gotLsaCount := bytesU32(res["lsa_store_count"])
	gotRailPuts := bytesU32(res["rail_put_count"])
	gotRailSigs := bytesU32(res["rail_sig_arrived"])
	gotEpochs := bytesU32(res["hybrid_barrier_epoch"])
	for r, n := range bytesU32(res["recv_overflow"]) {
		if n != 0 {
			t.Fatalf("recv_overflow[%d] = %d for routes that fit", r, n)
		}
	}

	for r := 0; r < totalRanks; r++ {
		if gotLsaCount[r] != wantLsaStores[r] {
			t.Fatalf("lsa_store_count[%d] = %d, want %d", r, gotLsaCount[r], wantLsaStores[r])
		}
		if gotRailSigs[r] != wantRailSigs[r] {
			t.Fatalf("rail_sig_arrived[%d] = %d, want %d", r, gotRailSigs[r], wantRailSigs[r])
		}
		if gotEpochs[r] != 1 {
			t.Fatalf("hybrid_barrier_epoch[%d] = %d, want 1", r, gotEpochs[r])
		}
	}
	for i, want := range wantRailPuts {
		if gotRailPuts[i] != want {
			t.Fatalf("rail_put_count[%d] = %d, want %d", i, gotRailPuts[i], want)
		}
	}

	// Verify every routed activation row landed in the exact LSA or GIN window slot.
	for srcRank := 0; srcRank < totalRanks; srcRank++ {
		srcRack := srcRank / ranksPerRack
		for tok := 0; tok < tokensPerRank; tok++ {
			srcRow := allX[(srcRank*tokensPerRank+tok)*hiddenDim : (srcRank*tokensPerRank+tok+1)*hiddenDim]
			for k := 0; k < topK; k++ {
				routeIdx := srcRank*routesPerRank + tok*topK + k
				dstRank := int(allDstRanks[routeIdx])
				dstSlot := int(allDstSlots[routeIdx])
				dstRack := dstRank / ranksPerRack
				rowOff := (dstRank*maxSlots + dstSlot) * hiddenDim

				var gotRow []float32
				if dstRack == srcRack {
					gotRow = gotLsaRecv[rowOff : rowOff+hiddenDim]
				} else {
					gotRow = gotGinRecv[rowOff : rowOff+hiddenDim]
				}
				for c := 0; c < hiddenDim; c++ {
					if math.Float32bits(gotRow[c]) != math.Float32bits(srcRow[c]) {
						t.Fatalf("srcRank=%d tok=%d k=%d col=%d got %v, want %v",
							srcRank, tok, k, c, gotRow[c], srcRow[c])
					}
				}
			}
		}
	}
}

func TestGINHybridWideEPDispatchValidation(t *testing.T) {
	bad := [][5]int{
		{0, 16, 2, 2, 2},
		{4, 0, 2, 2, 2},
		{4, 16, 0, 2, 2},
		{4, 16, 2, 0, 2},
		{4, 16, 2, 2, 0},
	}
	for i, args := range bad {
		if _, err := GINHybridWideEPDispatch(args[0], args[1], args[2], args[3], args[4]); err == nil {
			t.Fatalf("case %d (%v): expected error", i, args)
		}
	}
}

// TestGINHybridWideEPDispatchOverflow checks that a route to a slot past
// the receive rows, or to a rank past the last, is counted in
// recv_overflow and not written, and that a masked route is neither.
func TestGINHybridWideEPDispatchOverflow(t *testing.T) {
	const S, H, K, perRack, racks = 2, 4, 2, 2, 1
	const ranks = perRack * racks
	maxSlots := moonep.WorstCaseRecvRows(ranks, S, K)
	src, err := GINHybridWideEPDispatch(S, H, K, perRack, racks)
	if err != nil {
		t.Fatal(err)
	}
	dstRanks := []int32{1, ranks, -1, 1}
	dstSlots := []int32{int32(maxSlots), 0, 0, -1}
	recv := cudahostemu.Poison(ranks * maxSlots * H * 4)
	res, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf(`
    EG_LAUNCH(nvl72_gin_hybrid_dispatch, dim3(%d), dim3(16), 0, nullptr,
        0, x, dst_ranks, dst_slots, lsa_sym_recv, gin_rail_recv,
        lsa_store_count, rail_put_count, rail_sig_arrived, hybrid_barrier_epoch, recv_overflow);
`, S*K),
		Buffers: []cudahostemu.Buffer{
			{Name: "x", CType: "float", Data: f32Bytes(make([]float32, S*H))},
			{Name: "dst_ranks", CType: "int32_t", Data: i32Bytes(dstRanks)},
			{Name: "dst_slots", CType: "int32_t", Data: i32Bytes(dstSlots)},
			{Name: "lsa_sym_recv", CType: "float", Data: recv},
			{Name: "gin_rail_recv", CType: "float", Data: recv},
			{Name: "lsa_store_count", CType: "uint32_t", Data: make([]byte, ranks*4)},
			{Name: "rail_put_count", CType: "uint32_t", Data: make([]byte, racks*racks*4)},
			{Name: "rail_sig_arrived", CType: "uint32_t", Data: make([]byte, ranks*4)},
			{Name: "hybrid_barrier_epoch", CType: "uint32_t", Data: make([]byte, ranks*4)},
			{Name: "recv_overflow", CType: "uint32_t", Data: make([]byte, ranks*4)},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("cudahostemu.Run: %v", err)
	}
	if got := bytesU32(res["recv_overflow"]); got[0] != 3 || got[1] != 0 {
		t.Errorf("recv_overflow = %v, want [3 0]: a slot past the rows, a rank past the last, a negative slot", got)
	}
	if !bytes.Equal(res["lsa_sym_recv"], recv) || !bytes.Equal(res["gin_rail_recv"], recv) {
		t.Error("an overflowed route was written")
	}
	if got := bytesU32(res["lsa_store_count"]); slices.ContainsFunc(got, func(n uint32) bool { return n != 0 }) {
		t.Errorf("lsa_store_count = %v, want zeros", got)
	}
}
