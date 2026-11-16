package egservecmd

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

func TestBankLivenessSimulateWarpBankAccess(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	iters, err := srv.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		t.Fatalf("BuildKernelStreamIterations: %v", err)
	}
	if len(iters) != 24 {
		t.Fatalf("expected 24 simple iterations, got %d", len(iters))
	}

	// #00..#04: tree_reduce_unswizzled (2-way bank fold)
	for idx := 0; idx <= 4; idx++ {
		ba := SimulateWarpBankAccess(iters[idx])
		if ba.SwizzleMode != "tree_reduce_unswizzled" || ba.MaxWayConflict != 2 || ba.ConflictFree {
			t.Errorf("iter #%02d: got swizzle=%q conflict=%d free=%v, want tree_reduce_unswizzled/2/false",
				idx, ba.SwizzleMode, ba.MaxWayConflict, ba.ConflictFree)
		}
	}

	// #05..#09: uniform_broadcast (1-way conflict-free)
	for idx := 5; idx <= 9; idx++ {
		ba := SimulateWarpBankAccess(iters[idx])
		if ba.SwizzleMode != "uniform_broadcast" || ba.MaxWayConflict != 1 || !ba.ConflictFree {
			t.Errorf("iter #%02d: got swizzle=%q conflict=%d free=%v, want uniform_broadcast/1/true",
				idx, ba.SwizzleMode, ba.MaxWayConflict, ba.ConflictFree)
		}
	}

	// #10: linear_unswizzled_8way (8-way LDS.128 bank conflict)
	ba10 := SimulateWarpBankAccess(iters[10])
	if ba10.MaxWayConflict != 8 || ba10.ConflictFree || ba10.SwizzleMode != "linear_unswizzled_8way" {
		t.Fatalf("iter #10: got %+v, want MaxWayConflict=8, ConflictFree=false, SwizzleMode=linear_unswizzled_8way", ba10)
	}
	for lane := 0; lane < 32; lane++ {
		wantBank := (lane * 16) % 32
		if ba10.LaneToBank[lane] != wantBank {
			t.Errorf("iter #10 lane %d: got bank %d, want %d", lane, ba10.LaneToBank[lane], wantBank)
		}
	}

	// #11: pad_stride33_scalar (ConflictFree=true, WavefrontTransactions=4)
	ba11 := SimulateWarpBankAccess(iters[11])
	if !ba11.ConflictFree || ba11.MaxWayConflict != 1 || ba11.WavefrontTransactions != 4 || ba11.SwizzleMode != "pad_stride33_scalar" {
		t.Fatalf("iter #11: got %+v, want ConflictFree=true, MaxWayConflict=1, WavefrontTransactions=4, SwizzleMode=pad_stride33_scalar", ba11)
	}

	// #12: Swizzle64B (swizzle_64b_xor, MaxWayConflict=2)
	ba12 := SimulateWarpBankAccess(iters[12])
	if ba12.SwizzleMode != "swizzle_64b_xor" || ba12.MaxWayConflict != 2 || ba12.WavefrontTransactions != 2 || ba12.ConflictFree {
		t.Fatalf("iter #12: got %+v, want SwizzleMode=swizzle_64b_xor, MaxWayConflict=2, WavefrontTransactions=2, ConflictFree=false", ba12)
	}
	if !strings.Contains(ba12.AccessPattern, "Swizzle64B") && !strings.Contains(ba12.Summary, "Swizzle64B") {
		t.Errorf("iter #12: expected Swizzle64B description in AccessPattern or Summary, got %q / %q", ba12.AccessPattern, ba12.Summary)
	}

	// #13..#23: Swizzle128B LOP3.LUT bijection (MaxWayConflict=1, all 32 banks hit exactly once)
	for idx := 13; idx <= 23; idx++ {
		ba := SimulateWarpBankAccess(iters[idx])
		if ba.SwizzleMode != "swizzle_128b_lop3" || ba.MaxWayConflict != 1 || ba.WavefrontTransactions != 1 || !ba.ConflictFree {
			t.Fatalf("iter #%02d: got %+v, want swizzle_128b_lop3, MaxWayConflict=1, WavefrontTransactions=1, ConflictFree=true", idx, ba)
		}
		for b := 0; b < 32; b++ {
			if ba.BankHitCounts[b] != 1 {
				t.Fatalf("iter #%02d bank %d: got hit count %d, want 1", idx, b, ba.BankHitCounts[b])
			}
		}
	}
}

func TestBankLivenessAnalyzeCandidate(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	iters, err := srv.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		t.Fatalf("BuildKernelStreamIterations: %v", err)
	}

	// Peak live general registers computed by cudasass liveness over the
	// recorded sm_121a listing (CUDA 13.4), per candidate. A change to the
	// record, the analysis or the call handling shows up here.
	wantPeak := [24]int{14, 15, 13, 13, 13, 13, 13, 14, 14, 19, 24, 19, 17, 17, 17, 17, 17, 16, 17, 18, 18, 18, 18, 18}
	for idx, it := range iters {
		rep := AnalyzeCandidateBankAndLiveness(it)
		if rep.LivenessUnknown != "" {
			t.Fatalf("iter #%02d: liveness unknown: %s", idx, rep.LivenessUnknown)
		}
		if rep.PeakLiveRegs != wantPeak[idx] {
			t.Errorf("iter #%02d: PeakLiveRegs=%d, want %d", idx, rep.PeakLiveRegs, wantPeak[idx])
		}
		// Live registers cannot exceed the registers ptxas allocated.
		if rep.AllocatedRegs != it.MaxRegs || rep.PeakLiveRegs > rep.AllocatedRegs {
			t.Errorf("iter #%02d: PeakLiveRegs=%d AllocatedRegs=%d MaxRegs=%d", idx, rep.PeakLiveRegs, rep.AllocatedRegs, it.MaxRegs)
		}
	}

	// A candidate whose source is not the recorded one, or another
	// architecture, has no liveness.
	edited := iters[3]
	edited.CUDALines = append(slices.Clone(edited.CUDALines), "// edited")
	if rep := AnalyzeCandidateBankAndLiveness(edited); rep.PeakLiveRegs != 0 || rep.LivenessUnknown == "" {
		t.Errorf("edited #03: PeakLiveRegs=%d LivenessUnknown=%q, want unknown", rep.PeakLiveRegs, rep.LivenessUnknown)
	}
	other := iters[3]
	other.Arch = "sm_90a"
	if rep := AnalyzeCandidateBankAndLiveness(other); rep.PeakLiveRegs != 0 || rep.LivenessUnknown == "" {
		t.Errorf("sm_90a #03: PeakLiveRegs=%d LivenessUnknown=%q, want unknown", rep.PeakLiveRegs, rep.LivenessUnknown)
	}

	// #23: ConflictFree == true
	rep23 := AnalyzeCandidateBankAndLiveness(iters[23])
	if !rep23.BankAnalysis.ConflictFree || rep23.BankAnalysis.MaxWayConflict != 1 {
		t.Fatalf("iter #23: expected ConflictFree=true and MaxWayConflict=1, got %+v", rep23.BankAnalysis)
	}
}

func TestBankLivenessHTTPHandler(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{Arch: "sm_121a"})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	// 1. Full trajectory response
	reqAll := httptest.NewRequest(http.MethodGet, "/v1/kernels/bank-liveness", nil)
	recAll := httptest.NewRecorder()
	srv.handleKernelsBankLiveness(recAll, reqAll)
	if recAll.Code != http.StatusOK {
		t.Fatalf("GET /v1/kernels/bank-liveness status=%d body=%s", recAll.Code, recAll.Body.String())
	}
	var respAll TrajectoryBankLivenessResponse
	if err := json.Unmarshal(recAll.Body.Bytes(), &respAll); err != nil {
		t.Fatalf("decode full response: %v", err)
	}
	if respAll.Arch != "sm_121a" {
		t.Errorf("Arch=%q, want sm_121a", respAll.Arch)
	}
	if len(respAll.Reports) != 24 {
		t.Fatalf("len(Reports)=%d, want 24", len(respAll.Reports))
	}

	// 2. Single candidate query (?iter=10)
	req10 := httptest.NewRequest(http.MethodGet, "/v1/kernels/bank-liveness?iter=10", nil)
	rec10 := httptest.NewRecorder()
	srv.handleKernelsBankLiveness(rec10, req10)
	if rec10.Code != http.StatusOK {
		t.Fatalf("GET /v1/kernels/bank-liveness?iter=10 status=%d body=%s", rec10.Code, rec10.Body.String())
	}
	var resp10 TrajectoryBankLivenessResponse
	if err := json.Unmarshal(rec10.Body.Bytes(), &resp10); err != nil {
		t.Fatalf("decode iter=10 response: %v", err)
	}
	if len(resp10.Reports) != 1 {
		t.Fatalf("len(Reports)=%d, want 1", len(resp10.Reports))
	}
	if resp10.Reports[0].Iteration != 10 || resp10.Reports[0].BankAnalysis.MaxWayConflict != 8 {
		t.Errorf("iter=10 report mismatch: %+v", resp10.Reports[0])
	}
}
