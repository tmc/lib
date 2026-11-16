package egservecmd

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

// TestOccupancyMapCliffTableAndConstants pins the limits and cliff table of
// two architectures whose per-SM limits differ, so that one cannot be drawn
// with the other's: GB10's 100 KB and 48 warps per SM, and H200's 228 KB and
// 64 warps, where a CTA may opt in to 227 KB, not all 228.
func TestOccupancyMapCliffTableAndConstants(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    2,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	iters, err := srv.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		t.Fatalf("BuildKernelStreamIterations: %v", err)
	}

	tests := []struct {
		arch, product              string
		perSM, perCTA, warps, ctas int
		cliffs                     []OccupancyCliffStep
	}{
		{
			arch: "sm_121a", product: "GB10",
			perSM: 102400, perCTA: 101376, warps: 48, ctas: 24,
			cliffs: []OccupancyCliffStep{
				{MaxRegsPerThread: 32, MaxSharedBytesCTA: 17066, ActiveCTAsPerSM: 6, ActiveWarpsPerSM: 48, OccupancyPct: 100.0, LimitingResource: "WARP_SLOTS"},
				{MaxRegsPerThread: 40, MaxSharedBytesCTA: 17066, ActiveCTAsPerSM: 6, ActiveWarpsPerSM: 48, OccupancyPct: 100.0, LimitingResource: "WARP_SLOTS"},
				{MaxRegsPerThread: 64, MaxSharedBytesCTA: 25600, ActiveCTAsPerSM: 4, ActiveWarpsPerSM: 32, OccupancyPct: 66.7, LimitingResource: "REGISTERS"},
				{MaxRegsPerThread: 80, MaxSharedBytesCTA: 34133, ActiveCTAsPerSM: 3, ActiveWarpsPerSM: 24, OccupancyPct: 50.0, LimitingResource: "REGISTERS"},
				{MaxRegsPerThread: 128, MaxSharedBytesCTA: 51200, ActiveCTAsPerSM: 2, ActiveWarpsPerSM: 16, OccupancyPct: 33.3, LimitingResource: "REGISTERS"},
				{MaxRegsPerThread: 255, MaxSharedBytesCTA: 101376, ActiveCTAsPerSM: 1, ActiveWarpsPerSM: 8, OccupancyPct: 16.7, LimitingResource: "REGISTERS"},
			},
		},
		{
			arch: "sm_90a", product: "", // the H100s and the H200 share per-SM limits
			perSM: 233472, perCTA: 232448, warps: 64, ctas: 32,
			cliffs: []OccupancyCliffStep{
				{MaxRegsPerThread: 32, MaxSharedBytesCTA: 29184, ActiveCTAsPerSM: 8, ActiveWarpsPerSM: 64, OccupancyPct: 100.0, LimitingResource: "WARP_SLOTS"},
				{MaxRegsPerThread: 40, MaxSharedBytesCTA: 38912, ActiveCTAsPerSM: 6, ActiveWarpsPerSM: 48, OccupancyPct: 75.0, LimitingResource: "REGISTERS"},
				{MaxRegsPerThread: 64, MaxSharedBytesCTA: 58368, ActiveCTAsPerSM: 4, ActiveWarpsPerSM: 32, OccupancyPct: 50.0, LimitingResource: "REGISTERS"},
				{MaxRegsPerThread: 80, MaxSharedBytesCTA: 77824, ActiveCTAsPerSM: 3, ActiveWarpsPerSM: 24, OccupancyPct: 37.5, LimitingResource: "REGISTERS"},
				{MaxRegsPerThread: 128, MaxSharedBytesCTA: 116736, ActiveCTAsPerSM: 2, ActiveWarpsPerSM: 16, OccupancyPct: 25.0, LimitingResource: "REGISTERS"},
				{MaxRegsPerThread: 255, MaxSharedBytesCTA: 232448, ActiveCTAsPerSM: 1, ActiveWarpsPerSM: 8, OccupancyPct: 12.5, LimitingResource: "REGISTERS"},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.arch, func(t *testing.T) {
			rep, err := BuildOccupancyPhaseSpaceReport(tt.arch, iters)
			if err != nil {
				t.Fatalf("BuildOccupancyPhaseSpaceReport: %v", err)
			}
			if rep.Arch != tt.arch || rep.Product != tt.product {
				t.Fatalf("Arch, Product = %q, %q, want %q, %q", rep.Arch, rep.Product, tt.arch, tt.product)
			}
			if rep.MaxRegistersPerSM != 65536 || rep.ThreadsPerCTA != 256 {
				t.Fatalf("MaxRegistersPerSM, ThreadsPerCTA = %d, %d, want 65536, 256", rep.MaxRegistersPerSM, rep.ThreadsPerCTA)
			}
			if rep.MaxSharedMemPerSM != tt.perSM || rep.MaxSharedMemPerCTA != tt.perCTA ||
				rep.MaxWarpsPerSM != tt.warps || rep.MaxCTAsPerSM != tt.ctas {
				t.Fatalf("limits = %d/SM %d/CTA %d warps %d CTAs, want %d %d %d %d",
					rep.MaxSharedMemPerSM, rep.MaxSharedMemPerCTA, rep.MaxWarpsPerSM, rep.MaxCTAsPerSM,
					tt.perSM, tt.perCTA, tt.warps, tt.ctas)
			}
			if len(rep.CliffTable) != len(tt.cliffs) {
				t.Fatalf("len(CliffTable) = %d, want %d", len(rep.CliffTable), len(tt.cliffs))
			}
			for i, want := range tt.cliffs {
				if got := rep.CliffTable[i]; got != want {
					t.Errorf("CliffTable[%d] = %+v, want %+v", i, got, want)
				}
				if got := rep.CliffTable[i].MaxSharedBytesCTA; got > rep.MaxSharedMemPerCTA {
					t.Errorf("CliffTable[%d].MaxSharedBytesCTA = %d, above the per-CTA limit %d", i, got, rep.MaxSharedMemPerCTA)
				}
			}
		})
	}
}

// TestOccupancyMapRefusesUnknownArch checks that an architecture with no
// cudadevicetable profile is refused rather than drawn with another's limits.
func TestOccupancyMapRefusesUnknownArch(t *testing.T) {
	iters := []KernelStreamIteration{{Iteration: 0, MaxRegs: 64}}
	for _, arch := range []string{"", "sm_999", "h300"} {
		if rep, err := BuildOccupancyPhaseSpaceReport(arch, iters); err == nil {
			t.Errorf("BuildOccupancyPhaseSpaceReport(%q) = %s %d B/SM, want error", arch, rep.Product, rep.MaxSharedMemPerSM)
		}
	}
	// Rubin's per-SM limits are the programming guide's for 10.7.
	rep, err := BuildOccupancyPhaseSpaceReport("sm_107a", iters)
	if err != nil || rep.MaxSharedMemPerSM != 328<<10 || rep.MaxSharedMemPerCTA != 327<<10 || rep.MaxWarpsPerSM != 32 {
		t.Errorf("BuildOccupancyPhaseSpaceReport(sm_107a) = %+v, %v; want 328 KB/SM, 327 KB/CTA, 32 warps", rep, err)
	}
}

func TestOccupancyMap24CandidatesAndMargins(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    2,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	iters, err := srv.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		t.Fatalf("BuildKernelStreamIterations: %v", err)
	}
	if len(iters) != 24 {
		t.Fatalf("len(iters) = %d, want 24", len(iters))
	}

	rep, err := BuildOccupancyPhaseSpaceReport("sm_121a", iters)
	if err != nil {
		t.Fatalf("BuildOccupancyPhaseSpaceReport: %v", err)
	}
	if len(rep.CandidateCoordinates) != 24 {
		t.Fatalf("len(CandidateCoordinates) = %d, want 24", len(rep.CandidateCoordinates))
	}

	// The registers and shared memory are ptxas's for sm_121a in
	// testdata/multiarch.txtar. GB10 has 48 warp slots per SM, so every
	// candidate, at 17 to 28 registers, is limited by warp slots.
	for _, tc := range []struct {
		iter, regs, shared, margin int
	}{
		{0, 18, 5120, 14},
		{3, 17, 5120, 15},
		{8, 19, 4096, 13},
		{10, 28, 5120, 4},
		{11, 23, 5248, 9},
		{23, 23, 5120, 9},
	} {
		c := rep.CandidateCoordinates[tc.iter]
		want := CandidateOccupancyCoord{
			Iteration: tc.iter, Phase: iters[tc.iter].Phase,
			RegsPerThread: tc.regs, SharedBytesPerCTA: tc.shared,
			ActiveCTAsPerSM: 6, ActiveWarpsPerSM: 48, OccupancyPct: 100,
			MarginToNextCliffRegs: tc.margin, LimitingResource: "WARP_SLOTS",
		}
		if c != want {
			t.Errorf("candidate #%02d = %+v, want %+v", tc.iter, c, want)
		}
	}

	// A candidate with no recorded register count has no place in the
	// staircase rather than a default one.
	unknown, err := BuildOccupancyPhaseSpaceReport("sm_121a", []KernelStreamIteration{{Iteration: 7}})
	if err != nil {
		t.Fatal(err)
	}
	if c := unknown.CandidateCoordinates[0]; c.LimitingResource != "unknown" || c.ActiveCTAsPerSM != 0 || c.RegsPerThread != 0 {
		t.Errorf("unrecorded candidate = %+v, want limiting resource unknown and no occupancy", c)
	}

	// A CTA over its step's shared budget is limited by shared memory; one
	// over GB10's 99 KB opt-in limit does not launch at all.
	for _, tc := range []struct {
		shared, ctas int
		occ          float64
	}{
		{shared: 60000, ctas: 1, occ: 16.7},
		{shared: 120000, ctas: 0, occ: 0},
	} {
		iter := KernelStreamIteration{
			Iteration: 99,
			Phase:     "synthetic_smem_bound",
			Promoted:  true,
			MaxRegs:   32,
			Stages:    []AnnotatedStageSummary{{RegistersPerThread: 32, SharedBytes: tc.shared}},
		}
		smemRep, err := BuildOccupancyPhaseSpaceReport("sm_121a", []KernelStreamIteration{iter})
		if err != nil {
			t.Fatalf("BuildOccupancyPhaseSpaceReport(smemBound): %v", err)
		}
		sc := smemRep.CandidateCoordinates[0]
		if sc.LimitingResource != "SHARED_MEM" || sc.ActiveCTAsPerSM != tc.ctas || sc.OccupancyPct != tc.occ {
			t.Errorf("%d B smem-bound coord = %+v, want SHARED_MEM, %d CTA/SM, %v%%", tc.shared, sc, tc.ctas, tc.occ)
		}
	}
}

func TestOccupancyMapHTTPHandler(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    2,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v1/kernels/occupancy-map?arch=sm_121a&mode=simple&bucket=1", nil)
	rec := httptest.NewRecorder()
	srv.handleKernelsOccupancyMap(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", rec.Code, rec.Body.String())
	}

	var rep OccupancyPhaseSpaceReport
	if err := json.Unmarshal(rec.Body.Bytes(), &rep); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if rep.Arch != "sm_121a" {
		t.Fatalf("Arch = %q, want sm_121a", rep.Arch)
	}
	if len(rep.CliffTable) != 6 {
		t.Fatalf("len(CliffTable) = %d, want 6", len(rep.CliffTable))
	}
	if len(rep.CandidateCoordinates) != 24 {
		t.Fatalf("len(CandidateCoordinates) = %d, want 24", len(rep.CandidateCoordinates))
	}

	// Verify POST returns 405 Method Not Allowed.
	postReq := httptest.NewRequest(http.MethodPost, "/v1/kernels/occupancy-map", nil)
	postRec := httptest.NewRecorder()
	srv.handleKernelsOccupancyMap(postRec, postReq)
	if postRec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST status = %d, want 405", postRec.Code)
	}
}
