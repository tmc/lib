package cudamega_test

import (
	"bytes"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func TestPartitionRoleSplit(t *testing.T) {
	if got := cudamega.RoleTrain.String(); got != "train" {
		t.Fatalf("RoleTrain.String() = %q, want \"train\"", got)
	}
	if got := cudamega.RoleServe.String(); got != "serve" {
		t.Fatalf("RoleServe.String() = %q, want \"serve\"", got)
	}
	if got := cudamega.RoleSim.String(); got != "sim" {
		t.Fatalf("RoleSim.String() = %q, want \"sim\"", got)
	}
	if got := cudamega.Role(99).String(); got != "Role(99)" {
		t.Fatalf("Role(99).String() = %q, want \"Role(99)\"", got)
	}

	tests := []struct {
		name    string
		split   cudamega.RoleSplit
		wantErr bool
	}{
		{
			name: "valid GB10 split",
			split: cudamega.RoleSplit{
				TrainSMs:      36,
				ServeSMs:      8,
				SimSMs:        4,
				BlocksPerSM:   1,
				ThreadsPerCTA: 128,
			},
			wantErr: false,
		},
		{
			name: "valid B200 split with 2 blocks per SM",
			split: cudamega.RoleSplit{
				TrainSMs:      116,
				ServeSMs:      24,
				SimSMs:        8,
				BlocksPerSM:   2,
				ThreadsPerCTA: 256,
			},
			wantErr: false,
		},
		{
			name: "zero TrainSMs",
			split: cudamega.RoleSplit{
				TrainSMs:      0,
				ServeSMs:      8,
				SimSMs:        4,
				BlocksPerSM:   1,
				ThreadsPerCTA: 128,
			},
			wantErr: true,
		},
		{
			name: "zero ServeSMs",
			split: cudamega.RoleSplit{
				TrainSMs:      36,
				ServeSMs:      0,
				SimSMs:        4,
				BlocksPerSM:   1,
				ThreadsPerCTA: 128,
			},
			wantErr: true,
		},
		{
			name: "zero SimSMs",
			split: cudamega.RoleSplit{
				TrainSMs:      36,
				ServeSMs:      8,
				SimSMs:        0,
				BlocksPerSM:   1,
				ThreadsPerCTA: 128,
			},
			wantErr: true,
		},
		{
			name: "BlocksPerSM zero",
			split: cudamega.RoleSplit{
				TrainSMs:      4,
				ServeSMs:      2,
				SimSMs:        1,
				BlocksPerSM:   0,
				ThreadsPerCTA: 128,
			},
			wantErr: true,
		},
		{
			name: "BlocksPerSM exceeds 8",
			split: cudamega.RoleSplit{
				TrainSMs:      4,
				ServeSMs:      2,
				SimSMs:        1,
				BlocksPerSM:   9,
				ThreadsPerCTA: 128,
			},
			wantErr: true,
		},
		{
			name: "ThreadsPerCTA not warp multiple",
			split: cudamega.RoleSplit{
				TrainSMs:      4,
				ServeSMs:      2,
				SimSMs:        1,
				BlocksPerSM:   1,
				ThreadsPerCTA: 100,
			},
			wantErr: true,
		},
		{
			name: "ThreadsPerCTA exceeds 1024",
			split: cudamega.RoleSplit{
				TrainSMs:      4,
				ServeSMs:      2,
				SimSMs:        1,
				BlocksPerSM:   1,
				ThreadsPerCTA: 2048,
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.split.Validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("Validate() error = %v, wantErr %v", err, tc.wantErr)
			}
		})
	}

	split := cudamega.RoleSplit{
		TrainSMs:      4,
		ServeSMs:      2,
		SimSMs:        1,
		BlocksPerSM:   2,
		ThreadsPerCTA: 128,
	}
	if got := split.TotalSMs(); got != 7 {
		t.Fatalf("TotalSMs() = %d, want 7", got)
	}
	if got := split.TotalCTAs(); got != 14 {
		t.Fatalf("TotalCTAs() = %d, want 14", got)
	}

	// SM 0..1 -> Serve, SM 2 -> Sim, SM 3..6 -> Train, SM 7 -> Serve (modulo wrap).
	wantSMRoles := []cudamega.Role{
		cudamega.RoleServe,
		cudamega.RoleServe,
		cudamega.RoleSim,
		cudamega.RoleTrain,
		cudamega.RoleTrain,
		cudamega.RoleTrain,
		cudamega.RoleTrain,
		cudamega.RoleServe,
	}
	for sm, want := range wantSMRoles {
		if got := split.RoleForSM(uint32(sm)); got != want {
			t.Errorf("RoleForSM(%d) = %v, want %v", sm, got, want)
		}
	}
	// With BlocksPerSM=2, CTAs 0..3 -> Serve, CTAs 4..5 -> Sim, CTAs 6..13 -> Train.
	for cta := uint32(0); cta < split.TotalCTAs(); cta++ {
		want := split.RoleForSM(cta / 2)
		if got := split.RoleForCTA(cta); got != want {
			t.Errorf("RoleForCTA(%d) = %v, want %v", cta, got, want)
		}
	}
}

func TestPartitionPhaseValidation(t *testing.T) {
	validSplit := cudamega.RoleSplit{
		TrainSMs:      4,
		ServeSMs:      2,
		SimSMs:        1,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	validPhases := []cudamega.PhaseSpec{
		{Name: "P0", Kind: 1, NumTasks: 2},
		{Name: "P1", Kind: 2, NumTasks: 2, Deps: []int{0}},
	}

	if _, err := cudamega.NewPartitionedProgram(validSplit, validPhases, validPhases, validPhases, 0, 4, 4); err == nil {
		t.Fatal("expected error for trainSteps=0")
	}
	if _, err := cudamega.NewPartitionedProgram(validSplit, validPhases, validPhases, validPhases, 4, 0, 4); err == nil {
		t.Fatal("expected error for serveTokens=0")
	}
	if _, err := cudamega.NewPartitionedProgram(validSplit, validPhases, validPhases, validPhases, 4, 4, 0); err == nil {
		t.Fatal("expected error for simFrames=0")
	}
	if _, err := cudamega.NewPartitionedProgram(validSplit, nil, validPhases, validPhases, 4, 4, 4); err == nil {
		t.Fatal("expected error for empty trainPhases")
	}

	badPhaseCases := []struct {
		name   string
		phases []cudamega.PhaseSpec
	}{
		{
			name: "empty phase name",
			phases: []cudamega.PhaseSpec{
				{Name: "  ", Kind: 1, NumTasks: 1},
			},
		},
		{
			name: "zero NumTasks",
			phases: []cudamega.PhaseSpec{
				{Name: "P0", Kind: 1, NumTasks: 0},
			},
		},
		{
			name: "self dependency",
			phases: []cudamega.PhaseSpec{
				{Name: "P0", Kind: 1, NumTasks: 1, Deps: []int{0}},
			},
		},
		{
			name: "forward dependency",
			phases: []cudamega.PhaseSpec{
				{Name: "P0", Kind: 1, NumTasks: 1, Deps: []int{1}},
				{Name: "P1", Kind: 2, NumTasks: 1},
			},
		},
		{
			name: "negative dependency",
			phases: []cudamega.PhaseSpec{
				{Name: "P0", Kind: 1, NumTasks: 1},
				{Name: "P1", Kind: 2, NumTasks: 1, Deps: []int{-1}},
			},
		},
		{
			name: "duplicate dependency",
			phases: []cudamega.PhaseSpec{
				{Name: "P0", Kind: 1, NumTasks: 1},
				{Name: "P1", Kind: 2, NumTasks: 1, Deps: []int{0, 0}},
			},
		},
		{
			name: "two-phase cycle",
			phases: []cudamega.PhaseSpec{
				{Name: "P0", Kind: 1, NumTasks: 1, Deps: []int{1}},
				{Name: "P1", Kind: 2, NumTasks: 1, Deps: []int{0}},
			},
		},
	}

	for _, tc := range badPhaseCases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := cudamega.NewPartitionedProgram(validSplit, tc.phases, validPhases, validPhases, 4, 4, 4); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}
}

func TestPartitionSimulateCPUAndKernelSource(t *testing.T) {
	split := cudamega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, 24, 16, 12)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram failed: %v", err)
	}

	src, entry, err := prog.KernelSource()
	if err != nil {
		t.Fatalf("KernelSource() failed: %v", err)
	}
	if entry != "cudamega_partitioned_tri_worker" {
		t.Fatalf("entry = %q, want \"cudamega_partitioned_tri_worker\"", entry)
	}
	for _, needle := range []string{
		"cudamega_partitioned_tri_worker",
		"%%smid",
		"ld.acquire.gpu.global.s32",
		"nanosleep.u32",
		"__threadfence()",
		"atomicAdd",
		"encode_bf16_rne",
		"doom_render_pixel",
	} {
		if !strings.Contains(src, needle) {
			t.Errorf("KernelSource() missing %q", needle)
		}
	}

	initWeights := make([]float32, 64)
	for i := range initWeights {
		initWeights[i] = float32(math.Sin(float64(i+1)*0.23)) * 0.4
	}
	dataTokens := make([]int32, 32)
	for i := range dataTokens {
		dataTokens[i] = int32((i*7 + 5) % 31)
	}
	promptTokens := []int32{3, 11, 7, 19, 23, 5, 13, 29}

	r1, err := prog.SimulateCPU(initWeights, dataTokens, promptTokens)
	if err != nil {
		t.Fatalf("SimulateCPU failed: %v", err)
	}
	if r1.KernelLaunches != 1 {
		t.Errorf("KernelLaunches = %d, want 1", r1.KernelLaunches)
	}
	if r1.TrainStepsDone != 24 {
		t.Errorf("TrainStepsDone = %d, want 24", r1.TrainStepsDone)
	}
	if r1.TrainTasksDone != 24*12 {
		t.Errorf("TrainTasksDone = %d, want %d", r1.TrainTasksDone, 24*12)
	}
	if r1.ServeTasksDone != 16*5 {
		t.Errorf("ServeTasksDone = %d, want %d", r1.ServeTasksDone, 16*5)
	}
	if r1.SimFramesDone != 12 {
		t.Errorf("SimFramesDone = %d, want 12", r1.SimFramesDone)
	}
	if !(r1.FinalLoss < r1.InitialLoss) {
		t.Errorf("FinalLoss (%f) not less than InitialLoss (%f)", r1.FinalLoss, r1.InitialLoss)
	}
	if len(r1.LossHistory) != 24 {
		t.Errorf("len(LossHistory) = %d, want 24", len(r1.LossHistory))
	}
	if len(r1.UpdatedWeights) != len(initWeights) {
		t.Errorf("len(UpdatedWeights) = %d, want %d", len(r1.UpdatedWeights), len(initWeights))
	}
	if len(r1.WorkingBF16) != len(initWeights) {
		t.Errorf("len(WorkingBF16) = %d, want %d", len(r1.WorkingBF16), len(initWeights))
	}
	if len(r1.ServedTokens) != 16 {
		t.Fatalf("len(ServedTokens) = %d, want 16", len(r1.ServedTokens))
	}
	for i, tok := range r1.ServedTokens {
		if tok <= 0 {
			t.Errorf("ServedTokens[%d] = %d, want > 0", i, tok)
		}
	}
	if len(r1.FrameChecksums) != 12 {
		t.Fatalf("len(FrameChecksums) = %d, want 12", len(r1.FrameChecksums))
	}
	for i, csum := range r1.FrameChecksums {
		if csum == 0 {
			t.Errorf("FrameChecksums[%d] = 0, want non-zero", i)
		}
	}
	if r1.FrameChecksums[0] == r1.FrameChecksums[len(r1.FrameChecksums)-1] {
		t.Errorf("first and last frame checksums are identical (%#x), expected camera progression", r1.FrameChecksums[0])
	}
	if r1.FrameWidth != 64 || r1.FrameHeight != 64 {
		t.Errorf("frame dimensions = %dx%d, want 64x64", r1.FrameWidth, r1.FrameHeight)
	}
	if len(r1.LastFrameRGB) != 64*64*3 {
		t.Fatalf("len(LastFrameRGB) = %d, want %d", len(r1.LastFrameRGB), 64*64*3)
	}
	nonZeroRGB := 0
	for _, b := range r1.LastFrameRGB {
		if b != 0 {
			nonZeroRGB++
		}
	}
	if nonZeroRGB == 0 {
		t.Error("LastFrameRGB is all zeros")
	}

	// Verify deterministic execution across repeated runs.
	r2, err := prog.SimulateCPU(initWeights, dataTokens, promptTokens)
	if err != nil {
		t.Fatalf("second SimulateCPU failed: %v", err)
	}
	if !bytes.Equal(r1.LastFrameRGB, r2.LastFrameRGB) {
		t.Error("LastFrameRGB differs between deterministic runs")
	}
	for i := range r1.FrameChecksums {
		if r1.FrameChecksums[i] != r2.FrameChecksums[i] {
			t.Errorf("FrameChecksums[%d] = %#x vs %#x", i, r1.FrameChecksums[i], r2.FrameChecksums[i])
		}
	}

	// Verify that LossHistory has no synthetic schedule term (exact zero MSE when weights == targets)
	// and that ServedTokens genuinely depend on WorkingBF16.
	exactWeights := make([]float32, len(initWeights))
	for i := range exactWeights {
		tok := int(dataTokens[i%len(dataTokens)])
		tmod := ((tok % 31) + 31) % 31
		exactWeights[i] = float32(tmod-15) * float32(0.05)
	}
	altData := make([]int32, len(dataTokens))
	for i := range altData {
		altData[i] = int32((i*11 + 29) % 31)
	}
	rExact, err := prog.SimulateCPU(exactWeights, dataTokens, promptTokens)
	if err != nil {
		t.Fatalf("SimulateCPU(exactWeights) failed: %v", err)
	}
	if rExact.InitialLoss != 0 || rExact.FinalLoss != 0 {
		t.Errorf("exact-target MSE = (%v -> %v), want (0 -> 0) with no scheduled loss term", rExact.InitialLoss, rExact.FinalLoss)
	}
	rAlt, err := prog.SimulateCPU(initWeights, altData, promptTokens)
	if err != nil {
		t.Fatalf("SimulateCPU(altData) failed: %v", err)
	}
	sameTokens := true
	for i := range r1.ServedTokens {
		if r1.ServedTokens[i] != rAlt.ServedTokens[i] {
			sameTokens = false
			break
		}
	}
	if sameTokens {
		t.Errorf("ServedTokens did not change when trained WorkingBF16 changed: %v", r1.ServedTokens)
	}
}
