package cudamega

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
	"unsafe"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

const (
	partitionFrameWidth  = 64
	partitionFrameHeight = 64
	partitionFrameBytes  = partitionFrameWidth * partitionFrameHeight * 3
	maxPhasesPerRole     = 16
)

// Role identifies the static workload assigned to a streaming multiprocessor
// partition inside a persistent multi-job megakernel.
type Role uint8

const (
	RoleTrain Role = iota + 1
	RoleServe
	RoleSim
	RoleBackground
)

// String returns the lowercase role name ("train", "serve", "sim", or
// "background").
func (r Role) String() string {
	switch r {
	case RoleTrain:
		return "train"
	case RoleServe:
		return "serve"
	case RoleSim:
		return "sim"
	case RoleBackground:
		return "background"
	default:
		return fmt.Sprintf("Role(%d)", uint8(r))
	}
}

// RoleSplit partitions the resident SMs and CTAs of a persistent launch across
// training, live token serving, and interactive simulation/rendering, and
// optionally a background role.
//
// The background role's CTAs run a [BackgroundTile] in bounded blocks and
// read a yield word once per block; they pause or leave when it says so.
// In a [PartitionedProgram] the host moves the yield word through a
// [PartitionedLaunch], and the last foreground CTA to finish sets a
// separate leave word.
type RoleSplit struct {
	TrainSMs      uint32
	ServeSMs      uint32
	SimSMs        uint32
	BackgroundSMs uint32 // zero means no background role
	BlocksPerSM   uint32
	ThreadsPerCTA uint32
}

// Validate checks that every foreground role owns at least one SM and that
// the CTA geometry is within hardware persistent launch bounds.
func (s RoleSplit) Validate() error {
	if s.TrainSMs == 0 {
		return errors.New("cudamega: TrainSMs must be > 0")
	}
	if s.ServeSMs == 0 {
		return errors.New("cudamega: ServeSMs must be > 0")
	}
	if s.SimSMs == 0 {
		return errors.New("cudamega: SimSMs must be > 0")
	}
	if s.BlocksPerSM < 1 || s.BlocksPerSM > 8 {
		return fmt.Errorf("cudamega: BlocksPerSM %d outside 1..8", s.BlocksPerSM)
	}
	if s.ThreadsPerCTA < 32 || s.ThreadsPerCTA > 1024 || s.ThreadsPerCTA%32 != 0 {
		return fmt.Errorf("cudamega: ThreadsPerCTA %d must be a warp multiple in 32..1024", s.ThreadsPerCTA)
	}
	totalSMs := uint64(s.TrainSMs) + uint64(s.ServeSMs) + uint64(s.SimSMs) + uint64(s.BackgroundSMs)
	if totalSMs > math.MaxUint32 || totalSMs*uint64(s.BlocksPerSM) > math.MaxUint32 {
		return errors.New("cudamega: RoleSplit CTA count overflows uint32")
	}
	return nil
}

// TotalSMs returns the sum of SMs across all roles.
func (s RoleSplit) TotalSMs() uint32 {
	return s.TrainSMs + s.ServeSMs + s.SimSMs + s.BackgroundSMs
}

// TotalCTAs returns the total number of persistent CTAs across all SMs.
func (s RoleSplit) TotalCTAs() uint32 {
	return s.TotalSMs() * s.BlocksPerSM
}

// RoleForSM maps a streaming multiprocessor index (%smid) to its assigned Role.
// The modulo partition assigns [0, ServeSMs) to RoleServe,
// [ServeSMs, ServeSMs+SimSMs) to RoleSim, the next BackgroundSMs to
// RoleBackground, and the remaining SMs to RoleTrain.
func (s RoleSplit) RoleForSM(smIndex uint32) Role {
	total := s.TotalSMs()
	if total == 0 {
		return RoleTrain
	}
	smMod := smIndex % total
	if smMod < s.ServeSMs {
		return RoleServe
	}
	if smMod < s.ServeSMs+s.SimSMs {
		return RoleSim
	}
	if smMod < s.ServeSMs+s.SimSMs+s.BackgroundSMs {
		return RoleBackground
	}
	return RoleTrain
}

// RoleForCTA maps a linear CTA index (blockIdx.x) to its assigned Role.
func (s RoleSplit) RoleForCTA(ctaIndex uint32) Role {
	blocksPerSM := s.BlocksPerSM
	if blocksPerSM == 0 {
		blocksPerSM = 1
	}
	return s.RoleForSM(ctaIndex / blocksPerSM)
}

// PhaseSpec describes one phase of independent tile tasks within a job table.
// Every dependency in Deps must refer to a strictly lower phase index (dep < idx)
// so that monotonic atomicAdd ticket claiming is guaranteed deadlock-free.
type PhaseSpec struct {
	Name     string
	Kind     uint32
	NumTasks uint32
	Deps     []int
}

// PartitionedProgram is a synthetic scheduling exercise that binds a
// [RoleSplit] and topological phase tables for testing persistent ticket-queue
// and phase-barrier plumbing across three roles (Train, Serve, Sim). Its
// regression loss and hash-feature tokens demonstrate scheduling mechanics only,
// not a language model.
//
// When Split.BackgroundSMs is nonzero, those SMs' CTAs run Background beside
// the three roles until the last foreground CTA finishes and sets a leave
// word, pausing when [PartitionedLaunch.Pause] asks.
type PartitionedProgram struct {
	Split       RoleSplit
	TrainPhases []PhaseSpec
	ServePhases []PhaseSpec
	SimPhases   []PhaseSpec
	TrainSteps  uint32
	ServeTokens uint32
	SimFrames   uint32
	Background  BackgroundTile

	// roleSource, if set, replaces backgroundSource in the kernel, so
	// tests can run the partitioned kernel with a mutated role.
	roleSource string
}

// PartitionedRunReceipt records the execution telemetry and outputs of a
// single-launch [PartitionedProgram] run (on GPU or CPU reference).
type PartitionedRunReceipt struct {
	KernelLaunches int
	TrainStepsDone int
	TrainTasksDone int
	ServeTasksDone int
	SimFramesDone  int
	InitialLoss    float32
	FinalLoss      float32
	LossHistory    []float32
	UpdatedWeights []float32
	WorkingBF16    []uint16
	ServedTokens   []int32
	FrameChecksums []uint32
	LastFrameRGB   []byte
	FrameWidth     int
	FrameHeight    int

	// BackgroundBlocks counts the blocks the background role ran. It
	// depends on timing; SimulateCPU reports zero.
	BackgroundBlocks int
}

// DefaultPartitionedProgram returns a standard 3-role persistent program
// (Train: Forward -> Backward -> AdamW; Serve: EmbedLN -> DecodeProj -> ArgmaxEmit;
// Sim: GameTick -> RaycastColumns -> FrameCommit).
func DefaultPartitionedProgram(split RoleSplit, trainSteps, serveTokens, simFrames uint32) (*PartitionedProgram, error) {
	trainPhases := []PhaseSpec{
		{Name: "Forward", Kind: 1, NumTasks: 4},
		{Name: "Backward", Kind: 2, NumTasks: 4, Deps: []int{0}},
		{Name: "AdamW", Kind: 3, NumTasks: 4, Deps: []int{1}},
	}
	servePhases := []PhaseSpec{
		{Name: "EmbedLN", Kind: 1, NumTasks: 2},
		{Name: "DecodeProj", Kind: 2, NumTasks: 2, Deps: []int{0}},
		{Name: "ArgmaxEmit", Kind: 3, NumTasks: 1, Deps: []int{1}},
	}
	simPhases := []PhaseSpec{
		{Name: "GameTick", Kind: 1, NumTasks: 1},
		{Name: "RaycastColumns", Kind: 2, NumTasks: 4, Deps: []int{0}},
		{Name: "FrameCommit", Kind: 3, NumTasks: 1, Deps: []int{1}},
	}
	return NewPartitionedProgram(split, trainPhases, servePhases, simPhases, trainSteps, serveTokens, simFrames)
}

// NewPartitionedProgram validates the role split, step counts, and topological
// phase dependency tables and returns a new [PartitionedProgram].
func NewPartitionedProgram(
	split RoleSplit,
	trainPhases, servePhases, simPhases []PhaseSpec,
	trainSteps, serveTokens, simFrames uint32,
) (*PartitionedProgram, error) {
	if err := split.Validate(); err != nil {
		return nil, err
	}
	if trainSteps == 0 {
		return nil, errors.New("cudamega: trainSteps must be > 0")
	}
	if serveTokens == 0 {
		return nil, errors.New("cudamega: serveTokens must be > 0")
	}
	if simFrames == 0 {
		return nil, errors.New("cudamega: simFrames must be > 0")
	}
	tp, err := validateAndCopyPhases("train", trainPhases)
	if err != nil {
		return nil, err
	}
	svp, err := validateAndCopyPhases("serve", servePhases)
	if err != nil {
		return nil, err
	}
	smp, err := validateAndCopyPhases("sim", simPhases)
	if err != nil {
		return nil, err
	}
	return &PartitionedProgram{
		Split:       split,
		TrainPhases: tp,
		ServePhases: svp,
		SimPhases:   smp,
		TrainSteps:  trainSteps,
		ServeTokens: serveTokens,
		SimFrames:   simFrames,
	}, nil
}

func validateAndCopyPhases(roleName string, phases []PhaseSpec) ([]PhaseSpec, error) {
	if len(phases) == 0 {
		return nil, fmt.Errorf("cudamega: %s phase table must not be empty", roleName)
	}
	if len(phases) > maxPhasesPerRole {
		return nil, fmt.Errorf("cudamega: %s phase count %d exceeds maximum %d", roleName, len(phases), maxPhasesPerRole)
	}
	out := make([]PhaseSpec, len(phases))
	for i, ph := range phases {
		if strings.TrimSpace(ph.Name) == "" {
			return nil, fmt.Errorf("cudamega: %s phase %d has empty name", roleName, i)
		}
		if ph.NumTasks == 0 {
			return nil, fmt.Errorf("cudamega: %s phase %d (%q) must have NumTasks > 0", roleName, i, ph.Name)
		}
		seen := make(map[int]bool, len(ph.Deps))
		depsCopy := make([]int, 0, len(ph.Deps))
		for _, d := range ph.Deps {
			if d < 0 || d >= i {
				return nil, fmt.Errorf("cudamega: %s phase %d (%q) has non-topological dependency %d (must be in 0..%d)", roleName, i, ph.Name, d, i-1)
			}
			if seen[d] {
				return nil, fmt.Errorf("cudamega: %s phase %d (%q) has duplicate dependency %d", roleName, i, ph.Name, d)
			}
			seen[d] = true
			depsCopy = append(depsCopy, d)
		}
		out[i] = PhaseSpec{
			Name:     ph.Name,
			Kind:     ph.Kind,
			NumTasks: ph.NumTasks,
			Deps:     depsCopy,
		}
	}
	return out, nil
}

func (p *PartitionedProgram) validate() error {
	if p == nil {
		return errors.New("cudamega: nil PartitionedProgram")
	}
	_, err := NewPartitionedProgram(
		p.Split,
		p.TrainPhases,
		p.ServePhases,
		p.SimPhases,
		p.TrainSteps,
		p.ServeTokens,
		p.SimFrames,
	)
	if err != nil {
		return err
	}
	_, err = p.Background.normCompute()
	return err
}

func phaseTasksPerStep(phases []PhaseSpec) uint32 {
	var total uint32
	for _, ph := range phases {
		total += ph.NumTasks
	}
	return total
}

func encodeBF16RNE(x float32) uint16 {
	bits := math.Float32bits(x)
	lsb := (bits >> 16) & 1
	bits += 0x7fff + lsb
	return uint16(bits >> 16)
}

func decodeBF16(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

func doomRenderPixel(frame, x, y int) (r, g, b byte) {
	// HUD status bar occupies the bottom 8 rows (y in 56..63).
	if y >= 56 {
		barX := (x + frame*2) & 63
		r = 56
		g = 60
		b = 68
		if y == 56 {
			return 140, 148, 160
		}
		if x >= 6 && x < 26 && y >= 58 && y <= 61 {
			if (x - 6) <= (12 + (frame % 8)) {
				return 210, 48, 42
			}
			return 64, 24, 24
		}
		if x >= 34 && x < 58 && y >= 58 && y <= 61 {
			if barX < 32 {
				return 72, 168, 224
			}
			return 28, 52, 76
		}
		return r, g, b
	}

	// Scripted player camera motion along an E1M1-style corridor at 35 Hz.
	wave := ((frame * 5) & 15) - 8
	if ((frame * 5) & 16) != 0 {
		wave = -wave
	}
	cx := 32 + wave/2
	dx := x - cx
	if dx < 0 {
		dx = -dx
	}

	advance := (frame * 2) % 20
	corridorHalf := 10 + advance/3
	wallTop := 24 - dx/2 - advance/5
	if wallTop < 4 {
		wallTop = 4
	}
	wallBot := 55 - (24 - wallTop)
	if wallBot > 55 {
		wallBot = 55
	}

	// End-of-corridor doorway arch.
	inEndWall := dx <= corridorHalf
	if inEndWall {
		wallTop = 18 - advance/3
		if wallTop < 6 {
			wallTop = 6
		}
		wallBot = 54 - (18 - wallTop)
	}

	// Ceiling region with recessed light strips.
	if y < wallTop {
		dist := wallTop - y
		shade := 28 + dist*2
		if shade > 96 {
			shade = 96
		}
		if (dx <= 4) && ((y+frame)&3 == 0) {
			return byte(min(255, shade+90)), byte(min(255, shade+95)), byte(min(255, shade+110))
		}
		return byte(shade), byte(shade + 6), byte(shade + 18)
	}

	// Floor region with perspective checker tiles.
	if y >= wallBot {
		fy := y - wallBot + 1
		tx := (x - 32) / max(1, fy/3+1)
		ty := fy + frame
		checker := (tx ^ ty) & 1
		base := 52 + fy*3
		if base > 140 {
			base = 140
		}
		if checker != 0 {
			base += 22
		}
		return byte(base), byte(base + 4), byte(base + 10)
	}

	// Corridor walls and central E1M1 doorway.
	u := (x + frame*3) & 15
	v := ((y - wallTop) * 16) / max(1, wallBot-wallTop)
	mortar := (u == 0) || ((v & 3) == 0)

	if inEndWall {
		doorHalf := 4 + advance/5
		doorTop := wallTop + (wallBot-wallTop)/3
		if dx <= doorHalf && y >= doorTop {
			// Dark doorway interior with glowing tech pillar.
			if dx == doorHalf || y == doorTop {
				return 188, 152, 76
			}
			glow := 24 + ((y + frame*4) & 31)
			return byte(glow / 2), byte(glow), byte(glow + 20)
		}
		// Ochre/bronze end wall.
		if mortar {
			return 72, 56, 38
		}
		return 168, 124, 68
	}

	// Side walls: depth-shaded brick red with vertical support ribs.
	depthShade := 100 + dx*4
	if depthShade > 220 {
		depthShade = 220
	}
	if mortar {
		return byte(depthShade / 3), byte(depthShade / 5), byte(depthShade / 6)
	}
	if (u & 7) == 4 {
		return byte(depthShade / 2), byte(depthShade / 2), byte(depthShade/2 + 8)
	}
	return byte(depthShade), byte((depthShade * 45) / 100), byte((depthShade * 32) / 100)
}

func fnv1a32(data []byte) uint32 {
	hash := uint32(2166136261)
	for _, b := range data {
		hash ^= uint32(b)
		hash *= 16777619
	}
	return hash
}

// computeServedToken is the serve role's ArgmaxEmit for workingBF16, in
// the kernel's arithmetic: unfused float32 products and sums, the scale by
// 100 in float32, and rounding half to even, as __float2int_rn does.
func computeServedToken(promptTok int32, tokenStep int, workingBF16 []uint16) int32 {
	var dot float32
	limit := len(workingBF16)
	if limit > 32 {
		limit = 32
	}
	pmod := ((int(promptTok) % 251) + 251) % 251
	for i := 0; i < limit; i++ {
		w := decodeBF16(workingBF16[i])
		feat := float32(((pmod*(i+3) + tokenStep*13 + i*7) % 31) - 15)
		dot += float32(w * feat) // round the product, as the device's __fadd_rn(__fmul_rn) does
	}
	if math.IsNaN(float64(dot)) || math.IsInf(float64(dot), 0) {
		return -1
	}
	scaled := int(math.RoundToEven(float64(float32(dot*100)))) + pmod*37 + tokenStep*13
	tok := 1 + (((scaled % 251) + 251) % 251)
	return int32(tok)
}

// SimulateCPU executes the deterministic host reference for p, returning a
// [PartitionedRunReceipt] whose loss curve, updated weights, and raycast Doom
// corridor frames match [LaunchPartitionedProgram].
//
// Its served tokens are not a reference for the launch's. SimulateCPU
// serves every token from the final BF16 weights. The launched serve role
// reads the live BF16 weights while the train role is still publishing
// them, with nothing ordering one against the other, so each launched
// token is computed from whatever mixture of published weights it happened
// to read. Only the count of served tokens and their range agree.
func (p *PartitionedProgram) SimulateCPU(
	initWeights []float32,
	dataTokens []int32,
	promptTokens []int32,
) (*PartitionedRunReceipt, error) {
	if err := p.validate(); err != nil {
		return nil, err
	}
	if len(initWeights) == 0 {
		return nil, errors.New("cudamega: initWeights must not be empty")
	}
	for i, w := range initWeights {
		if math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
			return nil, fmt.Errorf("cudamega: initWeights[%d] is non-finite", i)
		}
	}
	if len(dataTokens) == 0 {
		return nil, errors.New("cudamega: dataTokens must not be empty")
	}
	if len(promptTokens) == 0 {
		return nil, errors.New("cudamega: promptTokens must not be empty")
	}

	nWeights := len(initWeights)
	nData := len(dataTokens)
	nPrompt := len(promptTokens)

	w32 := make([]float32, nWeights)
	copy(w32, initWeights)
	m := make([]float32, nWeights)
	v := make([]float32, nWeights)
	grad := make([]float32, nWeights)
	wBF16 := make([]uint16, nWeights)
	for i, w := range w32 {
		wBF16[i] = encodeBF16RNE(w)
	}

	lossHist := make([]float32, p.TrainSteps)
	invN := float32(1.0) / float32(nWeights)
	twoOverN := float32(2.0) / float32(nWeights)

	const (
		lr        = float32(0.02)
		beta1     = float32(0.9)
		oneMinus1 = float32(0.1)
		beta2     = float32(0.999)
		oneMinus2 = float32(0.001)
		eps       = float32(1e-8)
	)

	for s := 0; s < int(p.TrainSteps); s++ {
		// Phase 0: Forward & Loss (pure MSE against stationary per-weight targets).
		var sumSq float32
		for i := 0; i < nWeights; i++ {
			tok := int(dataTokens[i%nData])
			tmod := ((tok % 31) + 31) % 31
			target := float32(float32(tmod-15) * float32(0.05))
			diff := float32(w32[i] - target)
			sumSq = float32(sumSq + float32(diff*diff))
		}
		mse := float32(sumSq * invN)
		lossHist[s] = mse

		// Phase 1: Backward Gradients.
		for i := 0; i < nWeights; i++ {
			tok := int(dataTokens[i%nData])
			tmod := ((tok % 31) + 31) % 31
			target := float32(float32(tmod-15) * float32(0.05))
			diff := float32(w32[i] - target)
			grad[i] = float32(twoOverN * diff)
		}

		// Phase 2: Adam + Live BF16 Publish.
		for i := 0; i < nWeights; i++ {
			g := grad[i]
			// Each product is converted on its own, as above, so Go does
			// not fuse it into an FMA the kernel does not use.
			mi := float32(beta1*m[i]) + float32(oneMinus1*g)
			vi := float32(beta2*v[i]) + float32(oneMinus2*float32(g*g))
			m[i] = mi
			v[i] = vi
			denom := float32(math.Sqrt(float64(vi))) + eps
			step := float32(lr * (mi / denom))
			nw := w32[i] - step
			w32[i] = nw
			wBF16[i] = encodeBF16RNE(nw)
		}
	}

	// Serve role: live token stream reading wBF16.
	servedTokens := make([]int32, p.ServeTokens)
	for t := 0; t < int(p.ServeTokens); t++ {
		ptok := promptTokens[t%nPrompt]
		servedTokens[t] = computeServedToken(ptok, t, wBF16)
	}

	// Sim role: 64x64 Doom corridor raycaster at 35 fps + FNV-1a checksums.
	frameRGB := make([]byte, partitionFrameBytes)
	frameChecksums := make([]uint32, p.SimFrames)
	for f := 0; f < int(p.SimFrames); f++ {
		for y := 0; y < partitionFrameHeight; y++ {
			for x := 0; x < partitionFrameWidth; x++ {
				r, g, b := doomRenderPixel(f, x, y)
				off := (y*partitionFrameWidth + x) * 3
				frameRGB[off+0] = r
				frameRGB[off+1] = g
				frameRGB[off+2] = b
			}
		}
		frameChecksums[f] = fnv1a32(frameRGB)
	}

	trainTasksDone := int(p.TrainSteps) * int(phaseTasksPerStep(p.TrainPhases))
	serveTasksDone := int(p.ServeTokens) * int(phaseTasksPerStep(p.ServePhases))

	return &PartitionedRunReceipt{
		KernelLaunches: 1,
		TrainStepsDone: int(p.TrainSteps),
		TrainTasksDone: trainTasksDone,
		ServeTasksDone: serveTasksDone,
		SimFramesDone:  int(p.SimFrames),
		InitialLoss:    lossHist[0],
		FinalLoss:      lossHist[len(lossHist)-1],
		LossHistory:    lossHist,
		UpdatedWeights: w32,
		WorkingBF16:    wBF16,
		ServedTokens:   servedTokens,
		FrameChecksums: frameChecksums,
		LastFrameRGB:   frameRGB,
		FrameWidth:     partitionFrameWidth,
		FrameHeight:    partitionFrameHeight,
	}, nil
}

func emitPhaseTableCXX(prefix string, phases []PhaseSpec) string {
	var b strings.Builder
	n := len(phases)
	fmt.Fprintf(&b, "constexpr unsigned int %s_NUM_PHASES = %du;\n", prefix, n)
	fmt.Fprintf(&b, "constexpr unsigned int %s_TASKS_PER_STEP = %du;\n", prefix, phaseTasksPerStep(phases))

	tasksLit := make([]string, n)
	depMasksLit := make([]string, n)
	for i, ph := range phases {
		tasksLit[i] = fmt.Sprintf("%du", ph.NumTasks)
		var mask uint32
		for _, d := range ph.Deps {
			mask |= 1 << uint(d)
		}
		depMasksLit[i] = fmt.Sprintf("0x%xu", mask)
	}
	fmt.Fprintf(&b, "__device__ constexpr unsigned int %s_PHASE_TASKS[%d] = {%s};\n", prefix, n, strings.Join(tasksLit, ", "))
	fmt.Fprintf(&b, "__device__ constexpr unsigned int %s_PHASE_DEP_MASK[%d] = {%s};\n", prefix, n, strings.Join(depMasksLit, ", "))
	return b.String()
}

// KernelSource emits the self-contained NVRTC CUDA C++17 source and entry symbol
// ("cudamega_partitioned_tri_worker") for p.
func (p *PartitionedProgram) KernelSource() (source string, entry string, err error) {
	if err := p.validate(); err != nil {
		return "", "", err
	}
	const entryName = "cudamega_partitioned_tri_worker"

	var b strings.Builder
	b.WriteString("// Generated by github.com/tmc/lib/nvidia/x/cudamega. DO NOT EDIT.\n")
	b.WriteString("// Multi-role %smid partitioned persistent megakernel (Train + Serve + Sim/Doom).\n\n")
	fmt.Fprintf(&b, "constexpr unsigned int TRAIN_SMS = %du;\n", p.Split.TrainSMs)
	fmt.Fprintf(&b, "constexpr unsigned int SERVE_SMS = %du;\n", p.Split.ServeSMs)
	fmt.Fprintf(&b, "constexpr unsigned int SIM_SMS = %du;\n", p.Split.SimSMs)
	fmt.Fprintf(&b, "constexpr unsigned int TOTAL_SMS = %du;\n", p.Split.TotalSMs())
	fmt.Fprintf(&b, "constexpr unsigned int BLOCKS_PER_SM = %du;\n", p.Split.BlocksPerSM)
	fmt.Fprintf(&b, "constexpr unsigned int TOTAL_CTAS = %du;\n", p.Split.TotalCTAs())
	fmt.Fprintf(&b, "constexpr unsigned int THREADS_PER_CTA = %du;\n", p.Split.ThreadsPerCTA)
	fmt.Fprintf(&b, "constexpr unsigned int TRAIN_STEPS = %du;\n", p.TrainSteps)
	fmt.Fprintf(&b, "constexpr unsigned int SERVE_TOKENS = %du;\n", p.ServeTokens)
	fmt.Fprintf(&b, "constexpr unsigned int SIM_FRAMES = %du;\n", p.SimFrames)
	bg, err := p.Background.normCompute()
	if err != nil {
		return "", "", err
	}
	fmt.Fprintf(&b, "constexpr unsigned int BACKGROUND_SMS = %du;\n", p.Split.BackgroundSMs)
	fmt.Fprintf(&b, "constexpr unsigned int BG_ITERS = %du;\n", bg.Iters)
	fmt.Fprintf(&b, "constexpr unsigned long long BG_BUDGET = %dull;\n", bg.Budget)
	fmt.Fprintf(&b, "constexpr unsigned long long BG_MAX_PAUSE_NS = %dull;\n\n", bg.MaxPause.Nanoseconds())
	b.WriteString(backgroundPadSource())
	role := backgroundSource
	if p.roleSource != "" {
		role = p.roleSource
	}
	b.WriteString(role)
	b.WriteString("\n")

	b.WriteString(emitPhaseTableCXX("TRAIN", p.TrainPhases))
	b.WriteString("\n")
	b.WriteString(emitPhaseTableCXX("SERVE", p.ServePhases))
	b.WriteString("\n")
	b.WriteString(emitPhaseTableCXX("SIM", p.SimPhases))
	b.WriteString("\n")

	b.WriteString(`constexpr unsigned int ROLE_TRAIN = 1u;
constexpr unsigned int ROLE_SERVE = 2u;
constexpr unsigned int ROLE_SIM   = 3u;
constexpr unsigned int ROLE_BACKGROUND = 4u;
constexpr unsigned long long SPIN_LIMIT = 200000000ull;

// CUDAMEGA_SHARED declares a per-block shared variable. Under cudahostemu,
// whose static __shared__ is one object for all blocks running at once,
// it uses the emulator's per-block shared memory instead.
#if defined(CUDAHOSTEMU)
#define CUDAMEGA_SHARED(T, name) CUDAHOSTEMU_SHARED(T, name##_cell, [1]); T& name = name##_cell[0]
#else
#define CUDAMEGA_SHARED(T, name) __shared__ T name
#endif

__device__ __forceinline__ unsigned int get_smid() {
#if defined(EG_HOST_EMU)
    return blockIdx.x;
#else
    unsigned int r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
#endif
}

__device__ __forceinline__ int load_acquire_gpu_s32(const int* addr) {
#if defined(EG_HOST_EMU)
    return __atomic_load_n(addr, __ATOMIC_ACQUIRE);
#else
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
#endif
}

__device__ __forceinline__ unsigned short encode_bf16_rne(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (unsigned short)(bits >> 16);
}

__device__ __forceinline__ float decode_bf16(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ unsigned int role_for_sm(unsigned int sm_idx) {
    unsigned int sm_mod = sm_idx % TOTAL_SMS;
    if (sm_mod < SERVE_SMS) return ROLE_SERVE;
    if (sm_mod < SERVE_SMS + SIM_SMS) return ROLE_SIM;
    if (sm_mod < SERVE_SMS + SIM_SMS + BACKGROUND_SMS) return ROLE_BACKGROUND;
    return ROLE_TRAIN;
}

// The grid is always TOTAL_CTAS, BLOCKS_PER_SM consecutive CTAs per
// role SM.
__device__ __forceinline__ unsigned int role_for_cta(unsigned int cta) {
    return role_for_sm(cta / BLOCKS_PER_SM);
}

__device__ __forceinline__ bool wait_phase_slot(
    const int* done_base,
    unsigned int slot,
    int target,
    unsigned int* abort_code
) {
    unsigned long long spins = 0ull;
    while (load_acquire_gpu_s32(done_base + slot) < target) {
        if (*abort_code != 0u) return false;
        if (++spins > SPIN_LIMIT) {
            atomicCAS(abort_code, 0u, 1u);
            return false;
        }
        __nanosleep(64);
    }
    return true;
}

__device__ __forceinline__ void doom_render_pixel(
    int frame, int x, int y,
    unsigned char* r_out, unsigned char* g_out, unsigned char* b_out
) {
    if (y >= 56) {
        int barX = (x + frame * 2) & 63;
        if (y == 56) {
            *r_out = 140; *g_out = 148; *b_out = 160;
            return;
        }
        if (x >= 6 && x < 26 && y >= 58 && y <= 61) {
            if ((x - 6) <= (12 + (frame % 8))) {
                *r_out = 210; *g_out = 48; *b_out = 42;
            } else {
                *r_out = 64; *g_out = 24; *b_out = 24;
            }
            return;
        }
        if (x >= 34 && x < 58 && y >= 58 && y <= 61) {
            if (barX < 32) {
                *r_out = 72; *g_out = 168; *b_out = 224;
            } else {
                *r_out = 28; *g_out = 52; *b_out = 76;
            }
            return;
        }
        *r_out = 56; *g_out = 60; *b_out = 68;
        return;
    }

    int wave = ((frame * 5) & 15) - 8;
    if (((frame * 5) & 16) != 0) wave = -wave;
    int cx = 32 + wave / 2;
    int dx = x - cx;
    if (dx < 0) dx = -dx;

    int advance = (frame * 2) % 20;
    int corridorHalf = 10 + advance / 3;
    int wallTop = 24 - dx / 2 - advance / 5;
    if (wallTop < 4) wallTop = 4;
    int wallBot = 55 - (24 - wallTop);
    if (wallBot > 55) wallBot = 55;

    bool inEndWall = (dx <= corridorHalf);
    if (inEndWall) {
        wallTop = 18 - advance / 3;
        if (wallTop < 6) wallTop = 6;
        wallBot = 54 - (18 - wallTop);
    }

    if (y < wallTop) {
        int dist = wallTop - y;
        int shade = 28 + dist * 2;
        if (shade > 96) shade = 96;
        if (dx <= 4 && (((y + frame) & 3) == 0)) {
            int r = shade + 90; if (r > 255) r = 255;
            int g = shade + 95; if (g > 255) g = 255;
            int bl = shade + 110; if (bl > 255) bl = 255;
            *r_out = (unsigned char)r;
            *g_out = (unsigned char)g;
            *b_out = (unsigned char)bl;
            return;
        }
        *r_out = (unsigned char)shade;
        *g_out = (unsigned char)(shade + 6);
        *b_out = (unsigned char)(shade + 18);
        return;
    }

    if (y >= wallBot) {
        int fy = y - wallBot + 1;
        int div = fy / 3 + 1;
        if (div < 1) div = 1;
        int tx = (x - 32) / div;
        int ty = fy + frame;
        int checker = (tx ^ ty) & 1;
        int base = 52 + fy * 3;
        if (base > 140) base = 140;
        if (checker != 0) base += 22;
        *r_out = (unsigned char)base;
        *g_out = (unsigned char)(base + 4);
        *b_out = (unsigned char)(base + 10);
        return;
    }

    int span = wallBot - wallTop;
    if (span < 1) span = 1;
    int u = (x + frame * 3) & 15;
    int v = ((y - wallTop) * 16) / span;
    bool mortar = (u == 0) || ((v & 3) == 0);

    if (inEndWall) {
        int doorHalf = 4 + advance / 5;
        int doorTop = wallTop + span / 3;
        if (dx <= doorHalf && y >= doorTop) {
            if (dx == doorHalf || y == doorTop) {
                *r_out = 188; *g_out = 152; *b_out = 76;
                return;
            }
            int glow = 24 + ((y + frame * 4) & 31);
            *r_out = (unsigned char)(glow / 2);
            *g_out = (unsigned char)glow;
            *b_out = (unsigned char)(glow + 20);
            return;
        }
        if (mortar) {
            *r_out = 72; *g_out = 56; *b_out = 38;
        } else {
            *r_out = 168; *g_out = 124; *b_out = 68;
        }
        return;
    }

    int depthShade = 100 + dx * 4;
    if (depthShade > 220) depthShade = 220;
    if (mortar) {
        *r_out = (unsigned char)(depthShade / 3);
        *g_out = (unsigned char)(depthShade / 5);
        *b_out = (unsigned char)(depthShade / 6);
        return;
    }
    if ((u & 7) == 4) {
        *r_out = (unsigned char)(depthShade / 2);
        *g_out = (unsigned char)(depthShade / 2);
        *b_out = (unsigned char)(depthShade / 2 + 8);
        return;
    }
    *r_out = (unsigned char)depthShade;
    *g_out = (unsigned char)((depthShade * 45) / 100);
    *b_out = (unsigned char)((depthShade * 32) / 100);
}

extern "C" __global__ void cudamega_partitioned_tri_worker(
    float* w32,
    float* m,
    float* v,
    float* grad,
    unsigned short* w_bf16,
    const int* data_tokens,
    const int* prompt_tokens,
    float* loss_hist,
    int* served_tokens,
    unsigned int* frame_checksums,
    unsigned char* frame_rgb,
    unsigned int* counters,
    int* phase_done,
    unsigned int* yield_acks,
    unsigned int n_weights,
    unsigned int n_data,
    unsigned int n_prompt
) {
    CUDAMEGA_SHARED(unsigned int, s_step);
    CUDAMEGA_SHARED(unsigned int, s_phase);
    CUDAMEGA_SHARED(unsigned int, s_local_task);
    CUDAMEGA_SHARED(unsigned int, s_stop);
    CUDAMEGA_SHARED(unsigned int, s_smid);

    if (threadIdx.x == 0u) {
        s_smid = get_smid();
    }
    __syncthreads();

    const unsigned int role = role_for_cta(blockIdx.x);
    // A foreground CTA never pauses: its ack says so from the start.
    unsigned int* const yield_ack = yield_acks != nullptr ? yield_acks + blockIdx.x : nullptr;
    if (yield_ack != nullptr && role != ROLE_BACKGROUND && threadIdx.x == 0u) {
        cudamega_store_release_ack(yield_ack, CUDAMEGA_YIELD_LEAVE);
    }
    unsigned int* const train_ticket     = counters + 0;
    unsigned int* const serve_ticket     = counters + 1;
    unsigned int* const sim_ticket       = counters + 2;
    unsigned int* const train_steps_done = counters + 3;
    unsigned int* const train_tasks_done = counters + 4;
    unsigned int* const serve_tasks_done = counters + 5;
    unsigned int* const sim_frames_done  = counters + 6;
    unsigned int* const abort_code       = counters + 7;
    unsigned int* const yield_word       = counters + 8;
    unsigned int* const background_blocks = counters + 9;
    unsigned int* const foreground_done  = counters + 10;
    unsigned int* const background_sum   = counters + 11;
    unsigned int* const leave_word       = counters + 12;

    int* const train_done = phase_done;
    int* const serve_done = train_done + (TRAIN_STEPS * TRAIN_NUM_PHASES);
    int* const sim_done   = serve_done + (SERVE_TOKENS * SERVE_NUM_PHASES);

    if (role == ROLE_TRAIN) {
        const unsigned int total_tickets = TRAIN_STEPS * TRAIN_TASKS_PER_STEP;
        while (true) {
            if (threadIdx.x == 0u) {
                s_stop = 0u;
                unsigned int tk = atomicAdd(train_ticket, 1u);
                if (tk >= total_tickets || *abort_code != 0u) {
                    s_stop = 1u;
                } else {
                    unsigned int step = tk / TRAIN_TASKS_PER_STEP;
                    unsigned int rem  = tk % TRAIN_TASKS_PER_STEP;
                    unsigned int ph   = 0u;
                    for (unsigned int i = 0u; i < TRAIN_NUM_PHASES; ++i) {
                        if (rem < TRAIN_PHASE_TASKS[i]) {
                            ph = i;
                            break;
                        }
                        rem -= TRAIN_PHASE_TASKS[i];
                    }
                    s_step = step;
                    s_phase = ph;
                    s_local_task = rem;

                    // Wait for all phases of step - 1 before starting step.
                    if (step > 0u) {
                        for (unsigned int prev = 0u; prev < TRAIN_NUM_PHASES; ++prev) {
                            if (!wait_phase_slot(train_done, (step - 1u) * TRAIN_NUM_PHASES + prev, (int)TRAIN_PHASE_TASKS[prev], abort_code)) {
                                s_stop = 1u;
                                break;
                            }
                        }
                    }
                    // Wait for topological phase dependencies within the current step.
                    unsigned int dep_mask = TRAIN_PHASE_DEP_MASK[ph];
                    if (ph == TRAIN_NUM_PHASES - 1u && TRAIN_NUM_PHASES > 1u) {
                        dep_mask |= (1u << ph) - 1u;
                    }
                    for (unsigned int dep = 0u; dep < ph && s_stop == 0u; ++dep) {
                        if ((dep_mask & (1u << dep)) != 0u) {
                            if (!wait_phase_slot(train_done, step * TRAIN_NUM_PHASES + dep, (int)TRAIN_PHASE_TASKS[dep], abort_code)) {
                                s_stop = 1u;
                                break;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (s_stop != 0u) break;

            const unsigned int step = s_step;
            const unsigned int ph = s_phase;
            const unsigned int local_task = s_local_task;
            const unsigned int num_tasks = TRAIN_PHASE_TASKS[ph];

            // Phase 0: Forward & Loss (pure MSE against stationary per-weight targets).
            if (ph == 0u) {
                if (local_task == 0u && threadIdx.x == 0u) {
                    float sum_sq = 0.0f;
                    for (unsigned int i = 0u; i < n_weights; ++i) {
                        int tok = data_tokens[i % n_data];
                        int tmod = ((tok % 31) + 31) % 31;
                        float target = __fmul_rn((float)(tmod - 15), 0.05f);
                        float diff = __fsub_rn(w32[i], target);
                        sum_sq = __fadd_rn(sum_sq, __fmul_rn(diff, diff));
                    }
                    float inv_n = __fdiv_rn(1.0f, (float)n_weights);
                    float mse = __fmul_rn(sum_sq, inv_n);
                    loss_hist[step] = mse;
                }
            }

            // Phase 1 (or single-phase fallback): Backward Gradients.
            const unsigned int grad_phase = (TRAIN_NUM_PHASES >= 2u) ? 1u : 0u;
            if (ph == grad_phase) {
                float two_over_n = __fdiv_rn(2.0f, (float)n_weights);
                for (unsigned int i = local_task * blockDim.x + threadIdx.x; i < n_weights; i += num_tasks * blockDim.x) {
                    int tok = data_tokens[i % n_data];
                    int tmod = ((tok % 31) + 31) % 31;
                    float target = __fmul_rn((float)(tmod - 15), 0.05f);
                    float diff = __fsub_rn(w32[i], target);
                    grad[i] = __fmul_rn(two_over_n, diff);
                }
            }

            // Final phase: Adam + Live BF16 Publish.
            if (ph == TRAIN_NUM_PHASES - 1u) {
                if (TRAIN_NUM_PHASES == 1u) {
                    __syncthreads();
                }
                for (unsigned int i = local_task * blockDim.x + threadIdx.x; i < n_weights; i += num_tasks * blockDim.x) {
                    float g = grad[i];
                    float mi = __fadd_rn(__fmul_rn(0.9f, m[i]), __fmul_rn(0.1f, g));
                    float vi = __fadd_rn(__fmul_rn(0.999f, v[i]), __fmul_rn(0.001f, __fmul_rn(g, g)));
                    m[i] = mi;
                    v[i] = vi;
                    float denom = __fadd_rn(__fsqrt_rn(vi), 1e-8f);
                    float delta = __fmul_rn(0.02f, __fdiv_rn(mi, denom));
                    float nw = __fsub_rn(w32[i], delta);
                    w32[i] = nw;
                    w_bf16[i] = encode_bf16_rne(nw);
                }
            }

            __syncthreads();
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_done = atomicAdd(train_done + (step * TRAIN_NUM_PHASES + ph), 1);
                atomicAdd(train_tasks_done, 1u);
                if (ph == TRAIN_NUM_PHASES - 1u && (unsigned int)(prev_done + 1) == num_tasks) {
                    atomicAdd(train_steps_done, 1u);
                }
            }
            __syncthreads();
        }
    } else if (role == ROLE_SERVE) {
        const unsigned int total_tickets = SERVE_TOKENS * SERVE_TASKS_PER_STEP;
        while (true) {
            if (threadIdx.x == 0u) {
                s_stop = 0u;
                unsigned int tk = atomicAdd(serve_ticket, 1u);
                if (tk >= total_tickets || *abort_code != 0u) {
                    s_stop = 1u;
                } else {
                    unsigned int tok_step = tk / SERVE_TASKS_PER_STEP;
                    unsigned int rem      = tk % SERVE_TASKS_PER_STEP;
                    unsigned int ph       = 0u;
                    for (unsigned int i = 0u; i < SERVE_NUM_PHASES; ++i) {
                        if (rem < SERVE_PHASE_TASKS[i]) {
                            ph = i;
                            break;
                        }
                        rem -= SERVE_PHASE_TASKS[i];
                    }
                    s_step = tok_step;
                    s_phase = ph;
                    s_local_task = rem;

                    if (tok_step > 0u) {
                        for (unsigned int prev = 0u; prev < SERVE_NUM_PHASES; ++prev) {
                            if (!wait_phase_slot(serve_done, (tok_step - 1u) * SERVE_NUM_PHASES + prev, (int)SERVE_PHASE_TASKS[prev], abort_code)) {
                                s_stop = 1u;
                                break;
                            }
                        }
                    }
                    unsigned int dep_mask = SERVE_PHASE_DEP_MASK[ph];
                    if (ph == SERVE_NUM_PHASES - 1u && SERVE_NUM_PHASES > 1u) {
                        dep_mask |= (1u << ph) - 1u;
                    }
                    for (unsigned int dep = 0u; dep < ph && s_stop == 0u; ++dep) {
                        if ((dep_mask & (1u << dep)) != 0u) {
                            if (!wait_phase_slot(serve_done, tok_step * SERVE_NUM_PHASES + dep, (int)SERVE_PHASE_TASKS[dep], abort_code)) {
                                s_stop = 1u;
                                break;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (s_stop != 0u) break;

            const unsigned int tok_step = s_step;
            const unsigned int ph = s_phase;
            const unsigned int local_task = s_local_task;

            if (ph == SERVE_NUM_PHASES - 1u && local_task == 0u && threadIdx.x == 0u) {
                unsigned int limit = (n_weights < 32u) ? n_weights : 32u;
                int ptok = prompt_tokens[tok_step % n_prompt];
                int pmod = ((ptok % 251) + 251) % 251;
                float dot = 0.0f;
                for (unsigned int i = 0u; i < limit; ++i) {
                    unsigned short raw_bf16 = *(const volatile unsigned short*)(w_bf16 + i);
                    float w = decode_bf16(raw_bf16);
                    int feat_i = (((pmod * (int)(i + 3u) + (int)tok_step * 13 + (int)i * 7) % 31) - 15);
                    dot = __fadd_rn(dot, __fmul_rn(w, (float)feat_i));
                }
                if (!(dot == dot) || isinf(dot)) {
                    served_tokens[tok_step] = -1;
                } else {
                    int scaled = __float2int_rn(__fmul_rn(dot, 100.0f)) + pmod * 37 + (int)tok_step * 13;
                    int out_tok = 1 + (((scaled % 251) + 251) % 251);
                    served_tokens[tok_step] = out_tok;
                }
            }

            __syncthreads();
            if (threadIdx.x == 0u) {
                __threadfence();
                atomicAdd(serve_done + (tok_step * SERVE_NUM_PHASES + ph), 1);
                atomicAdd(serve_tasks_done, 1u);
            }
            __syncthreads();
        }
    } else if (role == ROLE_BACKGROUND) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        cudamega_background_role(cudamega_bg_pad, background_blocks, yield_word, leave_word, abort_code, yield_ack,
                                 BG_BUDGET, BG_ITERS, BG_MAX_PAUSE_NS, acc, &s_stop);
        // ptxas deletes an mma whose result nothing reads.
        if (threadIdx.x == 0u) atomicAdd(background_sum, (unsigned int)acc[0]);
    } else {
        // ROLE_SIM: 35 fps Doom corridor raycaster.
        const unsigned int total_tickets = SIM_FRAMES * SIM_TASKS_PER_STEP;
        while (true) {
            if (threadIdx.x == 0u) {
                s_stop = 0u;
                unsigned int tk = atomicAdd(sim_ticket, 1u);
                if (tk >= total_tickets || *abort_code != 0u) {
                    s_stop = 1u;
                } else {
                    unsigned int frame = tk / SIM_TASKS_PER_STEP;
                    unsigned int rem   = tk % SIM_TASKS_PER_STEP;
                    unsigned int ph    = 0u;
                    for (unsigned int i = 0u; i < SIM_NUM_PHASES; ++i) {
                        if (rem < SIM_PHASE_TASKS[i]) {
                            ph = i;
                            break;
                        }
                        rem -= SIM_PHASE_TASKS[i];
                    }
                    s_step = frame;
                    s_phase = ph;
                    s_local_task = rem;

                    if (frame > 0u) {
                        for (unsigned int prev = 0u; prev < SIM_NUM_PHASES; ++prev) {
                            if (!wait_phase_slot(sim_done, (frame - 1u) * SIM_NUM_PHASES + prev, (int)SIM_PHASE_TASKS[prev], abort_code)) {
                                s_stop = 1u;
                                break;
                            }
                        }
                    }
                    unsigned int dep_mask = SIM_PHASE_DEP_MASK[ph];
                    if (ph == SIM_NUM_PHASES - 1u && SIM_NUM_PHASES > 1u) {
                        dep_mask |= (1u << ph) - 1u;
                    }
                    for (unsigned int dep = 0u; dep < ph && s_stop == 0u; ++dep) {
                        if ((dep_mask & (1u << dep)) != 0u) {
                            if (!wait_phase_slot(sim_done, frame * SIM_NUM_PHASES + dep, (int)SIM_PHASE_TASKS[dep], abort_code)) {
                                s_stop = 1u;
                                break;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (s_stop != 0u) break;

            const unsigned int frame = s_step;
            const unsigned int ph = s_phase;
            const unsigned int local_task = s_local_task;
            const unsigned int num_tasks = SIM_PHASE_TASKS[ph];

            const unsigned int raycast_phase = (SIM_NUM_PHASES >= 2u) ? 1u : 0u;
            if (ph == raycast_phase) {
                for (unsigned int col = local_task; col < 64u; col += num_tasks) {
                    for (unsigned int row = threadIdx.x; row < 64u; row += blockDim.x) {
                        unsigned char r, g, bl;
                        doom_render_pixel((int)frame, (int)col, (int)row, &r, &g, &bl);
                        unsigned int off = (row * 64u + col) * 3u;
                        frame_rgb[off + 0u] = r;
                        frame_rgb[off + 1u] = g;
                        frame_rgb[off + 2u] = bl;
                    }
                }
            }

            if (ph == SIM_NUM_PHASES - 1u) {
                if (SIM_NUM_PHASES <= 2u) {
                    __syncthreads();
                }
                if (local_task == 0u && threadIdx.x == 0u) {
                    unsigned int hash = 2166136261u;
                    for (unsigned int i = 0u; i < 64u * 64u * 3u; ++i) {
                        hash ^= (unsigned int)frame_rgb[i];
                        hash *= 16777619u;
                    }
                    frame_checksums[frame] = hash;
                }
            }

            __syncthreads();
            if (threadIdx.x == 0u) {
                __threadfence();
                int prev_done = atomicAdd(sim_done + (frame * SIM_NUM_PHASES + ph), 1);
                if (ph == SIM_NUM_PHASES - 1u && (unsigned int)(prev_done + 1) == num_tasks) {
                    atomicAdd(sim_frames_done, 1u);
                }
            }
            __syncthreads();
        }
    }
    if (BACKGROUND_SMS != 0u && role != ROLE_BACKGROUND) {
        cudamega_foreground_exit(foreground_done, TOTAL_CTAS - BACKGROUND_SMS * BLOCKS_PER_SM, leave_word);
    }
    (void)s_smid;
}
`)
	return b.String(), entryName, nil
}

// LaunchPartitionedProgram compiles [PartitionedProgram.KernelSource] for target
// ("sm_90", "sm_90a", "sm_100a", or "sm_121a") via nvrtcx, launches ONE persistent
// kernel on dev and stream, and returns the resulting [PartitionedRunReceipt].
// It is [StartPartitionedProgram] followed by [PartitionedLaunch.Wait].
//
// The kernel runs as one cooperative grid of prog.Split.TotalCTAs() CTAs,
// BlocksPerSM consecutive CTAs per role SM. If dev cannot hold them all at
// once, the launch returns an error wrapping [ErrNotResident].
func LaunchPartitionedProgram(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	prog *PartitionedProgram,
	initWeights []float32,
	dataTokens []int32,
	promptTokens []int32,
) (*PartitionedRunReceipt, error) {
	l, err := StartPartitionedProgram(ctx, dev, stream, target, prog, initWeights, dataTokens, promptTokens)
	if err != nil {
		return nil, err
	}
	return l.Wait(ctx)
}

// A PartitionedLaunch is a running launch of a [PartitionedProgram]. Its
// Pause, Resume and Leave reach the background role through a [Yield];
// the foreground roles run on regardless. Wait ends it.
type PartitionedLaunch struct {
	prog   *PartitionedProgram
	stream *cuda.Stream
	yield  *Yield
	frees  []func() error

	counters, checksums cudamem.Slice[uint32]
	served              cudamem.Slice[int32]
	lossHist, weights   cudamem.Slice[float32]
	bf16                cudamem.Slice[uint16]
	frameRGB            cudamem.Slice[byte]

	done    bool
	receipt *PartitionedRunReceipt
	err     error
}

// StartPartitionedProgram compiles and launches prog as
// [LaunchPartitionedProgram] does, but returns once the kernel is
// launched.
func StartPartitionedProgram(
	ctx context.Context,
	dev *cuda.Device,
	stream *cuda.Stream,
	target string,
	prog *PartitionedProgram,
	initWeights []float32,
	dataTokens []int32,
	promptTokens []int32,
) (_ *PartitionedLaunch, err error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if dev == nil {
		return nil, errors.New("cudamega: nil cuda.Device")
	}
	if stream == nil {
		return nil, errors.New("cudamega: nil cuda.Stream")
	}
	if err := prog.validate(); err != nil {
		return nil, err
	}
	target = strings.TrimSpace(target)
	if _, _, _, err := Target(target).Capability(); err != nil {
		return nil, fmt.Errorf("cudamega: invalid target %q: %w", target, err)
	}
	if len(initWeights) == 0 {
		return nil, errors.New("cudamega: initWeights must not be empty")
	}
	for i, w := range initWeights {
		if math.IsNaN(float64(w)) || math.IsInf(float64(w), 0) {
			return nil, fmt.Errorf("cudamega: initWeights[%d] is non-finite", i)
		}
	}
	if len(dataTokens) == 0 {
		return nil, errors.New("cudamega: dataTokens must not be empty")
	}
	if len(promptTokens) == 0 {
		return nil, errors.New("cudamega: promptTokens must not be empty")
	}

	source, entry, err := prog.KernelSource()
	if err != nil {
		return nil, err
	}

	var frees []func() error
	defer func() {
		if err == nil {
			return
		}
		for i := len(frees) - 1; i >= 0; i-- {
			_ = frees[i]()
		}
	}()

	cm, err := compilePartitionedKernel(ctx, source, target)
	if err != nil {
		return nil, err
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		var pending io.Closer
		if errors.As(err, &pending) {
			err = errors.Join(err, pending.Close())
		}
		return nil, fmt.Errorf("cudamega: load partitioned module: %w", err)
	}

	frees = append(frees, mod.Close)
	kernel, err := mod.Function(entry)
	if err != nil {
		return nil, fmt.Errorf("cudamega: resolve kernel %q: %w", entry, err)
	}
	if err := checkResident(dev, kernel, prog.Split); err != nil {
		return nil, err
	}

	nWeights := len(initWeights)
	nData := len(dataTokens)
	nPrompt := len(promptTokens)

	dWeights, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dWeights.Free)
	if err := dWeights.CopyFromHost(initWeights); err != nil {
		return nil, err
	}

	zerosF32 := make([]float32, nWeights)
	dM, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dM.Free)
	if err := dM.CopyFromHost(zerosF32); err != nil {
		return nil, err
	}

	dV, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dV.Free)
	if err := dV.CopyFromHost(zerosF32); err != nil {
		return nil, err
	}

	dGrad, err := cudamem.Alloc[float32](dev, nWeights)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dGrad.Free)
	if err := dGrad.CopyFromHost(zerosF32); err != nil {
		return nil, err
	}

	initBF16 := make([]uint16, nWeights)
	for i, w := range initWeights {
		initBF16[i] = encodeBF16RNE(w)
	}
	dBF16, err := cudamem.Alloc[uint16](dev, nWeights)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dBF16.Free)
	if err := dBF16.CopyFromHost(initBF16); err != nil {
		return nil, err
	}

	dData, err := cudamem.Alloc[int32](dev, nData)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dData.Free)
	if err := dData.CopyFromHost(dataTokens); err != nil {
		return nil, err
	}

	dPrompt, err := cudamem.Alloc[int32](dev, nPrompt)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dPrompt.Free)
	if err := dPrompt.CopyFromHost(promptTokens); err != nil {
		return nil, err
	}

	dLossHist, err := cudamem.Alloc[float32](dev, int(prog.TrainSteps))
	if err != nil {
		return nil, err
	}
	frees = append(frees, dLossHist.Free)
	if err := dLossHist.CopyFromHost(make([]float32, prog.TrainSteps)); err != nil {
		return nil, err
	}

	dServedTokens, err := cudamem.Alloc[int32](dev, int(prog.ServeTokens))
	if err != nil {
		return nil, err
	}
	frees = append(frees, dServedTokens.Free)
	if err := dServedTokens.CopyFromHost(make([]int32, prog.ServeTokens)); err != nil {
		return nil, err
	}

	dFrameChecksums, err := cudamem.Alloc[uint32](dev, int(prog.SimFrames))
	if err != nil {
		return nil, err
	}
	frees = append(frees, dFrameChecksums.Free)
	if err := dFrameChecksums.CopyFromHost(make([]uint32, prog.SimFrames)); err != nil {
		return nil, err
	}

	dFrameRGB, err := cudamem.Alloc[byte](dev, partitionFrameBytes)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dFrameRGB.Free)
	if err := dFrameRGB.CopyFromHost(make([]byte, partitionFrameBytes)); err != nil {
		return nil, err
	}

	dCounters, err := cudamem.Alloc[uint32](dev, 16)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dCounters.Free)
	if err := dCounters.CopyFromHost(make([]uint32, 16)); err != nil {
		return nil, err
	}

	totalPhaseSlots := int(prog.TrainSteps)*len(prog.TrainPhases) +
		int(prog.ServeTokens)*len(prog.ServePhases) +
		int(prog.SimFrames)*len(prog.SimPhases)
	dPhaseDone, err := cudamem.Alloc[int32](dev, totalPhaseSlots)
	if err != nil {
		return nil, err
	}
	frees = append(frees, dPhaseDone.Free)
	if err := dPhaseDone.CopyFromHost(make([]int32, totalPhaseSlots)); err != nil {
		return nil, err
	}

	yield, err := NewYield(dev, dCounters.Ptr()+8*4, int(prog.Split.TotalCTAs()))
	if err != nil {
		return nil, err
	}
	frees = append(frees, yield.Close)
	pAcks := yield.Acks()

	pW32 := dWeights.Ptr()
	pM := dM.Ptr()
	pV := dV.Ptr()
	pGrad := dGrad.Ptr()
	pBF16 := dBF16.Ptr()
	pData := dData.Ptr()
	pPrompt := dPrompt.Ptr()
	pLossHist := dLossHist.Ptr()
	pServedTokens := dServedTokens.Ptr()
	pFrameChecksums := dFrameChecksums.Ptr()
	pFrameRGB := dFrameRGB.Ptr()
	pCounters := dCounters.Ptr()
	pPhaseDone := dPhaseDone.Ptr()
	uWeights := uint32(nWeights)
	uData := uint32(nData)
	uPrompt := uint32(nPrompt)

	args := []unsafe.Pointer{
		unsafe.Pointer(&pW32),
		unsafe.Pointer(&pM),
		unsafe.Pointer(&pV),
		unsafe.Pointer(&pGrad),
		unsafe.Pointer(&pBF16),
		unsafe.Pointer(&pData),
		unsafe.Pointer(&pPrompt),
		unsafe.Pointer(&pLossHist),
		unsafe.Pointer(&pServedTokens),
		unsafe.Pointer(&pFrameChecksums),
		unsafe.Pointer(&pFrameRGB),
		unsafe.Pointer(&pCounters),
		unsafe.Pointer(&pPhaseDone),
		unsafe.Pointer(&pAcks),
		unsafe.Pointer(&uWeights),
		unsafe.Pointer(&uData),
		unsafe.Pointer(&uPrompt),
	}

	if err := launchResident(stream, kernel, prog.Split, args); err != nil {
		return nil, fmt.Errorf("cudamega: launch persistent partitioned kernel: %w", err)
	}
	return &PartitionedLaunch{
		prog:      prog,
		stream:    stream,
		yield:     yield,
		frees:     frees,
		counters:  dCounters,
		checksums: dFrameChecksums,
		served:    dServedTokens,
		lossHist:  dLossHist,
		weights:   dWeights,
		bf16:      dBF16,
		frameRGB:  dFrameRGB,
	}, nil
}

// Yield returns the launch's [Yield], whose word asks the background role
// to pause, resume or leave.
func (l *PartitionedLaunch) Yield() *Yield { return l.yield }

// Pause pauses the background role at its CTAs' next block boundaries and
// waits until every one has paused or left. See [Yield.Pause].
func (l *PartitionedLaunch) Pause(ctx context.Context) error { return l.yield.Pause(ctx) }

// Resume lets the paused background role continue. See [Yield.Resume].
func (l *PartitionedLaunch) Resume(ctx context.Context) error { return l.yield.Resume(ctx) }

// Leave asks the background role to leave before the foreground roles
// finish. See [Yield.Leave].
func (l *PartitionedLaunch) Leave(ctx context.Context) error { return l.yield.Leave(ctx) }

// Wait waits until the launch ends, or ctx is done, and returns its
// receipt. If ctx is done first, the kernel may still be running and
// holds every buffer, so nothing is freed and Wait may be called again;
// a background role that is paused must be resumed, or asked to leave,
// for the launch to end. Once the launch has ended, Wait frees its
// buffers and later calls return the same result.
func (l *PartitionedLaunch) Wait(ctx context.Context) (*PartitionedRunReceipt, error) {
	if l.done {
		return l.receipt, l.err
	}
	if err := l.stream.Synchronize(ctx); err != nil {
		if ctx.Err() != nil {
			return nil, fmt.Errorf("cudamega: wait for persistent partitioned kernel: %w", err)
		}
		l.finish(nil, fmt.Errorf("cudamega: synchronize persistent partitioned kernel: %w", err))
		return l.receipt, l.err
	}
	l.finish(l.read())
	return l.receipt, l.err
}

func (l *PartitionedLaunch) finish(r *PartitionedRunReceipt, err error) {
	for i := len(l.frees) - 1; i >= 0; i-- {
		err = errors.Join(err, l.frees[i]())
	}
	if err != nil {
		r = nil
	}
	l.done, l.receipt, l.err, l.frees = true, r, err, nil
}

func (l *PartitionedLaunch) read() (*PartitionedRunReceipt, error) {
	prog := l.prog
	nWeights := l.weights.Len()
	counters := make([]uint32, 16)
	if err := l.counters.CopyToHost(counters); err != nil {
		return nil, err
	}
	if counters[7] != 0 {
		return nil, fmt.Errorf("cudamega: persistent partitioned kernel aborted with code %d", counters[7])
	}

	lossHist := make([]float32, prog.TrainSteps)
	if err := l.lossHist.CopyToHost(lossHist); err != nil {
		return nil, err
	}
	updatedWeights := make([]float32, nWeights)
	if err := l.weights.CopyToHost(updatedWeights); err != nil {
		return nil, err
	}
	workingBF16 := make([]uint16, nWeights)
	if err := l.bf16.CopyToHost(workingBF16); err != nil {
		return nil, err
	}
	servedTokens := make([]int32, prog.ServeTokens)
	if err := l.served.CopyToHost(servedTokens); err != nil {
		return nil, err
	}
	frameChecksums := make([]uint32, prog.SimFrames)
	if err := l.checksums.CopyToHost(frameChecksums); err != nil {
		return nil, err
	}
	frameRGB := make([]byte, partitionFrameBytes)
	if err := l.frameRGB.CopyToHost(frameRGB); err != nil {
		return nil, err
	}

	return &PartitionedRunReceipt{
		KernelLaunches: 1,
		TrainStepsDone: int(counters[3]),
		TrainTasksDone: int(counters[4]),
		ServeTasksDone: int(counters[5]),
		SimFramesDone:  int(counters[6]),
		InitialLoss:    lossHist[0],
		FinalLoss:      lossHist[len(lossHist)-1],
		LossHistory:    lossHist,
		UpdatedWeights: updatedWeights,
		WorkingBF16:    workingBF16,
		ServedTokens:   servedTokens,
		FrameChecksums: frameChecksums,
		LastFrameRGB:   frameRGB,
		FrameWidth:     partitionFrameWidth,
		FrameHeight:    partitionFrameHeight,

		BackgroundBlocks: int(counters[9]),
	}, nil
}

func compilePartitionedKernel(ctx context.Context, source, target string) (*nvrtcx.CompiledModule, error) {
	tryTargets := []string{target}
	if strings.HasSuffix(target, "a") {
		tryTargets = append(tryTargets, strings.TrimSuffix(target, "a"))
	}
	var lastErr error
	for _, arch := range tryTargets {
		cm, err := nvrtcx.Compile(
			source,
			nvrtcx.WithContext(ctx),
			nvrtcx.WithName("cudamega_partitioned_tri_worker.cu"),
			nvrtcx.WithPhysicalArchTarget(arch),
			nvrtcx.WithStandard("c++17"),
			nvrtcx.WithFlag("--fmad=false"),
			nvrtcx.WithFlag("--ftz=false"),
		)
		if err == nil {
			return cm, nil
		}
		var pending io.Closer
		if errors.As(err, &pending) {
			err = errors.Join(err, pending.Close())
		}
		lastErr = err
	}
	return nil, fmt.Errorf("cudamega: compile partitioned kernel for %s: %w", target, lastErr)
}
