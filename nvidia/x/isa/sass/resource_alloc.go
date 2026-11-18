package sass

import (
	"fmt"
	"strings"

	cudaerrors "github.com/tmc/lib/nvidia/x/cuda"
	cudadevicetable "github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// Architectural resource limits for sm_121a.
const (
	// SM121aMaxGPRs is the maximum number of general-purpose registers per
	// thread on sm_121a (R0..R254; R255 is the RZ zero sink).
	SM121aMaxGPRs = 255

	// SM121aMaxPreds is the number of allocatable predicate registers on
	// sm_121a (P0..P6; P7 is PT).
	SM121aMaxPreds = 7

	// SM121aMaxUGPRs is the number of allocatable uniform general-purpose
	// registers on sm_121a (UR0..UR62; UR63 is URZ).
	SM121aMaxUGPRs = 63

	// SM121aMaxBarriers is the number of hardware scoreboard barriers on
	// sm_121a (indices 0..5; 7 is NoBarrier).
	SM121aMaxBarriers = 6

	sm121aWarpSize           = 32
	sm121aMaxThreadsPerBlock = 1024
	sm121aMaxRegistersPerSM  = 65536
	sm121aRegAllocationUnit  = 256
	sm121aSmemAllocationUnit = 128
	defaultOccupancyThreads  = 256
)

// CaveAllocRequest specifies the scratch resources a cave requires and the
// kernel's current resource configuration.
type CaveAllocRequest struct {
	Arch            Arch // Target architecture; empty defaults to SM121a.
	AttrRegCount    int  // Kernel's current EIATTR_REGCOUNT (0..255).
	NeedGPRs        int  // Scratch GPRs required above AttrRegCount.
	NeedPreds       int  // Scratch predicate registers (P0..P6) required.
	NeedUGPRs       int  // Scratch uniform registers (UR0..UR62) required.
	NeedBarriers    int  // Scratch scoreboard barrier indices (0..5) required.
	ThreadsPerBlock int  // Block size for occupancy estimation; defaults to 256 if <= 0.
	SharedMemBytes  int  // Static + dynamic shared memory per block for occupancy estimation.
}

// ExitSite records a decoded EXIT instruction in a kernel's .text section.
type ExitSite struct {
	Index     int    // Index in Function.Instructions
	Address   uint64 // Hardware PC address of the EXIT instruction
	Predicate string // Guarding predicate, if any (e.g. "@P0")
}

// PredSpillPlan describes how to spill and restore live predicate registers
// around a cave using P2R and R2P when fewer than NeedPreds predicates are free.
type PredSpillPlan struct {
	Required     bool        // True when all needed predicates could not be satisfied from FreePreds
	ScratchPreds []Register  // Predicate registers borrowed by the cave
	SaveGPR      Register    // Scratch GPR above AttrRegCount holding saved PR bits
	Mask         uint8       // Bitmask of borrowed predicates (bit i for Pi)
	SpillInst    Instruction // P2R instruction saving PR into SaveGPR
	RestoreInst  Instruction // R2P instruction restoring PR from SaveGPR
}

// OccupancyEstimate describes SM theoretical occupancy for one register count.
type OccupancyEstimate struct {
	RegCount         int     // Registers per thread
	ActiveBlocks     int     // Resident thread blocks per SM
	TheoreticalWarps int     // Resident warps per SM
	MaxWarps         int     // Architecture maximum warps per SM
	Occupancy        float64 // TheoreticalWarps / MaxWarps
}

// OccupancyDelta compares SM theoretical occupancy before and after bumping
// AttrRegCount.
type OccupancyDelta struct {
	Before          OccupancyEstimate
	After           OccupancyEstimate
	ThreadsPerBlock int
	SharedMemBytes  int
	DeltaWarps      int     // After.TheoreticalWarps - Before.TheoreticalWarps
	DeltaBlocks     int     // After.ActiveBlocks - Before.ActiveBlocks
	DeltaOccupancy  float64 // After.Occupancy - Before.Occupancy
}

// CaveResources describes the unused hardware resources found in a decoded
// kernel function and the concrete allocation for a cave.
type CaveResources struct {
	Kernel            string
	Arch              Arch
	EntryAddress      uint64
	ExitSites         []ExitSite
	AttrRegCount      int
	NewAttrRegCount   int
	MaxUsedGPR        int            // Highest GPR index (0..254) observed, or -1 if none
	AllocatedGPRs     []Register     // Scratch GPRs allocated above max(AttrRegCount, MaxUsedGPR+1)
	FreePreds         []Register     // Unused P0..P6 across scanned instructions
	AllocatedPreds    []Register     // Scratch predicates allocated (from FreePreds or borrowed via PredSpill)
	PredSpill         *PredSpillPlan // Non-nil when P2R/R2P spill/restore is needed
	FreeUGPRs         []Register     // Unused UR0..UR62 across scanned instructions
	AllocatedUGPRs    []Register     // Scratch uniform registers allocated from FreeUGPRs
	FreeBarriers      []uint8        // Unused scoreboard barrier indices 0..5
	AllocatedBarriers []uint8        // Scratch barrier indices allocated from FreeBarriers
	BarriersScanned   bool           // True if at least one instruction carried a hardware Encoding
	Occupancy         OccupancyDelta
}

// AllocateCaveResources scans fn's decoded instructions (entry and each EXIT
// site) to find unused GPRs above req.AttrRegCount, unused predicates P0..P6,
// unused uniform registers UR0..UR62, and unused scoreboard barriers 0..5,
// returning a concrete allocation and SM occupancy-delta estimate.
//
// It refuses architectures other than SM121a, negative counts, AttrRegCount
// above SM121aMaxGPRs (255), or GPR allocations that would exceed 255. If all
// predicates are live and NeedPreds > len(FreePreds), it produces a P2R/R2P
// spill/restore plan using an extra scratch GPR above AttrRegCount.
func AllocateCaveResources(fn *Function, req CaveAllocRequest) (*CaveResources, error) {
	if fn == nil {
		return nil, fmt.Errorf("cudasass: nil function")
	}
	arch := req.Arch
	if arch == "" {
		arch = SM121a
	}
	if arch != SM121a {
		return nil, fmt.Errorf("%w: cave resource allocation is calibrated for %s only, not %s", cudaerrors.ErrUnsupported, SM121a, arch)
	}
	if err := validateAllocRequest(req); err != nil {
		return nil, err
	}

	res := &CaveResources{
		Kernel:       fn.Name,
		Arch:         arch,
		AttrRegCount: req.AttrRegCount,
		MaxUsedGPR:   -1,
	}
	if len(fn.Instructions) > 0 {
		res.EntryAddress = fn.Instructions[0].Address
	}

	var usedPred [SM121aMaxPreds]bool
	var usedUGPR [SM121aMaxUGPRs]bool
	var usedBar [SM121aMaxBarriers]bool

	for idx, inst := range fn.Instructions {
		if baseOpcode(inst.Opcode) == "EXIT" {
			res.ExitSites = append(res.ExitSites, ExitSite{
				Index:     idx,
				Address:   inst.Address,
				Predicate: inst.Predicate,
			})
		}

		for _, r := range instructionRegisters(inst) {
			if r.Sink() {
				continue
			}
			switch r.Class {
			case GPR:
				if r.Num >= 0 && r.Num < SM121aMaxGPRs && r.Num > res.MaxUsedGPR {
					res.MaxUsedGPR = r.Num
				}
			case Pred:
				if r.Num >= 0 && r.Num < SM121aMaxPreds {
					usedPred[r.Num] = true
				}
			case UGPR:
				if r.Num >= 0 && r.Num < SM121aMaxUGPRs {
					usedUGPR[r.Num] = true
				}
			}
		}

		if inst.Encoding.Present() {
			ctrl, err := DecodeControl(inst.Encoding, arch)
			if err != nil {
				return nil, fmt.Errorf("instruction %d at %#x: %w", idx, inst.Address, err)
			}
			res.BarriersScanned = true
			if ctrl.WriteBarrier < SM121aMaxBarriers {
				usedBar[ctrl.WriteBarrier] = true
			}
			if ctrl.ReadBarrier < SM121aMaxBarriers {
				usedBar[ctrl.ReadBarrier] = true
			}
			for b := uint8(0); b < SM121aMaxBarriers; b++ {
				if ctrl.Waits(int(b)) {
					usedBar[b] = true
				}
			}
		}
	}

	for p := 0; p < SM121aMaxPreds; p++ {
		if !usedPred[p] {
			res.FreePreds = append(res.FreePreds, Register{Class: Pred, Num: p})
		}
	}
	for u := 0; u < SM121aMaxUGPRs; u++ {
		if !usedUGPR[u] {
			res.FreeUGPRs = append(res.FreeUGPRs, Register{Class: UGPR, Num: u})
		}
	}
	for b := uint8(0); b < SM121aMaxBarriers; b++ {
		if !usedBar[b] {
			res.FreeBarriers = append(res.FreeBarriers, b)
		}
	}

	// Determine whether a P2R/R2P predicate spill GPR is needed.
	extraSpillGPR := 0
	if req.NeedPreds > len(res.FreePreds) {
		extraSpillGPR = 1
	}

	// Allocate GPRs strictly above max(AttrRegCount, MaxUsedGPR+1).
	gprBase := req.AttrRegCount
	if res.MaxUsedGPR+1 > gprBase {
		gprBase = res.MaxUsedGPR + 1
	}
	totalGPRs := req.NeedGPRs + extraSpillGPR
	if gprBase+totalGPRs > SM121aMaxGPRs {
		return nil, fmt.Errorf("cudasass: allocating %d GPRs above R%d exceeds %s limit of %d",
			totalGPRs, gprBase-1, SM121a, SM121aMaxGPRs)
	}
	for i := 0; i < req.NeedGPRs; i++ {
		res.AllocatedGPRs = append(res.AllocatedGPRs, Register{Class: GPR, Num: gprBase + i})
	}
	res.NewAttrRegCount = req.AttrRegCount
	if gprBase+totalGPRs > res.NewAttrRegCount {
		res.NewAttrRegCount = gprBase + totalGPRs
	}

	// Allocate predicates (from FreePreds first, borrowing P0.. if needed).
	if req.NeedPreds > 0 {
		for _, p := range res.FreePreds {
			if len(res.AllocatedPreds) == req.NeedPreds {
				break
			}
			res.AllocatedPreds = append(res.AllocatedPreds, p)
		}
		if len(res.AllocatedPreds) < req.NeedPreds {
			var borrowed []Register
			var mask uint8
			usedAlloc := make(map[int]bool, len(res.AllocatedPreds))
			for _, p := range res.AllocatedPreds {
				usedAlloc[p.Num] = true
			}
			for p := 0; p < SM121aMaxPreds && len(res.AllocatedPreds) < req.NeedPreds; p++ {
				if usedAlloc[p] {
					continue
				}
				reg := Register{Class: Pred, Num: p}
				res.AllocatedPreds = append(res.AllocatedPreds, reg)
				borrowed = append(borrowed, reg)
				mask |= 1 << uint(p)
			}
			saveGPR := Register{Class: GPR, Num: gprBase + req.NeedGPRs}
			res.PredSpill = buildPredSpillPlan(borrowed, saveGPR, mask)
		}
	}

	// Allocate uniform GPRs.
	if req.NeedUGPRs > len(res.FreeUGPRs) {
		return nil, fmt.Errorf("cudasass: need %d uniform registers, only %d of %d free",
			req.NeedUGPRs, len(res.FreeUGPRs), SM121aMaxUGPRs)
	}
	res.AllocatedUGPRs = append(res.AllocatedUGPRs, res.FreeUGPRs[:req.NeedUGPRs]...)

	// Allocate scoreboard barriers.
	if req.NeedBarriers > len(res.FreeBarriers) {
		return nil, fmt.Errorf("cudasass: need %d scoreboard barriers, only %d of %d free",
			req.NeedBarriers, len(res.FreeBarriers), SM121aMaxBarriers)
	}
	res.AllocatedBarriers = append(res.AllocatedBarriers, res.FreeBarriers[:req.NeedBarriers]...)

	occ, err := EstimateOccupancyDelta(arch, req.AttrRegCount, res.NewAttrRegCount, req.ThreadsPerBlock, req.SharedMemBytes)
	if err != nil {
		return nil, err
	}
	res.Occupancy = occ

	return res, nil
}

func validateAllocRequest(req CaveAllocRequest) error {
	if req.AttrRegCount < 0 || req.AttrRegCount > SM121aMaxGPRs {
		return fmt.Errorf("cudasass: AttrRegCount %d out of range [0, %d]", req.AttrRegCount, SM121aMaxGPRs)
	}
	if req.NeedGPRs < 0 || req.NeedPreds < 0 || req.NeedUGPRs < 0 || req.NeedBarriers < 0 {
		return fmt.Errorf("cudasass: negative resource request")
	}
	if req.NeedPreds > SM121aMaxPreds {
		return fmt.Errorf("cudasass: need %d predicates, %s has only %d (P0..P6)", req.NeedPreds, SM121a, SM121aMaxPreds)
	}
	if req.NeedUGPRs > SM121aMaxUGPRs {
		return fmt.Errorf("cudasass: need %d uniform registers, %s has only %d (UR0..UR62)", req.NeedUGPRs, SM121a, SM121aMaxUGPRs)
	}
	if req.NeedBarriers > SM121aMaxBarriers {
		return fmt.Errorf("cudasass: need %d scoreboard barriers, %s has only %d (0..5)", req.NeedBarriers, SM121a, SM121aMaxBarriers)
	}
	return nil
}

func buildPredSpillPlan(borrowed []Register, saveGPR Register, mask uint8) *PredSpillPlan {
	maskHex := fmt.Sprintf("0x%x", mask)
	return &PredSpillPlan{
		Required:     true,
		ScratchPreds: borrowed,
		SaveGPR:      saveGPR,
		Mask:         mask,
		SpillInst: Instruction{
			Opcode:   "P2R",
			Operands: fmt.Sprintf("%s, PR, RZ, %s", saveGPR, maskHex),
		},
		RestoreInst: Instruction{
			Opcode:   "R2P",
			Operands: fmt.Sprintf("PR, %s, %s", saveGPR, maskHex),
		},
	}
}

func baseOpcode(op string) string {
	op = strings.TrimSpace(op)
	if i := strings.IndexByte(op, '.'); i >= 0 {
		return op[:i]
	}
	return op
}

// instructionRegisters returns all registers referenced by inst, using DefsUses
// when the opcode is classified and falling back to lexical operand scanning
// for unclassified opcodes.
func instructionRegisters(inst Instruction) []Register {
	if defs, uses, ok := DefsUses(inst); ok {
		out := make([]Register, 0, len(defs)+len(uses))
		out = append(out, defs...)
		out = append(out, uses...)
		return out
	}

	var out []Register
	if p := strings.TrimSpace(inst.Predicate); p != "" {
		if reg, ok := parseRegister(strings.TrimPrefix(p, "@")); ok && !reg.Sink() {
			out = append(out, reg)
		}
	}
	width := sizeOf(inst.Opcode)
	for _, tok := range splitOperands(inst.Operands) {
		if strings.Contains(tok, "[") {
			out = append(out, addressRegisters(tok)...)
			continue
		}
		for _, r := range registersIn(tok) {
			if r.Sink() {
				continue
			}
			w := 1
			if width > 1 && (r.Class == GPR || r.Class == UGPR) {
				w = width
			}
			out = appendWidth(out, r, w)
		}
	}
	return out
}

// EstimateOccupancyDelta computes the theoretical SM occupancy before and after
// bumping AttrRegCount from oldRegCount to newRegCount on arch. If
// threadsPerBlock <= 0, it defaults to 256 threads per block.
func EstimateOccupancyDelta(arch Arch, oldRegCount, newRegCount, threadsPerBlock, sharedMemBytes int) (OccupancyDelta, error) {
	if arch == "" {
		arch = SM121a
	}
	if arch != SM121a {
		return OccupancyDelta{}, fmt.Errorf("%w: occupancy estimation is calibrated for %s only, not %s", cudaerrors.ErrUnsupported, SM121a, arch)
	}
	if oldRegCount < 0 || oldRegCount > SM121aMaxGPRs || newRegCount < 0 || newRegCount > SM121aMaxGPRs {
		return OccupancyDelta{}, fmt.Errorf("cudasass: register count (%d -> %d) out of range [0, %d]", oldRegCount, newRegCount, SM121aMaxGPRs)
	}
	if threadsPerBlock <= 0 {
		threadsPerBlock = defaultOccupancyThreads
	}
	if threadsPerBlock > sm121aMaxThreadsPerBlock {
		return OccupancyDelta{}, fmt.Errorf("cudasass: threadsPerBlock %d exceeds %s limit %d", threadsPerBlock, SM121a, sm121aMaxThreadsPerBlock)
	}
	if sharedMemBytes < 0 {
		return OccupancyDelta{}, fmt.Errorf("cudasass: negative shared memory %d", sharedMemBytes)
	}

	prof, err := cudadevicetable.LookupProfile(string(arch))
	if err != nil {
		return OccupancyDelta{}, fmt.Errorf("cudasass: lookup %s profile: %w", arch, err)
	}
	maxWarps := int(prof.ThreadsPerSM.Value) / sm121aWarpSize
	maxBlocks := int(prof.BlocksPerSM.Value)
	maxSmem := int(prof.SharedPerSM.Value)
	maxOptin := int(prof.SharedPerBlockOptin.Value)

	before := estimateSM121aOccupancy(oldRegCount, threadsPerBlock, sharedMemBytes, maxWarps, maxBlocks, maxSmem, maxOptin)
	after := estimateSM121aOccupancy(newRegCount, threadsPerBlock, sharedMemBytes, maxWarps, maxBlocks, maxSmem, maxOptin)

	return OccupancyDelta{
		Before:          before,
		After:           after,
		ThreadsPerBlock: threadsPerBlock,
		SharedMemBytes:  sharedMemBytes,
		DeltaWarps:      after.TheoreticalWarps - before.TheoreticalWarps,
		DeltaBlocks:     after.ActiveBlocks - before.ActiveBlocks,
		DeltaOccupancy:  after.Occupancy - before.Occupancy,
	}, nil
}

func estimateSM121aOccupancy(regCount, threadsPerBlock, sharedMemBytes, maxWarps, maxBlocks, maxSmem, maxOptin int) OccupancyEstimate {
	warpsPerBlock := (threadsPerBlock + sm121aWarpSize - 1) / sm121aWarpSize
	warpLimit := maxWarps / warpsPerBlock

	regLimit := maxBlocks
	if regCount > 0 {
		regsPerWarp := roundUpInt(regCount*sm121aWarpSize, sm121aRegAllocationUnit)
		regsPerBlock := warpsPerBlock * regsPerWarp
		if regsPerBlock > 0 {
			regLimit = sm121aMaxRegistersPerSM / regsPerBlock
		}
	}

	smemLimit := maxBlocks
	if sharedMemBytes > 0 {
		alignedSmem := roundUpInt(sharedMemBytes, sm121aSmemAllocationUnit)
		if maxOptin > 0 && alignedSmem > maxOptin {
			smemLimit = 0
		} else if alignedSmem > 0 {
			smemLimit = maxSmem / alignedSmem
		}
	}

	activeBlocks := min(maxBlocks, min(warpLimit, min(regLimit, smemLimit)))
	theoreticalWarps := activeBlocks * warpsPerBlock
	var occ float64
	if maxWarps > 0 {
		occ = float64(theoreticalWarps) / float64(maxWarps)
	}
	return OccupancyEstimate{
		RegCount:         regCount,
		ActiveBlocks:     activeBlocks,
		TheoreticalWarps: theoreticalWarps,
		MaxWarps:         maxWarps,
		Occupancy:        occ,
	}
}

func roundUpInt(v, align int) int {
	if align <= 1 || v <= 0 {
		return v
	}
	return ((v + align - 1) / align) * align
}
