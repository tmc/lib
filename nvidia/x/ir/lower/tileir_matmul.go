package lower

import (
	"bytes"
	"fmt"
	"math"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

// MaxSMRegisters is the per-SM 32-bit register file capacity (65536 regs).
// On tileiras 620.70.06, setting an occupancy hint whose CTA register demand
// exceeds MaxSMRegisters / occupancy spins indefinitely in USETMAXREG.TRY_ALLOC.
const MaxSMRegisters = 65536

// ClampOccupancyHint returns the largest occupancy <= requested whose per-CTA
// register budget (MaxSMRegisters / occupancy) is at least regsPerCTA.
func ClampOccupancyHint(requested, regsPerCTA int) int {
	if requested <= 1 {
		return requested
	}
	if regsPerCTA <= 0 {
		return requested
	}
	maxSafe := MaxSMRegisters / regsPerCTA
	if maxSafe < 1 {
		return 1
	}
	if requested > maxSafe {
		return maxSafe
	}
	return requested
}

func defaultMatmulTile(m Matmul) (bm, bn, bk int) {
	bm, bn, bk = m.BM, m.BN, m.BK
	defM, defN, defK := 16, 64, 32
	if m.Scale != nil {
		if m.Scale.IsScaled() {
			defM, defN, defK = 128, 64, 128
		} else {
			defM, defN, defK = 64, 64, 64
			if m.Scale.DataDType == egraph.DTypeBF16 {
				defK = 128
			}
		}
	}
	if bm == 0 {
		bm = defM
	}
	if bn == 0 {
		bn = defN
	}
	if bk == 0 {
		bk = defK
	}
	return bm, bn, bk
}

// EstimateMatmulRegsPerCTA returns a conservative estimate of the 32-bit
// registers per CTA required by m's accumulator and operand tiles when
// EstimatedRegsPerCTA is not supplied explicitly.
func EstimateMatmulRegsPerCTA(m Matmul) int {
	if m.EstimatedRegsPerCTA > 0 {
		return m.EstimatedRegsPerCTA
	}
	bm, bn, bk := defaultMatmulTile(m)
	// FP32 accumulator tile (BM*BN regs) plus operand staging overhead.
	regs := bm*bn + (bm+bn)*bk/2
	if m.PersistentCTA {
		// Persistent outer loop carries work-item index, decoded (tile_m, tile_n),
		// and grid stride live across the K reduction loop.
		regs += 16
	}
	return regs
}

// CheckCubinRetainsNVHost verifies that a Tile IR CUBIN retains its .nv.host
// section. Stripping .nv.host breaks Tile IR host-side launch metadata and
// runtime descriptor setup.
func CheckCubinRetainsNVHost(cubin []byte) error {
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return fmt.Errorf("tileirlower: parse cubin ELF: %w", err)
	}
	defer ef.Close()
	if ef.Section(".nv.host") == nil {
		return fmt.Errorf("tileirlower: cubin is missing required .nv.host section")
	}
	return nil
}

// A Matmul is the product C = A B (or C = A B^T when TransposeB is true) of
// row-major matrices: A is M by K, B is K by N (or N by K when TransposeB is
// true), and C is M by N. When Scale is nil, A, B and C are FP32. When Scale
// is set, A and B use Scale.DataDType (BF16, FP8 E4M3/E5M2, MXFP8, or NVFP4),
// accumulation is always FP32, and OutputDType selects the stored element type
// of C (defaulting to FP32).
type Matmul struct {
	Name    string
	M, N, K int

	// Each tile block computes a BM by BN tile of C, stepping through K
	// BK columns at a time. The tile sizes must be powers of two; zero
	// means 16, 64 and 32.
	BM, BN, BK int

	// Unroll writes the K steps out one after another instead of as a
	// cuda_tile.for loop that carries the accumulator and memory token.
	Unroll bool

	// RuntimeK passes K as a runtime tile<i32> parameter (%K) after the
	// matrix/scale parameters and uses it directly as the upper bound of
	// cuda_tile.for. When RuntimeK is true, K may be 0 and Unroll must be false.
	// When RequireTMA is also true, the caller guarantees runtime %K is
	// divisible by the TMA / block-scale alignment and LowerMatmul emits an
	// assume div_by hint on %K; when RequireTMA is false, no div_by assumption
	// is emitted on %K so arbitrary runtime K values remain well-defined.
	RuntimeK bool

	// Scale optionally specifies the data, block-scale, and accumulation
	// dtypes (BF16, FP8 E4M3/E5M2, MXFP8, NVFP4). Nil means unscaled FP32.
	Scale *egraph.ScaleSpec

	// ScaleStrideM optionally overrides the outer row stride (in elements) of
	// transposed block-scale tensor %SA, which is stored as [K/BlockSize, M]
	// (inner extent M, matching %SB's [K/BlockSize, N]). When 0, LowerMatmul
	// unconditionally pads M up to a 16-byte multiple (AlignScaleStride(M),
	// exposed via Matmul.ScaleStrideA) so TMA UTMALDG satisfies 16-byte leading
	// tile and non-inner stride alignment regardless of CheckTMA.
	ScaleStrideM int

	// ScaleStrideK optionally overrides the outer row stride (in elements) of
	// block-scale tensor %SB when TransposeB is true. When 0, LowerMatmul pads K/BlockSize up to a 16-byte multiple
	// (AlignScaleStride(K/BlockSize)) so TMA UTMALDG satisfies 16-byte
	// non-inner stride alignment.
	ScaleStrideK int

	// ScaleStrideN optionally overrides the outer row stride (in elements) of
	// block-scale tensor %SB when TransposeB is false. When 0, LowerMatmul pads N up to a 16-byte multiple.
	ScaleStrideN int

	// OutputDType optionally specifies the stored element type of C
	// (0 means FP32). For BF16 production matmuls, OutputDType may be BF16
	// while accumulation remains FP32.
	OutputDType DType

	// TransposeB treats %B as row-major [N, K]:(K, 1) and computes A * B^T
	// via a static-unit-inner-stride tensor_view + register tile permute
	// without any runtime memory transpose.
	TransposeB bool

	// SliceOffset and SliceExtent select a non-copying sub-tensor of %B
	// (e.g. gate or up half of a paired w1 weight buffer). SliceOffset is in
	// elements; SliceExtent, if > 0, must match N.
	SliceOffset int64
	SliceExtent int

	// SplitK partitions the K reduction across SplitK Z-blocks (0 or 1 means
	// no split-K).
	//
	// By default when SplitK > 1 (NondeterministicAtomics == false and
	// SplitKWorkspace == false), LowerMatmul emits a single-launch deterministic
	// last-CTA reduction kernel taking two trailing parameters:
	//   - %W (ptr<f32>) of shape [SplitK, M, N] for FP32 partial tiles, and
	//   - %S (ptr<i32>) of length tilesM*tilesN (zeroed once at allocation).
	// Each CTA stores its partial FP32 tile to %W[bz, mTile, nTile], atomically
	// increments %S[tileIdx] (acq_rel, device scope), and the last CTA
	// (prev == SplitK-1) resets %S[tileIdx] = 0 (so consecutive launches and
	// CUDA graph replays need zero memset), reduces %W[0..SplitK-1, mTile, nTile]
	// in fixed deterministic order, casts to OutputDType, and stores to %C.
	SplitK int

	// NondeterministicAtomics, when true with SplitK > 1, opts into direct
	// cuda_tile.atomic_red_view_tko (mode = addf) accumulation into %C instead
	// of deterministic last-CTA reduction. Requires %C to be zeroed before each
	// launch and is not bit-exact across runs due to atomic ordering.
	NondeterministicAtomics bool

	// SplitKWorkspace, when true with SplitK > 1, uses the legacy two-stage
	// deterministic workspace reduction instead of single-launch last-CTA
	// reduction:
	//   - Stage 1 (LowerMatmul): parameter 0 is %W (ptr<f32>) of shape
	//     [SplitK, M, N] with strides [M*N, N, 1]; each Z-block stores its FP32
	//     partial [1, tileM, tileN] tile via store_view_tko with zero atomics and
	//     zero pre-launch memset.
	//   - Stage 2 (LowerSplitKReduce): a companion reduction kernel reads
	//     %W[0..SplitK-1, bx, by], sums in FP32, converts to OutputDType, and
	//     stores the final [tileM, tileN] tile into %C.
	SplitKWorkspace bool

	// SwapAB computes C^T = B^T @ A^T so that N maps onto the hardware MMA
	// BM dimension (>= 64 for BF16, >= 128 for MXFP8) and small M (M <= 32)
	// maps onto BN, cutting wasted compute and register pressure on decode.
	SwapAB bool

	// PersistentCTA lowers the matmul with a persistent 1D CTA grid of size
	// min(PersistentSMs, totalWork) looping each CTA over assigned
	// (tile_m, tile_n) work items in an outer cuda_tile.for loop.
	PersistentCTA bool

	// PersistentSMs sets the SM cap for PersistentCTA grids. When <= 0, it
	// defaults to the GB300 Max-Q SM count (152).
	PersistentSMs int

	// OccupancyHint optionally requests a target CTA occupancy per SM.
	// LowerMatmul refuses any OccupancyHint whose register budget
	// (MaxSMRegisters / OccupancyHint) is smaller than EstimatedRegsPerCTA
	// (preventing USETMAXREG.TRY_ALLOC hangs on tileiras 620.70.06).
	OccupancyHint       int
	EstimatedRegsPerCTA int

	// LoadLatency optionally attaches an optimization_hints latency (1..10)
	// to load_view_tko operations (e.g. 3 or 4 for multi-stage TMA pipelining).
	LoadLatency int

	// AllowTMA optionally attaches an optimization_hints allow_tma boolean
	// to load_view_tko operations.
	AllowTMA *bool

	// TargetArch names the architecture key used in optimization_hints
	// dictionaries (defaulting to "sm_103" when any hint is set).
	TargetArch string

	// RequireTMA enforces full TMA legality via CheckTMA during lowering.
	RequireTMA bool

	// PDLWait emits cuda_tile.gdc_wait_tko after preamble tensor_view and
	// partition_view setup and before the first dependent load of A.
	PDLWait bool

	// PDLTrigger emits cuda_tile.gdc_launch_dependents_tko immediately after
	// the final store (or atomic reduction) of C and before returning.
	PDLTrigger bool
}

const maxUnrollMatmulOps = 1 << 18

func (m Matmul) norm() (Matmul, error) {
	m.BM, m.BN, m.BK = defaultMatmulTile(m)
	if m.Name == "" {
		return m, unsupported("matmul", "Matmul.Name", "empty")
	}
	if m.M < 1 || m.N < 1 || (!m.RuntimeK && m.K < 1) || (m.RuntimeK && m.K < 0) {
		return m, unsupported(m.Name, "Matmul.M", "shape %dx%dx%d", m.M, m.N, m.K)
	}
	if m.K > math.MaxInt32 {
		return m, unsupported(m.Name, "Matmul.K", "K=%d exceeds the Tile IR i32 loop range", m.K)
	}
	if m.RuntimeK && m.Unroll {
		return m, unsupported(m.Name, "Matmul.Unroll", "cannot statically unroll runtime K")
	}
	if m.SliceOffset < 0 {
		return m, unsupported(m.Name, "Matmul.SliceOffset", "negative slice offset %d", m.SliceOffset)
	}
	if m.SliceExtent < 0 || (m.SliceExtent > 0 && m.SliceExtent != m.N) {
		return m, unsupported(m.Name, "Matmul.SliceExtent", "slice extent %d does not match N=%d", m.SliceExtent, m.N)
	}
	if m.SplitK < 0 {
		return m, unsupported(m.Name, "Matmul.SplitK", "negative SplitK %d", m.SplitK)
	}
	if m.SplitK > 1 && m.Unroll {
		return m, unsupported(m.Name, "Matmul.SplitK", "cannot statically unroll SplitK=%d", m.SplitK)
	}
	if m.PersistentSMs < 0 {
		return m, unsupported(m.Name, "Matmul.PersistentSMs", "negative PersistentSMs %d", m.PersistentSMs)
	}
	if m.OccupancyHint < 0 {
		return m, unsupported(m.Name, "Matmul.OccupancyHint", "negative occupancy hint %d", m.OccupancyHint)
	}
	if m.LoadLatency < 0 || m.LoadLatency > 10 {
		return m, unsupported(m.Name, "Matmul.LoadLatency", "load latency hint %d outside [1, 10]", m.LoadLatency)
	}
	if m.OccupancyHint > 0 {
		estRegs := EstimateMatmulRegsPerCTA(m)
		budget := MaxSMRegisters / m.OccupancyHint
		if estRegs > budget {
			return m, unsupported(m.Name, "Matmul.OccupancyHint",
				"occupancy=%d allows %d regs/CTA, but estimated %d regs/CTA exceeds budget (clamp to %d to avoid USETMAXREG.TRY_ALLOC spin)",
				m.OccupancyHint, budget, estRegs, ClampOccupancyHint(m.OccupancyHint, estRegs))
		}
	}
	for _, t := range []int{m.BM, m.BN, m.BK} {
		if t < 1 || t&(t-1) != 0 || t > 1024 {
			return m, unsupported(m.Name, "Matmul.BM", "tile %dx%dx%d is not powers of two up to 1024", m.BM, m.BN, m.BK)
		}
	}
	tilesM, tilesN := m.tileCounts()
	z := max(1, m.SplitK)
	if m.PersistentCTA {
		if tilesM > math.MaxInt32/tilesN/z {
			return m, unsupported(m.Name, "Matmul.Grid", "%dx%dx%d work items exceed the persistent i32 range", tilesM, tilesN, z)
		}
	} else if err := checkMatmulGrid(m.Name, tilesM, tilesN, z); err != nil {
		return m, err
	}
	if m.ScaleStrideM < 0 {
		return m, unsupported(m.Name, "Matmul.ScaleStrideM", "negative scale stride M %d", m.ScaleStrideM)
	}
	if m.ScaleStrideK < 0 {
		return m, unsupported(m.Name, "Matmul.ScaleStrideK", "negative scale stride K %d", m.ScaleStrideK)
	}
	if m.ScaleStrideN < 0 {
		return m, unsupported(m.Name, "Matmul.ScaleStrideN", "negative scale stride N %d", m.ScaleStrideN)
	}
	if m.Scale != nil {
		if err := m.Scale.Validate(); err != nil {
			return m, unsupported(m.Name, "Matmul.Scale", "%v", err)
		}
		if m.Scale.IsScaled() {
			if m.BK < m.Scale.BlockSize || m.BK%m.Scale.BlockSize != 0 {
				return m, unsupported(m.Name, "Matmul.BK", "BK=%d must be a positive multiple of BlockSize=%d", m.BK, m.Scale.BlockSize)
			}
			if !m.RuntimeK && m.K%m.Scale.BlockSize != 0 {
				return m, unsupported(m.Name, "Matmul.K", "K=%d must be a multiple of BlockSize=%d", m.K, m.Scale.BlockSize)
			}
			if m.ScaleStrideM > 0 && m.ScaleStrideM < m.M {
				return m, unsupported(m.Name, "Matmul.ScaleStrideM", "ScaleStrideM=%d < M=%d", m.ScaleStrideM, m.M)
			}
			if !m.RuntimeK && m.ScaleStrideK > 0 && m.ScaleStrideK < m.K/m.Scale.BlockSize {
				return m, unsupported(m.Name, "Matmul.ScaleStrideK", "ScaleStrideK=%d < K/BlockSize=%d", m.ScaleStrideK, m.K/m.Scale.BlockSize)
			}
			if m.ScaleStrideN > 0 && m.ScaleStrideN < m.N {
				return m, unsupported(m.Name, "Matmul.ScaleStrideN", "ScaleStrideN=%d < N=%d", m.ScaleStrideN, m.N)
			}
			if m.SliceOffset > 0 {
				if m.TransposeB {
					if m.RuntimeK {
						return m, unsupported(m.Name, "Matmul.SliceOffset", "scaled TransposeB with RuntimeK cannot use a nonzero SliceOffset")
					}
					if m.SliceOffset%int64(m.K) != 0 {
						return m, unsupported(m.Name, "Matmul.SliceOffset", "scaled TransposeB SliceOffset=%d must be a multiple of K=%d", m.SliceOffset, m.K)
					}
				} else {
					elemsPerScaleRow := int64(m.Scale.BlockSize) * int64(m.N)
					if m.SliceOffset%elemsPerScaleRow != 0 {
						return m, unsupported(m.Name, "Matmul.SliceOffset", "scaled SliceOffset=%d must be a multiple of BlockSize*N=%d", m.SliceOffset, elemsPerScaleRow)
					}
				}
			}
			if m.Scale.DataDType == egraph.DTypeE2M1 {
				if m.TransposeB {
					if !m.RuntimeK && m.K%2 != 0 {
						return m, unsupported(m.Name, "Matmul.K", "K=%d must be even for transposed 4-bit E2M1 storage", m.K)
					}
				} else if m.N%2 != 0 {
					return m, unsupported(m.Name, "Matmul.N", "N=%d must be even for 4-bit E2M1 storage", m.N)
				}
			}
		}
	}
	if m.OutputDType != 0 && m.OutputDType != F32 && m.OutputDType != BF16 && m.OutputDType != F16 && m.OutputDType != E4M3 && m.OutputDType != E5M2 {
		return m, unsupported(m.Name, "Matmul.OutputDType", "unsupported output dtype %v", m.OutputDType)
	}
	if m.SplitK > 1 && m.NondeterministicAtomics && m.SplitKWorkspace {
		return m, unsupported(m.Name, "Matmul.SplitK", "cannot set both NondeterministicAtomics and SplitKWorkspace")
	}
	if m.SplitK > 1 && m.NondeterministicAtomics && (m.OutputDType == E4M3 || m.OutputDType == E5M2) {
		return m, unsupported(m.Name, "Matmul.SplitK", "atomic_red_view_tko addf does not support FP8 output dtype %v (use default deterministic SplitK or SplitKWorkspace)", m.OutputDType)
	}
	return m, nil
}

// CheckTMA validates that m's A, B, and C tensor views satisfy V1 TMA legality
// constraints (16-byte alignment, static unit inner stride, inner extent >= 16B,
// non-inner strides % 16 == 0, box <= 256, and descriptor/tile agreement via
// [egraph.CheckTMALegality] for 2-byte and 4-byte element formats).
func (m Matmul) CheckTMA() error {
	m, err := m.norm()
	if err != nil {
		return err
	}
	inDT := egraph.DTypeF32
	if m.Scale != nil {
		inDT = m.Scale.DataDType
	}
	outDT := egraph.DTypeF32
	if m.OutputDType != 0 {
		outDT = m.OutputDType.ToEGraphDType()
	}

	kExt := int64(m.K)
	if m.RuntimeK {
		kExt = -1
	}
	tileM, tileN := int64(m.BM), int64(m.BN)
	if m.SwapAB {
		tileM, tileN = int64(m.BN), int64(m.BM)
	}
	// Validate A: [M, K]:(K, 1), tile [tileM, BK]
	if err := egraph.CheckViewTMALegality(inDT, []int64{int64(m.M), kExt}, []int64{kExt, 1}, []int64{tileM, int64(m.BK)}, 16); err != nil {
		return fmt.Errorf("matmul %s A: %w", m.Name, err)
	}
	// Validate B: [N, K]:(K, 1) if TransposeB else [K, N]:(N, 1)
	var bShape, bStrides, bTile []int64
	if m.TransposeB {
		bShape = []int64{int64(m.N), kExt}
		bStrides = []int64{kExt, 1}
		bTile = []int64{tileN, int64(m.BK)}
	} else {
		bShape = []int64{kExt, int64(m.N)}
		bStrides = []int64{int64(m.N), 1}
		bTile = []int64{int64(m.BK), tileN}
	}
	if err := egraph.CheckViewTMALegality(inDT, bShape, bStrides, bTile, 16); err != nil {
		return fmt.Errorf("matmul %s B: %w", m.Name, err)
	}
	// Validate C: [M, N]:(N, 1), tile [tileM, tileN]
	if err := egraph.CheckViewTMALegality(outDT, []int64{int64(m.M), int64(m.N)}, []int64{int64(m.N), 1}, []int64{tileM, tileN}, 16); err != nil {
		return fmt.Errorf("matmul %s C: %w", m.Name, err)
	}
	if m.Scale != nil && m.Scale.IsScaled() {
		if m.ScaleStrideM > 0 && m.ScaleStrideM%16 != 0 {
			return fmt.Errorf("matmul %s SA: ScaleStrideM %d is not 16-byte aligned", m.Name, m.ScaleStrideM)
		}
		if m.ScaleStrideK > 0 && m.ScaleStrideK%16 != 0 {
			return fmt.Errorf("matmul %s SB: ScaleStrideK %d is not 16-byte aligned", m.Name, m.ScaleStrideK)
		}
		if m.ScaleStrideN > 0 && m.ScaleStrideN%16 != 0 {
			return fmt.Errorf("matmul %s SB: ScaleStrideN %d is not 16-byte aligned", m.Name, m.ScaleStrideN)
		}
	}
	if m.SliceOffset > 0 {
		elemBits := 32
		switch inDT {
		case egraph.DTypeBF16, egraph.DTypeF16:
			elemBits = 16
		case egraph.DTypeE4M3, egraph.DTypeE5M2:
			elemBits = 8
		case egraph.DTypeE2M1:
			elemBits = 4
		}
		if (m.SliceOffset*int64(elemBits))%128 != 0 {
			return fmt.Errorf("matmul %s SliceOffset %d is not 16-byte aligned", m.Name, m.SliceOffset)
		}
	}

	// For 2-byte / 4-byte dtypes with static dims >= box, also delegate directly
	// to egraph.CheckTMALegality (layout.Descriptor.Validate + AgreesWithTile).
	checkDesc := func(label string, dt egraph.DType, rows, cols, tileR, tileC int) error {
		elemBytes, elemType, ok := tmaLayoutElement(dt)
		if !ok || rows < tileR || cols < tileC {
			return nil
		}
		if uint64(tileC)*uint64(elemBytes) > 128 {
			return nil
		}
		desc := layout.Descriptor{
			Target:       layout.TargetSM121a,
			Rank:         2,
			Base:         0x1000,
			Dims:         [layout.MaxRank]uint64{uint64(cols), uint64(rows)},
			Strides:      [layout.MaxRank]uint64{uint64(cols) * uint64(elemBytes)},
			Box:          [layout.MaxRank]uint32{uint32(tileC), uint32(tileR)},
			ElementBytes: elemBytes,
			ElementType:  elemType,
		}
		tile, err := layout.NewTile(tileR, tileC, int(elemBytes), layout.WithAlignment(16))
		if err != nil {
			return fmt.Errorf("matmul %s %s tile: %w", m.Name, label, err)
		}
		if err := egraph.CheckTMALegality(desc, tile); err != nil {
			return fmt.Errorf("matmul %s %s: %w", m.Name, label, err)
		}
		return nil
	}
	if !m.RuntimeK {
		if err := checkDesc("A", inDT, m.M, m.K, int(tileM), m.BK); err != nil {
			return err
		}
		if m.TransposeB {
			if err := checkDesc("B", inDT, m.N, m.K, int(tileN), m.BK); err != nil {
				return err
			}
		} else {
			if err := checkDesc("B", inDT, m.K, m.N, m.BK, int(tileN)); err != nil {
				return err
			}
		}
	}
	if err := checkDesc("C", outDT, m.M, m.N, int(tileM), int(tileN)); err != nil {
		return err
	}
	return nil
}

func tmaLayoutElement(dt egraph.DType) (uint32, layout.ElementType, bool) {
	switch dt {
	case egraph.DTypeBF16:
		return 2, layout.ElementTypeBfloat16, true
	case egraph.DTypeF16:
		return 2, layout.ElementTypeFloat16, true
	case egraph.DTypeF32:
		return 4, layout.ElementTypeFloat32, true
	default:
		return 0, layout.ElementTypeDefault, false
	}
}

// tileCounts returns (tilesM, tilesN), the number of output tiles along M and N.
// When SwapAB is true, BM tiles N and BN tiles M.
func (m Matmul) tileCounts() (tilesM, tilesN int) {
	if m.SwapAB {
		return 1 + (m.M-1)/m.BN, 1 + (m.N-1)/m.BM
	}
	return 1 + (m.M-1)/m.BM, 1 + (m.N-1)/m.BN
}

func checkMatmulGrid(name string, x, y, z int) error {
	if x > math.MaxInt32 || y > 65535 || z > 65535 {
		return unsupported(name, "Matmul.Grid", "%dx%dx%d exceeds CUDA grid limits", x, y, z)
	}
	return nil
}

// Grid returns the launch grid of m's module:
//   - Standard: ceil(M/BM) by ceil(N/BN) by max(1, SplitK).
//   - SwapAB: ceil(M/BN) by ceil(N/BM) by max(1, SplitK).
//   - PersistentCTA: min(PersistentSMs, tilesM*tilesN*max(1, SplitK)) by 1 by 1.
func (m Matmul) Grid() ([3]int, error) {
	m, err := m.norm()
	if err != nil {
		return [3]int{}, err
	}
	tilesM, tilesN := m.tileCounts()
	z := 1
	if m.SplitK > 1 {
		z = m.SplitK
	}
	if m.PersistentCTA {
		sms := m.PersistentSMs
		if sms <= 0 {
			sms = defaultGB300SMs()
		}
		totalWork := tilesM * tilesN * z
		ctas := min(sms, totalWork)
		if ctas < 1 {
			ctas = 1
		}
		return [3]int{ctas, 1, 1}, nil
	}
	return [3]int{tilesM, tilesN, z}, nil
}

// ReduceGrid returns the launch grid of [LowerSplitKReduce]'s reduction
// kernel: one tile block per output tile of C, tilesM by tilesN by 1.
func (m Matmul) ReduceGrid() ([3]int, error) {
	m, err := m.norm()
	if err != nil {
		return [3]int{}, err
	}
	tilesM, tilesN := m.tileCounts()
	return [3]int{tilesM, tilesN, 1}, checkMatmulGrid(m.Name, tilesM, tilesN, 1)
}

// SplitKWorkspaceElements returns the number of float32 elements required in
// the [SplitK, M, N] workspace buffer %W when SplitK > 1, or 0 otherwise.
func (m Matmul) SplitKWorkspaceElements() int {
	if m.SplitK <= 1 || m.M <= 0 || m.N <= 0 {
		return 0
	}
	return m.SplitK * m.M * m.N
}

// SplitKSemaphoreElements returns the number of int32 elements required in the
// per-output-tile semaphore buffer %S for single-launch deterministic Split-K
// when SplitK > 1, or 0 otherwise. The buffer must be zeroed once at creation
// and is self-reset to 0 by the last CTA on each launch.
func (m Matmul) SplitKSemaphoreElements() int {
	if m.SplitK <= 1 || m.M <= 0 || m.N <= 0 {
		return 0
	}
	nm, err := m.norm()
	if err != nil {
		return 0
	}
	tilesM, tilesN := nm.tileCounts()
	return tilesM * tilesN
}

// UsesSingleLaunchSplitK reports whether m lowers with single-launch
// deterministic last-CTA Split-K reduction (SplitK > 1 with neither
// NondeterministicAtomics nor two-pass SplitKWorkspace set).
func (m Matmul) UsesSingleLaunchSplitK() bool {
	return m.SplitK > 1 && !m.NondeterministicAtomics && !m.SplitKWorkspace
}

// AlignScaleStride rounds a 1-byte block-scale row extent up to a 16-byte
// multiple so TMA UTMALDG satisfies 16-byte non-inner stride alignment.
func AlignScaleStride(elems int) int {
	if elems <= 0 {
		return 0
	}
	return ((elems + 15) / 16) * 16
}

// ScaleStrideA returns the outer row stride (in elements) of transposed
// block-scale tensor %SA ([K/BlockSize, ScaleStrideA()]). When ScaleStrideM > 0,
// that explicit stride is returned; otherwise [AlignScaleStride](M) is returned
// unconditionally so callers can pack %SA with [PackTransposedScaleA] without
// depending on TMA alignment of B or C.
func (m Matmul) ScaleStrideA() int {
	if m.ScaleStrideM > 0 {
		return m.ScaleStrideM
	}
	return AlignScaleStride(m.M)
}

// ScaleStrideB returns the outer row stride in elements of the block-scale
// tensor %SB. A zero result for transposed B with runtime K and no override
// means LowerMatmul computes the aligned stride from K at runtime.
func (m Matmul) ScaleStrideB() int {
	if !m.TransposeB {
		if m.ScaleStrideN > 0 {
			return m.ScaleStrideN
		}
		return AlignScaleStride(m.N)
	}
	if m.ScaleStrideK > 0 {
		return m.ScaleStrideK
	}
	if m.RuntimeK || m.Scale == nil || m.Scale.BlockSize <= 0 {
		return 0
	}
	return AlignScaleStride(m.K / m.Scale.BlockSize)
}

// PackTransposedScaleA packs row-major [M, ks] block scales into the transposed
// [ks, strideM] layout expected by [LowerMatmul]'s %SA tensor view (matching
// %SB's [ks, strideN] layout so TMA UTMALDG loads [BK/BlockSize, BM] with a
// 16-byte-aligned leading dimension). When strideM <= 0, [AlignScaleStride](m)
// is used.
func PackTransposedScaleA(src []uint8, m, ks, strideM int) ([]uint8, error) {
	if m < 0 || ks < 0 {
		return nil, fmt.Errorf("tileirlower: PackTransposedScaleA negative dimensions m=%d ks=%d", m, ks)
	}
	if strideM <= 0 {
		strideM = AlignScaleStride(m)
	}
	if strideM < m {
		return nil, fmt.Errorf("tileirlower: PackTransposedScaleA strideM=%d < m=%d", strideM, m)
	}
	need := m * ks
	if len(src) < need {
		return nil, fmt.Errorf("tileirlower: PackTransposedScaleA src len %d < %d (m=%d, ks=%d)", len(src), need, m, ks)
	}
	dst := make([]uint8, ks*strideM)
	for r := range m {
		for kb := range ks {
			dst[kb*strideM+r] = src[r*ks+kb]
		}
	}
	return dst, nil
}

// defaultGB300SMs returns the GB300 Max-Q SM count (152) from devicetable,
// falling back to GB300 or 152 if unavailable.
func defaultGB300SMs() int {
	if p, err := devicetable.LookupProfile("GB300 Max-Q"); err == nil && p.SMs.Known() && p.SMs.Value > 0 {
		return int(p.SMs.Value)
	}
	if p, err := devicetable.LookupProfile("GB300"); err == nil && p.SMs.Known() && p.SMs.Value > 0 {
		return int(p.SMs.Value)
	}
	return 152
}

// scoreMatmulSchedule estimates wave-quantized latency for a candidate
// (bm, bn, bk, splitK) schedule on sms streaming multiprocessors:
//
//	waves * (per_CTA_work + cta_startup) + splitK_reduction_overhead
//
// where waves = ceil(CTAs / sms) and per_CTA_work = ceil(kTiles / splitK) *
// (bm * bn * bk). Lower is better.
func scoreMatmulSchedule(m, n, k, bm, bn, bk, splitK, sms int, swapAB bool) float64 {
	tilesM, tilesN := (m+bm-1)/bm, (n+bn-1)/bn
	if swapAB {
		tilesM, tilesN = (m+bn-1)/bn, (n+bm-1)/bm
	}
	baseCTAs := tilesM * tilesN
	totalCTAs := baseCTAs * splitK
	waves := (totalCTAs + sms - 1) / sms
	kTiles := (k + bk - 1) / bk
	kTilesPerCTA := (kTiles + splitK - 1) / splitK
	tileVol := float64(bm) * float64(bn) * float64(bk)
	// Include a 2-K-tile equivalent fixed prologue/epilogue cost per CTA wave.
	computeCost := float64(waves) * (float64(kTilesPerCTA) + 2.0) * tileVol
	var splitOverhead float64
	if splitK > 1 {
		// Model fixed split-K epilogue/reduction launch overhead plus per-split
		// reduction traffic proportional to the output tile area.
		splitOverhead = (0.5 + 0.25*float64(splitK-1)) * tileVol
	}
	return computeCost + splitOverhead
}

// SelectMatmulSchedule selects tile dimensions and a SplitK factor for a
// matmul of dtype ("bf16", "mxfp8", or "f32"/"fp32") and dimensions (m, n, k)
// targeting sms streaming multiprocessors. When sms <= 0, it defaults to the
// GB300 Max-Q SM count (152) from devicetable.
//
// Tile floors satisfy sm_103 tcgen05 requirements: BM >= 64 for BF16 and
// BM >= 128, BK >= 128 for MXFP8. For small-M BF16 (M <= 32), SwapAB is
// enabled with compact 64x32x128 / 128x32x128 tiles and OccupancyHint = 2
// (clamped) to keep register usage <= 128/thread (2 CTAs/SM). For BF16 M > 32,
// compact 64x64x128 tiles with OccupancyHint = 2 (clamped) are selected.
// LoadLatency is set to 4, AllowTMA to true, and TargetArch to "sm_103" for
// multi-stage TMA pipelining on GB300.
func SelectMatmulSchedule(dtype string, m, n, k, sms int) Matmul {
	if sms <= 0 {
		sms = defaultGB300SMs()
	}
	dt := strings.ToLower(strings.TrimSpace(dtype))
	allowTrue := true
	mm := Matmul{
		Name:        fmt.Sprintf("sched_%s_m%d_n%d_k%d", dt, m, n, k),
		M:           m,
		N:           n,
		K:           k,
		SplitK:      1,
		LoadLatency: 4,
		AllowTMA:    &allowTrue,
		TargetArch:  "sm_103",
		RequireTMA:  true,
	}
	type tileCand struct{ bm, bn, bk int }
	var cands []tileCand
	switch dt {
	case "bf16":
		spec := egraph.ScaleSpecBF16()
		mm.Scale = &spec
		mm.OutputDType = BF16
		if egraph.SwapABEligible(m, n) {
			// Compact Swap-AB tiles (64x32x128 or 128x32x128 FP32 accumulator) keep
			// live registers <= 128/thread so 2 CTAs/SM fit on GB300.
			mm.SwapAB = true
			mm.BM, mm.BN, mm.BK = 64, 32, 128
			cands = []tileCand{{64, 32, 128}}
			if n >= 128 && n%128 == 0 {
				cands = append(cands, tileCand{128, 32, 128})
			}
		} else {
			// Compact 64x64x128 tile (4096 FP32 acc = 32 regs/thread for 128 threads)
			// fits 2 CTAs/SM under OccupancyHint=2 with multi-stage TMA pipelining.
			mm.BM, mm.BN, mm.BK = 64, 64, 128
			cands = []tileCand{{64, 64, 128}}
		}
	case "mxfp8":
		spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
		mm.BM, mm.BN, mm.BK = 128, 64, 128
		mm.RuntimeK = true
		mm.Scale = &spec
		mm.OutputDType = F32
		cands = []tileCand{{128, 64, 128}}
		if n >= 128 && n%128 == 0 {
			cands = append(cands, tileCand{128, 128, 128})
		}
	default:
		mm.BM, mm.BN, mm.BK = 16, 64, 32
		mm.OutputDType = F32
		cands = []tileCand{{16, 64, 32}}
	}

	if m <= 0 || n <= 0 || k <= 0 {
		if dt == "bf16" {
			mm.OccupancyHint = ClampOccupancyHint(2, EstimateMatmulRegsPerCTA(mm))
		}
		return mm
	}

	bestScore := math.Inf(1)
	bestTile := cands[0]
	bestSplit := 1

	for _, tc := range cands {
		tilesM, tilesN := (m+tc.bm-1)/tc.bm, (n+tc.bn-1)/tc.bn
		if mm.SwapAB {
			tilesM, tilesN = (m+tc.bn-1)/tc.bn, (n+tc.bm-1)/tc.bm
		}
		baseCTAs := tilesM * tilesN
		kTiles := (k + tc.bk - 1) / tc.bk

		// Always evaluate SplitK=1 first.
		if sc := scoreMatmulSchedule(m, n, k, tc.bm, tc.bn, tc.bk, 1, sms, mm.SwapAB); sc < bestScore {
			bestScore = sc
			bestTile = tc
			bestSplit = 1
		}

		// Skip split-K when base CTAs already fill >= 75% of SMs or when there
		// are fewer than 4 K-tiles (need at least 2 K-tiles per split).
		if baseCTAs*4 >= sms*3 || kTiles < 4 {
			continue
		}

		// Keep SplitK within a single SM wave (baseCTAs * d <= sms) so splitting
		// never introduces multi-wave quantization regressions.
		maxSplit := min(kTiles/2, min(16, sms/baseCTAs))
		for d := 2; d <= maxSplit; d++ {
			if kTiles%d != 0 && d&(d-1) != 0 {
				continue
			}
			sc := scoreMatmulSchedule(m, n, k, tc.bm, tc.bn, tc.bk, d, sms, mm.SwapAB)
			if sc < bestScore {
				bestScore = sc
				bestTile = tc
				bestSplit = d
			}
		}
	}

	mm.BM, mm.BN, mm.BK = bestTile.bm, bestTile.bn, bestTile.bk
	mm.SplitK = bestSplit
	if dt == "bf16" {
		mm.OccupancyHint = ClampOccupancyHint(2, EstimateMatmulRegsPerCTA(mm))
	}
	return mm
}

// LowerMatmul lowers m to a module with one entry function, m.Name, using
// cuda_tile.make_tensor_view, cuda_tile.make_partition_view,
// cuda_tile.load_view_tko, and cuda_tile.store_view_tko (or
// cuda_tile.atomic_red_view_tko when SplitK > 1).
//
// For unscaled matmuls (FP32, BF16, FP8 E4M3/E5M2), the parameters are
// %C, %A, %B (and %K when RuntimeK is set), emitting cuda_tile.mmaf with
// FP32 accumulation.
//
// For block-scaled matmuls (MXFP8 E4M3/E5M2 + UE8M0/32, NVFP4 E2M1 + UE4M3/16),
// the parameters are %C, %A, %B, %SA, %SB (plus scalar f32 %GS when
// HasGlobalScale is set, and %K when RuntimeK is set), loading both data and
// block scales through tensor_view + partition_view + load_view_tko (with
// padding_value = zero) and emitting cuda_tile.mmaf_scaled with FP32
// accumulation.
func LowerMatmul(m Matmul) (*tileir.Module, error) {
	m, err := m.norm()
	if err != nil {
		return nil, err
	}
	tmaErr := m.CheckTMA()
	if m.RequireTMA && tmaErr != nil {
		return nil, unsupported(m.Name, "Matmul.RequireTMA", "%v", tmaErr)
	}
	tmaAligned := tmaErr == nil

	inDType := F32
	var scaleDType DType
	var blockSize int
	var isScaled, hasGlobalScale bool
	if m.Scale != nil {
		inDType = FromEGraphDType(m.Scale.DataDType)
		isScaled = m.Scale.IsScaled()
		if isScaled {
			scaleDType = FromEGraphDType(m.Scale.ScaleDType)
			blockSize = m.Scale.BlockSize
			hasGlobalScale = m.Scale.HasGlobalScale
		}
	}
	outDType := m.OutputDType
	if outDType == 0 {
		outDType = F32
	}
	inElem, ok := inDType.TileIRType()
	if !ok {
		return nil, unsupported(m.Name, "Matmul.Scale", "unsupported input dtype %v", inDType)
	}
	outElem, ok := outDType.TileIRType()
	if !ok {
		return nil, unsupported(m.Name, "Matmul.OutputDType", "unsupported output dtype %v", outDType)
	}
	var scaleElem tileir.Type
	if isScaled {
		scaleElem, ok = scaleDType.TileIRType()
		if !ok {
			return nil, unsupported(m.Name, "Matmul.Scale", "unsupported scale dtype %v", scaleDType)
		}
	}

	var b tilebuild.Builder
	i32Scalar := tileir.NewTile(nil, tileir.Int32)
	f32Scalar := tileir.NewTile(nil, tileir.Float32)

	useWorkspace := m.SplitK > 1 && m.SplitKWorkspace
	useSingleLaunchSplitK := m.UsesSingleLaunchSplitK()
	outParamName := "%C"
	outParamElem := outElem
	if useWorkspace {
		outParamName = "%W"
		outParamElem = tileir.Float32
	}
	params := []*tileir.Param{
		tilebuild.Param(outParamName, ptrOf(outParamElem)),
		tilebuild.Param("%A", ptrOf(inElem)),
		tilebuild.Param("%B", ptrOf(inElem)),
	}
	if isScaled {
		params = append(params,
			tilebuild.Param("%SA", ptrOf(scaleElem)),
			tilebuild.Param("%SB", ptrOf(scaleElem)),
		)
		if hasGlobalScale {
			params = append(params, tilebuild.Param("%GS", f32Scalar))
		}
	}
	if m.RuntimeK {
		params = append(params, tilebuild.Param("%K", i32Scalar))
	}
	if useSingleLaunchSplitK {
		params = append(params,
			tilebuild.Param("%W", ptrOf(tileir.Float32)),
			tilebuild.Param("%S", ptrOf(tileir.Int32)),
		)
	}

	tok := b.MakeToken()
	bx, by, bz := b.BlockID()

	bm, bn, bk := int64(m.BM), int64(m.BN), int64(m.BK)
	tileM, tileN := bm, bn
	if m.SwapAB {
		tileM, tileN = bn, bm
	}
	f322d := tileir.NewTile([]int64{bm, bn}, tileir.Float32)
	f32Store2d := tileir.NewTile([]int64{tileM, tileN}, tileir.Float32)
	out2d := tileir.NewTile([]int64{bm, bn}, outElem)
	cStore2d := tileir.NewTile([]int64{tileM, tileN}, outElem)

	aPtr := "%A"
	bPtr := "%B"
	cPtr := outParamName
	wPtr := "%W"
	saPtr := "%SA"
	sbPtr := "%SB"

	kParam := "%K"
	if m.RuntimeK {
		lb := int64(0)
		ub := int64(math.MaxInt32)
		kParam = b.AssumeBounded(kParam, &lb, &ub, i32Scalar)
		if m.RequireTMA && tmaAligned {
			inBits := uint64(32)
			switch inDType {
			case BF16, F16:
				inBits = 16
			case E4M3, E5M2:
				inBits = 8
			case E2M1:
				inBits = 4
			}
			kDiv := uint64(128) / inBits
			if isScaled && uint64(blockSize) > kDiv {
				kDiv = uint64(blockSize)
			}
			kParam = b.AssumeDivBy(kParam, kDiv, i32Scalar)
		}
	}

	var saRowStride, sbRowStride, ksStatic, ksStrideStatic int64
	var ksScalar, ksStrideScalar string
	if isScaled {
		saRowStride = int64(m.ScaleStrideA())
		sbRowStride = int64(m.ScaleStrideB())
		if m.RuntimeK {
			lb := int64(0)
			ub := int64(math.MaxInt32)
			ksScalar = b.DivI(kParam, b.ConstI32("blk", blockSize, nil), false, i32Scalar)
			ksScalar = b.AssumeBounded(ksScalar, &lb, &ub, i32Scalar)
			if m.TransposeB && m.ScaleStrideK == 0 {
				c15 := b.ConstI32("pad15", 15, nil)
				c16 := b.ConstI32("pad16", 16, nil)
				ksStrideScalar = b.BinaryI("muli", b.DivI(b.BinaryI("addi", ksScalar, c15, i32Scalar), c16, false, i32Scalar), c16, i32Scalar)
				ksStrideScalar = b.AssumeDivBy(ksStrideScalar, 16, i32Scalar)
				ksStrideScalar = b.AssumeBounded(ksStrideScalar, &lb, &ub, i32Scalar)
			}
		} else {
			ksStatic = int64(m.K / blockSize)
			ksStrideStatic = int64(m.ScaleStrideB())
		}
	}

	if m.SliceOffset > 0 {
		bPtr = b.OffsetPtrOf(inElem, bPtr, b.ConstI64("slice_off", m.SliceOffset, nil), nil)
		if isScaled {
			if m.TransposeB {
				slicedRows := m.SliceOffset / int64(m.K)
				sbPtr = b.OffsetPtrOf(scaleElem, sbPtr, b.ConstI64("slice_scale_off", slicedRows*ksStrideStatic, nil), nil)
			} else {
				slicedScaleRows := m.SliceOffset / (int64(blockSize) * int64(m.N))
				sbPtr = b.OffsetPtrOf(scaleElem, sbPtr, b.ConstI64("slice_scale_off", slicedScaleRows*sbRowStride, nil), nil)
			}
		}
	}
	if tmaAligned {
		aPtr = b.AssumeDivBy(aPtr, 16, ptrOf(inElem))
		bPtr = b.AssumeDivBy(bPtr, 16, ptrOf(inElem))
		cPtr = b.AssumeDivBy(cPtr, 16, ptrOf(outParamElem))
		if useSingleLaunchSplitK {
			wPtr = b.AssumeDivBy(wPtr, 16, ptrOf(tileir.Float32))
		}
		if isScaled {
			saPtr = b.AssumeDivBy(saPtr, 16, ptrOf(scaleElem))
			sbPtr = b.AssumeDivBy(sbPtr, 16, ptrOf(scaleElem))
		}
	}

	// Build tensor_view and partition_view for A, B, and C with static unit inner stride.
	var aShape, aStrides, bShape, bStrides, bTileShape []int64
	var dynA, dynB []string
	if m.RuntimeK {
		aShape = []int64{int64(m.M), tileir.DynamicDim}
		aStrides = []int64{tileir.DynamicDim, 1}
		dynA = []string{kParam, kParam}
		if m.TransposeB {
			bShape = []int64{int64(m.N), tileir.DynamicDim}
			bStrides = []int64{tileir.DynamicDim, 1}
			bTileShape = []int64{tileN, bk}
			dynB = []string{kParam, kParam}
		} else {
			bShape = []int64{tileir.DynamicDim, int64(m.N)}
			bStrides = []int64{int64(m.N), 1}
			bTileShape = []int64{bk, tileN}
			dynB = []string{kParam}
		}
	} else {
		aShape = []int64{int64(m.M), int64(m.K)}
		aStrides = []int64{int64(m.K), 1}
		if m.TransposeB {
			bShape = []int64{int64(m.N), int64(m.K)}
			bStrides = []int64{int64(m.K), 1}
			bTileShape = []int64{tileN, bk}
		} else {
			bShape = []int64{int64(m.K), int64(m.N)}
			bStrides = []int64{int64(m.N), 1}
			bTileShape = []int64{bk, tileN}
		}
	}

	tvA := &tileir.TensorViewType{Shape: aShape, Strides: aStrides, ElementType: inElem}
	pvA := &tileir.PartitionViewType{TileShape: []int64{tileM, bk}, View: tvA, Padding: tileir.PadZero}
	pviewA := b.MakePartitionView(b.MakeTensorView(aPtr, tvA, dynA), pvA)

	tvB := &tileir.TensorViewType{Shape: bShape, Strides: bStrides, ElementType: inElem}
	pvB := &tileir.PartitionViewType{TileShape: bTileShape, View: tvB, Padding: tileir.PadZero}
	pviewB := b.MakePartitionView(b.MakeTensorView(bPtr, tvB, dynB), pvB)

	var pviewC, pviewW string
	var pvW *tileir.PartitionViewType
	if useWorkspace {
		tvW := &tileir.TensorViewType{
			Shape:       []int64{int64(m.SplitK), int64(m.M), int64(m.N)},
			Strides:     []int64{int64(m.M) * int64(m.N), int64(m.N), 1},
			ElementType: tileir.Float32,
		}
		pvW = &tileir.PartitionViewType{TileShape: []int64{1, tileM, tileN}, View: tvW, Padding: tileir.PadZero}
		pviewC = b.MakePartitionView(b.MakeTensorView(cPtr, tvW, nil), pvW)
	} else {
		tvC := &tileir.TensorViewType{Shape: []int64{int64(m.M), int64(m.N)}, Strides: []int64{int64(m.N), 1}, ElementType: outElem}
		pvC := &tileir.PartitionViewType{TileShape: []int64{tileM, tileN}, View: tvC, Padding: tileir.PadZero}
		pviewC = b.MakePartitionView(b.MakeTensorView(cPtr, tvC, nil), pvC)
		if useSingleLaunchSplitK {
			tvW := &tileir.TensorViewType{
				Shape:       []int64{int64(m.SplitK), int64(m.M), int64(m.N)},
				Strides:     []int64{int64(m.M) * int64(m.N), int64(m.N), 1},
				ElementType: tileir.Float32,
			}
			pvW = &tileir.PartitionViewType{TileShape: []int64{1, tileM, tileN}, View: tvW, Padding: tileir.PadZero}
			pviewW = b.MakePartitionView(b.MakeTensorView(wPtr, tvW, nil), pvW)
		}
	}

	// Block-scale tensors SA and SB are loaded through tensor_view +
	// partition_view + load_view_tko (padding_value = zero) so tileiras can
	// emit TMA UTMALDG instead of scalar per-byte LDG.E.U8.
	// OOB data lanes are zero-padded, so 0 * 2^-127 (UE8M0 0x00) or 0 * 0
	// (UE4M3 0x00) contributes exact zero without NaN/Inf.
	// SA is stored transposed as [K/BlockSize, AlignScaleStride(M)] (matching
	// SB's [K/BlockSize, AlignScaleStride(N)]) so TMA loads [bks, bm] with a
	// 16-byte-aligned leading tile dimension (e.g. 128 bytes for BM=128) and
	// permutes in Tile IR to [bm, bks] before mmaf_scaled.
	var pviewSA, pviewSB string
	var pvSA, pvSB *tileir.PartitionViewType
	var bks int64
	if isScaled {
		bks = bk / int64(blockSize)
		var saShape, saStrides, sbShape, sbStrides, sbTileShape []int64
		var dynSA, dynSB []string

		if m.RuntimeK {
			saShape = []int64{tileir.DynamicDim, int64(m.M)}
			saStrides = []int64{saRowStride, 1}
			dynSA = []string{ksScalar}

			if m.TransposeB {
				sbShape = []int64{int64(m.N), tileir.DynamicDim}
				sbTileShape = []int64{tileN, bks}
				if m.ScaleStrideK > 0 {
					sbStrides = []int64{int64(m.ScaleStrideK), 1}
					dynSB = []string{ksScalar}
				} else {
					sbStrides = []int64{tileir.DynamicDim, 1}
					dynSB = []string{ksScalar, ksStrideScalar}
				}
			} else {
				sbShape = []int64{tileir.DynamicDim, int64(m.N)}
				sbStrides = []int64{sbRowStride, 1}
				sbTileShape = []int64{bks, tileN}
				dynSB = []string{ksScalar}
			}
		} else {
			saShape = []int64{ksStatic, int64(m.M)}
			saStrides = []int64{saRowStride, 1}
			if m.TransposeB {
				sbShape = []int64{int64(m.N), ksStatic}
				sbStrides = []int64{ksStrideStatic, 1}
				sbTileShape = []int64{tileN, bks}
			} else {
				sbShape = []int64{ksStatic, int64(m.N)}
				sbStrides = []int64{sbRowStride, 1}
				sbTileShape = []int64{bks, tileN}
			}
		}
		tvSA := &tileir.TensorViewType{Shape: saShape, Strides: saStrides, ElementType: scaleElem}
		pvSA = &tileir.PartitionViewType{TileShape: []int64{bks, tileM}, View: tvSA, Padding: tileir.PadZero}
		pviewSA = b.MakePartitionView(b.MakeTensorView(saPtr, tvSA, dynSA), pvSA)

		tvSB := &tileir.TensorViewType{Shape: sbShape, Strides: sbStrides, ElementType: scaleElem}
		pvSB = &tileir.PartitionViewType{TileShape: sbTileShape, View: tvSB, Padding: tileir.PadZero}
		pviewSB = b.MakePartitionView(b.MakeTensorView(sbPtr, tvSB, dynSB), pvSB)
	}

	acc0 := b.ConstF32("acc", 0, []int64{bm, bn})
	bkScalar := b.ConstI32("bk", m.BK, nil)

	if m.PDLWait {
		tok = b.GridDependencyWait(tok)
	}

	hintArch := m.TargetArch
	if hintArch == "" {
		hintArch = "sm_103"
	}
	var loadAttrs string
	if m.LoadLatency > 0 || m.AllowTMA != nil {
		inner := make(map[string]tileir.OptHintValue)
		if m.LoadLatency > 0 {
			inner["latency"] = tileir.OptHintValue{Kind: tileir.OptHintInt, Int: int64(m.LoadLatency)}
		}
		if m.AllowTMA != nil {
			inner["allow_tma"] = tileir.OptHintValue{Kind: tileir.OptHintBool, Bool: *m.AllowTMA}
		}
		loadAttrs = fmt.Sprintf("{memory_ordering_semantics = weak, optimization_hints = %s}", tileir.OptHints{hintArch: inner}.String())
	}
	noTMAAttrs := fmt.Sprintf("{memory_ordering_semantics = weak, optimization_hints = %s}", tileir.OptHints{
		hintArch: {"allow_tma": {Kind: tileir.OptHintBool, Bool: false}},
	}.String())
	loadViewWithAttrs := func(view string, ty tilebuild.TileView, index []string, tokIn, attrs string) (string, string) {
		if attrs == "" {
			return b.LoadView(view, ty, index, tokIn)
		}
		val := b.Name("ld")
		tokOut := b.Name("tok")
		operands := append(append([]string{view}, index...), tokIn)
		b.Emit([]string{val, tokOut}, "load_view_tko", operands, attrs, tileir.NewFunction(nil, []tileir.Type{ty.TileType(), tileir.Token}))
		return val, tokOut
	}
	loadView := func(view string, ty tilebuild.TileView, index []string, tokIn string) (string, string) {
		return loadViewWithAttrs(view, ty, index, tokIn, loadAttrs)
	}

	var emitErr error
	emitTile := func(mTile, nTile, kSplit, tok string) string {
		// step emits one K-tile step starting at element index startScalar (tile<i32>).
		// All operand loads in the step share the same incoming token so TMA
		// UTMALDG.2D transfers for A, B (and SA, SB) issue in parallel, then join
		// their completion tokens via cuda_tile.join_tokens.
		step := func(startScalar, sum, tokIn string) (string, string) {
			kTile32 := b.DivI(startScalar, bkScalar, false, i32Scalar)
			var lhs2d, rhs2d, tLhs, tRhs string
			if m.SwapAB {
				// Swap-AB: compute C^T = B^T @ A^T so BM tiles N and BN tiles M.
				if m.TransposeB {
					lhs2d, tLhs = loadView(pviewB, pvB, []string{nTile, kTile32}, tokIn)
				} else {
					var bRaw string
					bRaw, tLhs = loadView(pviewB, pvB, []string{kTile32, nTile}, tokIn)
					lhs2d = b.Permute(bRaw, []int{1, 0}, tileir.NewTile([]int64{bm, bk}, inElem))
				}
				var aRaw string
				aRaw, tRhs = loadView(pviewA, pvA, []string{mTile, kTile32}, tokIn)
				rhs2d = b.Permute(aRaw, []int{1, 0}, tileir.NewTile([]int64{bk, bn}, inElem))
			} else {
				lhs2d, tLhs = loadView(pviewA, pvA, []string{mTile, kTile32}, tokIn)
				if m.TransposeB {
					var bRaw string
					bRaw, tRhs = loadView(pviewB, pvB, []string{nTile, kTile32}, tokIn)
					rhs2d = b.Permute(bRaw, []int{1, 0}, tileir.NewTile([]int64{bk, bn}, inElem))
				} else {
					rhs2d, tRhs = loadView(pviewB, pvB, []string{kTile32, nTile}, tokIn)
				}
			}

			if isScaled {
				var lhsS, rhsS, tSLhs, tSRhs string
				if m.SwapAB {
					if m.TransposeB {
						lhsS, tSLhs = loadView(pviewSB, pvSB, []string{nTile, kTile32}, tokIn)
					} else {
						var sbRaw string
						sbRaw, tSLhs = loadView(pviewSB, pvSB, []string{kTile32, nTile}, tokIn)
						lhsS = b.Permute(sbRaw, []int{1, 0}, tileir.NewTile([]int64{bm, bks}, scaleElem))
					}
					// SA is stored transposed as [K/BlockSize, AlignScaleStride(M)],
					// so loading [bks, tileM] = [bks, bn] already matches rhsS directly.
					rhsS, tSRhs = loadView(pviewSA, pvSA, []string{kTile32, mTile}, tokIn)
				} else {
					var saRaw string
					saRaw, tSLhs = loadView(pviewSA, pvSA, []string{kTile32, mTile}, tokIn)
					lhsS = b.Permute(saRaw, []int{1, 0}, tileir.NewTile([]int64{bm, bks}, scaleElem))
					if m.TransposeB {
						var sbRaw string
						sbRaw, tSRhs = loadView(pviewSB, pvSB, []string{nTile, kTile32}, tokIn)
						rhsS = b.Permute(sbRaw, []int{1, 0}, tileir.NewTile([]int64{bks, bn}, scaleElem))
					} else {
						rhsS, tSRhs = loadView(pviewSB, pvSB, []string{kTile32, nTile}, tokIn)
					}
				}
				tokOut := b.JoinTokens(tLhs, tRhs, tSLhs, tSRhs)
				return b.MmaFScaled(lhs2d, rhs2d, sum, lhsS, rhsS, f322d), tokOut
			}

			tokOut := b.JoinTokens(tLhs, tRhs)
			next := b.Name("mma")
			b.Emit([]string{next}, "mmaf", []string{lhs2d, rhs2d, sum}, "", f322d)
			return next, tokOut
		}

		sum := acc0
		switch {
		case m.Unroll:
			for k0 := int64(0); k0 < int64(m.K); k0 += bk {
				sum, tok = step(b.ConstI32("k0", int(k0), nil), sum, tok)
				if b.Len() > maxUnrollMatmulOps {
					emitErr = unsupported(m.Name, "Matmul.K", "more than %d operations at K=%d, BK=%d", maxUnrollMatmulOps, m.K, m.BK)
					return tok
				}
			}
		case m.SplitK > 1:
			splitKC := b.ConstI32("splitk", m.SplitK, nil)
			one32 := b.ConstI32("one", 1, nil)
			kUpper := kParam
			if !m.RuntimeK {
				kUpper = b.ConstI32("k", m.K, nil)
			}
			totalTiles := b.DivI(b.BinaryI("addi", kUpper, b.BinaryI("subi", bkScalar, one32, i32Scalar), i32Scalar), bkScalar, false, i32Scalar)
			tilesPerSplit := b.DivI(b.BinaryI("addi", totalTiles, b.BinaryI("subi", splitKC, one32, i32Scalar), i32Scalar), splitKC, false, i32Scalar)
			kPerSplit := b.BinaryI("muli", tilesPerSplit, bkScalar, i32Scalar)
			kLo := b.BinaryI("muli", kSplit, kPerSplit, i32Scalar)
			kHiRaw := b.BinaryI("muli", b.BinaryI("addi", kSplit, one32, i32Scalar), kPerSplit, i32Scalar)
			ltK := b.CmpI("less_than", kHiRaw, kUpper, false, nil)
			kHi := b.Select(ltK, kHiRaw, kUpper, i32Scalar)
			out := b.ForRange(kLo, kHi, bkScalar, i32Scalar, false, []string{sum, tok}, []tileir.Type{f322d, tileir.Token}, func(k0 string, carried []string) {
				next, t := step(k0, carried[0], carried[1])
				b.Continue(next, t)
			})
			sum, tok = out[0], out[1]
		case m.RuntimeK:
			lo := b.ConstI32("lo", 0, nil)
			out := b.ForRange(lo, kParam, bkScalar, i32Scalar, false, []string{sum, tok}, []tileir.Type{f322d, tileir.Token}, func(k0 string, carried []string) {
				next, t := step(k0, carried[0], carried[1])
				b.Continue(next, t)
			})
			sum, tok = out[0], out[1]
		default:
			lo := b.ConstI32("lo", 0, nil)
			hi := b.ConstI32("hi", m.K, nil)
			out := b.ForRange(lo, hi, bkScalar, i32Scalar, false, []string{sum, tok}, []tileir.Type{f322d, tileir.Token}, func(k0 string, carried []string) {
				next, t := step(k0, carried[0], carried[1])
				b.Continue(next, t)
			})
			sum, tok = out[0], out[1]
		}

		if hasGlobalScale {
			gs1 := b.Reshape("%GS", tileir.NewTile([]int64{1, 1}, tileir.Float32))
			gs2d := b.Broadcast(gs1, f322d)
			sum = b.BinaryF("mulf", sum, gs2d, f322d)
		}

		if useWorkspace {
			wsVal := sum
			if m.SwapAB {
				wsVal = b.Permute(wsVal, []int{1, 0}, f32Store2d)
			}
			f323d := tileir.NewTile([]int64{1, tileM, tileN}, tileir.Float32)
			return b.StoreView(pviewC, b.Reshape(wsVal, f323d), []string{kSplit, mTile, nTile}, tok)
		}
		if useSingleLaunchSplitK {
			wsVal := sum
			if m.SwapAB {
				wsVal = b.Permute(wsVal, []int{1, 0}, f32Store2d)
			}
			f323d := tileir.NewTile([]int64{1, tileM, tileN}, tileir.Float32)
			tok = b.StoreView(pviewW, b.Reshape(wsVal, f323d), []string{kSplit, mTile, nTile}, tok)

			_, tilesN := m.tileCounts()
			tilesNC := b.ConstI32("sem_tiles_n", tilesN, nil)
			zero32 := b.ConstI32("sem_zero", 0, nil)
			one32 := b.ConstI32("sem_one", 1, nil)
			splitKC := b.ConstI32("sem_splitk", m.SplitK, nil)
			splitKMinus1 := b.ConstI32("sem_last", m.SplitK-1, nil)

			tileIdx := b.BinaryI("addi", b.BinaryI("muli", mTile, tilesNC, i32Scalar), nTile, i32Scalar)
			tileIdx64 := b.ExtendU64(tileIdx, nil)
			semPtr := b.OffsetPtrOf(tileir.Int32, "%S", tileIdx64, nil)
			prev, tok := b.AtomicRMW(
				tilebuild.Ordering{Semantics: "acq_rel", Scope: "device"},
				"add", tileir.Int32, semPtr, one32, "", tok, nil,
			)
			isLast := b.CmpI("equal", prev, splitKMinus1, false, nil)
			return b.If(isLast, []tileir.Type{tileir.Token}, func() {
				t := b.Store(semPtr, zero32, tok)
				redAcc0 := b.ConstF32("red_acc", 0, []int64{tileM, tileN})
				redOut := b.ForRange(zero32, splitKC, one32, i32Scalar, false,
					[]string{redAcc0, t}, []tileir.Type{f32Store2d, tileir.Token},
					func(s string, carried []string) {
						part3d, lt := loadViewWithAttrs(pviewW, pvW, []string{s, mTile, nTile}, carried[1], noTMAAttrs)
						part2d := b.Reshape(part3d, f32Store2d)
						next := b.BinaryF("addf", carried[0], part2d, f32Store2d)
						b.Continue(next, lt)
					})
				redSum, rt := redOut[0], redOut[1]
				outVal := redSum
				if outElem.Kind() != tileir.KindFloat32 {
					outVal = b.FToF(redSum, cStore2d)
				}
				rt = b.StoreView(pviewC, outVal, []string{mTile, nTile}, rt)
				b.Yield(rt)
			}, func() {
				b.Yield(tok)
			})[0]
		}
		outVal := sum
		if outElem.Kind() != tileir.KindFloat32 {
			outVal = b.FToF(sum, out2d)
		}
		if m.SwapAB {
			outVal = b.Permute(outVal, []int{1, 0}, cStore2d)
		}
		if m.SplitK > 1 && m.NondeterministicAtomics {
			return b.AtomicRedView("device", "addf", pviewC, outVal, []string{mTile, nTile}, tok)
		}
		return b.StoreView(pviewC, outVal, []string{mTile, nTile}, tok)
	}
	if m.PersistentCTA {
		numBlocksX, _, _ := b.NumBlocks()
		tilesM, tilesN := m.tileCounts()
		z := 1
		if m.SplitK > 1 {
			z = m.SplitK
		}
		totalWork := tilesM * tilesN * z
		totalWorkC := b.ConstI32("total_work", totalWork, nil)
		tilesNC := b.ConstI32("tiles_n", tilesN, nil)
		var splitKOuter string
		if m.SplitK > 1 {
			splitKOuter = b.ConstI32("splitk_outer", m.SplitK, nil)
		}
		out := b.ForRange(bx, totalWorkC, numBlocksX, i32Scalar, false, []string{tok}, []tileir.Type{tileir.Token}, func(workIdx string, carried []string) {
			t := carried[0]
			tileIdx := workIdx
			kSplit := bz
			if m.SplitK > 1 {
				tileIdx = b.DivI(workIdx, splitKOuter, false, i32Scalar)
				kSplit = b.RemI(workIdx, splitKOuter, false, i32Scalar)
			}
			mTile := b.DivI(tileIdx, tilesNC, false, i32Scalar)
			nTile := b.RemI(tileIdx, tilesNC, false, i32Scalar)
			t = emitTile(mTile, nTile, kSplit, t)
			b.Continue(t)
		})
		tok = out[0]
	} else {
		tok = emitTile(bx, by, bz, tok)
	}
	if m.PDLTrigger {
		tok = b.GridDependencyLaunchDependents(tok)
	}
	if emitErr != nil {
		return nil, emitErr
	}
	_ = tok
	b.Return()

	var entryOptHints string
	if m.OccupancyHint > 0 {
		occ := ClampOccupancyHint(m.OccupancyHint, EstimateMatmulRegsPerCTA(m))
		entryOptHints = tileir.OptHints{
			hintArch: {"occupancy": {Kind: tileir.OptHintInt, Int: int64(occ)}},
		}.String()
	}

	mod := &tileir.Module{
		Name: m.Name + "_module",
		Functions: []*tileir.Function{{
			Name:       m.Name,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
			OptHints:   entryOptHints,
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: matmul %s: %w", m.Name, err)
	}
	return mod, nil
}

// LowerSplitKReduce lowers the Stage-2 reduction kernel for a matmul with
// SplitK > 1 and SplitKWorkspace enabled. The entry function is m.Name + "_reduce"
// with parameters %C (ptr<OutputDType>) and %W (ptr<f32> of shape [SplitK, M, N]).
// Each block (bx, by) sums %W[0..SplitK-1, bx, by] in FP32, casts to OutputDType,
// and stores the final [BM, BN] tile into %C with zero atomics and zero memset.
func LowerSplitKReduce(m Matmul) (*tileir.Module, error) {
	m, err := m.norm()
	if err != nil {
		return nil, err
	}
	tilesM, tilesN := m.tileCounts()
	if err := checkMatmulGrid(m.Name, tilesM, tilesN, 1); err != nil {
		return nil, err
	}
	if m.SplitK <= 1 {
		return nil, unsupported(m.Name, "Matmul.SplitK", "LowerSplitKReduce requires SplitK > 1, got %d", m.SplitK)
	}
	tmaErr := m.CheckTMA()
	if m.RequireTMA && tmaErr != nil {
		return nil, unsupported(m.Name, "Matmul.RequireTMA", "%v", tmaErr)
	}
	tmaAligned := tmaErr == nil

	outDType := m.OutputDType
	if outDType == 0 {
		outDType = F32
	}
	outElem, ok := outDType.TileIRType()
	if !ok {
		return nil, unsupported(m.Name, "Matmul.OutputDType", "unsupported output dtype %v", outDType)
	}

	var b tilebuild.Builder
	i32Scalar := tileir.NewTile(nil, tileir.Int32)
	params := []*tileir.Param{
		tilebuild.Param("%C", ptrOf(outElem)),
		tilebuild.Param("%W", ptrOf(tileir.Float32)),
	}

	tok := b.MakeToken()
	bx, by, _ := b.BlockID()

	bm, bn := int64(m.BM), int64(m.BN)
	tileM, tileN := bm, bn
	if m.SwapAB {
		tileM, tileN = bn, bm
	}
	f322d := tileir.NewTile([]int64{tileM, tileN}, tileir.Float32)
	out2d := tileir.NewTile([]int64{tileM, tileN}, outElem)

	cPtr := "%C"
	wPtr := "%W"
	if tmaAligned {
		cPtr = b.AssumeDivBy(cPtr, 16, ptrOf(outElem))
		wPtr = b.AssumeDivBy(wPtr, 16, ptrOf(tileir.Float32))
	}

	tvW := &tileir.TensorViewType{
		Shape:       []int64{int64(m.SplitK), int64(m.M), int64(m.N)},
		Strides:     []int64{int64(m.M) * int64(m.N), int64(m.N), 1},
		ElementType: tileir.Float32,
	}
	pvW := &tileir.PartitionViewType{TileShape: []int64{1, tileM, tileN}, View: tvW, Padding: tileir.PadZero}
	pviewW := b.MakePartitionView(b.MakeTensorView(wPtr, tvW, nil), pvW)

	tvC := &tileir.TensorViewType{
		Shape:       []int64{int64(m.M), int64(m.N)},
		Strides:     []int64{int64(m.N), 1},
		ElementType: outElem,
	}
	pvC := &tileir.PartitionViewType{TileShape: []int64{tileM, tileN}, View: tvC, Padding: tileir.PadZero}
	pviewC := b.MakePartitionView(b.MakeTensorView(cPtr, tvC, nil), pvC)

	acc0 := b.ConstF32("acc", 0, []int64{tileM, tileN})
	lo := b.ConstI32("lo", 0, nil)
	hi := b.ConstI32("hi", m.SplitK, nil)
	step1 := b.ConstI32("one", 1, nil)
	out := b.ForRange(lo, hi, step1, i32Scalar, false, []string{acc0, tok}, []tileir.Type{f322d, tileir.Token}, func(s string, carried []string) {
		part3d, t := b.LoadView(pviewW, pvW, []string{s, bx, by}, carried[1])
		part2d := b.Reshape(part3d, f322d)
		next := b.BinaryF("addf", carried[0], part2d, f322d)
		b.Continue(next, t)
	})
	sum, tok := out[0], out[1]

	outVal := sum
	if outElem.Kind() != tileir.KindFloat32 {
		outVal = b.FToF(sum, out2d)
	}
	b.StoreView(pviewC, outVal, []string{bx, by}, tok)
	b.Return()

	reduceName := m.Name + "_reduce"
	mod := &tileir.Module{
		Name: reduceName + "_module",
		Functions: []*tileir.Function{{
			Name:       reduceName,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: splitk reduce %s: %w", reduceName, err)
	}
	return mod, nil
}
