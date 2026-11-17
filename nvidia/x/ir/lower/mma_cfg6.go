package lower

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
	"strings"
)

// MMACfg6RawABI names the original token-slot routed ABI. It is not TileGEMM's
// expert-sorted row ABI and does not authenticate live device data.
const MMACfg6RawABI = "moe8-v16-cfg6-G1-raw-topk-pairs-v1"

// MMACfg12RawABI names the original M32/cfg12 G1 raw-route source contract.
// It retains the cfg6 tensor layout but selects a distinct schedule and entry.
const MMACfg12RawABI = "moe8-v16-cfg12-G1-M32-raw-topk-pairs-v1"

// MMACfg12HandSchedule returns the original M32 G1 cfg12 schedule.
// G2 cfg23 and full-forward/native qualification are not supplied by this entry.
func MMACfg12HandSchedule() MMACfg6Schedule {
	s := MMACfg6Stage3Schedule()
	s.ABI = MMACfg12RawABI
	return s
}

// MMACfg6Schedule describes the hand cfg6 G1 schedule or its explicit stage3
// experiment, or the explicit M32/cfg12 entry. Its zero value and all other
// schedules are unsupported. The original M1/M8/M16 entries have explicit
// cfg20/cfg21/cfg22 schedules.
type MMACfg6Schedule struct {
	ABI                                                  string
	GEMM, NTN, Units, KPartitions, Stages, ProducerWarps int
}

// MMACfg6HandSchedule returns the explicit supported G1 schedule, not a
// planner-selected default or proof that a live producer follows this ABI.
func MMACfg6HandSchedule() MMACfg6Schedule {
	return MMACfg6Schedule{MMACfg6RawABI, 1, 4, 4, 1, 2, 1}
}

// MMACfg6Stage3Schedule returns the opt-in STAGES3-only G1 experiment.
// It preserves NTN4/U4/KS1/P1/COMPUTE5 and supports original M128/M256 only.
// Source support is not native correctness or occupancy qualification.
func MMACfg6Stage3Schedule() MMACfg6Schedule {
	s := MMACfg6HandSchedule()
	s.Stages = 3
	return s
}

// MMACfg6 emits the finite original raw-route G1 source family.
// It retains the exact hand template, including split-K reductions.
// MMACfg6HandSchedule preserves STAGES2; stage3 requires explicit opt-in.
// The zero value is invalid. Emission is not native qualification.
//
// The kernel compiles for sm_90a, and the kernelbudget census records its
// registers, stack frame and spills for each schedule. Its numerics are
// unmeasured on device: no sm_90a hardware has run it.
type MMACfg6 struct {
	Name       string
	Schedule   MMACfg6Schedule
	FastScales bool // requires the original producer's positive-normal E4M3 check
}

func (g MMACfg6) check() error {
	if !cIdent(g.Name) {
		return fmt.Errorf("mma cfg6: invalid name %q", g.Name)
	}
	_, smallM, _ := smallG1Case(g.Schedule)
	if smallM == 0 && g.Schedule != MMACfg6HandSchedule() && g.Schedule != MMACfg6Stage3Schedule() && g.Schedule != MMACfg12HandSchedule() {
		return fmt.Errorf("mma cfg6: unsupported schedule/ABI %+v", g.Schedule)
	}
	return nil
}

// MMACfg6Geometry describes a DECLARED launch, not observed occupancy.
// FitPer must be a fresh cudaOccupancyMaxActiveBlocksPerMultiprocessor result
// for the actual compiled function/device/shared-memory size. It is not
// achieved occupancy. Native admission must bind the actual producer.
type MMACfg6Geometry struct {
	ABI                 string
	Tokens, SMs, FitPer int
	Grid, Block         [3]int
	DynamicSharedBytes  int
}

// SharedBytes returns the selected dynamic allocation, excluding static
// Route/mbarrier/fin variables. The cfg6 schedule accepts original M>64, its
// Stage3 experiment accepts M128/M256, cfg12 accepts M32, and the three
// small-case schedules accept their exact original M1/M8/M16 only;
// uint16 pair indices require M*8 <= 65536. CUDA must separately accept it.
func (g MMACfg6) SharedBytes(tokens int) (int, error) {
	if err := g.check(); err != nil {
		return 0, err
	}
	_, smallM, _ := smallG1Case(g.Schedule)
	if smallM != 0 {
		if tokens != smallM {
			return 0, fmt.Errorf("mma small G1: original M%d required", smallM)
		}
	} else if g.Schedule == MMACfg12HandSchedule() {
		if tokens != 32 {
			return 0, fmt.Errorf("mma cfg12: original M32 required")
		}
	} else if tokens < 65 || tokens > 8192 {
		return 0, fmt.Errorf("mma cfg6: original tokens %d outside 65..8192", tokens)
	}
	if g.Schedule == MMACfg6Stage3Schedule() && tokens != 128 && tokens != 256 {
		return 0, fmt.Errorf("mma cfg6: stage3 experiment requires original M128 or M256")
	}
	s := g.Schedule
	bytes := s.Stages*(s.Units*4608+8*s.NTN*512) + tokens*8*2
	if s.KPartitions > 1 {
		bytes += s.Units * s.KPartitions * 32 * 8 * s.NTN * 4
	}
	return bytes, nil
}

// Geometry validates declared SM/fit facts; it never queries or launches a GPU.
func (g MMACfg6) Geometry(tokens, sms, fitPer int) (MMACfg6Geometry, error) {
	bytes, err := g.SharedBytes(tokens)
	if err != nil {
		return MMACfg6Geometry{}, err
	}
	if sms < 1 || fitPer < 1 || sms > 2147483647/fitPer {
		return MMACfg6Geometry{}, fmt.Errorf("mma cfg6: invalid declared SM/fit grid")
	}
	return MMACfg6Geometry{ABI: g.Schedule.ABI, Tokens: tokens, SMs: sms, FitPer: fitPer, Grid: [3]int{sms * fitPer, 1, 1}, Block: [3]int{(g.Schedule.Units*g.Schedule.KPartitions + g.Schedule.ProducerWarps) * 32, 1, 1}, DynamicSharedBytes: bytes}, nil
}

// RejectTileBinding makes the incompatibility explicit. Sorted rows discard
// the original slot identity and are not a substitute for raw ids[M,8].
func (g MMACfg6) RejectTileBinding(TileGEMM) error {
	return fmt.Errorf("mma cfg6: %s requires raw topk ids, original M/local_start and inter[p]; ordinary grouped TileGEMM binding unsupported", MMACfg6RawABI)
}

// CUDA retains the exact hand helpers/template, changing only its namespace.
// There is no G2 launcher, fallback or source text from a caller.
func (g MMACfg6) CUDA() (string, error) {
	if err := g.check(); err != nil {
		return "", err
	}
	if strings.Count(tcgen05.CUDALowerMMACfg6HandPrefix, "namespace moe {") != 1 {
		return "", fmt.Errorf("mma cfg6: source namespace anchor differs")
	}
	ns := g.Name + "_detail"
	return strings.Replace(tcgen05.CUDALowerMMACfg6HandPrefix, "namespace moe {", "namespace "+ns+" {", 1) + "\n} // namespace " + ns + "\n", nil
}

// Launcher emits checked configure/launch entry points. Configure is a separate
// pre-capture operation with no cached fit or fallback. Native code must bind
// its returns, actual SM count, pointers/extents, stream and compiled identity.
// G1's original mask7 uses a null Norm, so no global ss/cnt reset is required;
// each launch resets its own shared route counters/barriers inside the kernel.
func (g MMACfg6) Launcher() (string, error) {
	if err := g.check(); err != nil {
		return "", err
	}
	limit := "M < 65 || M > 8192"
	if _, smallM, _ := smallG1Case(g.Schedule); smallM != 0 {
		limit = fmt.Sprintf("M != %d", smallM)
	} else if g.Schedule == MMACfg12HandSchedule() {
		limit = "M != 32"
	} else if g.Schedule.Stages == 3 {
		limit = "(M != 128 && M != 256)"
	}
	s := g.Schedule
	bytes := fmt.Sprintf("%d * (%d * 4608 + %d * 512)", s.Stages, s.Units, 8*s.NTN)
	if s.KPartitions > 1 {
		bytes += fmt.Sprintf(" + %d", s.Units*s.KPartitions*32*8*s.NTN*4)
	}
	bytes += " + (size_t)M * 8 * 2"
	kernel := fmt.Sprintf("%s_detail::moe_gemm<%d, true, %t, %d, %d, %d, 5, %d>", g.Name, s.NTN, g.FastScales, s.Units, s.KPartitions, s.Stages, s.ProducerWarps)
	threads := (s.Units*s.KPartitions + s.ProducerWarps) * 32
	return fmt.Sprintf(`
// NEW RAW-ROUTE ABI, NOT an ordinary TileGEMM launcher. Production NOT_RUN.
extern "C" cudaError_t %[1]s_configure(int M, int* fit_per, size_t* dynamic_bytes) {
  if (!fit_per || !dynamic_bytes || %[4]s) return cudaErrorInvalidValue;
  *fit_per = 0; *dynamic_bytes = 0;
  const size_t bytes = %[3]s;
  auto kernel = %[2]s;
  cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
  if (err != cudaSuccess) return err;
  int n = 0;
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, %[5]d, bytes);
  if (err != cudaSuccess) return err;
  if (n < 1) return cudaErrorInvalidConfiguration;
  *fit_per = n; *dynamic_bytes = bytes;
  return cudaSuccess;
}
extern "C" cudaError_t %[1]s_launch(const uint8_t* packed_SRC16_4608,
    const float* global_scales_times256, const __nv_bfloat16* X,
    const int* raw_topk_ids, int M, int local_start, __nv_bfloat16* inter,
    int actual_sms, int fresh_fit_per, size_t configured_bytes, cudaStream_t stream) {
  if (!packed_SRC16_4608 || !global_scales_times256 || !X || !raw_topk_ids || !inter ||
      %[4]s || local_start != 0 || actual_sms < 1 || fresh_fit_per < 1 ||
      actual_sms > 2147483647 / fresh_fit_per) return cudaErrorInvalidValue;
  const size_t bytes = %[3]s;
  if (configured_bytes != bytes) return cudaErrorInvalidValue;
  auto kernel = %[2]s;
  const %[1]s_detail::Norm null_norm = {nullptr, nullptr, nullptr, nullptr, nullptr};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(actual_sms * fresh_fit_per); cfg.blockDim = dim3(%[5]d);
  cfg.dynamicSmemBytes = bytes; cfg.stream = stream; cfg.attrs = nullptr; cfg.numAttrs = 0;
  return cudaLaunchKernelEx(&cfg, kernel, packed_SRC16_4608, global_scales_times256,
                           X, raw_topk_ids, M, local_start, inter, null_norm);
}
`, g.Name, kernel, bytes, limit, threads), nil
}

// Source returns standalone CUDA source, without Torch or a new module load.
func (g MMACfg6) Source() (string, error) {
	a, err := g.CUDA()
	if err != nil {
		return "", err
	}
	b, err := g.Launcher()
	if err != nil {
		return "", err
	}
	return a + b, nil
}

// SourceIdentity hashes the actual emitted source. It is UNMEASURED and has no
// core e-graph producer/lowering registration; fixed emission is not search.
func (g MMACfg6) SourceIdentity() (string, error) {
	source, err := g.Source()
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256([]byte(source))
	return hex.EncodeToString(sum[:]), nil
}
