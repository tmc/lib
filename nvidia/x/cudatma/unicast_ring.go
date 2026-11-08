package cudatma

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
)

// UnicastRingConfig describes a single-CTA multi-stage persistent shared-memory
// ring buffer fed by 2D Tensor Memory Accelerator (TMA) bulk asynchronous loads
// (cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes)
// and synchronized via per-stage shared mbarrier transaction byte counts.
type UnicastRingConfig struct {
	// Stages is the shared-memory ring buffer depth. Must be in [2, 8].
	Stages int

	// TileWidth is the 2D tile width in elements (innermost contiguous axis).
	// Must be > 0.
	TileWidth int

	// TileHeight is the 2D tile height in rows. Must be > 0.
	TileHeight int

	// ElementBytes is the byte width of each tensor element. Must be 1, 2, or 4.
	ElementBytes int

	// SwizzleBytes is the shared-memory swizzle pattern width in bytes.
	// Must be 0, 32, 64, or 128.
	SwizzleBytes int

	// TargetArch names the target SM architecture (for example "sm_90a",
	// "sm_100a", or "sm_121a"). Targets below sm_90 are refused with
	// [cudaerrors.ErrUnsupported].
	TargetArch string
}

// TileBytes returns the byte footprint of a single 2D stage tile
// (TileWidth * TileHeight * ElementBytes). It returns 0 if any dimension is
// non-positive or if the product overflows int.
func (c UnicastRingConfig) TileBytes() int {
	if c.TileWidth <= 0 || c.TileHeight <= 0 || c.ElementBytes <= 0 {
		return 0
	}
	w := int64(c.TileWidth)
	h := int64(c.TileHeight)
	eb := int64(c.ElementBytes)
	if w > math.MaxInt64/h {
		return 0
	}
	wh := w * h
	if wh > int64(math.MaxInt)/eb {
		return 0
	}
	return int(wh * eb)
}

// SharedBytes returns the total shared-memory footprint in bytes required by
// the multi-stage ring buffer plus its 8-byte per-stage mbarrier array
// (Stages*TileBytes() + Stages*8).
func (c UnicastRingConfig) SharedBytes() int {
	if c.Stages <= 0 {
		return 0
	}
	tb := c.TileBytes()
	if tb <= 0 {
		return 0
	}
	return c.Stages*tb + c.Stages*8
}

// Validate checks that c describes an admitted single-CTA 2D TMA persistent
// ring configuration. Targets below sm_90 and tile sizes that violate 16-byte
// alignment or the PTX mbarrier transaction-byte ceiling (2^20 - 1) return an
// error wrapping [cudaerrors.ErrUnsupported].
func (c UnicastRingConfig) Validate() error {
	if c.Stages < 2 || c.Stages > 8 {
		return fmt.Errorf("cudatma: unicast ring stages %d must be in [2, 8]", c.Stages)
	}
	if c.TileWidth <= 0 {
		return fmt.Errorf("cudatma: unicast ring tile width %d must be positive", c.TileWidth)
	}
	if c.TileHeight <= 0 {
		return fmt.Errorf("cudatma: unicast ring tile height %d must be positive", c.TileHeight)
	}
	switch c.ElementBytes {
	case 1, 2, 4:
	default:
		return fmt.Errorf("cudatma: unicast ring element bytes %d must be 1, 2, or 4", c.ElementBytes)
	}
	switch c.SwizzleBytes {
	case 0, 32, 64, 128:
	default:
		return fmt.Errorf("cudatma: unicast ring swizzle bytes %d must be 0, 32, 64, or 128", c.SwizzleBytes)
	}
	if err := validateUnicastRingTarget(c.TargetArch); err != nil {
		return err
	}
	tb := c.TileBytes()
	if tb <= 0 || tb > maxMulticastTransactionBytes {
		return fmt.Errorf("cudatma: unicast ring tile bytes %d exceed mbarrier tx-count limit %d: %w",
			tb, maxMulticastTransactionBytes, cudaerrors.ErrUnsupported)
	}
	if tb%16 != 0 {
		return fmt.Errorf("cudatma: unicast ring tile bytes %d must be a multiple of 16: %w",
			tb, cudaerrors.ErrUnsupported)
	}
	return nil
}

func validateUnicastRingTarget(target string) error {
	t := strings.TrimSpace(target)
	rest, ok := strings.CutPrefix(t, "sm_")
	if !ok || rest == "" {
		return fmt.Errorf("cudatma: invalid unicast ring target %q: %w", target, cudaerrors.ErrUnsupported)
	}
	digits := 0
	for digits < len(rest) && rest[digits] >= '0' && rest[digits] <= '9' {
		digits++
	}
	if digits == 0 {
		return fmt.Errorf("cudatma: invalid unicast ring target %q: %w", target, cudaerrors.ErrUnsupported)
	}
	suffix := rest[digits:]
	if suffix != "" && suffix != "a" && suffix != "f" {
		return fmt.Errorf("cudatma: invalid unicast ring target %q: %w", target, cudaerrors.ErrUnsupported)
	}
	sm, err := strconv.Atoi(rest[:digits])
	if err != nil {
		return fmt.Errorf("cudatma: invalid unicast ring target %q: %w", target, cudaerrors.ErrUnsupported)
	}
	if sm < 90 {
		return fmt.Errorf("cudatma: unicast ring target %q is below sm_90: %w", target, cudaerrors.ErrUnsupported)
	}
	return nil
}

// UnicastRingPlan holds a validated [UnicastRingConfig] and provides
// deterministic host reference simulation and standalone NVRTC-clean CUDA C++
// device code generation. The zero value is not usable; construct one with
// [NewUnicastRingPlan].
type UnicastRingPlan struct {
	cfg   UnicastRingConfig
	valid bool
}

// NewUnicastRingPlan validates cfg and constructs a [UnicastRingPlan].
func NewUnicastRingPlan(cfg UnicastRingConfig) (*UnicastRingPlan, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &UnicastRingPlan{cfg: cfg, valid: true}, nil
}

// Config returns the validated [UnicastRingConfig] for the plan.
func (p *UnicastRingPlan) Config() UnicastRingConfig {
	if p == nil || !p.valid {
		return UnicastRingConfig{}
	}
	return p.cfg
}

// SimulateRingTransfer executes a deterministic CPU reference model of 2D boxed
// TMA tile extraction across tileCoords from a row-major 2D source tensor of
// height rows by widthBytes bytes per row. Each coordinate pair [2]int{x, y}
// specifies the starting element column x and starting row y of a
// TileWidth-by-TileHeight box. Elements falling outside [0, widthBytes/ElementBytes)
// horizontally or [0, height) vertically are zero-filled, matching hardware TMA
// out-of-bounds zero-fill semantics.
func (p *UnicastRingPlan) SimulateRingTransfer(src2D []byte, widthBytes, height int, tileCoords [][2]int) ([][]byte, error) {
	if p == nil || !p.valid {
		return nil, fmt.Errorf("cudatma: uninitialized unicast ring plan")
	}
	if err := p.cfg.Validate(); err != nil {
		return nil, err
	}
	if widthBytes <= 0 || height <= 0 {
		return nil, fmt.Errorf("cudatma: source dimensions widthBytes=%d height=%d must be positive", widthBytes, height)
	}
	elemBytes := p.cfg.ElementBytes
	if widthBytes%elemBytes != 0 {
		return nil, fmt.Errorf("cudatma: widthBytes %d is not a multiple of element bytes %d", widthBytes, elemBytes)
	}
	if int64(widthBytes)*int64(height) != int64(len(src2D)) {
		return nil, fmt.Errorf("cudatma: src2D length %d does not match widthBytes*height (%d*%d=%d)",
			len(src2D), widthBytes, height, int64(widthBytes)*int64(height))
	}
	srcWidthElems := widthBytes / elemBytes
	tileW := p.cfg.TileWidth
	tileH := p.cfg.TileHeight
	tileBytes := p.cfg.TileBytes()

	// Ring staging buffer of depth Stages tracks the active stage slots before
	// consumer readback.
	ring := make([][]byte, p.cfg.Stages)
	for s := range ring {
		ring[s] = make([]byte, tileBytes)
	}

	out := make([][]byte, len(tileCoords))
	for step, coord := range tileCoords {
		stage := step % p.cfg.Stages
		slot := ring[stage]
		clear(slot)

		baseX := coord[0]
		baseY := coord[1]
		for dy := 0; dy < tileH; dy++ {
			srcY := baseY + dy
			if srcY < 0 || srcY >= height {
				continue
			}
			rowOff := srcY * widthBytes
			dstRowOff := dy * tileW * elemBytes
			for dx := 0; dx < tileW; dx++ {
				srcX := baseX + dx
				if srcX < 0 || srcX >= srcWidthElems {
					continue
				}
				srcOff := rowOff + srcX*elemBytes
				dstOff := dstRowOff + dx*elemBytes
				copy(slot[dstOff:dstOff+elemBytes], src2D[srcOff:srcOff+elemBytes])
			}
		}

		staged := make([]byte, tileBytes)
		copy(staged, slot)
		out[step] = staged
	}
	return out, nil
}

// EmitCUDA emits standalone NVRTC-clean CUDA C++ device code (with no
// <stdint.h> dependency) defining a persistent multi-stage 2D TMA ring helper
// named funcName. Thread 0 initializes the per-stage shared mbarrier array
// (mbarrier.init.shared::cta.b64), arrives with expected transaction bytes
// (mbarrier.arrive.expect_tx.shared::cta.b64), and issues
// cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes;
// consumer warps wait on each stage's rotating phase parity via
// mbarrier.try_wait.parity.shared::cta.b64.
func (p *UnicastRingPlan) EmitCUDA(funcName string) (string, error) {
	if p == nil || !p.valid {
		return "", fmt.Errorf("cudatma: uninitialized unicast ring plan")
	}
	if err := p.cfg.Validate(); err != nil {
		return "", err
	}
	name := strings.TrimSpace(funcName)
	if !isValidCUDAIdent(name) {
		return "", fmt.Errorf("cudatma: invalid CUDA function name %q", funcName)
	}

	tileBytes := p.cfg.TileBytes()
	sharedBytes := p.cfg.SharedBytes()
	barrierOffset := p.cfg.Stages * tileBytes

	var b strings.Builder
	fmt.Fprintf(&b, "// target=%s stages=%d tile=%dx%dx%dB (%dB/stage, %dB total shared, swizzle=%dB)\n",
		p.cfg.TargetArch, p.cfg.Stages, p.cfg.TileWidth, p.cfg.TileHeight, p.cfg.ElementBytes,
		tileBytes, sharedBytes, p.cfg.SwizzleBytes)
	fmt.Fprintf(&b, "template <typename ConsumerFn>\n")
	fmt.Fprintf(&b, "__device__ __forceinline__ void %s(\n", name)
	fmt.Fprintf(&b, "    unsigned char* __restrict__ smem_base,\n")
	fmt.Fprintf(&b, "    const void* __restrict__ tensor_map,\n")
	fmt.Fprintf(&b, "    const int* __restrict__ tile_coords_xy,\n")
	fmt.Fprintf(&b, "    int num_tiles,\n")
	fmt.Fprintf(&b, "    ConsumerFn consume_tile) {\n")
	fmt.Fprintf(&b, "  constexpr int kStages = %d;\n", p.cfg.Stages)
	fmt.Fprintf(&b, "  constexpr int kTileWidth = %d;\n", p.cfg.TileWidth)
	fmt.Fprintf(&b, "  constexpr int kTileHeight = %d;\n", p.cfg.TileHeight)
	fmt.Fprintf(&b, "  constexpr int kElementBytes = %d;\n", p.cfg.ElementBytes)
	fmt.Fprintf(&b, "  constexpr int kSwizzleBytes = %d;\n", p.cfg.SwizzleBytes)
	fmt.Fprintf(&b, "  constexpr int kTileBytes = %d;\n", tileBytes)
	fmt.Fprintf(&b, "  constexpr int kBarrierOffset = %d;\n", barrierOffset)
	fmt.Fprintf(&b, "  constexpr int kSharedBytes = %d;\n", sharedBytes)
	fmt.Fprintf(&b, "  (void)kTileWidth;\n")
	fmt.Fprintf(&b, "  (void)kTileHeight;\n")
	fmt.Fprintf(&b, "  (void)kElementBytes;\n")
	fmt.Fprintf(&b, "  (void)kSwizzleBytes;\n")
	fmt.Fprintf(&b, "  (void)kSharedBytes;\n\n")
	fmt.Fprintf(&b, "  unsigned long long* mbar = reinterpret_cast<unsigned long long*>(smem_base + kBarrierOffset);\n")
	fmt.Fprintf(&b, "  if (threadIdx.x == 0) {\n")
	fmt.Fprintf(&b, "    for (int s = 0; s < kStages; ++s) {\n")
	fmt.Fprintf(&b, "      unsigned int bar_addr = static_cast<unsigned int>(__cvta_generic_to_shared(&mbar[s]));\n")
	fmt.Fprintf(&b, "      asm volatile(\"mbarrier.init.shared::cta.b64 [%%0], 1;\\n\" :: \"r\"(bar_addr) : \"memory\");\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "  }\n")
	fmt.Fprintf(&b, "  __syncthreads();\n\n")
	fmt.Fprintf(&b, "  for (int t = 0; t < num_tiles; ++t) {\n")
	fmt.Fprintf(&b, "    const int stage = t %% kStages;\n")
	fmt.Fprintf(&b, "    const unsigned int parity = static_cast<unsigned int>((t / kStages) & 1);\n")
	fmt.Fprintf(&b, "    unsigned char* stage_ptr = smem_base + stage * kTileBytes;\n")
	fmt.Fprintf(&b, "    const unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(stage_ptr));\n")
	fmt.Fprintf(&b, "    const unsigned int bar_addr = static_cast<unsigned int>(__cvta_generic_to_shared(&mbar[stage]));\n")
	fmt.Fprintf(&b, "    if (threadIdx.x == 0) {\n")
	fmt.Fprintf(&b, "      const int coord_x = tile_coords_xy[t * 2 + 0];\n")
	fmt.Fprintf(&b, "      const int coord_y = tile_coords_xy[t * 2 + 1];\n")
	fmt.Fprintf(&b, "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%%0], %%1;\\n\"\n")
	fmt.Fprintf(&b, "                   :: \"r\"(bar_addr), \"r\"(kTileBytes) : \"memory\");\n")
	fmt.Fprintf(&b, "      asm volatile(\"cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%%0], [%%1, {%%2, %%3}], [%%4];\\n\"\n")
	fmt.Fprintf(&b, "                   :: \"r\"(smem_addr), \"l\"(tensor_map), \"r\"(coord_x), \"r\"(coord_y), \"r\"(bar_addr) : \"memory\");\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "    int ready = 0;\n")
	fmt.Fprintf(&b, "    while (!ready) {\n")
	fmt.Fprintf(&b, "      asm volatile(\"{\\n\\t.reg .pred p;\\n\\t\"\n")
	fmt.Fprintf(&b, "                   \"mbarrier.try_wait.parity.shared::cta.b64 p, [%%1], %%2;\\n\\t\"\n")
	fmt.Fprintf(&b, "                   \"selp.b32 %%0, 1, 0, p;\\n\\t}\"\n")
	fmt.Fprintf(&b, "                   : \"=r\"(ready) : \"r\"(bar_addr), \"r\"(parity) : \"memory\");\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "    __syncthreads();\n")
	fmt.Fprintf(&b, "    consume_tile(stage_ptr, t, stage);\n")
	fmt.Fprintf(&b, "    __syncthreads();\n")
	fmt.Fprintf(&b, "  }\n")
	fmt.Fprintf(&b, "}\n")

	return b.String(), nil
}

func isValidCUDAIdent(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		alpha := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
		digit := c >= '0' && c <= '9'
		if i == 0 && !alpha {
			return false
		}
		if !alpha && !digit {
			return false
		}
	}
	return true
}
