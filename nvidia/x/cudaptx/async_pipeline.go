package cudaptx

import (
	"fmt"
	"strconv"
	"strings"
)

// AsyncPipelineConfig configures a warp-specialized producer/consumer software
// pipeline over a multi-stage shared memory ring buffer using hardware
// asynchronous global-to-shared copies (cp.async).
type AsyncPipelineConfig struct {
	// TotalWarps is the total number of warps per CTA (for example 8 for 256
	// threads). Must be >= 2.
	TotalWarps int

	// ProducerWarps is the number of warps dedicated to issuing asynchronous
	// global-to-shared memory loads. Must be in [1, TotalWarps-1].
	ProducerWarps int

	// ConsumerWarps is the number of warps dedicated to consuming staged shared
	// memory tiles for compute. Must equal TotalWarps - ProducerWarps.
	ConsumerWarps int

	// Stages is the multi-stage shared memory ring depth. Must be in [2, 8].
	Stages int

	// TileBytes is the byte capacity of each shared memory stage tile. Must be
	// positive and a multiple of 16 for 16-byte cp.async.ca.shared.global
	// transfers.
	TileBytes int

	// TargetArch is the target SM architecture (for example "sm_121a", "sm_90a",
	// or "sm_80"). Must name a valid SM 80+ target supporting cp.async.
	TargetArch string
}

// Validate checks that c describes a well-formed warp-specialized cp.async
// pipeline configuration.
func (c AsyncPipelineConfig) Validate() error {
	if c.TotalWarps < 2 {
		return fmt.Errorf("cudaptx: async pipeline: total warps %d must be >= 2", c.TotalWarps)
	}
	if c.ProducerWarps < 1 || c.ProducerWarps >= c.TotalWarps {
		return fmt.Errorf("cudaptx: async pipeline: producer warps %d must be in [1, %d]", c.ProducerWarps, c.TotalWarps-1)
	}
	if c.ConsumerWarps != c.TotalWarps-c.ProducerWarps {
		return fmt.Errorf("cudaptx: async pipeline: consumer warps %d must equal total (%d) - producer (%d) = %d",
			c.ConsumerWarps, c.TotalWarps, c.ProducerWarps, c.TotalWarps-c.ProducerWarps)
	}
	if c.Stages < 2 || c.Stages > 8 {
		return fmt.Errorf("cudaptx: async pipeline: stages %d out of range [2, 8]", c.Stages)
	}
	if c.TileBytes <= 0 || c.TileBytes%16 != 0 {
		return fmt.Errorf("cudaptx: async pipeline: tile bytes %d must be > 0 and a multiple of 16", c.TileBytes)
	}
	if strings.TrimSpace(c.TargetArch) == "" {
		return fmt.Errorf("cudaptx: async pipeline: target architecture must not be empty")
	}
	arch, ok := targetArchitecture(c.TargetArch)
	if !ok {
		return fmt.Errorf("cudaptx: async pipeline: malformed target architecture %q", c.TargetArch)
	}
	smNum, err := parseSMNumber(arch)
	if err != nil || smNum < 80 {
		return fmt.Errorf("cudaptx: async pipeline: target architecture %q requires sm_80 or newer", c.TargetArch)
	}
	return nil
}

// SharedBufferBytes returns the total shared memory ring buffer footprint in
// bytes across all pipeline stages (Stages * TileBytes).
func (c AsyncPipelineConfig) SharedBufferBytes() int {
	return c.Stages * c.TileBytes
}

func parseSMNumber(arch string) (int, error) {
	rest, ok := strings.CutPrefix(arch, "sm_")
	if !ok || rest == "" {
		return 0, fmt.Errorf("missing sm_ prefix")
	}
	digits := 0
	for digits < len(rest) && rest[digits] >= '0' && rest[digits] <= '9' {
		digits++
	}
	if digits == 0 {
		return 0, fmt.Errorf("missing sm digits")
	}
	return strconv.Atoi(rest[:digits])
}

// OverlapReport summarizes modeled cycle counts and load hiding for a
// multi-stage asynchronous producer/consumer pipeline compared against a
// synchronous load-then-compute baseline.
type OverlapReport struct {
	SerialCycles       int64
	PipelinedCycles    int64
	HiddenLoadFraction float64
	Speedup            float64
}

// AsyncPipelinePlan holds a validated warp-specialized asynchronous pipeline
// configuration and provides overlap cycle modeling, CUDA C++ code generation,
// and PTX instruction verification.
type AsyncPipelinePlan struct {
	cfg AsyncPipelineConfig
}

// NewAsyncPipelinePlan validates cfg and constructs an [AsyncPipelinePlan].
func NewAsyncPipelinePlan(cfg AsyncPipelineConfig) (*AsyncPipelinePlan, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &AsyncPipelinePlan{cfg: cfg}, nil
}

// Config returns the validated [AsyncPipelineConfig] used by the plan.
func (p *AsyncPipelinePlan) Config() AsyncPipelineConfig {
	if p == nil {
		return AsyncPipelineConfig{}
	}
	return p.cfg
}

// EstimateOverlap models synchronous execution (load + math per tile) against
// a pipelined schedule with prologue fill, steady-state max(load, math) overlap
// across the configured stages, and epilogue drain.
func (p *AsyncPipelinePlan) EstimateOverlap(numTiles int, loadCyclesPerTile, mathCyclesPerTile int64) (OverlapReport, error) {
	if p == nil {
		return OverlapReport{}, fmt.Errorf("cudaptx: async pipeline: nil plan")
	}
	if err := p.cfg.Validate(); err != nil {
		return OverlapReport{}, err
	}
	if numTiles <= 0 {
		return OverlapReport{}, fmt.Errorf("cudaptx: async pipeline: numTiles %d must be > 0", numTiles)
	}
	if loadCyclesPerTile <= 0 {
		return OverlapReport{}, fmt.Errorf("cudaptx: async pipeline: loadCyclesPerTile %d must be > 0", loadCyclesPerTile)
	}
	if mathCyclesPerTile <= 0 {
		return OverlapReport{}, fmt.Errorf("cudaptx: async pipeline: mathCyclesPerTile %d must be > 0", mathCyclesPerTile)
	}

	tiles := int64(numTiles)
	serial := tiles * (loadCyclesPerTile + mathCyclesPerTile)

	stepCycles := loadCyclesPerTile
	if mathCyclesPerTile > stepCycles {
		stepCycles = mathCyclesPerTile
	}

	// Prologue loads the initial stage tile, steady-state overlaps (numTiles-1)
	// tile transitions across the multi-stage ring at max(load, math) per tile,
	// and epilogue drains the final tile's compute.
	pipelined := loadCyclesPerTile + (tiles-1)*stepCycles + mathCyclesPerTile

	totalLoad := tiles * loadCyclesPerTile
	saved := serial - pipelined
	hiddenFrac := float64(saved) / float64(totalLoad)
	if hiddenFrac < 0 {
		hiddenFrac = 0
	} else if hiddenFrac > 1 {
		hiddenFrac = 1
	}

	return OverlapReport{
		SerialCycles:       serial,
		PipelinedCycles:    pipelined,
		HiddenLoadFraction: hiddenFrac,
		Speedup:            float64(serial) / float64(pipelined),
	}, nil
}

// EmitCUDA emits a self-contained CUDA C++ __device__ __forceinline__ template
// function named funcName that implements a warp-specialized producer/consumer
// multi-stage cp.async pipeline.
func (p *AsyncPipelinePlan) EmitCUDA(funcName string) (string, error) {
	if p == nil {
		return "", fmt.Errorf("cudaptx: async pipeline: nil plan")
	}
	if err := p.cfg.Validate(); err != nil {
		return "", err
	}
	funcName = strings.TrimSpace(funcName)
	if !isValidCIdentifier(funcName) {
		return "", fmt.Errorf("cudaptx: async pipeline: invalid CUDA function name %q", funcName)
	}

	waitGroupInflight := p.cfg.Stages - 2
	producerThreads := p.cfg.ProducerWarps * 32
	vectorsPerTile := p.cfg.TileBytes / 16

	var b strings.Builder
	fmt.Fprintf(&b, "// Target architecture: %s (%d total warps: %d producer, %d consumer; %d stages * %d B = %d B shared ring)\n",
		p.cfg.TargetArch,
		p.cfg.TotalWarps,
		p.cfg.ProducerWarps,
		p.cfg.ConsumerWarps,
		p.cfg.Stages,
		p.cfg.TileBytes,
		p.cfg.SharedBufferBytes(),
	)
	fmt.Fprintf(&b, "template <typename ConsumerFn>\n")
	fmt.Fprintf(&b, "__device__ __forceinline__ void %s(\n", funcName)
	fmt.Fprintf(&b, "    unsigned char* __restrict__ smem_ring,\n")
	fmt.Fprintf(&b, "    const unsigned char* __restrict__ gmem_tiles,\n")
	fmt.Fprintf(&b, "    int num_tiles,\n")
	fmt.Fprintf(&b, "    ConsumerFn consume_tile) {\n")
	fmt.Fprintf(&b, "  constexpr int kTotalWarps = %d;\n", p.cfg.TotalWarps)
	fmt.Fprintf(&b, "  constexpr int kProducerWarps = %d;\n", p.cfg.ProducerWarps)
	fmt.Fprintf(&b, "  constexpr int kConsumerWarps = %d;\n", p.cfg.ConsumerWarps)
	fmt.Fprintf(&b, "  constexpr int kStages = %d;\n", p.cfg.Stages)
	fmt.Fprintf(&b, "  constexpr int kTileBytes = %d;\n", p.cfg.TileBytes)
	fmt.Fprintf(&b, "  constexpr int kSharedBufferBytes = %d;\n", p.cfg.SharedBufferBytes())
	fmt.Fprintf(&b, "  constexpr int kProducerThreads = %d;\n", producerThreads)
	fmt.Fprintf(&b, "  constexpr int kVectorsPerTile = %d;\n", vectorsPerTile)
	fmt.Fprintf(&b, "  (void)kTotalWarps;\n")
	fmt.Fprintf(&b, "  (void)kConsumerWarps;\n")
	fmt.Fprintf(&b, "  (void)kSharedBufferBytes;\n\n")
	fmt.Fprintf(&b, "  const int warp = threadIdx.x >> 5;\n")
	fmt.Fprintf(&b, "  const int lane = threadIdx.x & 31;\n")
	fmt.Fprintf(&b, "  const bool is_producer = (warp < kProducerWarps);\n")
	fmt.Fprintf(&b, "  const int producer_tid = (warp << 5) + lane;\n\n")
	fmt.Fprintf(&b, "  // Prologue: prime up to (kStages - 1) tiles into the shared memory ring.\n")
	fmt.Fprintf(&b, "  const int preload_tiles = (num_tiles < (kStages - 1)) ? num_tiles : (kStages - 1);\n")
	fmt.Fprintf(&b, "  for (int t = 0; t < preload_tiles; ++t) {\n")
	fmt.Fprintf(&b, "    if (is_producer) {\n")
	fmt.Fprintf(&b, "      unsigned char* stage_smem = smem_ring + (t %% kStages) * kTileBytes;\n")
	fmt.Fprintf(&b, "      const unsigned char* tile_gmem = gmem_tiles + static_cast<size_t>(t) * kTileBytes;\n")
	fmt.Fprintf(&b, "      for (int vec = producer_tid; vec < kVectorsPerTile; vec += kProducerThreads) {\n")
	fmt.Fprintf(&b, "        unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(stage_smem + (vec << 4)));\n")
	fmt.Fprintf(&b, "        const void* gmem_addr = tile_gmem + (vec << 4);\n")
	fmt.Fprintf(&b, "        asm volatile(\"cp.async.ca.shared.global [%%0], [%%1], 16;\\n\" :: \"r\"(smem_addr), \"l\"(gmem_addr) : \"memory\");\n")
	fmt.Fprintf(&b, "      }\n")
	fmt.Fprintf(&b, "      asm volatile(\"cp.async.commit_group;\\n\" ::: \"memory\");\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "  }\n\n")
	fmt.Fprintf(&b, "  // Steady-state + epilogue drain across all tiles.\n")
	fmt.Fprintf(&b, "  for (int tile = 0; tile < num_tiles; ++tile) {\n")
	fmt.Fprintf(&b, "    const int prefetch_tile = tile + (kStages - 1);\n")
	fmt.Fprintf(&b, "    if (prefetch_tile < num_tiles && is_producer) {\n")
	fmt.Fprintf(&b, "      unsigned char* stage_smem = smem_ring + (prefetch_tile %% kStages) * kTileBytes;\n")
	fmt.Fprintf(&b, "      const unsigned char* tile_gmem = gmem_tiles + static_cast<size_t>(prefetch_tile) * kTileBytes;\n")
	fmt.Fprintf(&b, "      for (int vec = producer_tid; vec < kVectorsPerTile; vec += kProducerThreads) {\n")
	fmt.Fprintf(&b, "        unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(stage_smem + (vec << 4)));\n")
	fmt.Fprintf(&b, "        const void* gmem_addr = tile_gmem + (vec << 4);\n")
	fmt.Fprintf(&b, "        asm volatile(\"cp.async.ca.shared.global [%%0], [%%1], 16;\\n\" :: \"r\"(smem_addr), \"l\"(gmem_addr) : \"memory\");\n")
	fmt.Fprintf(&b, "      }\n")
	fmt.Fprintf(&b, "      asm volatile(\"cp.async.commit_group;\\n\" ::: \"memory\");\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "    if (is_producer) {\n")
	fmt.Fprintf(&b, "      if (prefetch_tile < num_tiles) {\n")
	fmt.Fprintf(&b, "        asm volatile(\"cp.async.wait_group %%0;\\n\" :: \"n\"(%d) : \"memory\");\n", waitGroupInflight)
	fmt.Fprintf(&b, "      } else {\n")
	fmt.Fprintf(&b, "        asm volatile(\"cp.async.wait_group %%0;\\n\" :: \"n\"(0) : \"memory\");\n")
	fmt.Fprintf(&b, "      }\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "    __syncthreads();\n")
	fmt.Fprintf(&b, "    if (!is_producer) {\n")
	fmt.Fprintf(&b, "      const unsigned char* stage_smem = smem_ring + (tile %% kStages) * kTileBytes;\n")
	fmt.Fprintf(&b, "      consume_tile(stage_smem, tile, warp - kProducerWarps, lane);\n")
	fmt.Fprintf(&b, "    }\n")
	fmt.Fprintf(&b, "    __syncthreads();\n")
	fmt.Fprintf(&b, "  }\n")
	fmt.Fprintf(&b, "}\n")

	return b.String(), nil
}

// CountAsyncCopyInstructions scans PTX or inline-PTX source and returns the
// number of cp.async.* instructions outside of comments.
func (p *AsyncPipelinePlan) CountAsyncCopyInstructions(ptxSrc string) int {
	return CountAsyncCopyInstructions(ptxSrc)
}

// CountAsyncCopyInstructions scans PTX or inline-PTX source and returns the
// number of cp.async.* instructions outside of comments.
func CountAsyncCopyInstructions(ptxSrc string) int {
	const prefix = "cp.async."
	count := 0
	n := len(ptxSrc)
	i := 0
	for i < n {
		// Skip line comments.
		if i+1 < n && ptxSrc[i] == '/' && ptxSrc[i+1] == '/' {
			i += 2
			for i < n && ptxSrc[i] != '\n' {
				i++
			}
			continue
		}
		// Skip block comments.
		if i+1 < n && ptxSrc[i] == '/' && ptxSrc[i+1] == '*' {
			i += 2
			for i+1 < n && !(ptxSrc[i] == '*' && ptxSrc[i+1] == '/') {
				i++
			}
			if i+1 < n {
				i += 2
			} else {
				i = n
			}
			continue
		}
		if strings.HasPrefix(ptxSrc[i:], prefix) {
			if i == 0 || !isIdentOrDotChar(ptxSrc[i-1]) {
				after := i + len(prefix)
				if after < n && isAlphaNumChar(ptxSrc[after]) {
					count++
					i = after
					for i < n && isIdentOrDotChar(ptxSrc[i]) {
						i++
					}
					continue
				}
			}
		}
		i++
	}
	return count
}

func isValidCIdentifier(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isAlpha := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
		isDigit := c >= '0' && c <= '9'
		if i == 0 && !isAlpha {
			return false
		}
		if !isAlpha && !isDigit {
			return false
		}
	}
	return true
}

func isAlphaNumChar(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
}

func isIdentOrDotChar(c byte) bool {
	return isAlphaNumChar(c) || c == '_' || c == '.'
}
