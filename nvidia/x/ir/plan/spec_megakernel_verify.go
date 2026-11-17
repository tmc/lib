package plan

import (
	"fmt"
	nnspec "github.com/tmc/lib/nvidia/x/nn/spec"
	"math"
	"slices"
	"strings"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

const defaultVerifyStageName = "eg_spec_grammar_verify_sample"

const verifyNegInfPrelude = nnspec.VerifyNegInfPrelude

// FusedVerifySampleConfig configures [BuildFinalHeadVerifySampleMegakernel].
type FusedVerifySampleConfig struct {
	// Name is the fused megakernel identifier. When empty, it defaults to
	// "<finalPost.Name>_<head.Name>_verify_sample_mega".
	Name string

	// Glue configures the cross-layer boundary fusion between finalPost and
	// head. When empty, BridgeInput defaults to "xn", LayerLPrefix to
	// "final_", and LayerNextPrefix to "head_".
	Glue cudalower.CrossLayerGlue

	// BridgeInput overrides Glue.BridgeInput when non-empty.
	BridgeInput string

	// VerifyStageName names the speculative verification and sampling
	// epilogue stage. When empty, it defaults to
	// "eg_spec_grammar_verify_sample", which emits device function
	// eg_spec_grammar_verify_sample_dev.
	VerifyStageName string

	// DraftNodes is the number of speculative tree positions M (1..64).
	// When 0, it is inferred from head.Output.Shape[0].
	DraftNodes int

	// VocabSize is the vocabulary dimension V (2..1<<24).
	// When 0, it is inferred from head.Output.Shape[len(Shape)-1].
	VocabSize int

	// PerPositionBitmask indicates that vocab_bitmask holds M * ((V+31)/32)
	// uint32 words (one bitmask per draft position m in [0, M-1]) rather
	// than a single ((V+31)/32)-word mask shared across draft positions.
	PerPositionBitmask bool

	// DefaultTemperature is the default sampling temperature (>= 0; 0 means
	// greedy). The generated megakernel also takes runtime temperature as a
	// launch parameter.
	DefaultTemperature float32
}

// VerifySampleResult holds the deterministic output of
// [EvalFinalHeadVerifySample] and the in-megakernel epilogue stage
// eg_spec_grammar_verify_sample_dev.
type VerifySampleResult struct {
	// AcceptedTokens holds the accepted draft token IDs along the verified
	// tree path (length NumAccepted).
	AcceptedTokens []int32

	// NumAccepted is the number of accepted draft tokens (0 <= NumAccepted <= M).
	NumAccepted int32

	// NextBonusToken is the bonus or replacement token sampled from the
	// terminal or residual distribution (-1 when the grammar allows no token).
	NextBonusToken int32

	// AcceptedNodes holds the draft tree node indices (in [0, M-1]) of the
	// accepted tokens along the verified path.
	AcceptedNodes []int32

	// TargetProbs holds the [M][V] grammar-masked, temperature-scaled target
	// softmax distributions computed via online softmax.
	TargetProbs [][]float32
}

// FusedVerifySampleMegakernel fuses the final decoder layer's post-attention
// plan (o_proj -> rmsnorm -> gate_up -> swiglu -> down_proj -> final_rmsnorm)
// and lm_head projection with an in-megakernel grammar bitmask,
// Philox-4x32-10, and speculative tree verification epilogue stage
// (eg_spec_grammar_verify_sample_dev) synchronized via [cudalower.ReadyPrelude].
type FusedVerifySampleMegakernel struct {
	Name               string
	Config             FusedVerifySampleConfig
	FusedPlan          *cudalower.Plan
	BaseMegakernel     cudalower.Megakernel
	Stages             []cudalower.MegaStage
	LogitsTensor       cudalower.Tensor
	DraftNodes         int
	VocabSize          int
	BitmaskWords       int
	HeadStageIndex     int
	HeadReadySlot      int
	HeadBlocks         int
	VerifyStageIndex   int
	VerifyStageName    string
	PerPositionBitmask bool
}

// BuildFinalHeadVerifySampleMegakernel fuses finalPost and head via
// [cudalower.BuildCrossLayerMegakernel] and appends an in-megakernel grammar
// bitmask + Philox-4x32-10 + speculative tree verification epilogue stage
// (eg_spec_grammar_verify_sample_dev) that waits on the lm_head stage via
// eg_ready_wait and writes accepted_tokens, num_accepted, and next_bonus_token
// directly to device memory.
func BuildFinalHeadVerifySampleMegakernel(finalPost, head *cudalower.Plan, cfg FusedVerifySampleConfig) (*FusedVerifySampleMegakernel, error) {
	if finalPost == nil || len(finalPost.Kernels) == 0 {
		return nil, fmt.Errorf("fused verify sample megakernel: empty finalPost plan")
	}
	if head == nil || len(head.Kernels) == 0 {
		return nil, fmt.Errorf("fused verify sample megakernel: empty head plan")
	}
	if len(head.Output.Shape) < 2 {
		return nil, fmt.Errorf("fused verify sample megakernel: head output %q shape %v needs at least 2 dims [M, V]",
			head.Output.Name, head.Output.Shape)
	}
	if head.Output.DType != cudalower.F32 && head.Output.DType != cudalower.BF16 {
		return nil, fmt.Errorf("fused verify sample megakernel: unsupported head output dtype %v (want f32 or bf16)",
			head.Output.DType)
	}
	if math.IsNaN(float64(cfg.DefaultTemperature)) || math.IsInf(float64(cfg.DefaultTemperature), 0) || cfg.DefaultTemperature < 0 {
		return nil, fmt.Errorf("fused verify sample megakernel: invalid DefaultTemperature %v", cfg.DefaultTemperature)
	}

	headM := head.Output.Shape[0]
	for _, dim := range head.Output.Shape[1 : len(head.Output.Shape)-1] {
		headM *= dim
	}
	headV := head.Output.Shape[len(head.Output.Shape)-1]

	mNodes := cfg.DraftNodes
	if mNodes == 0 {
		mNodes = headM
	}
	if mNodes != headM {
		return nil, fmt.Errorf("fused verify sample megakernel: DraftNodes %d != head output rows %d", mNodes, headM)
	}
	if mNodes < 1 || mNodes > 64 {
		return nil, fmt.Errorf("fused verify sample megakernel: DraftNodes %d outside 1..64", mNodes)
	}

	vocabSize := cfg.VocabSize
	if vocabSize == 0 {
		vocabSize = headV
	}
	if vocabSize != headV {
		return nil, fmt.Errorf("fused verify sample megakernel: VocabSize %d != head output cols %d", vocabSize, headV)
	}
	if vocabSize < 2 || vocabSize > 1<<24 {
		return nil, fmt.Errorf("fused verify sample megakernel: VocabSize %d outside 2..%d", vocabSize, 1<<24)
	}

	glue := cfg.Glue
	if cfg.BridgeInput != "" {
		glue.BridgeInput = cfg.BridgeInput
	}
	if glue.BridgeInput == "" {
		glue.BridgeInput = "xn"
	}
	if glue.LayerLPrefix == "" {
		glue.LayerLPrefix = "final_"
	}
	if glue.LayerNextPrefix == "" {
		glue.LayerNextPrefix = "head_"
	}
	if glue.Name == "" {
		switch {
		case cfg.Name != "":
			glue.Name = cfg.Name
		case finalPost.Name != "" && head.Name != "":
			glue.Name = finalPost.Name + "_" + head.Name + "_verify_sample"
		default:
			glue.Name = "final_head_verify_sample"
		}
	}

	fusedPlan, baseMega, err := cudalower.BuildCrossLayerMegakernel(finalPost, head, glue)
	if err != nil {
		return nil, fmt.Errorf("fused verify sample megakernel: %w", err)
	}

	megaName := cfg.Name
	if megaName == "" {
		megaName = baseMega.Name
	}
	if !specVerifyCIdent(megaName) {
		return nil, fmt.Errorf("fused verify sample megakernel: bad name %q", megaName)
	}
	baseMega.Name = megaName

	verifyStageName := cfg.VerifyStageName
	if verifyStageName == "" || verifyStageName == defaultVerifyStageName+"_dev" {
		verifyStageName = defaultVerifyStageName
	}
	if verifyStageName != defaultVerifyStageName && !specVerifyCIdent(verifyStageName) {
		return nil, fmt.Errorf("fused verify sample megakernel: bad verify stage name %q", verifyStageName)
	}

	headIdx := len(baseMega.Stages) - 1
	headSlot := headIdx
	stages := make([]cudalower.MegaStage, len(baseMega.Stages)+1)
	copy(stages, baseMega.Stages)

	// Wire lm_head stage to publish its logits tensor on ready[headSlot].
	stages[headIdx].SignalSlot = headSlot
	stages[headIdx].Outputs = []cudalower.Tensor{fusedPlan.Output}

	headEndBlock := stages[headIdx].BlockBase + stages[headIdx].Blocks
	verifyIdx := len(baseMega.Stages)
	stages[verifyIdx] = cudalower.MegaStage{
		Name:       verifyStageName,
		Grid:       [3]int{1, 1, 1},
		Threads:    256,
		BlockBase:  headEndBlock,
		Blocks:     1,
		Shared:     0,
		WaitSlots:  []int{headSlot},
		SignalSlot: -1,
	}

	normCfg := cfg
	normCfg.Name = megaName
	normCfg.Glue = glue
	normCfg.BridgeInput = glue.BridgeInput
	normCfg.VerifyStageName = verifyStageName
	normCfg.DraftNodes = mNodes
	normCfg.VocabSize = vocabSize

	return &FusedVerifySampleMegakernel{
		Name:               megaName,
		Config:             normCfg,
		FusedPlan:          fusedPlan,
		BaseMegakernel:     baseMega,
		Stages:             stages,
		LogitsTensor:       fusedPlan.Output,
		DraftNodes:         mNodes,
		VocabSize:          vocabSize,
		BitmaskWords:       (vocabSize + 31) / 32,
		HeadStageIndex:     headIdx,
		HeadReadySlot:      headSlot,
		HeadBlocks:         stages[headIdx].Blocks,
		VerifyStageIndex:   verifyIdx,
		VerifyStageName:    verifyStageName,
		PerPositionBitmask: cfg.PerPositionBitmask,
	}, nil
}

// Grid returns the 1D persistent launch grid and 256-thread block size of m.
func (m *FusedVerifySampleMegakernel) Grid() (grid, block [3]int) {
	if m == nil {
		return [3]int{}, [3]int{}
	}
	total := 0
	for _, st := range m.Stages {
		total += st.Blocks
	}
	return [3]int{total, 1, 1}, [3]int{256, 1, 1}
}

// SharedBytes returns the dynamic shared memory bytes per CTA needed by m.
func (m *FusedVerifySampleMegakernel) SharedBytes() int {
	if m == nil {
		return 0
	}
	return m.BaseMegakernel.SharedBytes()
}

// EpochSlot returns the index in the ready counter array reserved for the
// device-resident launch epoch counter when epoch == 0.
func (m *FusedVerifySampleMegakernel) EpochSlot() int {
	if m == nil {
		return 0
	}
	return max(len(m.Stages)-1, 1)
}

// AbortSlot returns the index in the ready counter array of the abort
// word; see [cudalower.Megakernel.AbortSlot].
func (m *FusedVerifySampleMegakernel) AbortSlot() int {
	return m.EpochSlot() + 1
}

// ReadyWords returns the number of uint64 words required in the ready counter
// buffer (inter-stage ready slots, the device-resident epoch slot and the
// abort word).
func (m *FusedVerifySampleMegakernel) ReadyWords() int {
	if m == nil {
		return 0
	}
	return m.AbortSlot() + 1
}

// ReadyBytes returns the byte size of the ready counter buffer.
func (m *FusedVerifySampleMegakernel) ReadyBytes() int {
	return 8 * m.ReadyWords()
}

// StageFileLabels returns a map from synthetic #line file names to stage names
// and the megakernel entry name.
func (m *FusedVerifySampleMegakernel) StageFileLabels() map[string]string {
	if m == nil {
		return nil
	}
	labels := make(map[string]string, len(m.Stages)+1)
	if m.Name != "" {
		labels[m.Name+".cu"] = m.Name
	}
	for _, st := range m.Stages {
		if st.Name != "" {
			labels[st.Name+".cu"] = st.Name
		}
	}
	return labels
}

// StageAttributionMap returns the 1-based #line span ([cudalower.StageLineSpan])
// for each stage of m in the translation unit emitted by [FusedVerifySampleMegakernel.LineInfoSource],
// keyed by stage name.
func (m *FusedVerifySampleMegakernel) StageAttributionMap() map[string]cudalower.StageLineSpan {
	if m == nil {
		return nil
	}
	_, spans, err := m.LineInfoSource()
	if err != nil {
		return nil
	}
	out := make(map[string]cudalower.StageLineSpan, len(spans))
	for _, sp := range spans {
		out[sp.StageName] = sp
	}
	return out
}

func (m *FusedVerifySampleMegakernel) params() []string {
	mutated := make(map[string]bool)
	for _, st := range m.BaseMegakernel.Stages {
		for _, out := range st.Outputs {
			mutated[out.Name] = true
		}
		if st.Kernel.RoPE != nil && len(st.Kernel.Args) >= 3 {
			for _, a := range st.Kernel.Args[len(st.Kernel.Args)-3:] {
				mutated[a] = true
			}
		}
	}
	var params []string
	for _, t := range m.BaseMegakernel.Inputs {
		qual := "const "
		if mutated[t.Name] {
			qual = ""
		}
		params = append(params, qual+t.DType.CType()+"* __restrict__ "+t.Name)
	}
	for _, t := range m.BaseMegakernel.Temps {
		params = append(params, t.DType.CType()+"* __restrict__ "+t.Name)
	}
	if m.LogitsTensor.Name != "" {
		params = append(params, m.LogitsTensor.DType.CType()+"* __restrict__ "+m.LogitsTensor.Name)
	}
	params = append(params,
		"const uint32_t* __restrict__ vocab_bitmask",
		"const int32_t* __restrict__ tree_parent_idx",
		"const int32_t* __restrict__ draft_token_ids",
		"const float* __restrict__ draft_probs",
		"int32_t* __restrict__ accepted_tokens",
		"int32_t* __restrict__ num_accepted",
		"int32_t* __restrict__ next_bonus_token",
		"float temperature",
		"uint64_t philox_seed",
		"uint64_t philox_offset",
		"unsigned long long* __restrict__ ready",
		"unsigned int epoch",
	)
	return params
}

func (m *FusedVerifySampleMegakernel) verifyStageDeviceFunc() string {
	return nnspec.EmitVerifyStageDeviceFunc(nnspec.VerifyStageSourceConfig{
		VerifyStageName:    m.VerifyStageName,
		LogitsCType:        m.LogitsTensor.DType.CType(),
		LogitsBF16:         m.LogitsTensor.DType == cudalower.BF16,
		DraftNodes:         m.DraftNodes,
		VocabSize:          m.VocabSize,
		BitmaskWords:       m.BitmaskWords,
		PerPositionBitmask: m.PerPositionBitmask,
		HeadReadySlot:      m.HeadReadySlot,
		HeadBlocks:         m.HeadBlocks,
	})
}

func (m *FusedVerifySampleMegakernel) cudaSource(lineInfo bool) (string, []cudalower.StageLineSpan, error) {
	if m == nil || len(m.Stages) < 2 {
		return "", nil, fmt.Errorf("fused verify sample megakernel: uninitialized megakernel")
	}
	var (
		baseSrc   string
		baseSpans []cudalower.StageLineSpan
		err       error
	)
	if lineInfo {
		baseSrc, baseSpans, err = m.BaseMegakernel.LineInfoCUDA()
	} else {
		baseSrc, err = m.BaseMegakernel.CUDA()
	}
	if err != nil {
		return "", nil, err
	}

	baseGrid, _ := m.BaseMegakernel.Grid()
	entryComment := fmt.Sprintf("\n// %s: persistent %d-stage megakernel (%d blocks, %d ready counter words).\n",
		m.BaseMegakernel.Name, len(m.BaseMegakernel.Stages), baseGrid[0], m.BaseMegakernel.ReadyWords())
	splitIdx := strings.Index(baseSrc, entryComment)
	if splitIdx < 0 {
		return "", nil, fmt.Errorf("fused verify sample megakernel: missing base megakernel entry marker in generated CUDA")
	}

	stageDefs := baseSrc[:splitIdx]
	baseEntry := baseSrc[splitIdx+len(entryComment):]

	var b strings.Builder
	b.WriteString(stageDefs)
	b.WriteString("\n")
	b.WriteString(verifyNegInfPrelude)
	b.WriteString(nnspec.SpecPhiloxDevicePrelude())
	b.WriteString("\n")

	verifyFn := m.verifyStageDeviceFunc()
	commentIdx := strings.Index(verifyFn, "\n")
	verifyComment := verifyFn[:commentIdx+1]
	verifyBody := verifyFn[commentIdx+1:]

	b.WriteString(verifyComment)
	var spans []cudalower.StageLineSpan
	if lineInfo {
		spans = make([]cudalower.StageLineSpan, len(baseSpans)+1)
		copy(spans, baseSpans)
		file := m.VerifyStageName + ".cu"
		fmt.Fprintf(&b, "#line 1 %q\n", file)
		startLine := 1 + strings.Count(b.String(), "\n")
		b.WriteString(verifyBody)
		endLine := startLine + strings.Count(strings.TrimSuffix(verifyBody, "\n"), "\n")
		spans[len(baseSpans)] = cudalower.StageLineSpan{
			StageIndex: m.VerifyStageIndex,
			StageName:  m.VerifyStageName,
			File:       file,
			StartLine:  startLine,
			EndLine:    endLine,
		}
	} else {
		b.WriteString(verifyBody)
	}

	// Build the fused device entry kernel by adapting the base entry body.
	openBrace := strings.Index(baseEntry, ") {\n")
	if openBrace < 0 {
		return "", nil, fmt.Errorf("fused verify sample megakernel: malformed base entry header")
	}
	entryBody := baseEntry[openBrace+len(") {\n"):]

	totalGrid, _ := m.Grid()
	oldResolve := fmt.Sprintf("    epoch = eg_ready_resolve_epoch(&ready[%d], epoch, %d);\n",
		m.BaseMegakernel.EpochSlot(), baseGrid[0])
	newResolve := fmt.Sprintf("    epoch = eg_ready_resolve_epoch(&ready[%d], epoch, %d);\n",
		m.EpochSlot(), totalGrid[0])
	if !strings.Contains(entryBody, oldResolve) {
		return "", nil, fmt.Errorf("fused verify sample megakernel: missing epoch resolution line in base entry")
	}
	entryBody = strings.Replace(entryBody, oldResolve, newResolve, 1)
	oldAbort := fmt.Sprintf("    unsigned* const eg_abort = eg_ready_abort(ready, %d);\n", m.BaseMegakernel.AbortSlot())
	newAbort := fmt.Sprintf("    unsigned* const eg_abort = eg_ready_abort(ready, %d);\n", m.AbortSlot())
	if !strings.Contains(entryBody, oldAbort) {
		return "", nil, fmt.Errorf("fused verify sample megakernel: missing abort word line in base entry")
	}
	entryBody = strings.Replace(entryBody, oldAbort, newAbort, 1)

	// In the lm_head stage (the last stage of BaseMegakernel), signal ready[headSlot] before returning.
	headTailOld := "        return;\n    }\n}\n"
	if !strings.HasSuffix(entryBody, headTailOld) {
		return "", nil, fmt.Errorf("fused verify sample megakernel: unexpected base entry tail")
	}
	logitsElems := 1
	for _, d := range m.LogitsTensor.Shape {
		logitsElems *= d
	}
	logitsBytes := logitsElems * m.LogitsTensor.DType.Bits() / 8

	var tail strings.Builder
	tail.WriteString("        __syncthreads();\n")
	tail.WriteString("        if (threadIdx.x == 0) {\n")
	if logitsBytes > 0 {
		fmt.Fprintf(&tail, "            EG_READY_STAGE(&ready[%d], epoch, %d, %s, %d);\n",
			m.HeadReadySlot, m.HeadBlocks, m.LogitsTensor.Name, logitsBytes)
	}
	fmt.Fprintf(&tail, "            eg_ready_signal(&ready[%d], epoch, 1);\n", m.HeadReadySlot)
	tail.WriteString("        }\n")
	tail.WriteString("        return;\n")
	tail.WriteString("    }\n")

	verifySt := m.Stages[m.VerifyStageIndex]
	fmt.Fprintf(&tail, "    if (eg_bid < %d) {\n", verifySt.BlockBase+verifySt.Blocks)
	fmt.Fprintf(&tail, "        const int eg_local = eg_bid - %d;\n", verifySt.BlockBase)
	tail.WriteString("        const dim3 eg_bidx(eg_local % 1, (eg_local / 1) % 1, eg_local / 1);\n")
	tail.WriteString("        const dim3 eg_gdim(1, 1, 1);\n")
	fmt.Fprintf(&tail, "        eg_spec_grammar_verify_sample_dev(eg_bidx, eg_gdim, %s, vocab_bitmask, tree_parent_idx, draft_token_ids, draft_probs, accepted_tokens, num_accepted, next_bonus_token, temperature, philox_seed, philox_offset, ready, epoch, eg_abort);\n",
		m.LogitsTensor.Name)
	tail.WriteString("        return;\n")
	tail.WriteString("    }\n")
	tail.WriteString("}\n")

	entryBody = entryBody[:len(entryBody)-len(headTailOld)] + tail.String()

	b.WriteString(nnspec.FormatFusedVerifyMegakernelEntry(m.Name, len(m.Stages), totalGrid[0], m.ReadyWords(), lineInfo, m.params(), entryBody))

	return b.String(), spans, nil
}

// CUDA returns the fused megakernel device source (with [cudalower.ReadyPrelude],
// without [cudalower.Prelude]).
func (m *FusedVerifySampleMegakernel) CUDA() (string, error) {
	src, _, err := m.cudaSource(false)
	return src, err
}

// LineInfoCUDA returns the fused megakernel device source annotated with
// synthetic #line directives for every stage (including
// eg_spec_grammar_verify_sample_dev) and the megakernel entry, along with the
// 1-based [cudalower.StageLineSpan] slice.
func (m *FusedVerifySampleMegakernel) LineInfoCUDA() (string, []cudalower.StageLineSpan, error) {
	return m.cudaSource(true)
}

// Launcher returns the host launch functions <Name>_launch and <Name>_run.
func (m *FusedVerifySampleMegakernel) Launcher() (string, error) {
	if m == nil || len(m.Stages) < 2 {
		return "", fmt.Errorf("fused verify sample megakernel: uninitialized megakernel")
	}
	params := m.params()
	names := specVerifyParamNames(params)
	grid, block := m.Grid()
	smem := m.SharedBytes()

	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream) {\n",
		m.Name, strings.Join(params, ", "))
	if smem > 0 {
		fmt.Fprintf(&b, "    constexpr int smem = %d;\n", smem)
		fmt.Fprintf(&b, "    static const cudaError_t attr = cudaFuncSetAttribute(%s, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n    (void)attr;\n", m.Name)
		fmt.Fprintf(&b, "    const dim3 grid(%d), block(%d);\n", grid[0], block[0])
		fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, smem, stream, %s);\n}\n",
			m.Name, strings.Join(names, ", "))
	} else {
		fmt.Fprintf(&b, "    const dim3 grid(%d), block(%d);\n", grid[0], block[0])
		fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, %s);\n}\n",
			m.Name, strings.Join(names, ", "))
	}
	fmt.Fprintf(&b, "\ninline void %s_run(%s, cudaStream_t stream) {\n    %s_launch(%s, stream);\n}\n",
		m.Name, strings.Join(params, ", "), m.Name, strings.Join(names, ", "))
	return b.String(), nil
}

// Source returns a complete translation unit with [cudalower.Prelude],
// [cudalower.ReadyPrelude], all stage device functions including
// eg_spec_grammar_verify_sample_dev, the persistent megakernel entry, and its
// host launchers.
func (m *FusedVerifySampleMegakernel) Source() (string, error) {
	src, err := m.CUDA()
	if err != nil {
		return "", err
	}
	l, err := m.Launcher()
	if err != nil {
		return "", err
	}
	return cudalower.Prelude + "\n" + src + "\n" + l, nil
}

// LineInfoSource returns a complete translation unit with [cudalower.Prelude],
// [cudalower.ReadyPrelude], #line-annotated stage device functions (including
// eg_spec_grammar_verify_sample_dev) and megakernel entry, and host launchers,
// along with the shifted 1-based [cudalower.StageLineSpan] slice.
func (m *FusedVerifySampleMegakernel) LineInfoSource() (string, []cudalower.StageLineSpan, error) {
	src, spans, err := m.LineInfoCUDA()
	if err != nil {
		return "", nil, err
	}
	l, err := m.Launcher()
	if err != nil {
		return "", nil, err
	}
	shift := strings.Count(cudalower.Prelude, "\n") + 1
	for i := range spans {
		spans[i].StartLine += shift
		spans[i].EndLine += shift
	}
	return cudalower.Prelude + "\n" + src + "\n" + l, spans, nil
}

// EvalFinalHeadVerifySample is the deterministic CPU reference evaluator for
// the in-megakernel grammar bitmask, online softmax / temperature scaling, and
// Philox-4x32-10 speculative tree rejection sampling epilogue stage
// (eg_spec_grammar_verify_sample_dev).
//
// It applies the same 256-lane online softmax tree reduction and Philox-4x32-10
// counter schedule as the device stage so the CPU reference and device
// execution agree bit-for-bit.
func EvalFinalHeadVerifySample(
	logits [][]float32,
	vocabMask []uint32,
	draftIDs []int32,
	draftProbs []float32,
	parentIdx []int32,
	temp float32,
	seed, offset uint64,
) (VerifySampleResult, error) {
	mNodes := len(logits)
	if mNodes < 1 || mNodes > 64 {
		return VerifySampleResult{}, fmt.Errorf("eval verify sample: logits rows M=%d outside 1..64", mNodes)
	}
	vocabSize := len(logits[0])
	if vocabSize < 1 || vocabSize > 1<<24 {
		return VerifySampleResult{}, fmt.Errorf("eval verify sample: vocab size V=%d outside 1..%d", vocabSize, 1<<24)
	}
	for m, row := range logits {
		if len(row) != vocabSize {
			return VerifySampleResult{}, fmt.Errorf("eval verify sample: logits[%d] len=%d, want %d", m, len(row), vocabSize)
		}
	}
	if math.IsNaN(float64(temp)) || math.IsInf(float64(temp), 0) || temp < 0 {
		return VerifySampleResult{}, fmt.Errorf("eval verify sample: invalid temperature %v", temp)
	}

	wordsPerRow := (vocabSize + 31) / 32
	perPosMask := false
	if len(vocabMask) != 0 {
		switch len(vocabMask) {
		case wordsPerRow:
			perPosMask = false
		case mNodes * wordsPerRow:
			perPosMask = true
		default:
			return VerifySampleResult{}, fmt.Errorf("eval verify sample: vocabMask len=%d, want 0, %d, or %d",
				len(vocabMask), wordsPerRow, mNodes*wordsPerRow)
		}
	}

	if len(draftIDs) != mNodes {
		return VerifySampleResult{}, fmt.Errorf("eval verify sample: draftIDs len=%d, want %d", len(draftIDs), mNodes)
	}
	if len(draftProbs) != 0 && len(draftProbs) != mNodes {
		return VerifySampleResult{}, fmt.Errorf("eval verify sample: draftProbs len=%d, want 0 or %d", len(draftProbs), mNodes)
	}
	if len(parentIdx) != 0 && len(parentIdx) != mNodes {
		return VerifySampleResult{}, fmt.Errorf("eval verify sample: parentIdx len=%d, want 0 or %d", len(parentIdx), mNodes)
	}
	for m := range mNodes {
		par := int32(m - 1)
		if len(parentIdx) == mNodes {
			par = parentIdx[m]
		}
		if m == 0 && par != -1 {
			return VerifySampleResult{}, fmt.Errorf("eval verify sample: parentIdx[0]=%d, want -1", par)
		}
		if m > 0 && (par < -1 || int(par) >= m) {
			return VerifySampleResult{}, fmt.Errorf("eval verify sample: parentIdx[%d]=%d outside -1..%d", m, par, m-1)
		}
	}

	negInf := float32(math.Inf(-1))
	greedy := !(temp > 0)
	invTemp := float32(1.0)
	if !greedy {
		invTemp = 1.0 / temp
	}

	allowedAt := func(m, v int) bool {
		if v < 0 || v >= vocabSize {
			return false
		}
		if len(vocabMask) == 0 {
			return true
		}
		base := 0
		if perPosMask {
			base = m * wordsPerRow
		}
		w := vocabMask[base+(v>>5)]
		return ((w >> uint(v&31)) & 1) != 0
	}

	rowMax := make([]float32, mNodes)
	rowSum := make([]float32, mNodes)
	rowArgmax := make([]int32, mNodes)
	targetProbs := make([][]float32, mNodes)

	// Step 1 & 2: Per-position grammar bitmasking and 256-lane online softmax.
	var sMax [256]float32
	var sSum [256]float32
	var sArgmax [256]int32
	for m := range mNodes {
		for tid := range 256 {
			localMax := negInf
			localSum := float32(0)
			localArgmax := int32(-1)
			for v := tid; v < vocabSize; v += 256 {
				val := logits[m][v]
				if !allowedAt(m, v) {
					val = negInf
				}
				if val > negInf {
					scaled := val
					if !greedy {
						scaled = val * invTemp
					}
					if localArgmax < 0 {
						localMax = scaled
						localSum = 1.0
						localArgmax = int32(v)
					} else if scaled > localMax {
						localSum = localSum*float32(math.Exp(float64(localMax-scaled))) + 1.0
						localMax = scaled
						localArgmax = int32(v)
					} else {
						localSum += float32(math.Exp(float64(scaled - localMax)))
					}
				}
			}
			sMax[tid] = localMax
			sSum[tid] = localSum
			sArgmax[tid] = localArgmax
		}
		for stride := 128; stride > 0; stride >>= 1 {
			for tid := range stride {
				ma, mb := sMax[tid], sMax[tid+stride]
				da, db := sSum[tid], sSum[tid+stride]
				ida, idb := sArgmax[tid], sArgmax[tid+stride]
				if idb >= 0 {
					if ida < 0 {
						sMax[tid] = mb
						sSum[tid] = db
						sArgmax[tid] = idb
					} else {
						mNew := max(ma, mb)
						sMax[tid] = mNew
						sSum[tid] = da*float32(math.Exp(float64(ma-mNew))) + db*float32(math.Exp(float64(mb-mNew)))
						if mb > ma || (mb == ma && idb < ida) {
							sArgmax[tid] = idb
						}
					}
				}
			}
		}
		rowMax[m] = sMax[0]
		rowSum[m] = sSum[0]
		rowArgmax[m] = sArgmax[0]

		probs := make([]float32, vocabSize)
		for v := range vocabSize {
			if rowArgmax[m] < 0 || !allowedAt(m, v) {
				continue
			}
			raw := logits[m][v]
			if !(raw > negInf) {
				continue
			}
			if greedy {
				if int32(v) == rowArgmax[m] {
					probs[v] = 1.0
				}
				continue
			}
			if rowSum[m] > 0 {
				probs[v] = float32(math.Exp(float64((raw*invTemp)-rowMax[m]))) / rowSum[m]
			}
		}
		targetProbs[m] = probs
	}

	tokenProb := func(m, v int) float32 {
		if v < 0 || v >= vocabSize {
			return 0
		}
		return targetProbs[m][v]
	}

	// Step 3: Speculative tree rejection sampling with Philox-4x32-10.
	key := [2]uint32{uint32(seed), uint32(seed >> 32)}
	c0, c1 := uint32(offset), uint32(offset>>32)
	draws := uint32(0)

	curParent := int32(-1)
	searchStart := 0
	var acceptedTokens []int32
	var acceptedNodes []int32
	lastNode := int32(0)
	var rejTokens []int32
	var rejProbs []float32

	for range mNodes {
		acceptedNode := int32(-1)
		rejTokens = rejTokens[:0]
		rejProbs = rejProbs[:0]
		for m := searchStart; m < mNodes; m++ {
			par := int32(m - 1)
			if len(parentIdx) == mNodes {
				par = parentIdx[m]
			}
			if par != curParent {
				continue
			}
			lastNode = int32(m)
			draftID := draftIDs[m]
			qProb := float32(1.0)
			if len(draftProbs) == mNodes {
				qProb = draftProbs[m]
			}
			pProb := tokenProb(m, int(draftID))
			for r := range rejTokens {
				if rejTokens[r] == draftID {
					pProb = max(float32(0), pProb-rejProbs[r])
				}
			}
			accept := false
			if greedy {
				accept = draftID >= 0 && int(draftID) < vocabSize && draftID == rowArgmax[m]
			} else {
				w := nnspec.Philox4x32([4]uint32{c0, c1, draws, uint32(m)}, key)
				draws++
				u := nnspec.PhiloxUniform(w[0])
				if draftID >= 0 && int(draftID) < vocabSize && pProb > 0 {
					if qProb <= 0 {
						accept = true
					} else {
						accept = u*qProb <= pProb
					}
				}
			}
			if accept {
				acceptedTokens = append(acceptedTokens, draftID)
				acceptedNodes = append(acceptedNodes, int32(m))
				acceptedNode = int32(m)
				break
			}
			rejTokens = append(rejTokens, draftID)
			rejProbs = append(rejProbs, max(float32(0), qProb))
		}
		if acceptedNode < 0 {
			break
		}
		curParent = acceptedNode
		searchStart = int(acceptedNode) + 1
		rejTokens = rejTokens[:0]
		rejProbs = rejProbs[:0]
	}

	bonusNode := curParent
	if bonusNode < 0 {
		bonusNode = 0
	}
	if len(rejTokens) > 0 {
		bonusNode = lastNode
	}

	bonusToken := rowArgmax[bonusNode]
	if bonusToken >= 0 && !greedy {
		w := nnspec.Philox4x32([4]uint32{c0, c1, draws, uint32(bonusNode)}, key)
		draws++
		u := nnspec.PhiloxUniform(w[0])
		var totalResid float32
		for v := range vocabSize {
			rv := tokenProb(int(bonusNode), v)
			for r := range rejTokens {
				if int(rejTokens[r]) == v {
					rv = max(float32(0), rv-rejProbs[r])
				}
			}
			totalResid += rv
		}
		useResid := totalResid > 0
		normTotal := float32(1.0)
		if useResid {
			normTotal = totalResid
		}
		target := u * normTotal
		var cum float32
		lastValid := bonusToken
		for v := range vocabSize {
			rv := tokenProb(int(bonusNode), v)
			if useResid {
				for r := range rejTokens {
					if int(rejTokens[r]) == v {
						rv = max(float32(0), rv-rejProbs[r])
					}
				}
			}
			if rv <= 0 {
				continue
			}
			lastValid = int32(v)
			cum += rv
			if cum > target {
				bonusToken = int32(v)
				lastValid = -1
				break
			}
		}
		if lastValid >= 0 {
			bonusToken = lastValid
		}
	}

	return VerifySampleResult{
		AcceptedTokens: slices.Clone(acceptedTokens),
		NumAccepted:    int32(len(acceptedTokens)),
		NextBonusToken: bonusToken,
		AcceptedNodes:  slices.Clone(acceptedNodes),
		TargetProbs:    targetProbs,
	}, nil
}

func specVerifyCIdent(s string) bool {
	if s == "" || len(s) > 64 || strings.HasPrefix(s, "eg_") || strings.HasPrefix(s, "__") {
		return false
	}
	for i, r := range s {
		if !(r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || i > 0 && r >= '0' && r <= '9') {
			return false
		}
	}
	return true
}

func specVerifyParamNames(params []string) []string {
	names := make([]string, len(params))
	for i, p := range params {
		f := strings.Fields(p)
		names[i] = f[len(f)-1]
	}
	return names
}
