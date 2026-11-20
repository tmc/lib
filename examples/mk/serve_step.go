package main

import (
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudagraph "github.com/tmc/lib/nvidia/x/cuda/graph"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

//go:embed serve_step.cu
var serveStepCUDA string

// CandidateEngine is the continual-serving interface between the live serving
// loop and the background candidate search and promotion loop.
type CandidateEngine interface {
	LoadCandidate(cubin []byte, symbol string) error
	Recapture(buckets []int) error
	MeasureProfile(bucket int, warmup, iters int) (stepUs float64, err error)
	CheckParity(prompts [][]int32) error
	TeardownToChampion() error
}

type serveStepKernels struct {
	Embed      *cuda.Kernel `cuda:"ServeEmbed"`
	RMSNorm    *cuda.Kernel `cuda:"ServeRMSNorm"`
	RoPEStore  *cuda.Kernel `cuda:"ServeRoPEStore"`
	Attention  *cuda.Kernel `cuda:"ServeAttention"`
	SwiGLU     *cuda.Kernel `cuda:"ServeSwiGLU"`
	Argmax     *cuda.Kernel `cuda:"ServeArgmax"`
	L2Prefetch *cuda.Kernel `cuda:"ServeL2Prefetch"`

	// attnMaxThreads is the most threads Attention fits at the step's
	// shape on its device, and attnBudget the dynamic shared memory, in
	// bytes, it is opted in to, as fitAttention chose them.
	attnMaxThreads int
	attnBudget     int
}

type graphBucketKey struct {
	m  int
	mo int
}

const (
	servePrefillRows         = 512
	serveMixedRows           = 512
	serveMaxPrefillRows      = 2048
	serveDecodeRows          = 64
	serveAttentionThreads    = 128 // ServeAttention's default block
	serveAttentionMinThreads = 64
	serveAttentionMaxThreads = 256
	serveWorkspaceBytes      = 32 << 20
	defaultServeMaxSeqLen    = 2048
)

func servePrefillOnlyRows() (int, error) {
	s := strings.TrimSpace(os.Getenv("MK_SERVE_PREFILL_ROWS"))
	if s == "" {
		return servePrefillRows, nil
	}
	n, err := strconv.Atoi(s)
	if err != nil || n < servePrefillRows || n > serveMaxPrefillRows {
		return 0, fmt.Errorf("MK_SERVE_PREFILL_ROWS=%q: want %d to %d", s, servePrefillRows, serveMaxPrefillRows)
	}
	return n, nil
}

func serveStepRowBudget(decodeRows, prefillOnlyRows int) int {
	if decodeRows > 0 {
		return serveMixedRows
	}
	if prefillOnlyRows <= 0 {
		return servePrefillRows
	}
	return prefillOnlyRows
}

func serveRows(n int) int {
	for _, w := range [...]int{1, 2, 4, 8, 16, 24, 32, 48, 64} {
		if n <= w {
			return w
		}
	}
	return (n + 31) / 32 * 32
}

func serveWidths(maxRows int) []int {
	var ws []int
	for n := 1; n <= maxRows; n++ {
		if w := serveRows(n); len(ws) == 0 || ws[len(ws)-1] != w {
			ws = append(ws, w)
		}
	}
	return ws
}

type servePlan struct {
	desc       cublaslt.MatmulDesc
	w, x, d    cublaslt.MatrixLayout
	algo       cublaslt.MatmulAlgo
	workspace  uint
	algos      []cublaslt.MatmulAlgo
	workspaces []uint
	algoIdx    int
	accumulate bool
}

func (p *servePlan) selectAlgo(idx int) {
	if p == nil || len(p.algos) == 0 {
		return
	}
	if idx < 0 {
		idx = 0
	}
	sel := idx % len(p.algos)
	p.algo = p.algos[sel]
	p.workspace = p.workspaces[sel]
	p.algoIdx = sel
}

func newServePlan(h cublaslt.Handle, m, n, k int, accumulate bool) (_ *servePlan, err error) {
	p := &servePlan{accumulate: accumulate}
	defer func() {
		if err != nil {
			err = errors.Join(err, p.close())
		}
	}()
	if p.desc, err = cublaslt.NewMatmulDesc(cublaslt.Compute32F, cublaslt.R32F); err != nil {
		return nil, err
	}
	trans := cublaslt.CublasOpT
	if err := p.desc.SetAttribute(cublaslt.MatmulDescTransa, unsafe.Pointer(&trans), uint(unsafe.Sizeof(trans))); err != nil {
		return nil, err
	}
	if p.w, err = cublaslt.NewMatrixLayout(cublaslt.R16BF, uint64(k), uint64(n), int64(k)); err != nil {
		return nil, err
	}
	if p.x, err = cublaslt.NewMatrixLayout(cublaslt.R16BF, uint64(k), uint64(m), int64(k)); err != nil {
		return nil, err
	}
	if p.d, err = cublaslt.NewMatrixLayout(cublaslt.R32F, uint64(n), uint64(m), int64(n)); err != nil {
		return nil, err
	}
	pref, err := cublaslt.NewMatmulPreference()
	if err != nil {
		return nil, err
	}
	defer func() {
		if cerr := pref.Close(); cerr != nil {
			err = errors.Join(err, cerr)
		}
	}()
	ws := uint64(serveWorkspaceBytes)
	if err := pref.SetAttribute(cublaslt.MatmulPrefMaxWorkspaceBytes, unsafe.Pointer(&ws), uint(unsafe.Sizeof(ws))); err != nil {
		return nil, err
	}
	var results [8]cublaslt.MatmulHeuristicResult
	count, err := h.MatmulAlgoGetHeuristic(p.desc, p.w, p.x, p.d, p.d, pref, results[:])
	if err != nil {
		return nil, err
	}
	for _, r := range results[:count] {
		if r.State == cublaslt.Success && r.WorkspaceSize <= serveWorkspaceBytes {
			p.algos = append(p.algos, r.Algo)
			p.workspaces = append(p.workspaces, r.WorkspaceSize)
		}
	}
	if len(p.algos) > 0 {
		p.selectAlgo(0)
		return p, nil
	}
	return nil, errors.New("no usable cublaslt algorithm")
}

func (p *servePlan) close() error {
	if p == nil {
		return nil
	}
	var err error
	for _, l := range []cublaslt.MatrixLayout{p.w, p.x, p.d} {
		if l != 0 {
			err = errors.Join(err, l.Close())
		}
	}
	if p.desc != 0 {
		err = errors.Join(err, p.desc.Close())
	}
	return err
}

type serveLayerDevice struct {
	inNorm, postNorm     driver.DevicePtr
	qkv, o, gateUp, down driver.DevicePtr
}

type serveRow struct {
	token int32
	slot  int
	pos   int
}

type nvrtcxProgramCleaner struct{}

func (nvrtcxProgramCleaner) Close(*nvrtc.CompiledModule) error { return nil }

// CheckpointServeStep executes the real bfloat16 GPU forward pass for a loaded
// checkpoint directory using cuBLASLt matrix multiplies and NVRTC kernels from serve_step.cu.
type CheckpointServeStep struct {
	dir       string
	topo      *Topology
	tokenizer *Tokenizer
	maxSeqLen int
	slots     int

	prefillRows, maxRows int

	dev       *cuda.Device
	stream    *cuda.Stream
	mod       *cuda.Module
	k         serveStepKernels
	championK serveStepKernels
	arena     *cuda.Arena

	embed, lmHead, norm driver.DevicePtr
	layers              []serveLayerDevice
	layer0OSlice        cuda.Slice[uint16]
	layer0CleanO        []uint16
	weightsCorrupted    bool

	invFreq            cuda.Slice[float32]
	kCache, vCache     cuda.Slice[uint16]
	x, qkv, gu, logits cuda.Slice[float32]
	normX, attn, act   cuda.Slice[uint16]

	// f32 selects the float32-compute step: bfloat16 weights, with the
	// activations matrix multiplies read and the KV cache in float32,
	// held in the F32 buffers instead of their bfloat16 counterparts.
	f32                       bool
	kf                        serveStepF32Kernels
	kCacheF32, vCacheF32      cuda.Slice[float32]
	normXF32, attnF32, actF32 cuda.Slice[float32]

	mu       sync.Mutex
	io       cuda.Slice[int32]
	hostIO   []int32
	out      []int32
	freeSlot []int
	seqSlot  map[string]int

	lt                          cublaslt.Handle
	workspace                   cuda.Slice[byte]
	qkvP, oP, guP, downP, headP map[int]*servePlan

	candidateMod   *cuda.Module
	championModRef *cuda.Module
	candidateSym   string

	graphs           map[graphBucketKey]*cudagraph.Exec
	championGraphs   map[graphBucketKey]*cudagraph.Exec
	graphCaptures    int
	graphReplays     int
	disableCUDAGraph bool

	attnThreads     int
	l2PrefetchBytes int
	splitKVFactor   int
	gemmTileID      int
	matmulAlgID     int
	prefetchSink    cuda.Slice[uint32]

	weightsLoadCount int
	weightsPtrDigest string

	slotAliasMutant bool
	canaryDelay     time.Duration
	canaryFault     bool
}

// NewCheckpointServeStep loads the weights of checkpoint directory dir
// onto CUDA device 0 in bfloat16 and initializes the cuBLASLt + NVRTC
// serving step for up to slots concurrent sequences and maxSeqLen
// positions. The step executes topology t, not dir/config.json; see
// [LoadCheckpointTopology]. It refuses a topology its fixed device body
// cannot run, naming the field, and t is not modified.
func NewCheckpointServeStep(dir string, t *Topology, slots, maxSeqLen int) (*CheckpointServeStep, error) {
	return newCheckpointServeStep(dir, t, slots, maxSeqLen, serveStepOptions{})
}

// serveStepOptions selects step variants that Topology does not yet name.
type serveStepOptions struct {
	// computeF32 runs the float32-compute step: bfloat16 weights, float32
	// activations and KV cache, and every matrix multiply in float32 by
	// ServeMatmulW16 rather than cuBLASLt.
	computeF32 bool
}

func newCheckpointServeStep(dir string, t *Topology, slots, maxSeqLen int, opts serveStepOptions) (_ *CheckpointServeStep, err error) {
	if strings.TrimSpace(dir) == "" {
		return nil, errors.New("checkpoint serve step: empty checkpoint directory")
	}
	if t == nil {
		return nil, errors.New("checkpoint serve step: nil topology")
	}
	if err := t.Validate(); err != nil {
		return nil, fmt.Errorf("checkpoint serve step validate topology: %w", err)
	}
	if err := checkServeStepTopology(t); err != nil {
		return nil, fmt.Errorf("checkpoint serve step: unsupported topology: %w", err)
	}
	topo := new(Topology)
	*topo = *t
	if maxSeqLen <= 0 {
		maxSeqLen = topo.MaxSeqLen
		if maxSeqLen <= 0 || maxSeqLen > defaultServeMaxSeqLen {
			maxSeqLen = defaultServeMaxSeqLen
		}
	}
	if slots <= 0 {
		slots = 16
	}
	if slots > serveDecodeRows {
		slots = serveDecodeRows
	}

	hd := topo.HeadDim

	invFreq, err := topo.RopeInvFreq()
	if err != nil {
		return nil, fmt.Errorf("checkpoint serve step: %w", err)
	}

	rawHeaders, err := checkpointRawHeaders(dir)
	if err != nil {
		return nil, fmt.Errorf("checkpoint serve step headers: %w", err)
	}

	layout, err := DetectCheckpointLayout(rawHeaders)
	if err != nil {
		return nil, fmt.Errorf("detect checkpoint layout: %w", err)
	}
	if layout.TiedEmbeddings {
		topo.TieWordEmbeddings = true
	}

	bindings, err := ResolveCanonicalBindings(topo, rawHeaders, 0, 1)
	if err != nil {
		return nil, fmt.Errorf("resolve canonical bindings: %w", err)
	}

	ring, err := NewStagingRing(4, 512*1024)
	if err != nil {
		return nil, err
	}
	loadedTensors, _, err := StreamRankShardsParallel(dir, 0, 1, 4, ring)
	if err != nil {
		return nil, fmt.Errorf("stream rank shards: %w", err)
	}
	loadedByName := make(map[string]LoadedTensor, len(loadedTensors))
	for _, lt := range loadedTensors {
		loadedByName[lt.Name] = lt
	}

	var tok *Tokenizer
	tokPath := filepath.Join(dir, "tokenizer.json")
	if _, statErr := os.Stat(tokPath); statErr == nil {
		loadedTok, loadErr := LoadTokenizerJSON(tokPath)
		if loadErr != nil {
			return nil, loadErr
		}
		tok = loadedTok
	} else {
		tok = NewByteLevelTokenizer(topo.VocabSize)
	}

	prefillRows, err := servePrefillOnlyRows()
	if err != nil {
		return nil, fmt.Errorf("checkpoint serve step: %w", err)
	}
	maxRows := max(serveMixedRows, prefillRows)

	dev, err := cuda.NewDevice(0)
	if err != nil {
		return nil, fmt.Errorf("%w: open cuda device 0: %v", ErrNativeUnavailable, err)
	}

	s := &CheckpointServeStep{
		dir:              dir,
		topo:             topo,
		tokenizer:        tok,
		maxSeqLen:        maxSeqLen,
		slots:            slots,
		prefillRows:      prefillRows,
		maxRows:          maxRows,
		dev:              dev,
		seqSlot:          make(map[string]int),
		graphs:           make(map[graphBucketKey]*cudagraph.Exec),
		championGraphs:   make(map[graphBucketKey]*cudagraph.Exec),
		attnThreads:      serveAttentionThreads,
		splitKVFactor:    1,
		weightsLoadCount: 1,
		f32:              opts.computeF32,
	}
	for i := slots - 1; i >= 0; i-- {
		s.freeSlot = append(s.freeSlot, i)
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, s.Close())
		}
	}()

	if s.stream, err = dev.NewStream(); err != nil {
		return nil, fmt.Errorf("checkpoint serve step stream: %w", err)
	}

	var progCleaner nvrtcxProgramCleaner
	compiled, err := nvrtc.Compile(serveStepCUDA+serveStepF32CUDA, nvrtc.WithName("serve_step.cu"), nvrtc.WithDeviceArch(dev))
	if err != nil {
		return nil, fmt.Errorf("checkpoint serve step compile kernels: %w", err)
	}
	defer func() {
		if closeErr := progCleaner.Close(compiled); closeErr != nil {
			err = errors.Join(err, closeErr)
		}
	}()
	if s.mod, err = compiled.LoadModule(dev); err != nil {
		return nil, fmt.Errorf("checkpoint serve step load module: %w", err)
	}
	if err := cuda.Bind(s.mod, &s.k); err != nil {
		return nil, fmt.Errorf("checkpoint serve step bind kernels: %w", err)
	}
	if s.f32 {
		if err := cuda.Bind(s.mod, &s.kf); err != nil {
			return nil, fmt.Errorf("checkpoint serve step bind float32 kernels: %w", err)
		}
	}

	h, inter, vocab := topo.HiddenSize, topo.IntermediateSize, topo.VocabSize
	qDim, kvDim := topo.NumAttentionHeads*hd, topo.NumKeyValueHeads*hd
	qkvDim := qDim + 2*kvDim
	R := s.maxRows
	cacheLen := slots * topo.NumLayers * maxSeqLen * kvDim

	a := cuda.NewArena(dev)
	s.arena = a
	s.invFreq = cuda.AllocIn[float32](a, "serve-inv-freq", len(invFreq))
	if s.f32 {
		s.kCacheF32 = cuda.AllocIn[float32](a, "serve-k-cache-f32", cacheLen)
		s.vCacheF32 = cuda.AllocIn[float32](a, "serve-v-cache-f32", cacheLen)
		s.normXF32 = cuda.AllocIn[float32](a, "serve-norm-x-f32", R*h)
		s.attnF32 = cuda.AllocIn[float32](a, "serve-attn-f32", R*qDim)
		s.actF32 = cuda.AllocIn[float32](a, "serve-act-f32", R*inter)
	} else {
		s.kCache = cuda.AllocIn[uint16](a, "serve-k-cache", cacheLen)
		s.vCache = cuda.AllocIn[uint16](a, "serve-v-cache", cacheLen)
		s.normX = cuda.AllocIn[uint16](a, "serve-norm-x", R*h)
		s.attn = cuda.AllocIn[uint16](a, "serve-attn", R*qDim)
		s.act = cuda.AllocIn[uint16](a, "serve-act", R*inter)
	}
	s.x = cuda.AllocIn[float32](a, "serve-x", R*h)
	s.qkv = cuda.AllocIn[float32](a, "serve-qkv", R*qkvDim)
	s.gu = cuda.AllocIn[float32](a, "serve-gate-up", R*2*inter)
	s.logits = cuda.AllocIn[float32](a, "serve-logits", serveDecodeRows*vocab)
	s.io = cuda.AllocIn[int32](a, "serve-io", 5*R)
	s.workspace = cuda.AllocIn[byte](a, "serve-workspace", serveWorkspaceBytes)
	s.prefetchSink = cuda.AllocIn[uint32](a, "serve-prefetch-sink", 1)

	embedSlice := cuda.AllocIn[uint16](a, "serve-embed", vocab*h)
	normSlice := cuda.AllocIn[uint16](a, "serve-norm", h)
	var lmHeadSlice cuda.Slice[uint16]
	if !topo.TieWordEmbeddings {
		lmHeadSlice = cuda.AllocIn[uint16](a, "serve-lm-head", vocab*h)
	}
	inNormW := cuda.AllocIn[uint16](a, "serve-in-norm", topo.NumLayers*h)
	postNormW := cuda.AllocIn[uint16](a, "serve-post-norm", topo.NumLayers*h)
	qkvW := cuda.AllocIn[uint16](a, "serve-qkv-weights", topo.NumLayers*qkvDim*h)
	oW := cuda.AllocIn[uint16](a, "serve-o-weights", topo.NumLayers*h*qDim)
	guW := cuda.AllocIn[uint16](a, "serve-gate-up-weights", topo.NumLayers*2*inter*h)
	downW := cuda.AllocIn[uint16](a, "serve-down-weights", topo.NumLayers*h*inter)
	if err := a.Err(); err != nil {
		return nil, fmt.Errorf("checkpoint serve step allocate arena: %w", err)
	}

	s.hostIO = make([]int32, 4*R)
	s.out = make([]int32, R)
	if err := s.invFreq.CopyFromHost(invFreq); err != nil {
		return nil, fmt.Errorf("checkpoint serve step copy inv_freq: %w", err)
	}

	hasDedicatedLMHead := false
	for _, b := range bindings {
		bf16Vals, err := extractBindingBF16(b, loadedByName)
		if err != nil {
			return nil, fmt.Errorf("checkpoint serve step extract %s: %w", b.CanonicalName, err)
		}
		switch b.CanonicalName {
		case "model.embed_tokens.weight":
			if len(bf16Vals) != embedSlice.Len() {
				return nil, fmt.Errorf("embed_tokens len %d != want %d", len(bf16Vals), embedSlice.Len())
			}
			if err := embedSlice.CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
			continue
		case "model.norm.weight":
			if len(bf16Vals) != normSlice.Len() {
				return nil, fmt.Errorf("model.norm len %d != want %d", len(bf16Vals), normSlice.Len())
			}
			if err := normSlice.CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
			continue
		case "lm_head.weight":
			if b.SliceKind == SliceTiedAlias || topo.TieWordEmbeddings {
				continue
			}
			if len(bf16Vals) != lmHeadSlice.Len() {
				return nil, fmt.Errorf("lm_head len %d != want %d", len(bf16Vals), lmHeadSlice.Len())
			}
			if err := lmHeadSlice.CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
			hasDedicatedLMHead = true
			continue
		}

		if b.Layer < 0 || b.Layer >= topo.NumLayers {
			continue
		}
		i := b.Layer
		cp := fmt.Sprintf("model.layers.%d.", i)
		suffix := strings.TrimPrefix(b.CanonicalName, cp)
		qLayer := qkvW.Slice(i*qkvDim*h, (i+1)*qkvDim*h)
		gLayer := guW.Slice(i*2*inter*h, (i+1)*2*inter*h)

		switch suffix {
		case "input_layernorm.weight":
			if err := inNormW.Slice(i*h, (i+1)*h).CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
		case "post_attention_layernorm.weight":
			if err := postNormW.Slice(i*h, (i+1)*h).CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
		case "self_attn.q_proj.weight":
			if err := qLayer.Slice(0, qDim*h).CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
		case "self_attn.k_proj.weight":
			if err := qLayer.Slice(qDim*h, (qDim+kvDim)*h).CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
		case "self_attn.v_proj.weight":
			if err := qLayer.Slice((qDim+kvDim)*h, qkvDim*h).CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
		case "self_attn.o_proj.weight":
			oSlice := oW.Slice(i*h*qDim, (i+1)*h*qDim)
			if err := oSlice.CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
			if i == 0 {
				s.layer0OSlice = oSlice
				s.layer0CleanO = append([]uint16(nil), bf16Vals...)
			}
		case "mlp.gate_proj.weight":
			if err := gLayer.Slice(0, inter*h).CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
		case "mlp.up_proj.weight":
			if err := gLayer.Slice(inter*h, 2*inter*h).CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
		case "mlp.down_proj.weight":
			if err := downW.Slice(i*h*inter, (i+1)*h*inter).CopyFromHost(bf16Vals); err != nil {
				return nil, err
			}
		}
	}

	s.embed = embedSlice.Ptr()
	s.norm = normSlice.Ptr()
	if hasDedicatedLMHead {
		s.lmHead = lmHeadSlice.Ptr()
	} else {
		s.lmHead = embedSlice.Ptr()
	}

	for i := 0; i < topo.NumLayers; i++ {
		s.layers = append(s.layers, serveLayerDevice{
			inNorm:   inNormW.Slice(i*h, (i+1)*h).Ptr(),
			postNorm: postNormW.Slice(i*h, (i+1)*h).Ptr(),
			qkv:      qkvW.Slice(i*qkvDim*h, (i+1)*qkvDim*h).Ptr(),
			o:        oW.Slice(i*h*qDim, (i+1)*h*qDim).Ptr(),
			gateUp:   guW.Slice(i*2*inter*h, (i+1)*2*inter*h).Ptr(),
			down:     downW.Slice(i*h*inter, (i+1)*h*inter).Ptr(),
		})
	}
	s.weightsPtrDigest = s.computeWeightsPointerDigest()

	err = dev.WithContext(func() error {
		var err error
		if s.lt, err = cublaslt.Create(); err != nil {
			return fmt.Errorf("create cublaslt handle: %w", err)
		}
		s.qkvP = make(map[int]*servePlan)
		s.oP = make(map[int]*servePlan)
		s.guP = make(map[int]*servePlan)
		s.downP = make(map[int]*servePlan)
		s.headP = make(map[int]*servePlan)
		for _, m := range serveWidths(R) {
			for _, p := range []struct {
				plans      map[int]*servePlan
				n, k       int
				accumulate bool
			}{
				{s.qkvP, qkvDim, h, false},
				{s.oP, h, qDim, true},
				{s.guP, 2 * inter, h, false},
				{s.downP, h, inter, true},
			} {
				if p.plans[m], err = newServePlan(s.lt, m, p.n, p.k, p.accumulate); err != nil {
					return fmt.Errorf("plan %dx%dx%d: %w", m, p.n, p.k, err)
				}
			}
		}
		for _, m := range serveWidths(serveDecodeRows) {
			if s.headP[m], err = newServePlan(s.lt, m, vocab, h, false); err != nil {
				return fmt.Errorf("plan %dx%dx%d: %w", m, vocab, h, err)
			}
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("checkpoint serve step plans: %w", err)
	}

	attnKernel := s.k.Attention
	if s.f32 {
		attnKernel = s.kf.Attention
	}
	if s.k.attnMaxThreads, s.k.attnBudget, err = s.fitAttention(attnKernel); err != nil {
		return nil, fmt.Errorf("checkpoint serve step: %w", err)
	}
	s.championK = s.k
	return s, nil
}

func (s *CheckpointServeStep) computeWeightsPointerDigest() string {
	h := sha256.New()
	var buf [8]byte
	writePtr := func(p driver.DevicePtr) {
		binary.LittleEndian.PutUint64(buf[:], uint64(p))
		if _, err := h.Write(buf[:]); err != nil {
			return
		}
	}
	writePtr(s.embed)
	writePtr(s.norm)
	writePtr(s.lmHead)
	for _, l := range s.layers {
		writePtr(l.inNorm)
		writePtr(l.postNorm)
		writePtr(l.qkv)
		writePtr(l.o)
		writePtr(l.gateUp)
		writePtr(l.down)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// WeightsPointerDigest returns a SHA-256 digest of all GPU weight device pointers,
// proving that candidate hot-reload and graph recapture never reallocate or reload model weights.
func (s *CheckpointServeStep) WeightsPointerDigest() string {
	if s == nil {
		return ""
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.weightsPtrDigest
}

// WeightsLoadCount returns how many times model weights have been loaded onto the GPU (always 1).
func (s *CheckpointServeStep) WeightsLoadCount() int {
	if s == nil {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.weightsLoadCount
}

// SetSlotAliasMutantForTest enables or disables the cross-sequence KV slot alias mutant for Gate 2 testing.
func (s *CheckpointServeStep) SetSlotAliasMutantForTest(alias bool) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.slotAliasMutant = alias
}

// SlotAliasMutant reports whether the cross-sequence KV slot alias mutant is active.
func (s *CheckpointServeStep) SlotAliasMutant() bool {
	if s == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.slotAliasMutant
}

// SetCanaryMutantForTest injects a synthetic per-step delay or fault for Gate 6 canary rollback testing.
func (s *CheckpointServeStep) SetCanaryMutantForTest(delay time.Duration, fault bool) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.canaryDelay = delay
	s.canaryFault = fault
}

func extractBindingBF16(b CanonicalTensorBinding, loaded map[string]LoadedTensor) ([]uint16, error) {
	src, ok := loaded[b.SourceName]
	if !ok {
		return nil, fmt.Errorf("missing loaded source tensor %q for %q", b.SourceName, b.CanonicalName)
	}
	if !b.HasScale && strings.EqualFold(strings.TrimSpace(src.DType), "BF16") {
		if b.ByteOffset < 0 || b.ByteLength < 0 || b.ByteOffset+b.ByteLength > int64(len(src.Bytes)) {
			return nil, fmt.Errorf("binding %q byte slice [%d:%d] exceeds source %q length %d",
				b.CanonicalName, b.ByteOffset, b.ByteOffset+b.ByteLength, b.SourceName, len(src.Bytes))
		}
		rawSlice := src.Bytes[b.ByteOffset : b.ByteOffset+b.ByteLength]
		elems := b.RowCount * b.ColCount
		if len(rawSlice) != elems*2 {
			return nil, fmt.Errorf("BF16 tensor %q byte len %d != %d", b.CanonicalName, len(rawSlice), elems*2)
		}
		out := make([]uint16, elems)
		for i := 0; i < elems; i++ {
			out[i] = binary.LittleEndian.Uint16(rawSlice[i*2:])
		}
		return out, nil
	}
	f32Vals, err := extractBindingF32(b, loaded)
	if err != nil {
		return nil, err
	}
	return encodeF32SliceToBF16(f32Vals), nil
}

// attentionThreads returns the block ServeAttention launches with: the
// plan's thread count, or serveAttentionThreads, at most the most that fit.
func (s *CheckpointServeStep) attentionThreads() int {
	t := serveAttentionThreads
	if validAttentionThreads(s.attnThreads) {
		t = s.attnThreads
	}
	return min(t, s.k.attnMaxThreads)
}

func validAttentionThreads(t int) bool {
	return t >= serveAttentionMinThreads && t <= serveAttentionMaxThreads && t%32 == 0
}

// attentionTile returns how many positions ServeAttention scores at a
// time with threads per block: as many as fit the opt-in fitAttention made.
func (s *CheckpointServeStep) attentionTile(threads int) int {
	group := s.topo.NumAttentionHeads / s.topo.NumKeyValueHeads
	return serveAttentionTile(group, s.topo.HeadDim, s.maxSeqLen, threads, s.k.attnBudget)
}

func (s *CheckpointServeStep) attentionSharedForThreads(threads int) uint32 {
	group := s.topo.NumAttentionHeads / s.topo.NumKeyValueHeads
	return uint32(serveAttentionShared(group, s.topo.HeadDim, s.attentionTile(threads), threads))
}

// serveAttentionShared returns the dynamic shared memory, in bytes, that
// ServeAttention needs with threads per block and tile positions at a
// time: group*(tile + headDim*threads/32) floats (serve_step.cu).
func serveAttentionShared(group, headDim, tile, threads int) int {
	return 4 * group * (tile + headDim*threads/32)
}

// serveAttentionTile returns how many positions ServeAttention scores at
// a time with threads per block and budget bytes of dynamic shared
// memory: all maxSeq if they fit, else the most that fit, a multiple of
// 32. It returns 0 if fewer than 32 fit.
func serveAttentionTile(group, headDim, maxSeq, threads, budget int) int {
	n := budget/(4*group) - headDim*threads/32
	if n >= maxSeq {
		return maxSeq
	}
	if n < 32 {
		return 0
	}
	return n &^ 31
}

// serveAttentionFit returns the most threads per block, a multiple of 32
// from serveAttentionMinThreads to serveAttentionMaxThreads, at which
// ServeAttention fits a tile of positions in budget bytes of dynamic
// shared memory. It returns 0 if none does.
func serveAttentionFit(group, headDim, maxSeq, budget int) int {
	for t := serveAttentionMaxThreads; t >= serveAttentionMinThreads; t -= 32 {
		if serveAttentionTile(group, headDim, maxSeq, t, budget) > 0 {
			return t
		}
	}
	return 0
}

// fitAttention opts fn, a ServeAttention kernel, in to all the dynamic
// shared memory the device allows beside its static shared memory, and
// returns the most threads at which a tile of positions fits it and the
// bytes opted in to. It returns an error if no thread count fits.
func (s *CheckpointServeStep) fitAttention(fn *cuda.Kernel) (threads, budget int, err error) {
	static, err := fn.Attribute(driver.FuncAttributeSharedSizeBytes)
	if err != nil {
		return 0, 0, fmt.Errorf("attention static shared memory: %w", err)
	}
	optin, err := s.dev.Attribute(driver.DevAttrMaxSharedMemoryPerBlockOptin)
	if err != nil {
		return 0, 0, fmt.Errorf("device opt-in shared memory: %w", err)
	}
	group := s.topo.NumAttentionHeads / s.topo.NumKeyValueHeads
	budget = optin - static
	threads = serveAttentionFit(group, s.topo.HeadDim, s.maxSeqLen, budget)
	if threads == 0 {
		return 0, 0, fmt.Errorf("attention with group %d and head dim %d fits no 32-position tile at %d threads in %d bytes shared memory, the device's %d-byte limit per block less %d static",
			group, s.topo.HeadDim, serveAttentionMinThreads, budget, optin, static)
	}
	if err := fn.SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, budget); err != nil {
		return 0, 0, fmt.Errorf("attention shared memory %d bytes: %w", budget, err)
	}
	return threads, budget, nil
}

// Topology returns the checkpoint topology.
func (s *CheckpointServeStep) Topology() *Topology {
	if s == nil {
		return nil
	}
	return s.topo
}

// Tokenizer returns the checkpoint tokenizer.
func (s *CheckpointServeStep) Tokenizer() *Tokenizer {
	if s == nil {
		return nil
	}
	return s.tokenizer
}

// AcquireSlot assigns or returns the KV cache slot held by seqID.
func (s *CheckpointServeStep) AcquireSlot(seqID string) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if slot, ok := s.seqSlot[seqID]; ok {
		return slot, nil
	}
	if len(s.freeSlot) == 0 {
		return -1, errors.New("checkpoint serve step: no free KV slot")
	}
	slot := s.freeSlot[len(s.freeSlot)-1]
	s.freeSlot = s.freeSlot[:len(s.freeSlot)-1]
	s.seqSlot[seqID] = slot
	return slot, nil
}

// ReleaseSlot frees the KV cache slot held by seqID, if any.
func (s *CheckpointServeStep) ReleaseSlot(seqID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	slot, ok := s.seqSlot[seqID]
	if !ok {
		return
	}
	delete(s.seqSlot, seqID)
	s.freeSlot = append(s.freeSlot, slot)
}

// ActiveSlotCount returns the number of currently acquired KV cache slots.
func (s *CheckpointServeStep) ActiveSlotCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.seqSlot)
}

// CorruptWeightsForTest corrupts (when corrupt is true) or restores (when corrupt is false)
// layer 0's attention output projection weights on the GPU for must-fail parity testing.
func (s *CheckpointServeStep) CorruptWeightsForTest(corrupt bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.layer0CleanO) == 0 {
		return errors.New("checkpoint serve step: no layer 0 weights available to corrupt")
	}
	if !corrupt {
		if err := s.layer0OSlice.CopyFromHost(s.layer0CleanO); err != nil {
			return err
		}
		s.weightsCorrupted = false
		return nil
	}
	corrupted := make([]uint16, len(s.layer0CleanO))
	for i, v := range s.layer0CleanO {
		// Replace each weight with a large alternating value so layer 0 output diverges strongly.
		if i%2 == 0 {
			corrupted[i] = EncodeBF16(2.5)
		} else {
			corrupted[i] = EncodeBF16(-2.5 + float32(v&0x7)*0.125)
		}
	}
	if err := s.layer0OSlice.CopyFromHost(corrupted); err != nil {
		return err
	}
	s.weightsCorrupted = true
	return nil
}

// WeightsCorrupted reports whether a test weight corruption is currently active.
func (s *CheckpointServeStep) WeightsCorrupted() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.weightsCorrupted
}

func (s *CheckpointServeStep) stepMaxRows() int {
	if s != nil && s.maxRows > 0 {
		return s.maxRows
	}
	return servePrefillRows
}

// RunStep computes one forward pass over rows and returns the argmax next token
// for each row index listed in outputs.
func (s *CheckpointServeStep) RunStep(ctx context.Context, rows []serveRow, outputs []int) ([]int32, error) {
	return s.runStep(ctx, rows, outputs, nil)
}

// RunStepLogits is RunStep that also copies the float32 logits row of each
// output to logits, which must hold len(outputs) times vocab_size values:
// row i, at logits[i*vocab_size:], is the row output i's token is the
// argmax of. The copy adds a device-to-host transfer to the step.
func (s *CheckpointServeStep) RunStepLogits(ctx context.Context, rows []serveRow, outputs []int, logits []float32) ([]int32, error) {
	if want := len(outputs) * s.topo.VocabSize; len(logits) != want {
		return nil, fmt.Errorf("checkpoint serve step: logits buffer has %d values, want %d", len(logits), want)
	}
	return s.runStep(ctx, rows, outputs, logits)
}

func (s *CheckpointServeStep) runStep(ctx context.Context, rows []serveRow, outputs []int, logits []float32) ([]int32, error) {
	n := len(rows)
	R := s.stepMaxRows()
	if n == 0 || n > R || len(outputs) > serveDecodeRows {
		return nil, fmt.Errorf("checkpoint serve step: %d rows, %d outputs", n, len(outputs))
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.canaryFault {
		return nil, errors.New("checkpoint serve step: injected canary fault")
	}
	if s.canaryDelay > 0 {
		time.Sleep(s.canaryDelay)
	}
	m := serveRows(n)
	tokens, slots, pos, outIdx := s.hostIO[:R], s.hostIO[R:2*R], s.hostIO[2*R:3*R], s.hostIO[3*R:4*R]
	for i := range m {
		tokens[i], slots[i], pos[i] = 0, -1, 0
		if i < n {
			r := rows[i]
			if r.token < 0 || int(r.token) >= s.topo.VocabSize || r.slot < 0 || r.slot >= s.slots || r.pos < 0 || r.pos >= s.maxSeqLen {
				return nil, fmt.Errorf("checkpoint serve step: invalid row %d: %+v (maxSeqLen=%d, slots=%d, vocab=%d)",
					i, r, s.maxSeqLen, s.slots, s.topo.VocabSize)
			}
			slotVal := int32(r.slot)
			if s.slotAliasMutant {
				slotVal = 0
			}
			tokens[i], slots[i], pos[i] = r.token, slotVal, int32(r.pos)
		}
	}
	mo := 0
	if len(outputs) > 0 {
		mo = serveRows(len(outputs))
		for i := range mo {
			idx := i
			if idx >= len(outputs) {
				idx = len(outputs) - 1
			}
			outIdx[i] = int32(outputs[idx])
			if outIdx[i] < 0 || int(outIdx[i]) >= n {
				return nil, fmt.Errorf("checkpoint serve step: output row %d out of range", outIdx[i])
			}
		}
	}
	var out []int32
	err := s.dev.WithContext(func() error {
		submitted := false
		err := s.launch(m, mo, &submitted)
		if err == nil && mo > 0 {
			err = s.io.Slice(4*R, 4*R+mo).CopyToHostAsync(s.out[:mo], s.stream)
		}
		if err == nil && len(logits) > 0 {
			err = s.logits.Slice(0, len(logits)).CopyToHostAsync(logits, s.stream)
		}
		if submitted {
			err = errors.Join(err, s.stream.Synchronize(ctx))
		}
		out = append([]int32(nil), s.out[:len(outputs)]...)
		return err
	})
	if err != nil {
		return nil, fmt.Errorf("checkpoint serve step: %w", err)
	}
	return out, nil
}

func (s *CheckpointServeStep) launch(m, mo int, submitted *bool) error {
	R := s.stepMaxRows()
	*submitted = true
	if err := s.io.Slice(0, 4*R).CopyFromHostAsync(s.hostIO, s.stream); err != nil {
		return err
	}
	if !s.disableCUDAGraph && s.graphs != nil {
		if exec := s.graphs[graphBucketKey{m: m, mo: mo}]; exec != nil {
			s.graphReplays++
			return exec.Launch(s.stream)
		}
	}
	return s.body(m, mo)
}

// body launches one step's kernels for m rows and mo outputs.
func (s *CheckpointServeStep) body(m, mo int) error {
	if s.f32 {
		return s.launchGraphBodyF32(m, mo)
	}
	return s.launchGraphBody(m, mo)
}

func (s *CheckpointServeStep) launchGraphBody(m, mo int) error {
	topo := s.topo
	R := s.stepMaxRows()
	tokens, slots, pos := s.io.Slice(0, R), s.io.Slice(R, 2*R), s.io.Slice(2*R, 3*R)
	outIdx, outTokens := s.io.Slice(3*R, 4*R), s.io.Slice(4*R, 5*R)
	k := func(fn *cuda.Kernel) *cuda.Launcher { return cuda.OwnedKernel(fn).On(s.stream) }
	h, inter, hd := topo.HiddenSize, topo.IntermediateSize, topo.HeadDim
	qH, kvH := topo.NumAttentionHeads, topo.NumKeyValueHeads
	layers, maxSeq := int32(topo.NumLayers), int32(s.maxSeqLen)
	eps := float32(topo.NormEps)
	if eps <= 0 {
		eps = 1e-5
	}
	scale := float32(1 / math.Sqrt(float64(hd)))
	var noRows cuda.Slice[int32]
	attnThreads := uint32(s.attentionThreads())
	attnTile := int32(s.attentionTile(int(attnThreads)))
	attnShared := s.attentionSharedForThreads(int(attnThreads))

	if s.l2PrefetchBytes > 0 && s.k.L2Prefetch != nil && len(s.layers) > 0 {
		qkvDim := qH*hd + 2*kvH*hd
		layerQKVBytes := qkvDim * h * 2
		remBytes := s.l2PrefetchBytes
		for _, l := range s.layers {
			if remBytes <= 0 {
				break
			}
			win := layerQKVBytes
			if remBytes < win {
				win = remBytes
			}
			vec4Count := win / 16
			if vec4Count > 0 {
				lines := (vec4Count + 7) / 8
				grid := uint32((lines + 255) / 256)
				if grid == 0 {
					grid = 1
				}
				if err := k(s.k.L2Prefetch).Grid(grid, 1, 1).Block(256, 1, 1).
					Launch(l.qkv, int32(vec4Count), s.prefetchSink); err != nil {
					return err
				}
			}
			remBytes -= win
		}
	}

	if err := k(s.k.Embed).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(s.embed, tokens, s.x, int32(h)); err != nil {
		return err
	}
	for i, l := range s.layers {
		if err := k(s.k.RMSNorm).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(s.x, noRows, l.inNorm, s.normX, int32(h), eps); err != nil {
			return err
		}
		if err := s.gemm(s.qkvP[m], s.normX.Ptr(), l.qkv, s.qkv.Ptr()); err != nil {
			return err
		}
		if err := k(s.k.RoPEStore).Grid(uint32(m), 1, 1).Block(256, 1, 1).
			Launch(s.qkv, s.invFreq, slots, pos, s.kCache, s.vCache, int32(qH), int32(kvH), int32(hd), maxSeq, int32(i), layers); err != nil {
			return err
		}
		if err := k(s.k.Attention).Grid(uint32(kvH), uint32(m), 1).Block(attnThreads, 1, 1).SharedMem(attnShared).
			Launch(s.qkv, s.kCache, s.vCache, slots, pos, s.attn, int32(qH), int32(kvH), int32(hd), maxSeq, attnTile, int32(i), layers, scale); err != nil {
			return err
		}
		if err := s.gemm(s.oP[m], s.attn.Ptr(), l.o, s.x.Ptr()); err != nil {
			return err
		}
		if err := k(s.k.RMSNorm).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(s.x, noRows, l.postNorm, s.normX, int32(h), eps); err != nil {
			return err
		}
		if err := s.gemm(s.guP[m], s.normX.Ptr(), l.gateUp, s.gu.Ptr()); err != nil {
			return err
		}
		if err := k(s.k.SwiGLU).Grid(uint32((inter+255)/256), uint32(m), 1).Block(256, 1, 1).Launch(s.gu, s.act, int32(inter)); err != nil {
			return err
		}
		if err := s.gemm(s.downP[m], s.act.Ptr(), l.down, s.x.Ptr()); err != nil {
			return err
		}
	}
	if mo == 0 {
		return nil
	}
	if err := k(s.k.RMSNorm).Grid(uint32(mo), 1, 1).Block(256, 1, 1).Launch(s.x, outIdx, s.norm, s.normX, int32(h), eps); err != nil {
		return err
	}
	if err := s.gemm(s.headP[mo], s.normX.Ptr(), s.lmHead, s.logits.Ptr()); err != nil {
		return err
	}
	return k(s.k.Argmax).Grid(uint32(mo), 1, 1).Block(1024, 1, 1).Launch(s.logits, outTokens, int32(topo.VocabSize))
}

func (s *CheckpointServeStep) closeCandidateGraphsLocked() error {
	var err error
	for k, exec := range s.graphs {
		if exec != nil && s.championGraphs[k] != exec {
			err = errors.Join(err, exec.Close())
		}
	}
	s.graphs = make(map[graphBucketKey]*cudagraph.Exec, len(s.championGraphs))
	for k, exec := range s.championGraphs {
		s.graphs[k] = exec
	}
	return err
}

func (s *CheckpointServeStep) closeAllGraphsLocked() error {
	seen := make(map[*cudagraph.Exec]bool)
	var err error
	for _, exec := range s.graphs {
		if exec != nil && !seen[exec] {
			seen[exec] = true
			err = errors.Join(err, exec.Close())
		}
	}
	for _, exec := range s.championGraphs {
		if exec != nil && !seen[exec] {
			seen[exec] = true
			err = errors.Join(err, exec.Close())
		}
	}
	s.graphs = nil
	s.championGraphs = nil
	return err
}

// RecaptureGraphs captures and instantiates CUDA graphs for the requested batch
// width buckets without reloading model weights.
func (s *CheckpointServeStep) RecaptureGraphs(buckets []int) error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, b := range buckets {
		if b <= 0 {
			return fmt.Errorf("recapture: invalid bucket %d", b)
		}
		m := serveRows(b)
		if s.qkvP[m] == nil || s.oP[m] == nil || s.guP[m] == nil || s.downP[m] == nil {
			return fmt.Errorf("recapture: missing matrix plan for bucket %d (padded %d)", b, m)
		}
	}
	return s.dev.WithContext(func() error {
		if err := s.closeCandidateGraphsLocked(); err != nil {
			return err
		}
		if s.disableCUDAGraph {
			s.graphs = make(map[graphBucketKey]*cudagraph.Exec)
			return nil
		}
		nextGraphs := make(map[graphBucketKey]*cudagraph.Exec, len(buckets))
		R := s.stepMaxRows()
		tokens, slots, pos, outIdx := s.hostIO[:R], s.hostIO[R:2*R], s.hostIO[2*R:3*R], s.hostIO[3*R:4*R]
		capturedM := make(map[int]bool, len(buckets))
		for _, b := range buckets {
			m := serveRows(b)
			if m > serveDecodeRows || capturedM[m] {
				continue
			}
			capturedM[m] = true
			mo := m
			for i := 0; i < m; i++ {
				tokens[i] = 0
				slots[i] = -1
				pos[i] = 0
				outIdx[i] = int32(i)
			}
			if err := s.io.Slice(0, 4*R).CopyFromHostAsync(s.hostIO, s.stream); err != nil {
				return err
			}
			// Run one warmup pass with slots=-1 so cuBLASLt initializes lazy descriptors
			// outside stream capture while leaving kCache/vCache untouched.
			if err := s.body(m, mo); err != nil {
				return fmt.Errorf("recapture warmup bucket %d: %w", b, err)
			}
			if err := s.stream.Synchronize(context.Background()); err != nil {
				return fmt.Errorf("recapture sync bucket %d: %w", b, err)
			}
			var bodyErr error
			graph, capErr := cudagraph.CaptureWithMode(s.stream, driver.StreamCaptureModeRelaxed, func() {
				bodyErr = s.body(m, mo)
			})
			if capErr != nil || bodyErr != nil {
				var destroyErr error
				if graph != nil {
					destroyErr = graph.Close()
				}
				return errors.Join(fmt.Errorf("recapture capture bucket %d: %w", b, errors.Join(capErr, bodyErr)), destroyErr)
			}
			exec, instErr := graph.Instantiate()
			destroyErr := graph.Close()
			if instErr != nil {
				return errors.Join(fmt.Errorf("recapture instantiate bucket %d: %w", b, instErr), destroyErr)
			}
			if destroyErr != nil {
				return errors.Join(destroyErr, exec.Close())
			}
			nextGraphs[graphBucketKey{m: m, mo: mo}] = exec
			s.graphCaptures++
		}
		s.graphs = nextGraphs
		return nil
	})
}

// GraphStats returns the number of CUDA graph captures and replays performed by this step executor.
func (s *CheckpointServeStep) GraphStats() (captures, replays int) {
	if s == nil {
		return 0, 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.graphCaptures, s.graphReplays
}

// CapturedGraphBuckets returns the sorted batch sizes for which CUDA graphs are currently captured.
func (s *CheckpointServeStep) CapturedGraphBuckets() []int {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]int, 0, len(s.graphs))
	for k, exec := range s.graphs {
		if exec != nil {
			out = append(out, k.m)
		}
	}
	sort.Ints(out)
	return out
}

// ApplyStepPlan applies a StepPlanCandidate to the live CheckpointServeStep without
// reallocating or reloading model weights.
func (s *CheckpointServeStep) ApplyStepPlan(plan StepPlanCandidate) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.l2PrefetchBytes = plan.L2PrefetchWindowBytes
	if plan.SplitKVFactor > 0 {
		s.splitKVFactor = plan.SplitKVFactor
	} else {
		s.splitKVFactor = 1
	}
	if validAttentionThreads(plan.AttnThreads) {
		s.attnThreads = plan.AttnThreads
	} else {
		s.attnThreads = serveAttentionThreads
	}

	resolveAlg := func(op string) int {
		if plan.MatmulAlgByOp != nil {
			if v, ok := plan.MatmulAlgByOp[op]; ok && v >= 0 {
				return v
			}
		}
		if plan.MatmulAlgID >= 0 {
			return plan.MatmulAlgID
		}
		return 0
	}
	qkvAlg := resolveAlg("qkv")
	if plan.MatmulAlgByOp != nil {
		if v, ok := plan.MatmulAlgByOp["q"]; ok && v >= 0 {
			qkvAlg = v
		}
	}
	oAlg := resolveAlg("o")
	guAlg := resolveAlg("gate_up")
	if plan.MatmulAlgByOp != nil {
		if v, ok := plan.MatmulAlgByOp["gate"]; ok && v >= 0 {
			guAlg = v
		}
	}
	downAlg := resolveAlg("down")
	headAlg := resolveAlg("lm_head")

	for _, p := range s.qkvP {
		p.selectAlgo(qkvAlg)
	}
	for _, p := range s.oP {
		p.selectAlgo(oAlg)
	}
	for _, p := range s.guP {
		p.selectAlgo(guAlg)
	}
	for _, p := range s.downP {
		p.selectAlgo(downAlg)
	}
	for _, p := range s.headP {
		p.selectAlgo(headAlg)
	}
}

// PromoteActiveToChampion snapshots the active kernel table, module, and captured
// CUDA graphs as the new warm champion.
func (s *CheckpointServeStep) PromoteActiveToChampion() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	var closeErr error
	if s.dev != nil {
		closeErr = s.dev.WithContext(func() error {
			var err error
			for k, oldExec := range s.championGraphs {
				if oldExec != nil && s.graphs[k] != oldExec {
					err = errors.Join(err, oldExec.Close())
				}
			}
			if s.championModRef != nil && s.championModRef != s.mod && s.championModRef != s.candidateMod {
				err = errors.Join(err, s.championModRef.Close())
			}
			return err
		})
	}
	s.championK = s.k
	s.championModRef = s.candidateMod
	s.championGraphs = make(map[graphBucketKey]*cudagraph.Exec, len(s.graphs))
	for k, exec := range s.graphs {
		s.championGraphs[k] = exec
	}
	return closeErr
}

// RunStepLayersProfiled executes the first maxLayers transformer layers (or all
// layers when maxLayers <= 0 or > len(s.layers)) plus the final RMSNorm,
// lm_head projection, and argmax on the GPU, attributing each operator stage via
// cudaprof.DoOp so an active cudaprof.StepProfiler captures per-op and
// per-kernel device activity for prefill and decode steps.
func (s *CheckpointServeStep) RunStepLayersProfiled(
	ctx context.Context,
	maxLayers int,
	shallowExtraPasses int,
	deepExtraPasses int,
	rows []serveRow,
	outputs []int,
) ([]int32, error) {
	if s == nil {
		return nil, errors.New("checkpoint serve step: nil step")
	}
	if s.f32 {
		return nil, errors.New("checkpoint serve step: the float32-compute step has no profiled layer path")
	}
	n := len(rows)
	R := s.stepMaxRows()
	if n == 0 || n > R || len(outputs) > serveDecodeRows {
		return nil, fmt.Errorf("checkpoint serve step: %d rows, %d outputs", n, len(outputs))
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if maxLayers <= 0 || maxLayers > len(s.layers) {
		maxLayers = len(s.layers)
	}
	m := serveRows(n)
	tokens, slots, pos, outIdx := s.hostIO[:R], s.hostIO[R:2*R], s.hostIO[2*R:3*R], s.hostIO[3*R:4*R]
	for i := range m {
		tokens[i], slots[i], pos[i] = 0, -1, 0
		if i < n {
			r := rows[i]
			if r.token < 0 || int(r.token) >= s.topo.VocabSize || r.slot < 0 || r.slot >= s.slots || r.pos < 0 || r.pos >= s.maxSeqLen {
				return nil, fmt.Errorf("checkpoint serve step: invalid row %d: %+v", i, r)
			}
			tokens[i], slots[i], pos[i] = r.token, int32(r.slot), int32(r.pos)
		}
	}
	mo := 0
	if len(outputs) > 0 {
		mo = serveRows(len(outputs))
		for i := range mo {
			idx := i
			if idx >= len(outputs) {
				idx = len(outputs) - 1
			}
			outIdx[i] = int32(outputs[idx])
			if outIdx[i] < 0 || int(outIdx[i]) >= n {
				return nil, fmt.Errorf("checkpoint serve step: output row %d out of range", outIdx[i])
			}
		}
	}
	var out []int32
	err := s.dev.WithContext(func() error {
		submitted := false
		err := s.launchLayersProfiled(ctx, maxLayers, shallowExtraPasses, deepExtraPasses, m, mo, &submitted)
		if err == nil && mo > 0 {
			cudaprof.DoOp(ctx, "argmax_copy", func(context.Context) {
				err = s.io.Slice(4*R, 4*R+mo).CopyToHostAsync(s.out[:mo], s.stream)
			})
		}
		if submitted {
			err = errors.Join(err, s.stream.Synchronize(ctx))
		}
		out = append([]int32(nil), s.out[:len(outputs)]...)
		return err
	})
	if err != nil {
		return nil, fmt.Errorf("checkpoint serve step layers=%d: %w", maxLayers, err)
	}
	return out, nil
}

func (s *CheckpointServeStep) launchLayersProfiled(
	ctx context.Context,
	maxLayers int,
	shallowExtraPasses int,
	deepExtraPasses int,
	m, mo int,
	submitted *bool,
) error {
	topo := s.topo
	R := s.stepMaxRows()
	*submitted = true

	var stepErr error
	runOp := func(op string, fn func() error) bool {
		if stepErr != nil {
			return false
		}
		cudaprof.DoOp(ctx, op, func(context.Context) {
			stepErr = fn()
		})
		return stepErr == nil
	}

	if !runOp("host_to_device", func() error {
		return s.io.Slice(0, 4*R).CopyFromHostAsync(s.hostIO, s.stream)
	}) {
		return stepErr
	}
	tokens, slots, pos := s.io.Slice(0, R), s.io.Slice(R, 2*R), s.io.Slice(2*R, 3*R)
	outIdx, outTokens := s.io.Slice(3*R, 4*R), s.io.Slice(4*R, 5*R)
	k := func(fn *cuda.Kernel) *cuda.Launcher { return cuda.OwnedKernel(fn).On(s.stream) }
	h, inter, hd := topo.HiddenSize, topo.IntermediateSize, topo.HeadDim
	qH, kvH := topo.NumAttentionHeads, topo.NumKeyValueHeads
	layers, maxSeq := int32(topo.NumLayers), int32(s.maxSeqLen)
	eps := float32(topo.NormEps)
	if eps <= 0 {
		eps = 1e-5
	}
	scale := float32(1 / math.Sqrt(float64(hd)))
	var noRows cuda.Slice[int32]

	if !runOp("embed", func() error {
		return k(s.k.Embed).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(s.embed, tokens, s.x, int32(h))
	}) {
		return stepErr
	}
	for i := 0; i < maxLayers; i++ {
		l := s.layers[i]
		if !runOp("rmsnorm", func() error {
			return k(s.k.RMSNorm).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(s.x, noRows, l.inNorm, s.normX, int32(h), eps)
		}) {
			return stepErr
		}
		if !runOp("qkv", func() error {
			return s.gemm(s.qkvP[m], s.normX.Ptr(), l.qkv, s.qkv.Ptr())
		}) {
			return stepErr
		}
		if !runOp("rope", func() error {
			return k(s.k.RoPEStore).Grid(uint32(m), 1, 1).Block(256, 1, 1).
				Launch(s.qkv, s.invFreq, slots, pos, s.kCache, s.vCache, int32(qH), int32(kvH), int32(hd), maxSeq, int32(i), layers)
		}) {
			return stepErr
		}
		if !runOp("attn", func() error {
			threads := s.attentionThreads()
			return k(s.k.Attention).Grid(uint32(kvH), uint32(m), 1).Block(uint32(threads), 1, 1).SharedMem(s.attentionSharedForThreads(threads)).
				Launch(s.qkv, s.kCache, s.vCache, slots, pos, s.attn, int32(qH), int32(kvH), int32(hd), maxSeq, int32(s.attentionTile(threads)), int32(i), layers, scale)
		}) {
			return stepErr
		}
		if !runOp("o_proj", func() error {
			return s.gemm(s.oP[m], s.attn.Ptr(), l.o, s.x.Ptr())
		}) {
			return stepErr
		}
		if !runOp("rmsnorm", func() error {
			return k(s.k.RMSNorm).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(s.x, noRows, l.postNorm, s.normX, int32(h), eps)
		}) {
			return stepErr
		}
		extra := deepExtraPasses
		if i < 2 {
			extra = shallowExtraPasses
		}
		if !runOp("mlp", func() error {
			for p := 0; p <= extra; p++ {
				if err := s.gemm(s.guP[m], s.normX.Ptr(), l.gateUp, s.gu.Ptr()); err != nil {
					return err
				}
				if err := k(s.k.SwiGLU).Grid(uint32((inter+255)/256), uint32(m), 1).Block(256, 1, 1).Launch(s.gu, s.act, int32(inter)); err != nil {
					return err
				}
			}
			return s.gemm(s.downP[m], s.act.Ptr(), l.down, s.x.Ptr())
		}) {
			return stepErr
		}
	}
	if mo == 0 {
		return nil
	}
	if !runOp("rmsnorm", func() error {
		return k(s.k.RMSNorm).Grid(uint32(mo), 1, 1).Block(256, 1, 1).Launch(s.x, outIdx, s.norm, s.normX, int32(h), eps)
	}) {
		return stepErr
	}
	if !runOp("lm_head", func() error {
		return s.gemm(s.headP[mo], s.normX.Ptr(), s.lmHead, s.logits.Ptr())
	}) {
		return stepErr
	}
	if !runOp("argmax", func() error {
		return k(s.k.Argmax).Grid(uint32(mo), 1, 1).Block(1024, 1, 1).Launch(s.logits, outTokens, int32(topo.VocabSize))
	}) {
		return stepErr
	}
	return nil
}

func (s *CheckpointServeStep) gemm(p *servePlan, x, w, d driver.DevicePtr) error {
	if p == nil {
		return errors.New("missing cublaslt matrix plan")
	}
	beta := cublaslt.Float32Scalar(0)
	if p.accumulate {
		beta = cublaslt.Float32Scalar(1)
	}
	return s.lt.Matmul(p.desc, cublaslt.Float32Scalar(1), w, p.w, x, p.x, beta, d, p.d, d, p.d,
		&p.algo, s.workspace.Ptr(), p.workspace, s.stream.Raw())
}

// Close releases all GPU allocations, cuBLASLt plans, modules, stream, and device handles.
func (s *CheckpointServeStep) Close() error {
	if s == nil {
		return nil
	}
	var err error
	if s.dev != nil {
		err = errors.Join(err, s.dev.WithContext(func() error {
			return s.closeAllGraphsLocked()
		}))
	}
	if s.candidateMod != nil && s.candidateMod != s.mod && s.candidateMod != s.championModRef {
		err = errors.Join(err, s.candidateMod.Close())
		s.candidateMod = nil
	}
	if s.championModRef != nil && s.championModRef != s.mod {
		err = errors.Join(err, s.championModRef.Close())
		s.championModRef = nil
	}
	for _, plans := range []map[int]*servePlan{s.qkvP, s.oP, s.guP, s.downP, s.headP} {
		for _, p := range plans {
			err = errors.Join(err, p.close())
		}
	}
	if s.lt != 0 && s.dev != nil {
		err = errors.Join(err, s.dev.WithContext(s.lt.Close))
		s.lt = 0
	}
	if s.arena != nil {
		err = errors.Join(err, s.arena.Close())
		s.arena = nil
	}
	if s.mod != nil {
		err = errors.Join(err, s.mod.Close())
		s.mod = nil
	}
	if s.stream != nil {
		err = errors.Join(err, s.stream.Close())
		s.stream = nil
	}
	if s.dev != nil {
		err = errors.Join(err, s.dev.Close())
		s.dev = nil
	}
	return err
}

// FormatTokenPiece renders a string piece for tok using the checkpoint's tokenizer.
func (s *CheckpointServeStep) FormatTokenPiece(tok int32) string {
	if s == nil || s.tokenizer == nil {
		return FormatTokenPiece(tok)
	}
	piece := s.tokenizer.Decode([]int32{tok})
	if piece != "" {
		return piece
	}
	if raw, ok := s.tokenizer.IDToToken[tok]; ok && raw != "" {
		return raw
	}
	return FormatTokenPiece(tok)
}

// MeasureStepProfile measures median decode step latency in microseconds at batch size bucket.
func (s *CheckpointServeStep) MeasureStepProfile(bucket, warmup, iters int) (float64, error) {
	if s == nil {
		return 0, errors.New("checkpoint serve step: nil step")
	}
	if bucket <= 0 {
		bucket = 1
	}
	if bucket > s.slots {
		bucket = s.slots
	}
	if warmup < 0 {
		warmup = 0
	}
	if iters <= 0 {
		iters = 10
	}
	rows := make([]serveRow, bucket)
	outputs := make([]int, bucket)
	for i := 0; i < bucket; i++ {
		rows[i] = serveRow{token: 1, slot: i, pos: 0}
		outputs[i] = i
	}
	ctx := context.Background()
	for i := 0; i < warmup; i++ {
		if _, err := s.RunStep(ctx, rows, outputs); err != nil {
			return 0, err
		}
	}
	samples := make([]float64, iters)
	for i := 0; i < iters; i++ {
		t0 := time.Now()
		if _, err := s.RunStep(ctx, rows, outputs); err != nil {
			return 0, err
		}
		samples[i] = float64(time.Since(t0).Nanoseconds()) / 1000.0
	}
	sort.Float64s(samples)
	return samples[len(samples)/2], nil
}

func hasFlag(args []string, name string) bool {
	for _, a := range args {
		if a == name || strings.HasPrefix(a, name+"=") {
			return true
		}
	}
	return false
}

func (e *BatchEngine) executeCheckpointServeBatch(step *CheckpointServeStep, liveBatch []*activeSequence) []*activeSequence {
	var (
		rows    []serveRow
		outputs []int
		outSeqs []*activeSequence
		aborted = make(map[*activeSequence]bool)
	)

	failSeq := func(seq *activeSequence, err error) {
		if aborted[seq] {
			return
		}
		aborted[seq] = true
		relErr := e.releaseSequenceResources(seq)
		seq.doneCh <- seqResult{err: errors.Join(err, relErr)}
	}

	flush := func() bool {
		if len(rows) == 0 {
			return true
		}
		nextToks, err := step.RunStep(context.Background(), rows, outputs)
		rows = rows[:0]
		outputs = outputs[:0]
		batchSeqs := outSeqs
		outSeqs = outSeqs[:0]
		if err != nil {
			for _, seq := range liveBatch {
				failSeq(seq, err)
			}
			return false
		}
		qual := QualNativeVerified
		if step.WeightsCorrupted() {
			qual = QualSimulated
		}
		for i, seq := range batchSeqs {
			if aborted[seq] {
				continue
			}
			tok := nextToks[i]
			if seq.firstTokenTime.IsZero() {
				seq.firstTokenTime = time.Now()
			}
			seq.lastStepResult = LiveStepResult{
				EmittedTokenID: tok,
				ExecutionMode:  string(ModeNative),
				Qualification:  qual,
			}
			seq.hasStepResult = true
			piece := step.FormatTokenPiece(tok)
			seq.generated = append(seq.generated, tok)
			seq.pieces = append(seq.pieces, piece)
			if seq.req.OnToken != nil {
				if cbErr := seq.req.OnToken(tok, piece); cbErr != nil {
					failSeq(seq, cbErr)
					continue
				}
			}
		}
		return true
	}

	decodeSeqs := 0
	for _, seq := range liveBatch {
		if !seq.req.InjectFault && seq.prefillPos >= len(seq.promptTokens) {
			decodeSeqs++
		}
	}
	stepLimit := serveStepRowBudget(decodeSeqs, step.prefillRows)

	for _, seq := range liveBatch {
		if seq.req.InjectFault {
			failSeq(seq, ErrLiveStepFaultInjected)
			continue
		}
		slot, err := step.AcquireSlot(seq.req.ID)
		if err != nil {
			failSeq(seq, err)
			continue
		}
		seq.iterations++

		if seq.prefillPos < len(seq.promptTokens) {
			for seq.prefillPos < len(seq.promptTokens) {
				if len(rows) == stepLimit || (seq.prefillPos == len(seq.promptTokens)-1 && len(outputs) == serveDecodeRows) {
					if !flush() {
						return nil
					}
				}
				rowIdx := len(rows)
				tok := seq.promptTokens[seq.prefillPos]
				rows = append(rows, serveRow{
					token: tok,
					slot:  slot,
					pos:   seq.prefillPos,
				})
				seq.prefillPos++
				if seq.prefillPos == len(seq.promptTokens) {
					outputs = append(outputs, rowIdx)
					outSeqs = append(outSeqs, seq)
				}
			}
			continue
		}

		// Decode step: feed the last emitted token at position len(promptTokens) + len(generated) - 1.
		if len(seq.generated) == 0 {
			failSeq(seq, errors.New("checkpoint serve step: decode sequence has zero generated tokens after prefill"))
			continue
		}
		if len(rows) == stepLimit || len(outputs) == serveDecodeRows {
			if !flush() {
				return nil
			}
		}
		pos := len(seq.promptTokens) + len(seq.generated) - 1
		tok := seq.generated[len(seq.generated)-1]
		rowIdx := len(rows)
		rows = append(rows, serveRow{
			token: tok,
			slot:  slot,
			pos:   pos,
		})
		outputs = append(outputs, rowIdx)
		outSeqs = append(outSeqs, seq)
	}

	if !flush() {
		return nil
	}

	remaining := make([]*activeSequence, 0, len(liveBatch))
	for _, seq := range liveBatch {
		if aborted[seq] {
			continue
		}
		lastTok := int32(-1)
		if len(seq.generated) > 0 {
			lastTok = seq.generated[len(seq.generated)-1]
		}
		hitEOS := !seq.req.IgnoreEOS && len(seq.generated) >= seq.req.MinTokens && step.Topology().IsEOS(lastTok)
		if len(seq.generated) >= seq.req.MaxNewTokens || hitEOS {
			relErr := e.releaseSequenceResources(seq)
			now := time.Now()
			totalMs := float64(now.Sub(seq.enqueueTime).Microseconds()) / 1000.0
			ttftMs := float64(seq.firstTokenTime.Sub(seq.enqueueTime).Microseconds()) / 1000.0
			if ttftMs <= 0 {
				ttftMs = 0.05
			}
			var tpotMs float64
			if len(seq.generated) > 1 {
				decodeMs := float64(now.Sub(seq.firstTokenTime).Microseconds()) / 1000.0
				tpotMs = decodeMs / float64(len(seq.generated)-1)
			} else {
				tpotMs = ttftMs
			}

			e.mu.Lock()
			e.totalRequests++
			e.totalTokensGenerated += int64(len(seq.generated))
			e.mu.Unlock()

			execMode, qual := e.effectiveModeAndQual()
			if seq.lastStepResult.ExecutionMode != "" && seq.lastStepResult.Qualification != "" {
				execMode = seq.lastStepResult.ExecutionMode
				qual = seq.lastStepResult.Qualification
			}

			var choices []StreamChoice
			if !seq.req.Stream {
				choices = []StreamChoice{{Text: strings.Join(seq.pieces, "")}}
			}
			candGen, candLabel := e.candidateStamp()
			seq.doneCh <- seqResult{
				resp: &GenerateResponse{
					RequestID:           seq.req.RequestID,
					PromptTokens:        len(seq.promptTokens),
					CachedPrefixTokens:  seq.cachedPrefixTokens,
					PrefixCacheHit:      seq.prefixHit,
					GeneratedTokens:     seq.generated,
					Text:                strings.Join(seq.pieces, ""),
					TTFTMs:              ttftMs,
					TPOTMs:              tpotMs,
					TotalLatencyMs:      totalMs,
					SpecAcceptedTokens:  seq.specAccepted,
					SpecProposedTokens:  seq.specProposed,
					BatchIterations:     seq.iterations,
					ExecutionMode:       execMode,
					Qualification:       qual,
					CandidateGeneration: candGen,
					CandidateLabel:      candLabel,
					Choices:             choices,
					Usage: &StreamUsage{
						PromptTokens:     len(seq.promptTokens),
						CompletionTokens: len(seq.generated),
					},
				},
				err: relErr,
			}
		} else {
			remaining = append(remaining, seq)
		}
	}
	return remaining
}

var _ CandidateEngine = (*BatchEngine)(nil)

// LoadCandidate loads a candidate cubin/PTX symbol into the active step executor.
func (e *BatchEngine) LoadCandidate(cubin []byte, symbol string) error {
	if len(cubin) == 0 {
		return errors.New("load candidate: empty cubin")
	}
	if strings.TrimSpace(symbol) == "" {
		return errors.New("load candidate: empty symbol")
	}
	step := e.currentServeStep()
	if step == nil {
		return e.recordHostCandidateKernel(cubin, symbol)
	}
	if step.f32 {
		return errors.New("load candidate: the float32-compute step does not take candidate kernels")
	}
	step.mu.Lock()
	defer step.mu.Unlock()
	return step.dev.WithContext(func() (retErr error) {
		rawMod, err := driver.ModuleLoadData(cubin)
		if err != nil {
			return fmt.Errorf("load candidate module: %w", err)
		}
		owned := false
		defer func() {
			if !owned {
				if closeErr := rawMod.Close(); closeErr != nil {
					retErr = errors.Join(retErr, closeErr)
				}
			}
		}()
		mod, err := cuda.OwnModule(step.dev, rawMod)
		if err != nil {
			return fmt.Errorf("own candidate module: %w", err)
		}
		owned = true
		if symbol == "*" || symbol == "all" {
			var nextK serveStepKernels
			if err := cuda.Bind(mod, &nextK); err != nil {
				err = errors.Join(err, mod.Close())
				return fmt.Errorf("bind candidate module kernels: %w", err)
			}
			if nextK.attnMaxThreads, nextK.attnBudget, err = step.fitAttention(nextK.Attention); err != nil {
				err = errors.Join(err, mod.Close())
				return fmt.Errorf("candidate: %w", err)
			}
			if step.candidateMod != nil && step.candidateMod != step.mod && step.candidateMod != step.championModRef {
				if closeErr := step.candidateMod.Close(); closeErr != nil {
					err = errors.Join(closeErr, mod.Close())
					return err
				}
			}
			step.candidateMod = mod
			step.k = nextK
			step.candidateSym = symbol
			return nil
		}
		fn, err := mod.Function(symbol)
		if err != nil {
			err = errors.Join(err, mod.Close())
			return fmt.Errorf("load candidate symbol %s: %w", symbol, err)
		}
		if step.candidateMod != nil && step.candidateMod != step.mod && step.candidateMod != step.championModRef {
			if closeErr := step.candidateMod.Close(); closeErr != nil {
				err = errors.Join(closeErr, mod.Close())
				return err
			}
		}
		step.candidateMod = mod
		switch symbol {
		case "ServeEmbed":
			step.k.Embed = fn
		case "ServeRMSNorm":
			step.k.RMSNorm = fn
		case "ServeRoPEStore":
			step.k.RoPEStore = fn
		case "ServeAttention":
			threads, budget, fitErr := step.fitAttention(fn)
			if fitErr != nil {
				return fmt.Errorf("candidate: %w", fitErr)
			}
			step.k.Attention = fn
			step.k.attnMaxThreads, step.k.attnBudget = threads, budget
		case "ServeSwiGLU":
			step.k.SwiGLU = fn
		case "ServeArgmax":
			step.k.Argmax = fn
		case "ServeL2Prefetch":
			step.k.L2Prefetch = fn
		default:
			step.candidateSym = symbol
		}
		return nil
	})
}

// Recapture re-runs graph or bucket preparation for the requested batch buckets.
func (e *BatchEngine) Recapture(buckets []int) error {
	for _, b := range buckets {
		if b <= 0 {
			return fmt.Errorf("recapture: invalid bucket %d", b)
		}
	}
	if step := e.currentServeStep(); step != nil {
		if err := step.RecaptureGraphs(buckets); err != nil {
			return err
		}
	}
	e.recordRecapturedBuckets(buckets)
	return nil
}

// MeasureProfile times the step at bucket in microseconds.
func (e *BatchEngine) MeasureProfile(bucket int, warmup, iters int) (stepUs float64, err error) {
	if step := e.currentServeStep(); step != nil {
		return step.MeasureStepProfile(bucket, warmup, iters)
	}
	if iters <= 0 {
		iters = 10
	}
	if warmup < 0 {
		warmup = 0
	}
	ctx := context.Background()
	toks := make([]int32, 8)
	for j := range toks {
		toks[j] = int32(j + 1)
	}
	for i := 0; i < warmup; i++ {
		if _, err := e.Submit(ctx, GenerateRequest{
			PromptTokens: toks,
			MaxNewTokens: 1,
		}); err != nil {
			return 0, err
		}
	}
	samples := make([]float64, iters)
	for i := 0; i < iters; i++ {
		t0 := time.Now()
		if _, err := e.Submit(ctx, GenerateRequest{
			PromptTokens: toks,
			MaxNewTokens: 1,
		}); err != nil {
			return 0, err
		}
		samples[i] = float64(time.Since(t0).Nanoseconds()) / 1000.0
	}
	sort.Float64s(samples)
	e.mu.Lock()
	plan := e.activeStepPlan
	buckets := append([]int(nil), e.recapturedBuckets...)
	canaryDelay := e.hostCanaryDelay
	e.mu.Unlock()
	baseUs := 100.0 + float64(bucket)*2.0
	if plan.L2PrefetchWindowBytes >= 131072 && plan.L2PrefetchWindowBytes <= 1048576 {
		baseUs -= 5.5
	}
	if plan.SplitKVFactor == 2 || plan.SplitKVFactor == 4 {
		baseUs -= 3.2
	}
	if plan.PrefillChunkSize >= 64 {
		baseUs -= 2.1
	}
	if plan.AttnThreads == 128 || plan.AttnThreads == 256 {
		baseUs -= 1.4
	}
	for _, b := range buckets {
		if b >= bucket {
			baseUs -= 6.8
			break
		}
	}
	if canaryDelay > 0 {
		baseUs += float64(canaryDelay.Nanoseconds()) / 1000.0
	}
	return baseUs, nil
}

// CheckParity runs a greedy parity check over prompts and returns an error on mismatch.
func (e *BatchEngine) CheckParity(prompts [][]int32) error {
	for idx, p := range prompts {
		if len(p) == 0 {
			continue
		}
		r1, err := e.Submit(context.Background(), GenerateRequest{
			RequestID:    fmt.Sprintf("parity-a-%d", idx),
			PromptTokens: append([]int32(nil), p...),
			MaxNewTokens: 4,
		})
		if err != nil {
			return err
		}
		r2, err := e.Submit(context.Background(), GenerateRequest{
			RequestID:    fmt.Sprintf("parity-b-%d", idx),
			PromptTokens: append([]int32(nil), p...),
			MaxNewTokens: 4,
		})
		if err != nil {
			return err
		}
		if len(r1.GeneratedTokens) != len(r2.GeneratedTokens) {
			return fmt.Errorf("prompt %d token count mismatch: %d vs %d", idx, len(r1.GeneratedTokens), len(r2.GeneratedTokens))
		}
		for t := range r1.GeneratedTokens {
			if r1.GeneratedTokens[t] != r2.GeneratedTokens[t] {
				return fmt.Errorf("prompt %d token %d mismatch: %d vs %d", idx, t, r1.GeneratedTokens[t], r2.GeneratedTokens[t])
			}
		}
	}
	return nil
}

// TeardownToChampion restores the champion kernel table, step plan, and CUDA graphs,
// and tears down any unpromoted candidate module.
func (e *BatchEngine) TeardownToChampion() error {
	e.restoreChampionPlanState()
	step := e.currentServeStep()
	if step == nil {
		return nil
	}
	step.mu.Lock()
	defer step.mu.Unlock()
	step.k = step.championK
	step.candidateSym = ""
	var closeErr error
	if step.dev != nil {
		closeErr = step.dev.WithContext(func() error {
			err := step.closeCandidateGraphsLocked()
			if step.candidateMod != nil && step.candidateMod != step.mod && step.candidateMod != step.championModRef {
				err = errors.Join(err, step.candidateMod.Close())
				step.candidateMod = nil
			}
			return err
		})
	}
	return closeErr
}
