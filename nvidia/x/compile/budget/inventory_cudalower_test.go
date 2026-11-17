package budget

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	egraph "github.com/tmc/lib/nvidia/x/ir/egraph"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	model "github.com/tmc/lib/nvidia/x/ir/plan"
)

// The cudalower units are the emitters' translation units in the
// configurations the tree's shipping code builds. Each source is what the
// emitter returns: [cudalower.Plan.Source] and the emitters' Source
// methods are Prelude, the kernels and their host launchers, as a
// load_inline or nvcc caller compiles them. What each kernel declares
// comes from the emitter's own size method. The request is the launcher's:
// for kernels that Go code launches, such as llama-infer's, it is read from
// that Go code (launch_test.go); only where the emitted C++ launcher is
// itself what ships is it read from the launcher text (constexpr int smem
// = N), and the unit says why.

// llama1B are the dimensions of Llama 3.2 1B, which llama-infer's e-graph
// decoder runs (examples/nvidia/llama-infer/egraph_plan.go
// buildEgraphPlans, through egraphDims), at a 2048-position cache.
var llama1B = llamaDims{hidden: 2048, inter: 8192, heads: 32, kvHeads: 8, headDim: 64, maxSeq: 2048, eps: 1e-5}

// llama8B are the dimensions of Llama 3.1 8B.
var llama8B = llamaDims{hidden: 4096, inter: 14336, heads: 32, kvHeads: 8, headDim: 128, maxSeq: 2048, eps: 1e-5}

type llamaDims struct {
	hidden, inter, heads, kvHeads, headDim, maxSeq int
	eps                                            float32
}

// llamaPost returns the post plan of a Llama decoder layer over rows rows
// for target, as examples/internal/llamaegraph Layer builds it (with
// Chain, as Decode asks, reading the attention output in attn) and
// Compile lowers it: OptimizeRewrites, CompileFor, FuseTails.
//
// Its skinny gemms choose their rows per block for GB10's 48 SMs, as
// llama-infer gives them.
func llamaPost(d llamaDims, prefix string, rows int, attn cudalower.DType, target string) (*cudalower.Plan, error) {
	b, out := llamaPostTerm(d, rows, attn)
	p, err := lowerPlan(prefix+"_post", b, out, cudalower.BF16, target)
	if err != nil {
		return nil, err
	}
	return p, p.UseSMs(48)
}

// llamaPostUnfused is llamaPost's term lowered without FuseTails, as
// egtune (cmd/egtune/main.go) and model.CompileLayer lower theirs, for
// egtune's default 48 SMs.
func llamaPostUnfused(d llamaDims, prefix string, rows int, target string) (*cudalower.Plan, error) {
	b, out := llamaPostTerm(d, rows, cudalower.F32)
	e, err := cudalower.Optimize(b.G, out)
	if err != nil {
		return nil, err
	}
	p, err := cudalower.CompileFor(e, prefix+"_post", cudalower.BF16, target)
	if err != nil {
		return nil, err
	}
	return p, p.UseSMs(48)
}

func llamaPostTerm(d llamaDims, rows int, attn cudalower.DType) (*cudalower.Builder, egraph.Id) {
	h, qDim := d.hidden, d.heads*d.headDim
	b := cudalower.NewBuilder()
	ao := b.Input("attn", attn, rows, qDim)
	if attn != cudalower.BF16 {
		ao = b.Cast(cudalower.BF16, ao)
	}
	x := b.Input("x", cudalower.F32, rows, h)
	hid := b.Map(cudalower.MustLambda("(add $0 $1)"), b.MatMul(ao, b.Input("w_o", cudalower.BF16, h, qDim)), x)
	norm := b.Cast(cudalower.BF16, b.RMSNorm(hid, b.Input("ffn_norm", cudalower.F32, h), h, d.eps))
	act := b.SwiGLU(b.MatMul(norm, b.Input("w_gu", cudalower.BF16, 2*d.inter, h)))
	out := b.Map(cudalower.MustLambda("(add $0 $1)"), b.MatMul(act, b.Input("w_down", cudalower.BF16, h, d.inter)), hid)
	return b, b.Cast(cudalower.BF16, b.RMSNorm(out, b.Input("next_norm", cudalower.F32, h), h, d.eps))
}

// lowerPlan is examples/internal/llamaegraph Compile.
func lowerPlan(name string, b *cudalower.Builder, root egraph.Id, out cudalower.DType, target string) (*cudalower.Plan, error) {
	e, rewrites, err := cudalower.OptimizeRewrites(b.G, root)
	if err != nil {
		return nil, fmt.Errorf("optimize %s: %w", name, err)
	}
	p, err := cudalower.CompileFor(e, name, out, target)
	if err != nil {
		return nil, err
	}
	p.Rewrites = rewrites
	p.FuseTails()
	return p, nil
}

// llamaPrefillPost is the prefill post plan llama-infer builds on GB10:
// buildEgraphPlans takes the first of prefillTiles (128 rows, 3 stages)
// whose tile GEMMs fit the 99 KiB opt-in limit, reading the attention
// output in BF16.
func llamaPrefillPost(d llamaDims, rows int) (*cudalower.Plan, error) {
	tiles := []struct {
		bm, stages int
		swizzle    bool
	}{{128, 3, false}, {128, 3, true}, {128, 2, false}, {64, 3, false}, {64, 2, false}}
	const optin = 99 << 10 // sm_121a
	for _, t := range tiles {
		p, err := llamaPost(d, "llama_pf", (rows+t.bm-1)/t.bm*t.bm, cudalower.BF16, "sm_121a")
		if err != nil {
			return nil, err
		}
		fits := true
		for _, k := range p.Kernels {
			if k.Tile != nil {
				k.Tile.BM, k.Tile.Stages = t.bm, t.stages
				if t.swizzle {
					k.Tile.Swizzle128B = true
				}
				fits = fits && k.Tile.SharedBytes() <= optin
			}
		}
		if fits {
			return p, nil
		}
	}
	return nil, fmt.Errorf("no prefill tile fits %d bytes", optin)
}

// declaredOf returns the dynamic shared memory each kernel of p declares,
// by name: the emitter's SharedBytes for the kernels that take theirs
// dynamically. SkinnyGEMM and row kernels use static shared memory only.
func declaredOf(p *cudalower.Plan) map[string]int {
	m := make(map[string]int)
	for _, k := range p.Kernels {
		switch {
		case k.Tile != nil:
			m[k.Tile.Name] = k.Tile.SharedBytes()
		case k.MMA != nil:
			m[k.MMA.Name] = k.MMA.SharedBytes()
		case k.UMMA != nil:
			m[k.UMMA.Name] = k.UMMA.SharedBytes()
		}
	}
	return m
}

var (
	launcherRE = regexp.MustCompile(`(?s)inline \w+ (\w+)_launch\((.*?)\n}\n`)
	smemRE     = regexp.MustCompile(`constexpr int smem = (\d+)`)
	boundsRE   = regexp.MustCompile(`__launch_bounds__\((\d+)[^)]*\)\s+(\w+)\(`)
	mangledRE  = regexp.MustCompile(`^_Z(\d+)`)
)

// launcherSmem returns the dynamic shared memory each host launcher in src
// requests, by kernel name: its constexpr smem, or 0.
func launcherSmem(src string) map[string]int {
	m := make(map[string]int)
	for _, l := range launcherRE.FindAllStringSubmatch(src, -1) {
		if s := smemRE.FindStringSubmatch(l[2]); s != nil {
			m[l[1]], _ = strconv.Atoi(s[1])
		}
	}
	return m
}

// launchBounds returns each kernel's __launch_bounds__ thread count in
// src, by name.
func launchBounds(src string) map[string]int {
	m := make(map[string]int)
	for _, b := range boundsRE.FindAllStringSubmatch(src, -1) {
		m[b[2]], _ = strconv.Atoi(b[1])
	}
	return m
}

// baseName returns the source name of a mangled C++ entry function.
func baseName(entry string) string {
	m := mangledRE.FindStringSubmatch(entry)
	if m == nil {
		return entry
	}
	n, _ := strconv.Atoi(m[1])
	rest := entry[len(m[0]):]
	if n > len(rest) {
		return entry
	}
	return rest[:n]
}

// An emitted is a translation unit an emitter returned, and what its
// kernels need.
type emitted struct {
	src      string
	declared map[string]int // dynamic shared memory each kernel declares
	block    map[string]int // threads per block, where launch bounds do not say
	launcher string         // where the tree launches them

	// request is the dynamic shared memory the Go code that launches
	// the kernels requests, by kernel name, read from that code. Where
	// no Go code launches them, request is nil and cpp says why: the
	// emitted C++ launchers ship, and their constexpr smem is the
	// request.
	request map[string]int
	cpp     string
}

// emitUnit returns a unit compiling the source emit returns, with a kernel
// row for each entry function ptxas reports (entries, mangled), whose
// block is the kernel's launch bounds, smem what its launcher requests
// (emitted.request, or the emitted C++ launcher's where that ships), and
// declared what the emitter's size method says. An emit error becomes the
// unit's source error.
func emitUnit(name string, archs, flags []string, emit func() (emitted, error), entries ...string) unit {
	fail := func(err error) unit {
		return unit{name: name, archs: archs, flags: flags, source: func() (string, error) { return "", fmt.Errorf("%s: %w", name, err) }}
	}
	e, err := emit()
	if err != nil {
		return fail(err)
	}
	smem, bounds := e.request, launchBounds(e.src)
	switch {
	case smem != nil:
	case e.cpp != "":
		smem = launcherSmem(e.src)
	default:
		return fail(fmt.Errorf("no request: read it from the Go launch site, or say why the emitted C++ launcher ships"))
	}
	u := unit{name: name, archs: archs, flags: flags, source: text(e.src)}
	for _, entry := range entries {
		base := baseName(entry)
		block, ok := e.block[base]
		if !ok {
			block = bounds[base]
		}
		if _, ok := smem[base]; !ok && e.request != nil {
			return fail(fmt.Errorf("%s: no request from its Go launch site", base))
		}
		u.kernels = append(u.kernels, kernel{
			entry:    entry,
			block:    block,
			smem:     smem[base],
			declared: e.declared[base],
			launcher: e.launcher,
		})
	}
	return u
}

// bindEmit returns an emit of the plan build returns, with the source src
// gives for it, whose kernels llama-infer launches through
// egraphDecoder.bind: the request is bind's (bindRequest).
func bindEmit(build func() (*cudalower.Plan, error), src func(*cudalower.Plan) (string, error)) func() (emitted, error) {
	return func() (emitted, error) {
		p, err := build()
		if err != nil {
			return emitted{}, err
		}
		s, err := src(p)
		if err != nil {
			return emitted{}, err
		}
		kinds, err := egraphBindSmem()
		if err != nil {
			return emitted{}, err
		}
		req, err := bindRequest(p, kinds)
		if err != nil {
			return emitted{}, err
		}
		return emitted{src: s, declared: declaredOf(p), launcher: llamaInferBindLauncher, request: req}, nil
	}
}

// planSource is [cudalower.Plan.Source].
func planSource(p *cudalower.Plan) (string, error) { return p.Source() }

// goLaunched returns emit with the request req returns, read from the Go
// code that launches its kernels.
func goLaunched(emit func() (emitted, error), req func() (map[string]int, error)) func() (emitted, error) {
	return func() (emitted, error) {
		e, err := emit()
		if err != nil {
			return e, err
		}
		e.request, err = req()
		return e, err
	}
}

// cppLaunched returns emit with its request taken from the emitted C++
// launchers, which ship, for the reason why.
func cppLaunched(why string, emit func() (emitted, error)) func() (emitted, error) {
	return func() (emitted, error) {
		e, err := emit()
		e.cpp = why
		return e, err
	}
}

// prelude returns a source that is Prelude before the kernel src returns,
// as llama-infer's egraphDecoder.source assembles its module.
func prelude(src func() (string, error)) func() (string, error) {
	return func() (string, error) {
		s, err := src()
		return cudalower.Prelude + "\n" + s, err
	}
}

// except returns u with exceptions, keyed "arch function", for the
// functions that spill or use a stack frame.
func except(u unit, exceptions map[string]exception) unit {
	u.exceptions = exceptions
	return u
}

var cxx20 = []string{"-std=c++20"}

// srcEmit returns an emit of the source src returns, launched from launcher,
// with the dynamic shared memory each kernel declares and the block of
// those without launch bounds.
func srcEmit(launcher string, src func() (string, error), declared, block map[string]int) func() (emitted, error) {
	return func() (emitted, error) {
		s, err := src()
		return emitted{src: s, declared: declared, block: block, launcher: launcher}, err
	}
}

// layerEmit returns an emit of the plan model.CompileLayer lowers for cfg
// at batchM rows on device: the layer term, lowered and scheduled for the
// device (cudalower SelectSchedules, then the model's Hopper and Blackwell
// tile choices), through Plan.Source. CompiledLayer.CUDASource is that
// text, followed at small batches by the layer's megakernel, which no
// unit covers yet.
func layerEmit(cfg model.ArchConfig, batchM int, device string) func() (emitted, error) {
	return func() (emitted, error) {
		l, err := model.CompileLayer(cfg, batchM, 2048, device)
		if err != nil {
			return emitted{}, err
		}
		src, err := l.Plan.Source()
		if err != nil {
			return emitted{}, err
		}
		declared := declaredOf(l.Plan)
		for _, k := range l.Plan.Kernels {
			if a := k.Attention; a != nil && a.WGMMA {
				declared[a.Name] = attnDynamic(*a)
			}
		}
		return emitted{src: src, declared: declared, launcher: "nvidia/x/egraph/model/layer_compile.go CompileLayer", cpp: layerCPP}, nil
	}
}

// layerCPP is why a model.CompileLayer unit's request is its emitted C++
// launchers': no Go code launches a CompiledLayer's kernels. Its
// CUDASource, kernels and launchers, is what egcompile writes out
// (cmd/egcompile), and RunCompiledDenseLayer runs the plan on the host
// emulator, not a device.
const layerCPP = "no Go launch site: CompiledLayer.CUDASource, with its C++ launchers, is what egcompile writes; RunCompiledDenseLayer emulates on the host"

// attnDynamic is the dynamic shared memory a WGMMA PagedAttention
// declares: SharedBytes counts the static red_m and red_l (4 bytes each
// per row of 64) and last with the dynamic sq and ring.
func attnDynamic(a cudalower.PagedAttention) int {
	return a.SharedBytes() - (8*64 + 4)
}

// llamaInferBindLauncher is where llama-infer launches its plans' kernels.
var llamaInferBindLauncher = llamaInferLaunch("egraph_gpu.go", llamaInferBind)

// llamaDecodeMega returns the megakernel llama-infer's -mega builds of the
// Llama 3.2 1B decode post plan (egraph_gpu.go newEgraphDecoder:
// p.Megakernel("")).
func llamaDecodeMega() (cudalower.Megakernel, error) {
	p, err := llamaPost(llama1B, "llama", 1, cudalower.F32, "sm_121a")
	if err != nil {
		return cudalower.Megakernel{}, err
	}
	return p.Megakernel("")
}

// llamaIKETSource is the source llama-infer's egraphDecoder.source builds
// with -egraph-iket for the decode post plan: Prelude, PDLHelpers,
// IKETScopePrelude, the kernels, each scoped to its own slot by
// AddIKETScope. With pdl, compile then rewrites it with AddPDLEntry.
func llamaIKETSource(pdl bool) func() (string, error) {
	return func() (string, error) {
		p, err := llamaPost(llama1B, "llama", 1, cudalower.F32, "sm_121a")
		if err != nil {
			return "", err
		}
		src, err := p.Source()
		if err != nil {
			return "", err
		}
		scopes := make(map[string]cudalower.IKETScope)
		for i, k := range p.Kernels {
			if k.GEMM == nil && k.Row == nil {
				return "", fmt.Errorf("%s: kernel %d is neither gemm nor row", p.Name, i)
			}
			name := ""
			if k.GEMM != nil {
				name = k.GEMM.Name
			} else {
				name = k.Row.Name
			}
			scopes[name] = cudalower.IKETScope{Slot: i}
		}
		src = strings.Replace(src, cudalower.Prelude, cudalower.Prelude+cudalower.PDLHelpers()+cudalower.IKETScopePrelude(len(scopes)), 1)
		src, _, err = cudalower.AddIKETScope(src, scopes)
		if err != nil || !pdl {
			return src, err
		}
		src, _, err = cudalower.AddPDLEntry(src)
		return src, err
	}
}

// kernelsSource returns Prelude and each kernel of p with its launcher,
// as Plan.Source does without the run function (which a split-K
// SkinnyMMA plan does not have).
func kernelsSource(p *cudalower.Plan) (string, error) {
	var b strings.Builder
	b.WriteString(cudalower.Prelude)
	for _, k := range p.Kernels {
		var e interface {
			CUDA() (string, error)
			Launcher() (string, error)
		}
		switch {
		case k.GEMM != nil:
			e = k.GEMM
		case k.Tile != nil:
			e = k.Tile
		case k.MMA != nil:
			e = k.MMA
		case k.UMMA != nil:
			e = k.UMMA
		case k.Quant != nil:
			e = k.Quant
		case k.RoPE != nil:
			e = k.RoPE
		case k.Attention != nil:
			e = k.Attention
		case k.TopK != nil:
			e = k.TopK
		case k.Align != nil:
			e = k.Align
		case k.ExpertSum != nil:
			e = k.ExpertSum
		default:
			e = k.Row
		}
		src, err := e.CUDA()
		if err != nil {
			return "", err
		}
		l, err := e.Launcher()
		if err != nil {
			return "", err
		}
		b.WriteString("\n" + src + "\n" + l)
	}
	return b.String(), nil
}

// attnFP8H200 is FP8 paged attention as SelectSchedules schedules it for an
// H200 (cudalower/cost.go): an E4M3 query whose G·QLen reaches 16 takes the
// WGMMA kernel with QKFP8 and Swizzle, and 2048 keys in 64-key chunks
// split 32 ways take ClusterCombine. The heads are Llama 3.1 70B's (64/8)
// verifying two tokens.
func attnFP8H200() func() (emitted, error) {
	return func() (emitted, error) {
		const batch, maxKeys, pages = 1, 2048, 2048 / 16
		cfg := cudalower.PagedAttention{Hq: 64, Hkv: 8, QLen: 2, Page: 16, Q: cudalower.E4M3, Chunk: 64}
		b := cudalower.NewBuilder()
		q := b.Input("q", cudalower.E4M3, batch*cfg.QLen, cfg.Hq, cudalower.HeadDim)
		kc := b.Input("k_cache", cudalower.U8, pages*16, cfg.Hkv, cudalower.HeadDim)
		vc := b.Input("v_cache", cudalower.U8, pages*16, cfg.Hkv, cudalower.HeadDim)
		pt := b.Input("page_table", cudalower.I32, batch, pages)
		sl := b.Input("seqlens", cudalower.I32, batch)
		ks := b.Input("k_scale", cudalower.F32, 1)
		vs := b.Input("v_scale", cudalower.F32, 1)
		root := b.PagedAttention(cfg, q, kc, vc, pt, sl, ks, vs)
		e, err := cudalower.Optimize(b.G, root)
		if err != nil {
			return emitted{}, err
		}
		p, err := cudalower.CompileWithCost(e, "attn", cudalower.F32, cudalower.CostConfig{Device: "NVIDIA H200", MaxKeys: maxKeys})
		if err != nil {
			return emitted{}, err
		}
		src, err := p.Source()
		if err != nil {
			return emitted{}, err
		}
		declared := make(map[string]int)
		for _, k := range p.Kernels {
			if a := k.Attention; a != nil && a.WGMMA {
				declared[a.Name] = attnDynamic(*a)
			}
		}
		return emitted{src: src, declared: declared, launcher: "nvidia/x/nn/attn/cudalower_attention.go PagedAttention.Launcher",
			cpp: "no Go launch site: no Go code launches a PagedAttention; Plan.Source's C++ launcher, PagedAttention.Launcher, is the only launch"}, nil
	}
}

func cudalowerUnits() []unit {
	// llama-infer compiles its e-graph module with nvrtcx.WithDeviceArch
	// and c++20 (egraph_gpu.go egraphDecoder.compile). Plans for a target
	// without tcgen05 are the same text on sm_90a and sm_121a; on sm_100a
	// CompileFor lowers their GEMMs to UMMAGEMM instead.
	noTCGen05 := []string{sm90a, sm121a}
	sdpa := cudalower.SM120PagedAttention{ // llamaegraph.Attention on GB10: 48 SMs, AttnSplits(48, 8) = 6
		Name: "llama_sdpa", NumQHeads: 32, NumKVHeads: 8, HeadDim: 64, PageSize: 16, MaxPages: 2048 / 16, SeqLen: 2048,
		Target: "sm_121a", KVFormat: cudalower.WeightBF16, Splits: 6, Q: cudalower.BF16,
	}
	rope := cudalower.QKNormRoPEKVAppend{ // llamaegraph.Rope(dims, "llama_rope_kv", 1, 1)
		Name: "llama_rope_kv", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 1, MaxPages: 1, DType: cudalower.BF16,
	}
	flash := cudalower.PrefillAttention{ // egraph_plan.go buildEgraphPlans pf.flash; cacheSlots 2048 + qtok - 1, paged by 16
		Name: "llama_pf_flash", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16, MaxPages: (2048 + 64/4 - 1 + 15) / 16,
	}
	_, flashBlock := flash.Grid(1)
	mega, megaErr := llamaDecodeMega()
	megaRequest := func() (map[string]int, error) {
		if megaErr != nil {
			return nil, megaErr
		}
		kinds, err := egraphBindSmem()
		if err != nil {
			return nil, err
		}
		n, err := bindMegaRequest(mega, kinds)
		return map[string]int{mega.Name: n}, err
	}
	qwenMoE := model.ArchConfig{ // Qwen3-30B-A3B, NVFP4 weights
		HiddenSize: 2048, IntermediateSize: 6144, MoEIntermediateSize: 768, NumHiddenLayers: 48,
		NumAttentionHeads: 32, NumKeyValueHeads: 4, HeadDim: 128, NumExperts: 128, NumLocalExperts: 32, NumExpertsPerTok: 8,
		RMSNormEps: 1e-6, QKNorm: true, WeightDType: cuda.E2M1, KVDType: cuda.E4M3,
	}
	llama8B := model.ArchConfig{ // Llama 3.1 8B
		HiddenSize: 4096, IntermediateSize: 14336, NumHiddenLayers: 32, NumAttentionHeads: 32, NumKeyValueHeads: 8, HeadDim: 128,
		RMSNormEps: 1e-5, WeightDType: cuda.BF16, KVDType: cuda.BF16,
	}
	return []unit{
		emitUnit("cudalower/llama1b-post-m1", noTCGen05, cxx20,
			bindEmit(func() (*cudalower.Plan, error) {
				return llamaPost(llama1B, "llama", 1, cudalower.F32, "sm_121a")
			}, planSource),
			"_Z24llama_post_llama_post_t1ILi1EEvPKtS1_PKfPfS3_PtPi",
			"_Z24llama_post_llama_post_t2ILi1EEvPKtS1_Pt",
			"_Z24llama_post_llama_post_t4ILi1EEvPKfPKtS1_PfS1_PtPi",
		),
		// egraph_narrow.go planNarrow: prefill's narrow chunks of 32 rows run
		// SkinnyMMA GEMMs split along K over GB10's 48 SMs. A split-K
		// plan has no Plan.Source; llama-infer emits its kernels one by one.
		except(emitUnit("cudalower/llama1b-narrow-post-mma", noTCGen05, cxx20, bindEmit(func() (*cudalower.Plan, error) {
			p, err := llamaPost(llama1B, "llama_pfn", 32, cudalower.BF16, "")
			if err != nil {
				return nil, err
			}
			if err := p.UseSkinnyMMA(48); err != nil {
				return nil, err
			}
			return p, nil
		}, kernelsSource),
			"_Z33llama_pfn_post_llama_pfn_post_outiPKfS0_Pt",
			"_Z32llama_pfn_post_llama_pfn_post_t1iPKtS0_PKfPfS3_",
			"_Z32llama_pfn_post_llama_pfn_post_t2iPKfPt",
			"_Z32llama_pfn_post_llama_pfn_post_t3iPKtS0_Pf",
			"_Z32llama_pfn_post_llama_pfn_post_t4iPKfS0_Pt",
			"_Z32llama_pfn_post_llama_pfn_post_t5iPKtS0_PKfPfS3_",
		), map[string]exception{
			"sm_90a _Z32llama_pfn_post_llama_pfn_post_t2iPKfPt": {frame: 8, stores: 8, loads: 8, why: "spills on sm_90a only; known, not fixed in this lane"},
		}),
		emitUnit("cudalower/llama1b-prefill-post", []string{sm121a}, cxx20,
			bindEmit(func() (*cudalower.Plan, error) { return llamaPrefillPost(llama1B, 2048) }, planSource),
			"_Z31llama_pf_post_llama_pf_post_outiPKfS0_Pt",
			"_Z30llama_pf_post_llama_pf_post_t1iPKtS0_PKfPf",
			"_Z30llama_pf_post_llama_pf_post_t2iPKfPt",
			"_Z30llama_pf_post_llama_pf_post_t3iPKtS0_Pf",
			"_Z30llama_pf_post_llama_pf_post_t4iPKfS0_Pt",
			"_Z30llama_pf_post_llama_pf_post_t5iPKtS0_PKfPf",
		),
		emitUnit("cudalower/llama1b-post-m1-sm100a", []string{sm100a}, cxx20,
			bindEmit(func() (*cudalower.Plan, error) {
				return llamaPost(llama1B, "llama", 1, cudalower.F32, "sm_100a")
			}, planSource),
			"_Z25llama_post_llama_post_outiPKfS0_Pt",
			"_Z24llama_post_llama_post_t1i14CUtensorMap_stS_PKfPf",
			"_Z24llama_post_llama_post_t2iPKfPt",
			"_Z24llama_post_llama_post_t3i14CUtensorMap_stS_Pf",
			"_Z24llama_post_llama_post_t4iPKfS0_Pt",
			"_Z24llama_post_llama_post_t5i14CUtensorMap_stS_PKfPf",
			"_Z24llama_post_llama_post_t6iPKfPt",
		),
		emitUnit("cudalower/llama1b-rope", noTCGen05, cxx20,
			goLaunched(srcEmit(llamaInferLaunch("egraph_gpu.go", "egraphDecoder.bindDecode")+", "+llamaInferLaunch("egraph_prefill.go", "egraphDecoder.bindPrefill"), rope.Source, nil, nil),
				func() (map[string]int, error) {
					n, err := egraphLiteralRequests("ropeFn", "egraph_gpu.go egraphDecoder.bindDecode")
					if err != nil {
						return nil, err
					}
					if _, err := egraphLiteralRequests("eg.fns[pl.rope.Name]", "egraph_prefill.go egraphDecoder.bindPrefill"); err != nil {
						return nil, err
					}
					return map[string]int{rope.Name: n}, nil
				}),
			"_Z13llama_rope_kvPKtPKfPKiS4_S4_S4_S4_PtS5_S5_",
		),
		emitUnit("cudalower/llama1b-sdpa-gb10", []string{sm121a}, cxx20,
			goLaunched(srcEmit(llamaInferLaunch("egraph_gpu.go", "egraphDecoder.bindDecode"), sdpa.Source, nil,
				map[string]int{sdpa.Name: sdpa.Block()[0], sdpa.Name + "_combine": 128}),
				func() (map[string]int, error) {
					n, err := egraphLiteralRequests("sdpaFn", "egraph_gpu.go egraphDecoder.bindDecode")
					if err != nil {
						return nil, err
					}
					c, err := egraphLiteralRequests(`eg.fns[plans.sdpa.Name+"_combine"]`, "egraph_gpu.go egraphDecoder.bindDecode")
					return map[string]int{sdpa.Name: n, sdpa.Name + "_combine": c}, err
				}),
			"_Z18llama_sdpa_combinePKfPf",
			"_Z10llama_sdpaPKtPKhS2_S2_S2_PKiPfi",
		),
		emitUnit("cudalower/llama1b-prefill-flash", noTCGen05, cxx20,
			goLaunched(srcEmit(llamaInferLaunch("egraph_prefill.go", "egraphDecoder.bindPrefill"), prelude(flash.CUDA), nil, map[string]int{flash.Name: flashBlock[0] * flashBlock[1] * flashBlock[2]}),
				func() (map[string]int, error) {
					n, err := egraphLiteralRequests("eg.fns[pl.flash.Name]", "egraph_prefill.go egraphDecoder.bindPrefill")
					return map[string]int{flash.Name: n}, err
				}),
			"_Z14llama_pf_flashPKtS0_S0_PKiiiPt",
		),
		emitUnit("cudalower/llama1b-mega", noTCGen05, cxx20,
			goLaunched(srcEmit(llamaInferBindLauncher, func() (string, error) {
				if megaErr != nil {
					return "", megaErr
				}
				return mega.Source()
			}, map[string]int{mega.Name: mega.SharedBytes()}, nil), megaRequest),
			"_Z15llama_post_megaPKfPKtS0_S0_S2_S2_S0_PfPtS4_S3_PiS5_S4_Pyj",
		),
		// With -egraph-iket, egraphDecoder.source emits the megakernel's
		// TracedCUDA; Prelude and TracedLauncher make it a unit, as
		// Megakernel.Source does for CUDA.
		emitUnit("cudalower/llama1b-mega-traced", noTCGen05, cxx20,
			goLaunched(srcEmit(llamaInferBindLauncher, func() (string, error) {
				if megaErr != nil {
					return "", megaErr
				}
				src, err := mega.TracedCUDA()
				if err != nil {
					return "", err
				}
				l, err := mega.TracedLauncher()
				return cudalower.Prelude + "\n" + src + "\n" + l, err
			}, map[string]int{mega.Name: mega.SharedBytes()}, nil), megaRequest),
			"_Z15llama_post_megaPKfPKtS0_S0_S2_S2_S0_PfPtS4_S3_PiS5_S4_PyjPh",
		),
		emitUnit("cudalower/llama1b-iket-pdl", noTCGen05, cxx20,
			goLaunched(srcEmit(llamaInferBindLauncher, llamaIKETSource(true), nil, nil), func() (map[string]int, error) {
				p, err := llamaPost(llama1B, "llama", 1, cudalower.F32, "sm_121a")
				if err != nil {
					return nil, err
				}
				kinds, err := egraphBindSmem()
				if err != nil {
					return nil, err
				}
				return bindRequest(p, kinds)
			}),
			"_Z24llama_post_llama_post_t1ILi1EEvPKtS1_PKfPfS3_PtPi",
			"_Z24llama_post_llama_post_t2ILi1EEvPKtS1_Pt",
			"_Z24llama_post_llama_post_t4ILi1EEvPKfPKtS1_PfS1_PtPi",
		),
		// The decode post plan as llamaegraph Compile lowers it, with
		// FuseTails, through EmitPDL.
		emitUnit("cudalower/llama1b-pdl-plan-fused", []string{sm90a}, cxx20,
			cppLaunched("no Go launch site: as for llama1b-pdl-plan, qualify.QualifyPlan emits the PDL source to check that it emits; no code in the tree launches it", srcEmit("nvidia/x/egraph/qualify/hopper_gate.go", func() (string, error) {
				p, err := llamaPost(llama1B, "llama", 1, cudalower.F32, "sm_90a")
				if err != nil {
					return "", err
				}
				s, err := p.EmitPDL(p.Name)
				if err != nil {
					return "", err
				}
				return s.CUDA()
			}, nil, nil)),
			"_Z28llama_post_llama_post_t4_pdlPKfPKtS0_PfS0_PtPi",
			"_Z28llama_post_llama_post_t2_pdlPKtS0_Pt",
			"_Z28llama_post_llama_post_t1_pdlPKtS0_PKfPfS2_PtPi",
		),
		emitUnit("cudalower/llama1b-pdl-plan", []string{sm90a}, cxx20,
			cppLaunched("no Go launch site: qualify.QualifyPlan emits the PDL source to check that it emits; no code in the tree launches it", srcEmit("nvidia/x/egraph/qualify/hopper_gate.go QualifyPlan", func() (string, error) {
				p, err := llamaPostUnfused(llama1B, "llama", 1, "sm_90a")
				if err != nil {
					return "", err
				}
				s, err := p.EmitPDL(p.Name)
				if err != nil {
					return "", err
				}
				return s.CUDA()
			}, nil, nil)),
			"_Z29llama_post_llama_post_out_pdlPKfS0_Pt",
			"_Z28llama_post_llama_post_t1_pdlPKtS0_PKfPf",
			"_Z28llama_post_llama_post_t2_pdlPKtS0_Pt",
			"_Z28llama_post_llama_post_t3_pdlPKfS0_Pt",
			"_Z28llama_post_llama_post_t4_pdlPKfPKtS0_Pf",
		),
		except(emitUnit("cudalower/qwen3moe-layer-h200-m8", []string{sm90a}, cxx20, layerEmit(qwenMoE, 8, "NVIDIA H200"),
			"_Z20layer_layer_out_wideiPKfS0_PKtPt",
			"_Z23layer_layer_out_clusteriPKfS0_PKtPt",
			"_Z15layer_layer_outiPKfS0_PKtPt",
			"_Z14layer_layer_t1iPKtPKfPKiS2_Pf",
			"_Z14layer_layer_t2iPKtPKjPKhPKfPKiS0_PtPf",
			"_Z14layer_layer_t4iPKtPKiPKjPKhPKfS2_Pt",
			"_Z12layer_align8iPKiS0_PiS1_S1_",
			"_Z11layer_topk7iPKfS0_PiPf",
			"_Z19layer_layer_t5_wideiPKfPKtPt",
			"_Z22layer_layer_t5_clusteriPKfPKtPt",
			"_Z14layer_layer_t5iPKfPKtPt",
			"_Z14layer_layer_t6ILi8EEvPKtPKhS3_PKfS1_Pf",
			"_Z14layer_layer_t6ILi7EEvPKtPKhS3_PKfS1_Pf",
			"_Z14layer_layer_t6ILi6EEvPKtPKhS3_PKfS1_Pf",
			"_Z14layer_layer_t6ILi5EEvPKtPKhS3_PKfS1_Pf",
			"_Z14layer_layer_t6ILi4EEvPKtPKhS3_PKfS1_Pf",
			"_Z14layer_layer_t6ILi3EEvPKtPKhS3_PKfS1_Pf",
			"_Z14layer_layer_t6ILi2EEvPKtPKhS3_PKfS1_Pf",
			"_Z14layer_layer_t6ILi1EEvPKtPKhS3_PKfS1_Pf",
			"_Z14layer_layer_t7PKtPKhS2_PKiiS4_PKfS6_PtPh",
			"_Z19layer_layer_t8_wideiPKfPKtPt",
			"_Z22layer_layer_t8_clusteriPKfPKtPt",
			"_Z14layer_layer_t8iPKfPKtPt",
			"_Z14layer_layer_t9ILi8EEvPKtPKhS3_PKfPf",
			"_Z14layer_layer_t9ILi7EEvPKtPKhS3_PKfPf",
			"_Z14layer_layer_t9ILi6EEvPKtPKhS3_PKfPf",
			"_Z14layer_layer_t9ILi5EEvPKtPKhS3_PKfPf",
			"_Z14layer_layer_t9ILi4EEvPKtPKhS3_PKfPf",
			"_Z14layer_layer_t9ILi3EEvPKtPKhS3_PKfPf",
			"_Z14layer_layer_t9ILi2EEvPKtPKhS3_PKfPf",
			"_Z14layer_layer_t9ILi1EEvPKtPKhS3_PKfPf",
			"_Z20layer_layer_t10_wideiPKtS0_Pt",
			"_Z23layer_layer_t10_clusteriPKtS0_Pt",
			"_Z15layer_layer_t10iPKtS0_Pt",
		), map[string]exception{
			"sm_90a _Z14layer_layer_t7PKtPKhS2_PKiiS4_PKfS6_PtPh": {frame: 24, why: "PagedAttention; known, not fixed in this lane"},
		}),
		except(emitUnit("cudalower/attn-fp8-h200-q2", []string{sm90a}, cxx20, attnFP8H200(),
			"_Z13attn_attn_outPKhS0_S0_PKiiS2_PKfS4_PfPh",
		), map[string]exception{
			"sm_90a _Z13attn_attn_outPKhS0_S0_PKiiS2_PKfS4_PfPh": {frame: 24, why: "WGMMA PagedAttention; known, not fixed in this lane"},
		}),
		// At 128 rows on an H200 every dense GEMM is a warp-specialized
		// WGMMA tile.
		except(emitUnit("cudalower/llama8b-layer-h200-m128", []string{sm90a}, cxx20, layerEmit(llama8B, 128, "NVIDIA H200"),
			"_Z20layer_layer_out_wideiPKfPKtPt",
			"_Z23layer_layer_out_clusteriPKfPKtPt",
			"_Z15layer_layer_outiPKfPKtPt",
			"_Z14layer_layer_t1iPKtS0_PKfPf",
			"_Z19layer_layer_t2_wideiPKfPt",
			"_Z22layer_layer_t2_clusteriPKfPt",
			"_Z14layer_layer_t2iPKfPt",
			"_Z14layer_layer_t3iPKtS0_Pf",
			"_Z19layer_layer_t4_wideiPKfPKtPt",
			"_Z22layer_layer_t4_clusteriPKfPKtPt",
			"_Z14layer_layer_t4iPKfPKtPt",
			"_Z14layer_layer_t5iPKtS0_S0_Pf",
			"_Z14layer_layer_t6PKtPKhS2_PKiiS4_PKfS6_PtPh",
			"_Z14layer_layer_t7iPKtS0_Pt",
			"_Z19layer_layer_t8_wideiPKtS0_Pt",
			"_Z22layer_layer_t8_clusteriPKtS0_Pt",
			"_Z14layer_layer_t8iPKtS0_Pt",
		), map[string]exception{
			"sm_90a _Z14layer_layer_t6PKtPKhS2_PKiiS4_PKfS6_PtPh": {frame: 24, why: "PagedAttention; known, not fixed in this lane"},
			"sm_90a _Z19layer_layer_t2_wideiPKfPt":                {frame: 8, stores: 8, loads: 8, why: "wide row kernel; known, not fixed in this lane"},
		}),
	}
}

// cudalowerSites are the emitter files. sm120.go's SM120BlockScaledGEMM
// and umma.go's NVFP4Quant are not compiled by any unit: no non-test code
// constructs the first (model/lower_all.go emits its own), and the second
// is lowered only for NVFP4 weights on a tcgen05 target, which no caller
// of CompileFor builds.
var cudalowerSites = map[string]site{
	"nvidia/x/tile/tcgen05/cudalower_mma_cfg6_source.go":   {n: 1, units: []string{"cudalower/mma-cfg6-hand-m8192", "cudalower/mma-cfg6-stage3-m256", "cudalower/mma-cfg12-m32", "cudalower/mma-cfg20-m1", "cudalower/mma-cfg21-m8", "cudalower/mma-cfg22-m16"}},
	"nvidia/x/nn/moe/cudalower_align.go":                   {n: 2, units: []string{"cudalower/qwen3moe-layer-h200-m8"}},
	"nvidia/x/nn/attn/cudalower_attention.go":              {n: 5, units: []string{"cudalower/qwen3moe-layer-h200-m8", "cudalower/attn-fp8-h200-q2"}},
	"nvidia/x/nn/attn/cudalower_attention_decode.go":       {n: 1, skip: "not built by any non-test code path: the only non-test code that constructs a cudalower.DecodeAttention is internal/cmd/dattnbench, which writes its source to .cu files and compiles none; qualify.QualifyDecodeAttention, which takes one, has no non-test caller (grep across the repo)"},
	"nvidia/x/nn/attn/cudalower_attention_mla.go":          {n: 2, skip: "not built by any non-test code path: no non-test code constructs a cudalower.MLAPagedAttention; model lowers MLA to tcgen05.TCGen05MLAPagedAttention (grep across the repo)"},
	"nvidia/x/nn/spec/attention_mtp.go":                    {n: 2, units: []string{"cudalower/llama1b-prefill-mtp-attn"}},
	"nvidia/x/nn/attn/cudalower_attention_prefill.go":      {n: 1, units: []string{"cudalower/llama1b-prefill-flash"}},
	"nvidia/x/nn/quant/cudalower_dynquant.go":              {n: 2, skip: "not built by any non-test code path: no non-test code constructs RMSNormDynamicNVFP4Quant or SwiGLUDynamicNVFP4Quant; model/lower_all.go emits its own RMSNorm quantizer (grep across the repo)"},
	"nvidia/x/nn/moe/cudalower_expertsum.go":               {n: 2, units: []string{"cudalower/qwen3moe-layer-h200-m8"}},
	"nvidia/x/tile/tcgen05/cudalower_gemm.go":              {n: 1, units: []string{"cudalower/llama1b-post-m1", "cudalower/llama1b-iket-pdl", "cudalower/qwen3moe-layer-h200-m8"}},
	"nvidia/x/tile/mega/cudalower_iket_scope.go":           {n: 3, units: []string{"cudalower/llama1b-iket-pdl"}},
	"nvidia/x/tile/mega/cudalower_megakernel.go":           {n: 5, units: []string{"cudalower/llama1b-mega", "cudalower/llama1b-mega-traced"}},
	"nvidia/x/tile/mega/cudalower_megakernel_multiarch.go": {n: 1, skip: "not built by any non-test code path: no non-test code constructs a cudalower.MultiArchMegakernel; model/lower_all.go emits its own (emitMultiArchMegakernelCUDA) (grep across the repo)"},
	"nvidia/x/tile/mega/cudalower_megakernel_warpspec.go":  {n: 1, skip: "not built by any non-test code path: its only caller, model/autonomous_pipeline.go, builds it when WarpSpecConfig is set, and no non-test code sets WarpSpecConfig (grep across the repo)"},
	"nvidia/x/tile/tcgen05/cudalower_nvfp4_tma_source.go":  {n: 1, skip: "not built by any non-test code path: NVFP4TMAGEMM is built only by LowerPreparedNVFP4TMA and PreparedNVFP4TMAEvaluator, which no non-test code calls (grep across the repo)"},
	"nvidia/x/tile/mega/cudalower_pdl.go":                  {n: 2, units: []string{"cudalower/llama1b-pdl-plan", "cudalower/llama1b-pdl-plan-fused"}},
	"nvidia/x/tile/mega/cudalower_pdl_entry.go":            {n: 8, units: []string{"cudalower/llama1b-iket-pdl"}},
	"nvidia/x/tile/tcgen05/cudalower_ptx94_simd.go":        {n: 1, skip: "not built by any non-test code path: no non-test code constructs a RubinQuadSubByteSIMDEpilogue; model/lower_all.go emits its own (grep across the repo)"},
	"nvidia/x/nn/attn/cudalower_qk_rope_kv.go":             {n: 1, units: []string{"cudalower/llama1b-rope"}},
	"nvidia/x/tile/mega/cudalower_ready_sys.go":            {n: 1, skip: "not built by any non-test code path: EmitSysEpochBarrierSource has no non-test caller; tensorparallel builds SysEpochBarrierConfig values but only swaps in ReadySysPrelude, which declares no kernel (grep across the repo)"},
	"nvidia/x/tile/mega/cudalower_row.go":                  {n: 2, units: []string{"cudalower/llama1b-post-m1", "cudalower/llama1b-narrow-post-mma", "cudalower/llama1b-prefill-post", "cudalower/qwen3moe-layer-h200-m8"}},
	"nvidia/x/tile/mega/cudalower_row_cluster.go":          {n: 2, units: []string{"cudalower/qwen3moe-layer-h200-m8"}},
	"nvidia/x/tile/tcgen05/cudalower_rubin_ptx94.go":       {n: 2, skip: "not built by any non-test code path: no non-test code constructs RubinUE5M3ScaledQuant or RubinPackedF32x2ResidualRMSNorm; model/lower_all.go emits its own (grep across the repo)"},
	"nvidia/x/tile/tcgen05/cudalower_skinnymma.go":         {n: 2, units: []string{"cudalower/llama1b-narrow-post-mma"}},
	"nvidia/x/tile/tcgen05/cudalower_sm120.go":             {n: 3, units: []string{"cudalower/llama1b-sdpa-gb10"}},
	"nvidia/x/tile/tcgen05/cudalower_tile.go":              {n: 2, units: []string{"cudalower/llama1b-prefill-post", "cudalower/qwen3moe-layer-h200-m8"}},
	"nvidia/x/nn/moe/cudalower_topk.go":                    {n: 2, units: []string{"cudalower/qwen3moe-layer-h200-m8"}},
	"nvidia/x/tile/tcgen05/cudalower_umma.go":              {n: 2, units: []string{"cudalower/llama1b-post-m1-sm100a"}},
	"nvidia/x/tile/tcgen05/cudalower_warpspec.go":          {n: 1, units: []string{"cudalower/llama8b-layer-h200-m128"}},
	"nvidia/x/tile/tcgen05/cudalower_wgmma.go":             {n: 1, units: []string{"cudalower/qwen3moe-layer-h200-m8"}},

	// dattnbench writes benchmark sources for an nvcc build outside the tree.
	"nvidia/internal/cmd/dattnbench/main.go": {n: 3, skip: "not built by any non-test code path: dattnbench writes .cu files (its l2flush kernel, the gen_tail wrapper around the generated DecodeAttention, and the hand-written ServeAttention) and compiles none; the benchmark builds them with nvcc outside the tree; the third __global__ is the declaration tailControl searches for"},
}
