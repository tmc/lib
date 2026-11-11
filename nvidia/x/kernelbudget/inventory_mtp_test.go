package kernelbudget

import (
	"fmt"
	"go/ast"
	"go/constant"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

var (
	llamaInferPackage  = &goPackage{dir: llamaInfer, goos: "linux"}
	llamaEgraphPackage = &goPackage{dir: "examples/internal/llamaegraph", goos: "linux"}
)

// llamaEgraphProgram is the NVRTC program name egraphDecoder.compile gives.
const llamaEgraphProgram = "llama_egraph.cu"

// mtpUnits are the [cudalower.MTPPagedAttention] kernels the tree compiles.
// Only llama-infer's e-graph prefill compiles one: buildEgraphPlans
// (egraph_plan.go) builds pf.attn, which serves qtok rows per CTA, and
// planNarrow (egraph_narrow.go) copies it to pf.narrowAttn at one row;
// egraphDecoder.source emits both with CUDA, after Prelude, and
// egraphDecoder.compile compiles them with NVRTC for the device. The
// model is Llama 3.2 1B at a 2048-position cache, as for the other
// llama-infer units. specdecode's flight buckets and
// model.CompileExtendedLayer build MTPPagedAttention values too, but
// nothing compiles them: specdecode reads only Grid and SharedBytes, and
// CompileExtendedLayer, which emits Source and discards it, has no
// non-test caller.
//
// bindPrefill launches both with no dynamic shared memory, where the
// kernel declares SharedBytes: since f43c54a80 the warp kernel keeps sq,
// sk and sv in dynamic shared memory, and llama-infer still sizes them as
// static (prefillQTokens). That is a finding, not fixed here.
func mtpUnits() []unit {
	u := unit{
		name:  "cudalower/llama1b-prefill-mtp-attn",
		archs: allArchs,
		nvrtc: &nvrtcProgram{
			name:    llamaEgraphProgram,
			headers: func() (map[string]string, error) { return nil, nil },
			options: shippedOptions(llamaInferPackage, "egraph_gpu.go", "egraphDecoder.compile", llamaEgraphProgram),
		},
	}
	fail := func(err error) []unit {
		u.source = func() (string, error) { return "", fmt.Errorf("%s: %w", u.name, err) }
		return []unit{u}
	}
	wide, narrow, err := llamaPrefillMTP(llama1B)
	if err != nil {
		return fail(err)
	}
	smem, err := egraphLaunchSmem(llamaInferPackage, "egraph_prefill.go", "egraphDecoder.bindPrefill", "eg.fns[a.k.Name]")
	if err != nil {
		return fail(err)
	}
	const launcher = llamaInfer + "/egraph_prefill.go egraphDecoder.bindPrefill"
	src := cudalower.Prelude
	u.nvrtc.exprs = []string{wide.Name, narrow.Name}
	finding := "bindPrefill sets no smem for the MTP attention launch, so the kernel's sq, sk and sv, in dynamic shared memory since f43c54a80, get none; llama-infer's prefillQTokens still sizes them as static shared memory"
	u.findings = make(map[string]string)
	for _, a := range []cudalower.MTPPagedAttention{wide, narrow} {
		cu, err := a.CUDA()
		if err != nil {
			return fail(err)
		}
		src += "\n" + cu + "\n"
		_, b := a.Grid(1)
		k := kernel{
			entry:    mtpEntry(a),
			block:    b[0] * b[1] * b[2],
			smem:     smem,
			declared: a.SharedBytes(),
			launcher: launcher,
		}
		// The finding expects any refusal of the function but a spill,
		// so a block the kernel does not fit would pass under it; the
		// block must equal the kernel's launch bounds instead.
		if bounds := launchBounds(cu)[a.Name]; k.block != bounds {
			return fail(fmt.Errorf("%s: launched with %d threads per block, launch bounds %d", a.Name, k.block, bounds))
		}
		u.kernels = append(u.kernels, k)
		for _, arch := range u.archs {
			u.findings[arch+" "+k.entry] = finding
		}
	}
	u.source = text(src)
	return []unit{u}
}

// mtpEntry returns the mangled name of a's kernel, whose parameters are
// MTPPagedAttention.params with BF16 KV and no gate:
// q, k_cache, v_cache, page_table, seqlens, draft_mask (uint64_t, which
// NVRTC spells unsigned long long), out.
func mtpEntry(a cudalower.MTPPagedAttention) string {
	return fmt.Sprintf("_Z%d%sPKtS0_S0_PKiS2_PKyPt", len(a.Name), a.Name)
}

// llamaPrefillMTP returns the wide and narrow MTP attention of
// llama-infer's prefill plans for d, as buildEgraphPlans and planNarrow
// build them: qtok from prefillQTokens with the target's static shared
// memory per block, and the cache padded for a last partial group.
func llamaPrefillMTP(d llamaDims) (wide, narrow cudalower.MTPPagedAttention, err error) {
	static := 0
	for _, arch := range allArchs {
		p, err := cudadevicetable.LookupProfile(arch)
		if err != nil {
			return wide, narrow, err
		}
		n := int(p.SharedPerBlock.Value)
		if static != 0 && n != static {
			return wide, narrow, fmt.Errorf("static shared memory per block differs by target (%d, %d): qtok, and so the source, would too", static, n)
		}
		static = n
	}
	page, err := llamaEgraphPackage.intConst("PageSize")
	if err != nil {
		return wide, narrow, err
	}
	qtok := llamaPrefillQTokens(d.heads/d.kvHeads, d.headDim, static)
	slots := (d.maxSeq + qtok - 1 + page - 1) / page * page
	wide = cudalower.MTPPagedAttention{
		Name:          "llama_pf_attn",
		NumHeads:      d.heads,
		KVHeads:       d.kvHeads,
		HeadDim:       d.headDim,
		PageSize:      page,
		MaxPages:      slots / page,
		QTokensPerSeq: qtok,
	}
	narrow = wide
	narrow.Name = "llama_pfn_attn"
	narrow.QTokensPerSeq = 1
	return wide, narrow, nil
}

// llamaPrefillQTokens is llama-infer's prefillQTokens (egraph_plan.go):
// the most query rows per group such that G·qtok is at most 64 and the
// FP32 query rows, 16-row K and V tiles and a mask word per row fit in
// staticShared bytes.
func llamaPrefillQTokens(g, headDim, staticShared int) int {
	q := 64 / g
	for q > 1 && 4*headDim*(g*q+2*16)+8*q > staticShared {
		q--
	}
	return q
}

// intConst returns the integer constant name of p.
func (p *goPackage) intConst(name string) (int, error) {
	if err := p.load(); err != nil {
		return 0, err
	}
	v, ok := p.consts[name]
	if !ok || v.Kind() != constant.Int {
		return 0, fmt.Errorf("no integer constant %s in %s", name, p.dir)
	}
	n, ok := constant.Int64Val(v)
	if !ok {
		return 0, fmt.Errorf("%s.%s overflows int64", p.dir, name)
	}
	return int(n), nil
}

// egraphLaunchSmem returns the dynamic shared memory of the egraphLaunch
// literal in function fn, in file of p, whose fn field is fnExpr: 0 if it
// sets no smem. One that sets smem is an error, so that the inventory
// follows a change to the launch.
func egraphLaunchSmem(p *goPackage, file, fn, fnExpr string) (int, error) {
	body, err := p.funcBody(file, fn)
	if err != nil {
		return 0, err
	}
	found := 0
	var errs []error
	ast.Inspect(body, func(n ast.Node) bool {
		lit, ok := n.(*ast.CompositeLit)
		if !ok {
			return true
		}
		if id, ok := lit.Type.(*ast.Ident); !ok || id.Name != "egraphLaunch" {
			return true
		}
		var smem ast.Expr
		match := false
		for _, e := range lit.Elts {
			kv, ok := e.(*ast.KeyValueExpr)
			if !ok {
				continue
			}
			switch key, _ := kv.Key.(*ast.Ident); {
			case key == nil:
			case key.Name == "fn":
				match = exprString(kv.Value) == fnExpr
			case key.Name == "smem":
				smem = kv.Value
			}
		}
		if !match {
			return true
		}
		found++
		if smem != nil {
			errs = append(errs, fmt.Errorf("%s/%s %s: the launch of %s sets smem to %s; update the inventory", p.dir, file, fn, fnExpr, exprString(smem)))
		}
		return true
	})
	switch {
	case found != 1:
		return 0, fmt.Errorf("%s/%s %s: %d egraphLaunch literals launch %s, want 1", p.dir, file, fn, found, fnExpr)
	case errs != nil:
		return 0, errs[0]
	}
	return 0, nil
}
