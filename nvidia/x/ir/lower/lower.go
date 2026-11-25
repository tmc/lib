package lower

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// A Plan is the kernel sequence that computes an extracted term.
type Plan struct {
	Name    string
	Inputs  []Tensor // the term's Tensor leaves, in first-use order
	Temps   []Tensor // intermediates the caller allocates
	Output  Tensor
	Outputs []Tensor // all outputs for multi-output ([OpOutputs]) plans; nil for single-output plans
	Kernels []PlanKernel

	// Rewrites names the rules that merged e-classes while the term was
	// optimized, sorted ([OptimizeRewrites]). Compile leaves it nil; the
	// caller that optimized the term sets it.
	Rewrites []string

	// SMs is the device's multiprocessor count that [Plan.UseSMs] or
	// [Plan.SelectSchedules] gave p, or 0. A [SkinnyGEMM] that a later
	// transformation of p creates, such as [FuseCrossLayerPlans] turning a
	// UMMAGEMM back into one, takes it.
	SMs int
}

// AllOutputs returns all output tensors of p: p.Outputs when non-empty,
// otherwise a single-element slice containing p.Output when p.Output.Name != "".
func (p *Plan) AllOutputs() []Tensor {
	if p == nil {
		return nil
	}
	if len(p.Outputs) > 0 {
		return p.Outputs
	}
	if p.Output.Name != "" {
		return []Tensor{p.Output}
	}
	return nil
}

// A PlanKernel is one launch of a Plan. Exactly one of GEMM, Tile, MMA,
// UMMA, Quant, Row, RoPE, Attention, TopK, Align and ExpertSum is set.
type PlanKernel struct {
	GEMM          *SkinnyGEMM
	Tile          *TileGEMM
	MMA           *SkinnyMMA
	UMMA          *UMMAGEMM
	Quant         *NVFP4Quant
	Row           *RowKernel
	RoPE          *QKNormRoPEKVAppend
	Attention     *PagedAttention
	TopK          *RowTopK
	Align         *ExpertAlign
	ExpertSum     *ExpertSum
	M             int         // GEMM, Tile, MMA, UMMA, Quant, RoPE: rows of x
	MaxRows       int         // Grouped Tile: max rows per expert
	Experts       int         // Grouped Tile: local expert count
	Batch         int         // Attention: batch size
	MaxKeys       int         // Attention: max keys per request
	MaxPages      int         // Attention: max pages per request
	Rows          int         // Row, RoPE, TopK, Align, ExpertSum: rows or tokens
	Args          []string    // buffer names, in kernel parameter order (after leading size args)
	EClass        egraph.Id   // root e-class lowered to this kernel
	ChosenENode   string      // root e-node op lowered to this kernel
	FusedMembers  []string    // e-node ops absorbed into this fused kernel
	MemberClasses []egraph.Id // e-class IDs absorbed into this fused kernel
	Shape         []int       // output tensor shape of this kernel
	LoopCarried   bool        // loop-carried stage using iket_sentinel_token
}

// Compile lowers an extracted term to a Plan whose output is a tensor named
// name+"_out" of dtype out (F32 or BF16, or E4M3 for row kernels). gemm terms
// become [SkinnyGEMM] launches for up to 16 rows and [TileGEMM] launches
// beyond; trees of map, reduction, cast, col, sgn and
// pair over a common row width become one [RowKernel]; slices and reshapes of
// inputs become row addressing. A gemm whose result feeds a row tree is
// materialized to an FP32 temporary first.
func Compile(e *egraph.Expr, name string, out DType) (*Plan, error) {
	return CompileFor(e, name, out, "")
}

// CompileOptions configures [CompileWithOptions].
type CompileOptions struct {
	// Target is an nvcc -arch value such as "sm_103a"; "" means no particular GPU.
	Target string
	// PDL enables Hopper/Blackwell Programmatic Dependent Launch
	// (griddepcontrol.wait / griddepcontrol.launch_dependents) on lowered
	// [RowKernel]s.
	PDL bool
	// SumPrecision records the residual pre-norm precision expected by lowered
	// [RowKernel]s (SumPrecisionF32 default, or SumPrecisionBF16 for stock-exact
	// BF16 pre-norm rounding).
	SumPrecision SumPrecision
	// ReductionOrder selects the floating-point reduction & inv-RMS schedule
	// emitted by lowered [RowKernel]s (RowOrderDefault or RowOrderFlashInfer0618).
	ReductionOrder RowReductionOrder
}

// CompileFor is [Compile] for the GPU named by target, an nvcc -arch value
// such as "sm_103a"; "" means no particular GPU. For a target with tcgen05
// (see [UMMATarget]), a gemm whose weight is BF16 or NVFP4
// and whose shape fits becomes a [UMMAGEMM]: the decode form for up to 128
// rows, the prefill form beyond. An NVFP4 gemm is preceded by an
// [NVFP4Quant] of its x (once per x) into temporaries named after the gemm.
// Other gemms, and every gemm for other targets, lower as Compile lowers
// them. A target cudadevicetable never probed for tcgen05 is an error.
func CompileFor(e *egraph.Expr, name string, out DType, target string) (*Plan, error) {
	return CompileWithOptions(e, name, out, CompileOptions{Target: target})
}

// CompileWithOptions lowers an extracted term with explicit target and
// codegen options (such as opt-in Blackwell PDL on lowered [RowKernel]s).
// Multi-output [OpOutputs] roots emit all outputs from one fused [RowKernel]
// and populate [Plan.Outputs] (with [Plan.Output] set to the last output).
func CompileWithOptions(e *egraph.Expr, name string, out DType, opts CompileOptions) (*Plan, error) {
	if !cIdent(name) {
		return nil, fmt.Errorf("compile: bad name %q", name)
	}
	umma, err := UMMATarget(opts.Target)
	if err != nil {
		return nil, fmt.Errorf("compile %s: %w", name, err)
	}
	c := &compiler{
		plan:           &Plan{Name: name},
		inputs:         make(map[string]bool),
		done:           make(map[egraph.Id]string),
		multi:          make(map[egraph.Id][]Tensor),
		uses:           make(map[egraph.Id]int),
		umma:           umma,
		pdl:            opts.PDL,
		sumPrecision:   opts.SumPrecision,
		reductionOrder: opts.ReductionOrder,
		quant:          make(map[string][2]Tensor),
	}
	c.countUses(e, make(map[egraph.Id]bool))
	if e.Op == OpOutputs {
		if err := c.emitOutputs(e, out); err != nil {
			return nil, fmt.Errorf("compile %s: %w", name, err)
		}
		return c.plan, nil
	}
	if err := c.emit(e, name+"_out", out); err != nil {
		return nil, fmt.Errorf("compile %s: %w", name, err)
	}
	return c.plan, nil
}

type compiler struct {
	plan           *Plan
	inputs         map[string]bool
	done           map[egraph.Id]string   // e-class → buffer holding it
	multi          map[egraph.Id][]Tensor // e-class → buffers holding a multi-output op
	uses           map[egraph.Id]int      // e-class → terms reading it
	temps          int
	umma           bool                 // lower gemms to UMMAGEMM where they fit
	pdl            bool                 // opt-in PDL emission on lowered RowKernels
	sumPrecision   SumPrecision         // optional pre-norm precision expectation for RowKernels
	reductionOrder RowReductionOrder    // opt-in reduction/inv-RMS schedule on lowered RowKernels
	quant          map[string][2]Tensor // x → its NVFP4Quant outputs
}

// UMMATarget reports whether target, an nvcc -arch value, has the tcgen05
// tensor cores [UMMAGEMM] uses, as probed with ptxas and recorded in
// [cudadevicetable]. The empty target, no particular GPU, has none. A
// target the table has not probed for tcgen05 is an error.
func UMMATarget(target string) (bool, error) {
	if target == "" {
		return false, nil
	}
	a := devicetable.Ask(target, "tcgen05")
	if !a.Measured {
		return false, fmt.Errorf("target %s was never probed for tcgen05", target)
	}
	return a.Supported, nil
}

// countUses records in c.uses how many e-classes of e read each e-class.
// An extracted term may repeat a class as distinct nodes, so readers are
// counted once per class.
func (c *compiler) countUses(e *egraph.Expr, seen map[egraph.Id]bool) {
	if e.Class != 0 {
		if seen[e.Class] {
			return
		}
		seen[e.Class] = true
	}
	for _, k := range e.Children {
		if k.Class != 0 {
			c.uses[k.Class]++
		}
		c.countUses(k, seen)
	}
}

func (c *compiler) input(t Tensor) {
	if !c.inputs[t.Name] {
		c.inputs[t.Name] = true
		c.plan.Inputs = append(c.plan.Inputs, t)
	}
}

// buffer returns the name of a buffer holding e, emitting kernels as needed.
func (c *compiler) buffer(e *egraph.Expr) (Tensor, error) {
	if e.Op == OpOutput || e.Op == OpOutputs {
		return Tensor{}, fmt.Errorf("compile: misplaced %s (only valid at root of a multi-output plan)", e.Op)
	}
	if t, ok := e.Data.(Tensor); ok {
		c.input(t)
		return t, nil
	}
	if t, ok, err := c.modelProjectionBuffer(e); ok || err != nil {
		return t, err
	}
	if name, ok := c.done[e.Class]; ok && e.Class != 0 {
		for _, t := range c.plan.Temps {
			if t.Name == name {
				return t, nil
			}
		}
	}
	c.temps++
	name := fmt.Sprintf("%s_t%d", c.plan.Name, c.temps)
	if err := c.emit(e, name, defaultTempDType(e)); err != nil {
		return Tensor{}, err
	}
	return c.plan.Temps[len(c.plan.Temps)-1], nil
}

// emit appends the kernels computing e into a new tensor dst.
func (c *compiler) emit(e *egraph.Expr, dst string, d DType) error {
	if e.Op == OpOutput || e.Op == OpOutputs {
		return fmt.Errorf("compile: misplaced %s (only valid at root of a multi-output plan)", e.Op)
	}
	if e.Op == OpCast {
		cd, ok := e.Children[0].Data.(DType)
		if !ok {
			return fmt.Errorf("cast without dtype")
		}
		// Computing the operand straight into d records dst as the
		// operand's buffer, so it is right only when nothing else reads the
		// operand or the operand is d already; otherwise the cast is a row
		// kernel over the operand's own buffer.
		if x := e.Children[1]; cd == d && (c.uses[x.Class] <= 1 || defaultTempDType(x) == d) {
			return c.emit(x, dst, d)
		}
	}
	shape, err := shapeOf(e)
	if err != nil {
		return err
	}
	t := Tensor{Name: dst, DType: d, Shape: shape}
	beforeKernels := len(c.plan.Kernels)
	switch {
	case e.Op == OpMatMul:
		gemmExpr := &egraph.Expr{
			Op:       OpGEMM,
			Class:    e.Class,
			Children: []*egraph.Expr{{Op: "fn:$0"}, e.Children[0], e.Children[1]},
		}
		if err := c.gemm(gemmExpr, t, false); err != nil {
			return err
		}
	case e.Op == OpGEMM:
		if err := c.gemm(e, t, false); err != nil {
			return err
		}
	case isModelOp(e.Op):
		if err := c.emitModel(e, t); err != nil {
			return err
		}
	default:
		if err := c.rows(e, t); err != nil {
			return err
		}
	}
	if len(c.plan.Kernels) > beforeKernels {
		last := &c.plan.Kernels[len(c.plan.Kernels)-1]
		if last.EClass == 0 && e.Class != 0 {
			last.EClass = e.Class
		}
		if last.ChosenENode == "" {
			last.ChosenENode = e.Op
		}
		if len(last.FusedMembers) == 0 && last.ChosenENode != "" {
			last.FusedMembers = []string{last.ChosenENode}
		}
		if len(last.MemberClasses) == 0 && last.EClass != 0 {
			last.MemberClasses = []egraph.Id{last.EClass}
		}
		if len(last.Shape) == 0 && len(t.Shape) > 0 {
			last.Shape = slices.Clone(t.Shape)
		}
	}
	if dst == c.plan.Name+"_out" {
		c.plan.Output = t
	} else {
		c.plan.Temps = append(c.plan.Temps, t)
	}
	if e.Class != 0 {
		c.done[e.Class] = dst
	}
	return nil
}

// gemm appends the kernel computing the gemm term e into out. With glu,
// e's weight rows are two halves whose products the epilogue pairs (see
// [SkinnyGEMM.GLU]); the caller checks [compiler.skinny] first.
func (c *compiler) gemm(e *egraph.Expr, out Tensor, glu bool) error {
	f, ok := lambdaOf(egraph.ENode{Op: e.Children[0].Op})
	if !ok {
		return fmt.Errorf("gemm: bad epilogue %q", e.Children[0].Op)
	}
	x, err := c.gemmX(e.Children[1])
	if err != nil {
		return err
	}
	if x.DType != BF16 && (x.DType != F32 || !c.skinny(x.Shape)) || len(x.Shape) != 2 {
		return fmt.Errorf("gemm: x must be a BF16 matrix, have %v %v (cast it)", x.DType, x.Shape)
	}
	w := e.Children[2]
	g := SkinnyGEMM{Name: c.plan.Name + "_" + out.Name, MaxM: x.Shape[0], Out: out.DType, Epilogue: f, K: x.Shape[1], X: x.DType, GLU: glu}
	args := []string{x.Name}
	switch w.Op {
	case OpHiLo:
		g.Weight = WeightBF16HiLo
		for _, k := range w.Children {
			t, ok := k.Data.(Tensor)
			if !ok || t.DType != BF16 {
				return fmt.Errorf("gemm: hilo weights must be BF16 inputs")
			}
			c.input(t)
			args = append(args, t.Name)
			g.N = t.Shape[0]
		}
	case OpNVFP4:
		g.Weight = WeightNVFP4
		for _, k := range w.Children {
			t, ok := k.Data.(Tensor)
			if !ok {
				return fmt.Errorf("gemm: nvfp4 operands must be inputs")
			}
			c.input(t)
			args = append(args, t.Name)
		}
		g.N = w.Children[0].Data.(Tensor).Shape[0]
	default:
		t, ok := w.Data.(Tensor)
		if !ok || t.DType != BF16 || len(t.Shape) != 2 {
			return fmt.Errorf("gemm: weight must be a BF16 [N, K] input, hilo or nvfp4")
		}
		c.input(t)
		g.Weight = WeightBF16
		g.N = t.Shape[0]
		args = append(args, t.Name)
	}
	m, n := x.Shape[0], g.N
	if glu {
		n /= 2
	}
	for i, k := range e.Children[3:] {
		t, err := c.buffer(k)
		if err != nil {
			return err
		}
		var bc Broadcast
		switch {
		case slices.Equal(trim1(t.Shape), []int{n}) && t.Shape[len(t.Shape)-1] == n:
			bc = PerCol
		case slices.Equal(t.Shape, []int{m, n}):
			bc = Full
		case slices.Equal(t.Shape, []int{m, 1}) || slices.Equal(t.Shape, []int{m}):
			bc = PerRow
		default:
			return fmt.Errorf("gemm: epilogue operand %d shaped %v does not broadcast to [%d %d]", i+1, t.Shape, m, n)
		}
		if t.DType != F32 && t.DType != BF16 {
			return fmt.Errorf("gemm: epilogue operand %s is %v", t.Name, t.DType)
		}
		g.Extras = append(g.Extras, Operand{Name: fmt.Sprintf("e%d", i+1), DType: t.DType, Broadcast: bc})
		args = append(args, t.Name)
	}
	args = append(args, out.Name)
	chosen := e.Op
	if chosen == "" {
		chosen = OpGEMM
	}
	members := []string{chosen}
	var memberClasses []egraph.Id
	if e.Class != 0 {
		memberClasses = append(memberClasses, e.Class)
	}
	if len(e.Children) > 0 && e.Children[0].Op != "" && e.Children[0].Op != "fn:$0" {
		members = append(members, e.Children[0].Op)
		if e.Children[0].Class != 0 && !slices.Contains(memberClasses, e.Children[0].Class) {
			memberClasses = append(memberClasses, e.Children[0].Class)
		}
	}
	if len(e.Children) > 1 && e.Children[1].Op == OpCast && len(e.Children[1].Children) == 2 {
		if t, ok := e.Children[1].Children[1].Data.(Tensor); ok && t.DType == F32 && c.skinny(t.Shape) {
			members = append(members, OpCast)
			if e.Children[1].Class != 0 && !slices.Contains(memberClasses, e.Children[1].Class) {
				memberClasses = append(memberClasses, e.Children[1].Class)
			}
		}
	}
	if w.Op == OpHiLo || w.Op == OpNVFP4 {
		members = append(members, w.Op)
		if w.Class != 0 && !slices.Contains(memberClasses, w.Class) {
			memberClasses = append(memberClasses, w.Class)
		}
	}
	if g.X == BF16 && !glu {
		if ok, err := c.ummaGEMM(g, x, args, m); ok || err != nil {
			if ok && len(c.plan.Kernels) > 0 {
				last := &c.plan.Kernels[len(c.plan.Kernels)-1]
				last.EClass = e.Class
				last.ChosenENode = chosen
				last.FusedMembers = members
				last.MemberClasses = memberClasses
				last.Shape = slices.Clone(out.Shape)
			}
			return err
		}
	}
	if m > 16 {
		t := TileGEMM{Name: g.Name, N: g.N, K: g.K, Weight: g.Weight, Out: g.Out, Epilogue: g.Epilogue, Extras: g.Extras}
		if t.N%128 != 0 {
			t.BN = 64
		}
		if m <= 64 {
			t.BM = 64
		}
		if _, err := t.norm(); err != nil {
			return err
		}
		c.plan.Kernels = append(c.plan.Kernels, PlanKernel{
			Tile:          &t,
			M:             m,
			Args:          args,
			EClass:        e.Class,
			ChosenENode:   chosen,
			FusedMembers:  members,
			MemberClasses: memberClasses,
			Shape:         slices.Clone(out.Shape),
		})
		return nil
	}
	if _, err := g.norm(); err != nil {
		return err
	}
	c.plan.Kernels = append(c.plan.Kernels, PlanKernel{
		GEMM:          &g,
		M:             m,
		Args:          args,
		EClass:        e.Class,
		ChosenENode:   chosen,
		FusedMembers:  members,
		MemberClasses: memberClasses,
		Shape:         slices.Clone(out.Shape),
	})
	return nil
}

// FuseTails runs each row kernel that would launch a single CTA right
// after the skinny gemm whose output it reads, over that gemm's rows, as
// the gemm's tail ([SkinnyGEMM.Tail]): the gemm's last block runs it, so
// the plan launches one kernel fewer. Each fused gemm gets an I32 counter
// temporary named after it, which the caller zeroes once before the first
// launch. FuseTails reports the number of row kernels it folded.
func (p *Plan) FuseTails() int {
	var ks []PlanKernel
	n := 0
	for i := 0; i < len(p.Kernels); i++ {
		k := p.Kernels[i]
		if i+1 < len(p.Kernels) {
			if f, count, ok := tailOf(k, p.Kernels[i+1]); ok {
				ks = append(ks, f)
				p.Temps = append(p.Temps, count)
				n++
				i++
				continue
			}
		}
		ks = append(ks, k)
	}
	p.Kernels = ks
	return n
}

// tailOf returns gk with rk as its tail and the tail's counter, if rk can
// be gk's tail.
func tailOf(gk, rk PlanKernel) (PlanKernel, Tensor, bool) {
	if gk.GEMM == nil || gk.GEMM.Tail != nil || rk.Row == nil || rk.Rows != gk.M {
		return gk, Tensor{}, false
	}
	if grid, _ := rk.Row.Grid(rk.Rows); grid[0] != 1 {
		return gk, Tensor{}, false
	}
	g, err := gk.GEMM.norm()
	if err != nil {
		return gk, Tensor{}, false
	}
	out := len(gk.Args) - 1
	if g.SplitK > 1 {
		out--
	}
	if out < 0 || !slices.Contains(rk.Args, gk.Args[out]) {
		return gk, Tensor{}, false
	}
	t := *gk.GEMM
	t.Tail, t.TailIn = rk.Row, gk.Args[out]
	if _, err := t.norm(); err != nil {
		return gk, Tensor{}, false
	}
	count := Tensor{Name: t.Name + "_count", DType: I32, Shape: []int{1}}
	gk.GEMM = &t
	gk.Args = slices.Clone(gk.Args)
	for _, a := range rk.Args {
		if a != t.TailIn {
			gk.Args = append(gk.Args, a)
		}
	}
	gk.Args = append(gk.Args, count.Name)
	gk.FusedMembers = slices.Clone(gk.FusedMembers)
	if len(rk.FusedMembers) > 0 {
		gk.FusedMembers = append(gk.FusedMembers, rk.FusedMembers...)
	} else if rk.ChosenENode != "" {
		gk.FusedMembers = append(gk.FusedMembers, rk.ChosenENode)
	}
	gk.MemberClasses = slices.Clone(gk.MemberClasses)
	for _, cid := range rk.MemberClasses {
		if cid != 0 && !slices.Contains(gk.MemberClasses, cid) {
			gk.MemberClasses = append(gk.MemberClasses, cid)
		}
	}
	if rk.EClass != 0 && !slices.Contains(gk.MemberClasses, rk.EClass) {
		gk.MemberClasses = append(gk.MemberClasses, rk.EClass)
	}
	if len(rk.Shape) > 0 {
		gk.Shape = slices.Clone(rk.Shape)
	}
	gk.LoopCarried = gk.LoopCarried || rk.LoopCarried
	return gk, count, true
}

// skinny reports whether a gemm over x shaped xs lowers to a
// [SkinnyGEMM], the form whose x may be F32 and whose epilogue may pair
// weight rows.
func (c *compiler) skinny(xs []int) bool {
	return !c.umma && len(xs) == 2 && xs[0] <= 16
}

// gemmX returns the buffer holding a gemm's x. A skinny gemm reads a cast
// of an F32 input to BF16 from the input itself and rounds as it loads, so
// the cast needs no kernel.
func (c *compiler) gemmX(x *egraph.Expr) (Tensor, error) {
	if x.Op == OpCast && len(x.Children) == 2 {
		t, ok := x.Children[1].Data.(Tensor)
		if d, _ := x.Children[0].Data.(DType); ok && d == BF16 && t.DType == F32 && c.skinny(t.Shape) {
			c.input(t)
			return t, nil
		}
	}
	return c.buffer(x)
}

// ummaGEMM appends g as a UMMAGEMM over m rows of x, reporting false if c
// does not lower to UMMAGEMM or g does not fit one. args are g's
// SkinnyGEMM arguments.
func (c *compiler) ummaGEMM(g SkinnyGEMM, x Tensor, args []string, m int) (bool, error) {
	if !c.umma || g.Weight != WeightBF16 && g.Weight != WeightNVFP4 {
		return false, nil
	}
	u := UMMAGEMM{Name: g.Name, N: g.N, K: g.K, Weight: g.Weight, Out: g.Out, Epilogue: g.Epilogue, Extras: g.Extras}
	switch {
	case m <= 128:
		u.MaxM = m
	case g.N%128 == 0:
		u.BN = 128
	default:
		u.BN = 64
	}
	if _, err := u.norm(); err != nil {
		return false, nil
	}
	if g.Weight == WeightNVFP4 {
		q, ok := c.quant[x.Name]
		if !ok {
			quant := NVFP4Quant{Name: g.Name + "_quant", K: g.K}
			q = [2]Tensor{
				{Name: g.Name + "_xq", DType: U8, Shape: []int{m, g.K / 2}},
				{Name: g.Name + "_xsf", DType: U8, Shape: []int{m, g.K / 16}},
			}
			c.plan.Temps = append(c.plan.Temps, q[0], q[1])
			c.plan.Kernels = append(c.plan.Kernels, PlanKernel{Quant: &quant, M: m, Args: []string{x.Name, q[0].Name, q[1].Name}})
			c.quant[x.Name] = q
		}
		// args are x, w, w_sf, w_gs, extras..., out.
		args = append([]string{q[0].Name, q[1].Name}, args[1:]...)
	}
	c.plan.Kernels = append(c.plan.Kernels, PlanKernel{UMMA: &u, M: m, Args: args})
	return true, nil
}

func trim1(s []int) []int {
	for len(s) > 1 && s[0] == 1 {
		s = s[1:]
	}
	return s
}

func (c *compiler) checkRowKernel(k *RowKernel, allowFallback bool) error {
	if allowFallback && c.reductionOrder == RowOrderFlashInfer0618 {
		k.ReductionOrder = RowOrderDefault
		if _, err := k.check(); err != nil {
			return err
		}
		k.ReductionOrder = RowOrderFlashInfer0618
		if _, err := k.check(); err != nil {
			k.ReductionOrder = RowOrderDefault
		}
		return nil
	}
	k.ReductionOrder = c.reductionOrder
	_, err := k.check()
	return err
}

// rows lowers a map/reduce tree with out's shape to one RowKernel.
func (c *compiler) rows(e *egraph.Expr, out Tensor) error {
	if e.Op == OpOutput || e.Op == OpOutputs {
		return fmt.Errorf("rows: misplaced %s (only valid at root of a multi-output plan)", e.Op)
	}
	if len(out.Shape) == 0 {
		return fmt.Errorf("rows: scalar result")
	}
	domain := out.Shape
	d := domain[len(domain)-1]
	nrows := size(domain) / d
	k := &RowKernel{Name: c.plan.Name + "_" + out.Name, D: d, PDL: c.pdl, SumPrecision: c.sumPrecision}
	rb := &rowBuilder{c: c, k: k, domain: domain, names: make(map[egraph.Id]string), bufs: make(map[string]bool)}
	v, err := rb.value(e)
	if err != nil {
		return err
	}
	if !rb.isVector(v) {
		return fmt.Errorf("rows: result is not a row of %d values", d)
	}
	group, gs, rs, err := rowGeometry(domain, compact(domain), 0)
	if err != nil {
		return err
	}
	k.Outputs = append(k.Outputs, RowTensor{Name: out.Name, DType: out.DType, Kind: RowData, Value: v, Group: group, GroupStride: gs, RowStride: rs})
	isTemp := out.Name != c.plan.Name+"_out"
	if err := c.checkRowKernel(k, isTemp); err != nil {
		return err
	}
	pk := PlanKernel{
		Row:           k,
		Rows:          nrows,
		EClass:        e.Class,
		ChosenENode:   e.Op,
		FusedMembers:  slices.Clone(rb.members),
		MemberClasses: slices.Clone(rb.memberClasses),
		Shape:         slices.Clone(out.Shape),
	}
	for _, p := range k.params()[1:] {
		f := strings.Fields(p)
		pk.Args = append(pk.Args, f[len(f)-1])
	}
	c.plan.Kernels = append(c.plan.Kernels, pk)
	return nil
}

// emitOutputs lowers a multi-output OpOutputs root into one fused RowKernel
// sharing common subterms across all outputs (for example, fused residual_add
// + RMSNorm writing both residual_out and norm_out).
func (c *compiler) emitOutputs(e *egraph.Expr, defaultOut DType) error {
	if len(e.Children) == 0 {
		return fmt.Errorf("outputs: empty")
	}
	type outItem struct {
		tensor Tensor
		expr   *egraph.Expr
	}
	items := make([]outItem, len(e.Children))
	seenNames := make(map[string]bool, len(e.Children))
	var domain []int
	for i, ch := range e.Children {
		var spec OutputSpec
		target := ch
		if ch.Op == OpOutput {
			if len(ch.Children) != 2 {
				return fmt.Errorf("outputs: malformed output node %d", i)
			}
			s, ok := ch.Children[0].Data.(OutputSpec)
			if !ok {
				return fmt.Errorf("outputs: output %d missing spec", i)
			}
			spec = s
			target = ch.Children[1]
		}
		if target.Op == OpOutput || target.Op == OpOutputs {
			return fmt.Errorf("outputs: nested %s is not allowed", target.Op)
		}
		if spec.Name == "" {
			spec.Name = fmt.Sprintf("%s_out%d", c.plan.Name, i)
		}
		if !cIdent(spec.Name) {
			return fmt.Errorf("outputs: bad output name %q", spec.Name)
		}
		if seenNames[spec.Name] {
			return fmt.Errorf("outputs: duplicate output name %q", spec.Name)
		}
		seenNames[spec.Name] = true
		if spec.DType == 0 {
			spec.DType = defaultOut
		}
		shape, err := shapeOf(target)
		if err != nil {
			return err
		}
		if len(shape) == 0 {
			return fmt.Errorf("outputs: %s has scalar shape", spec.Name)
		}
		if len(domain) == 0 && shape[len(shape)-1] > 1 {
			domain = shape
		}
		items[i] = outItem{
			tensor: Tensor{Name: spec.Name, DType: spec.DType, Shape: slices.Clone(shape)},
			expr:   target,
		}
	}
	if len(domain) == 0 {
		return fmt.Errorf("outputs: need at least one row-vector output")
	}
	d := domain[len(domain)-1]
	nrows := size(domain) / d
	group, gs, rs, err := rowGeometry(domain, compact(domain), 0)
	if err != nil {
		return err
	}
	k := &RowKernel{Name: c.plan.Name, D: d, PDL: c.pdl, SumPrecision: c.sumPrecision}
	rb := &rowBuilder{c: c, k: k, domain: domain, names: make(map[egraph.Id]string), bufs: make(map[string]bool)}
	outs := make([]Tensor, len(items))
	for i, it := range items {
		v, err := rb.value(it.expr)
		if err != nil {
			return err
		}
		if rb.isVector(v) {
			if !slices.Equal(it.tensor.Shape, domain) {
				return fmt.Errorf("outputs: %s shape %v does not match row domain %v", it.tensor.Name, it.tensor.Shape, domain)
			}
			k.Outputs = append(k.Outputs, RowTensor{
				Name:        it.tensor.Name,
				DType:       it.tensor.DType,
				Kind:        RowData,
				Value:       v,
				Group:       group,
				GroupStride: gs,
				RowStride:   rs,
			})
		} else {
			if size(it.tensor.Shape) != nrows {
				return fmt.Errorf("outputs: scalar output %s has %d elements, want %d rows", it.tensor.Name, size(it.tensor.Shape), nrows)
			}
			k.Outputs = append(k.Outputs, RowTensor{
				Name:  it.tensor.Name,
				DType: it.tensor.DType,
				Kind:  RowScalar,
				Value: v,
			})
		}
		outs[i] = it.tensor
	}
	if err := c.checkRowKernel(k, false); err != nil {
		return err
	}
	pk := PlanKernel{
		Row:           k,
		Rows:          nrows,
		EClass:        e.Class,
		ChosenENode:   e.Op,
		FusedMembers:  slices.Clone(rb.members),
		MemberClasses: slices.Clone(rb.memberClasses),
		Shape:         slices.Clone(outs[len(outs)-1].Shape),
	}
	for _, p := range k.params()[1:] {
		f := strings.Fields(p)
		pk.Args = append(pk.Args, f[len(f)-1])
	}
	c.plan.Kernels = append(c.plan.Kernels, pk)
	c.plan.Outputs = outs
	lastOut := outs[len(outs)-1]
	c.plan.Output = Tensor{Name: lastOut.Name, DType: lastOut.DType, Shape: slices.Clone(lastOut.Shape)}
	return nil
}

type rowBuilder struct {
	c             *compiler
	k             *RowKernel
	domain        []int
	names         map[egraph.Id]string
	vector        map[string]bool
	bufs          map[string]bool
	n             int
	members       []string
	memberClasses []egraph.Id
}

func (rb *rowBuilder) recordNode(e *egraph.Expr, label string) {
	if label == "" && e != nil {
		label = e.Op
	}
	if label != "" {
		rb.members = append(rb.members, label)
	}
	if e != nil && e.Class != 0 && !slices.Contains(rb.memberClasses, e.Class) {
		rb.memberClasses = append(rb.memberClasses, e.Class)
	}
}

func (rb *rowBuilder) fresh(prefix string) string {
	rb.n++
	return fmt.Sprintf("%s%d", prefix, rb.n)
}

// value returns the RowKernel name holding e.
func (rb *rowBuilder) value(e *egraph.Expr) (string, error) {
	if rb.vector == nil {
		rb.vector = make(map[string]bool)
	}
	if n, ok := rb.names[e.Class]; ok && e.Class != 0 {
		return n, nil
	}
	n, err := rb.value1(e)
	if err != nil {
		return "", err
	}
	if e.Class != 0 {
		rb.names[e.Class] = n
	}
	return n, nil
}

func (rb *rowBuilder) def(v RowValue, vector bool) string {
	rb.k.Values = append(rb.k.Values, v)
	rb.vector[v.Name] = vector
	return v.Name
}

func (rb *rowBuilder) value1(e *egraph.Expr) (string, error) {
	switch e.Op {
	case OpOutput, OpOutputs:
		return "", fmt.Errorf("rows: misplaced %s (only valid at root of a multi-output plan)", e.Op)
	case OpMap:
		f, ok := lambdaOf(egraph.ENode{Op: e.Children[0].Op})
		if !ok {
			return "", fmt.Errorf("rows: bad lambda %q", e.Children[0].Op)
		}
		var args []string
		vec := false
		for _, k := range e.Children[1:] {
			a, err := rb.arg(k)
			if err != nil {
				return "", err
			}
			args = append(args, a)
			vec = vec || rb.isVector(a)
		}
		rb.recordNode(e, e.Op+":"+e.Children[0].Op)
		return rb.def(RowValue{Name: rb.fresh("v"), Body: f, Args: args}, vec), nil
	case OpReduceSum, OpReduceMax:
		a, err := rb.arg(e.Children[0])
		if err != nil {
			return "", err
		}
		if !rb.isVector(a) {
			return "", fmt.Errorf("rows: reduction over a row scalar")
		}
		op := "sum"
		if e.Op == OpReduceMax {
			op = "max"
		}
		rb.recordNode(e, e.Op)
		return rb.def(RowValue{Name: rb.fresh("s"), Reduce: op, Body: Identity, Args: []string{a}}, false), nil
	case OpCast:
		dt, _ := e.Children[0].Data.(DType)
		a, err := rb.arg(e.Children[1])
		if err != nil {
			return "", err
		}
		body := Identity
		switch dt {
		case BF16:
			body = MustLambda("(bf16 $0)")
		case E4M3:
			body = MustLambda("(e4m3 $0)")
		case F32:
		default:
			return "", fmt.Errorf("rows: cast to %v", dt)
		}
		rb.recordNode(e, e.Op)
		return rb.def(RowValue{Name: rb.fresh("v"), Body: body, Args: []string{a}}, rb.isVector(a)), nil
	}
	a, err := rb.arg(e)
	if err != nil {
		return "", err
	}
	if strings.HasPrefix(a, "~") || a == "col" || a == "sgn" {
		return rb.def(RowValue{Name: rb.fresh("v"), Body: Identity, Args: []string{a}}, true), nil
	}
	return a, nil
}

func (rb *rowBuilder) isVector(a string) bool {
	if a == "col" || a == "sgn" || strings.HasPrefix(a, "~") {
		return true
	}
	if v, ok := rb.vector[a]; ok {
		return v
	}
	for _, in := range rb.k.Inputs {
		if in.Name == a {
			return in.Kind == RowData || in.Kind == ColVector
		}
	}
	return false
}

// arg returns the RowValue argument for e: an input, a value, or a special.
func (rb *rowBuilder) arg(e *egraph.Expr) (string, error) {
	switch e.Op {
	case OpOutput, OpOutputs:
		return "", fmt.Errorf("rows: misplaced %s (only valid at root of a multi-output plan)", e.Op)
	case OpCol, OpSgn:
		rb.recordNode(e, e.Op)
		return e.Op, nil
	case OpPair:
		v, err := rb.value(e.Children[0])
		if err != nil {
			return "", err
		}
		rb.recordNode(e, e.Op)
		return "~" + v, nil
	case OpMap, OpReduceSum, OpReduceMax, OpCast:
		return rb.value(e)
	}
	if n, ok := rb.names[e.Class]; ok && e.Class != 0 {
		return n, nil
	}
	// A view of a buffer: a leaf, a gemm result, or slices and reshapes of one.
	view, err := rb.view(e)
	if err != nil {
		return "", err
	}
	in, err := rb.classify(view)
	if err != nil {
		return "", err
	}
	in.Name = rb.fresh("in")
	rb.k.Inputs = append(rb.k.Inputs, in)
	if e.Class != 0 {
		rb.names[e.Class] = in.Name
	}
	return in.Name, nil
}

// A view is an affine window onto a buffer.
type view struct {
	buf     Tensor
	offset  int
	shape   []int
	strides []int
}

func compact(shape []int) []int {
	s := make([]int, len(shape))
	n := 1
	for i := len(shape) - 1; i >= 0; i-- {
		s[i] = n
		n *= shape[i]
	}
	return s
}

func (rb *rowBuilder) view(e *egraph.Expr) (view, error) {
	switch e.Op {
	case OpOutput, OpOutputs:
		return view{}, fmt.Errorf("rows: misplaced %s (only valid at root of a multi-output plan)", e.Op)
	case OpSlice:
		v, err := rb.view(e.Children[0])
		if err != nil {
			return view{}, err
		}
		start, _ := e.Children[1].Data.(int)
		n, _ := e.Children[2].Data.(int)
		last := len(v.shape) - 1
		if start < 0 || n < 1 || start+n > v.shape[last] {
			return view{}, fmt.Errorf("rows: bad slice")
		}
		v.offset += start * v.strides[last]
		v.shape = append(slices.Clone(v.shape[:last]), n)
		rb.recordNode(e, e.Op)
		return v, nil
	case OpReshape:
		v, err := rb.view(e.Children[0])
		if err != nil {
			return view{}, err
		}
		dims, _ := e.Children[1].Data.(Dims)
		if size(dims.Shape) != size(v.shape) {
			return view{}, fmt.Errorf("rows: bad reshape")
		}
		if slices.Equal(v.strides, compact(v.shape)) {
			v.shape, v.strides = slices.Clone(dims.Shape), compact(dims.Shape)
			rb.recordNode(e, e.Op)
			return v, nil
		}
		// Split the last axis of a strided view: [..., a*b] -> [..., a, b].
		last := len(v.shape) - 1
		if len(dims.Shape) == len(v.shape)+1 && slices.Equal(dims.Shape[:last], v.shape[:last]) && v.strides[last] == 1 {
			b := dims.Shape[last+1]
			v.shape = slices.Clone(dims.Shape)
			v.strides = append(slices.Clone(v.strides[:last]), b, 1)
			rb.recordNode(e, e.Op)
			return v, nil
		}
		return view{}, fmt.Errorf("rows: reshape of a strided view %v to %v", v.shape, dims.Shape)
	}
	t, err := rb.c.buffer(e)
	if err != nil {
		return view{}, err
	}
	return view{buf: t, shape: slices.Clone(t.Shape), strides: compact(t.Shape)}, nil
}

// classify turns a view into a RowTensor input relative to the row domain.
func (rb *rowBuilder) classify(v view) (RowTensor, error) {
	dom := rb.domain
	if len(v.shape) > len(dom) {
		return RowTensor{}, fmt.Errorf("rows: operand rank %d above domain %v", len(v.shape), dom)
	}
	// Left-pad to the domain's rank.
	pad := len(dom) - len(v.shape)
	shape := append(make([]int, 0, len(dom)), v.shape...)
	strides := append(make([]int, 0, len(dom)), v.strides...)
	for range pad {
		shape = append([]int{1}, shape...)
		strides = append([]int{0}, strides...)
	}
	in := RowTensor{DType: v.buf.DType, Offset: v.offset, Buffer: v.buf.Name, Dynamic: !rb.c.inputs[v.buf.Name]}
	last := len(dom) - 1
	ones := func(s []int) bool {
		for _, d := range s {
			if d != 1 {
				return false
			}
		}
		return true
	}
	switch {
	case slices.Equal(shape, dom):
		if strides[last] != 1 {
			return RowTensor{}, fmt.Errorf("rows: operand columns are strided")
		}
		g, gs, rs, err := rowGeometry(dom, strides, v.offset)
		if err != nil {
			return RowTensor{}, err
		}
		in.Kind, in.Group, in.GroupStride, in.RowStride = RowData, g, gs, rs
	case ones(shape[:last]) && shape[last] == dom[last]:
		if strides[last] != 1 {
			return RowTensor{}, fmt.Errorf("rows: column vector is strided")
		}
		in.Kind = ColVector
	case ones(shape):
		in.Kind = Scalar
	case shape[last] == 1:
		// A prefix of the domain's leading dims, then ones: one value per row group.
		i := 0
		for i < last && shape[i] == dom[i] {
			i++
		}
		if !ones(shape[i:]) || !slices.Equal(strides[:i], compact(shape)[:i]) {
			return RowTensor{}, fmt.Errorf("rows: operand %v does not broadcast to %v", v.shape, dom)
		}
		in.Kind, in.Group = RowScalar, size(dom[i:last])
	default:
		return RowTensor{}, fmt.Errorf("rows: operand %v does not broadcast to %v", v.shape, dom)
	}
	return in, nil
}

// rowGeometry maps the leading dims of a strided [d0, ..., dk, D] view onto
// RowTensor's (group, group stride, row stride) addressing.
func rowGeometry(dom, strides []int, offset int) (group, gs, rs int, err error) {
	lead := dom[:len(dom)-1]
	st := strides[:len(strides)-1]
	switch len(lead) {
	case 0:
		return 1, dom[0], dom[0], nil
	case 1:
		return 1, st[0], st[0], nil
	}
	// Merge all but the last leading dim into one, if compact among themselves.
	k := len(lead) - 1
	for i := 0; i < k-1; i++ {
		if st[i] != st[i+1]*lead[i+1] {
			return 0, 0, 0, fmt.Errorf("rows: leading dims %v are not mergeable", lead)
		}
	}
	return lead[k], st[k-1], st[k], nil
}

// shapeOf infers e's shape.
func shapeOf(e *egraph.Expr) ([]int, error) {
	if t, ok := e.Data.(Tensor); ok {
		return t.Shape, nil
	}
	kid := func(i int) ([]int, error) { return shapeOf(e.Children[i]) }
	switch e.Op {
	case OpMap:
		var shapes [][]int
		for i := 1; i < len(e.Children); i++ {
			s, err := kid(i)
			if err != nil {
				return nil, err
			}
			shapes = append(shapes, s)
		}
		return broadcastShape(shapes...)
	case OpReduceSum, OpReduceMax:
		s, err := kid(0)
		if err != nil {
			return nil, err
		}
		return append(slices.Clone(s[:len(s)-1]), 1), nil
	case OpSlice:
		s, err := kid(0)
		if err != nil {
			return nil, err
		}
		n, _ := e.Children[2].Data.(int)
		return append(slices.Clone(s[:len(s)-1]), n), nil
	case OpReshape:
		dims, ok := e.Children[1].Data.(Dims)
		if !ok {
			return nil, fmt.Errorf("reshape without dims")
		}
		return dims.Shape, nil
	case OpCast:
		return kid(1)
	case OpCol, OpSgn, OpPair:
		return kid(0)
	case OpOutput:
		return kid(1)
	case OpOutputs:
		if len(e.Children) == 0 {
			return nil, fmt.Errorf("outputs: empty")
		}
		return kid(len(e.Children) - 1)
	case OpMatMul, OpGEMM:
		xi, wi := 0, 1
		if e.Op == OpGEMM {
			xi, wi = 1, 2
		}
		x, err := kid(xi)
		if err != nil {
			return nil, err
		}
		w := e.Children[wi]
		var n int
		switch w.Op {
		case OpHiLo, OpNVFP4:
			s, err := shapeOf(w.Children[0])
			if err != nil {
				return nil, err
			}
			n = s[0]
		default:
			s, err := shapeOf(w)
			if err != nil {
				return nil, err
			}
			n = s[0]
		}
		mm := []int{x[0], n}
		if e.Op == OpMatMul {
			return mm, nil
		}
		shapes := [][]int{mm}
		for i := 3; i < len(e.Children); i++ {
			s, err := kid(i)
			if err != nil {
				return nil, err
			}
			shapes = append(shapes, s)
		}
		return broadcastShape(shapes...)
	}
	return shapeOfModel(e)
}

// tileRunArgs returns args, the tensors a run function passes to g's
// launcher, with each tensor whose element type is not the parameter's
// reinterpreted as the parameter's type: a WGMMA tile with Repacked NVFP4
// weights reads the U8 weight tensor as 32-bit words.
func tileRunArgs(g TileGEMM, args []string, dtypes map[string]DType) ([]string, error) {
	g, err := g.norm()
	if err != nil {
		return nil, err
	}
	params := g.params()[1:]
	if len(params) != len(args) {
		return nil, fmt.Errorf("tile gemm %s: %d args for %d parameters", g.Name, len(args), len(params))
	}
	out := slices.Clone(args)
	for i, decl := range params {
		dt, ok := dtypes[args[i]]
		if !ok {
			continue
		}
		f := strings.Fields(decl)
		typ := strings.Join(slices.DeleteFunc(f[:len(f)-1], func(s string) bool { return s == "__restrict__" }), " ")
		elem := strings.TrimSuffix(strings.TrimPrefix(typ, "const "), "*")
		if elem != dt.cType() {
			out[i] = fmt.Sprintf("reinterpret_cast<%s>(%s)", typ, args[i])
		}
	}
	return out, nil
}

// Source returns one load_inline translation unit with every kernel of the
// plan and a host function
//
//	void Name_run(<inputs...>, <temps...>, <output>, cudaStream_t stream)
//
// that launches them in order. Split-K GEMMs are not used by plans, and
// a split-K [SkinnyMMA] is an error.
func (p *Plan) Source() (string, error) {
	var b strings.Builder
	b.WriteString(Prelude)
	for _, k := range p.Kernels {
		src, l, err := k.source()
		if err != nil {
			return "", fmt.Errorf("plan %s: %w", p.Name, err)
		}
		b.WriteString("\n" + src + "\n" + l)
	}
	mutatedInputs := make(map[string]bool)
	for _, k := range p.Kernels {
		if k.RoPE != nil && len(k.Args) >= 3 {
			for _, a := range k.Args[len(k.Args)-3:] {
				mutatedInputs[a] = true
			}
		}
	}
	dtypes := make(map[string]DType)
	var params []string
	for _, t := range p.Inputs {
		dtypes[t.Name] = t.DType
		qual := "const "
		if mutatedInputs[t.Name] {
			qual = ""
		}
		params = append(params, qual+t.DType.cType()+"* "+t.Name)
	}
	outs := p.Outputs
	if len(outs) == 0 {
		outs = []Tensor{p.Output}
	}
	for _, t := range append(slices.Clone(p.Temps), outs...) {
		dtypes[t.Name] = t.DType
		params = append(params, t.DType.cType()+"* "+t.Name)
	}
	fmt.Fprintf(&b, "\ninline void %s_run(%s, cudaStream_t stream) {\n", p.Name, strings.Join(params, ", "))
	for _, k := range p.Kernels {
		switch {
		case k.GEMM != nil:
			fmt.Fprintf(&b, "    %s_launch(%d, %s, stream);\n", k.GEMM.Name, k.M, strings.Join(k.Args, ", "))
		case k.Tile != nil:
			args, err := tileRunArgs(*k.Tile, k.Args, dtypes)
			if err != nil {
				return "", fmt.Errorf("plan %s: %w", p.Name, err)
			}
			if k.Tile.Grouped {
				fmt.Fprintf(&b, "    %s_launch(%d, %d, %d, %s, stream);\n", k.Tile.Name, k.M, k.MaxRows, k.Experts, strings.Join(args, ", "))
			} else {
				fmt.Fprintf(&b, "    %s_launch(%d, %s, stream);\n", k.Tile.Name, k.M, strings.Join(args, ", "))
			}
		case k.MMA != nil:
			fmt.Fprintf(&b, "    %s_launch(%d, %s, stream);\n", k.MMA.Name, k.M, strings.Join(k.Args, ", "))
		case k.UMMA != nil:
			fmt.Fprintf(&b, "    %s_launch(%d, %s, stream);\n", k.UMMA.Name, k.M, strings.Join(k.Args, ", "))
		case k.Quant != nil:
			fmt.Fprintf(&b, "    %s_launch(%d, %s, stream);\n", k.Quant.Name, k.M, strings.Join(k.Args, ", "))
		case k.RoPE != nil:
			rows := k.M
			if rows <= 0 {
				rows = k.Rows
			}
			fmt.Fprintf(&b, "    %s_launch(%d, %s, stream);\n", k.RoPE.Name, rows, strings.Join(k.Args, ", "))
		case k.Attention != nil:
			// Args are q, k_cache, v_cache, page_table, seqlens, k_scale, v_scale, [gate,] out, ws;
			// Launcher expects max_pages after page_table.
			args := slices.Clone(k.Args)
			if len(args) >= 4 {
				args = append(args[:4], append([]string{fmt.Sprint(k.MaxPages)}, args[4:]...)...)
			}
			fmt.Fprintf(&b, "    %s_launch(%d, %d, %s, stream);\n", k.Attention.Name, k.Batch, k.MaxKeys, strings.Join(args, ", "))
		case k.TopK != nil:
			fmt.Fprintf(&b, "    %s_launch(%d, %s, stream);\n", k.TopK.Name, k.Rows, strings.Join(k.Args, ", "))
		case k.Align != nil:
			fmt.Fprintf(&b, "    %s_launch(%d, %s, stream);\n", k.Align.Name, k.Rows, strings.Join(k.Args, ", "))
		case k.ExpertSum != nil:
			fmt.Fprintf(&b, "    %s_launch(%d, %s, stream);\n", k.ExpertSum.Name, k.Rows, strings.Join(k.Args, ", "))
		default:
			fmt.Fprintf(&b, "    %s_launch(%d, %s, stream);\n", k.Row.Name, k.Rows, strings.Join(k.Args, ", "))
		}
	}
	b.WriteString("}\n")
	return b.String(), nil
}

// source returns k's kernel source and its host launcher.
func (k PlanKernel) source() (src, launcher string, err error) {
	var l string
	switch {
	case k.GEMM != nil:
		if src, err = k.GEMM.CUDA(); err == nil {
			l, err = k.GEMM.Launcher()
		}
	case k.Tile != nil:
		if src, err = k.Tile.CUDA(); err == nil {
			l, err = k.Tile.Launcher()
		}
	case k.MMA != nil:
		if k.MMA.WorkspaceBytes() > 0 {
			return "", "", fmt.Errorf("%s splits K and needs a workspace", k.MMA.Name)
		}
		if src, err = k.MMA.CUDA(); err == nil {
			l, err = k.MMA.Launcher()
		}
	case k.UMMA != nil:
		if src, err = k.UMMA.CUDA(); err == nil {
			l, err = k.UMMA.Launcher()
		}
	case k.Quant != nil:
		if src, err = k.Quant.CUDA(); err == nil {
			l, err = k.Quant.Launcher()
		}
	case k.RoPE != nil:
		if src, err = k.RoPE.CUDA(); err == nil {
			l, err = k.RoPE.Launcher()
		}
	case k.Attention != nil:
		if src, err = k.Attention.CUDA(); err == nil {
			l, err = k.Attention.Launcher()
		}
	case k.TopK != nil:
		if src, err = k.TopK.CUDA(); err == nil {
			l, err = k.TopK.Launcher()
		}
	case k.Align != nil:
		if src, err = k.Align.CUDA(); err == nil {
			l, err = k.Align.Launcher()
		}
	case k.ExpertSum != nil:
		if src, err = k.ExpertSum.CUDA(); err == nil {
			l, err = k.ExpertSum.Launcher()
		}
	default:
		if src, err = k.Row.CUDA(); err == nil {
			l, err = k.Row.Launcher()
		}
	}
	return src, l, err
}
