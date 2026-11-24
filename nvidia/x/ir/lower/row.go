package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/mega"
	"math"
	"strings"
)

// A RowKernel computes elementwise maps and reductions over rows of D values:
// per-head RMSNorm (D = 64), whole-row norms (D = 8192), gates, RoPE, casts,
// and stores to strided or scattered rows. One warp owns a row when D ≤ 1024
// and one block otherwise, of Threads threads or, when Threads is zero, of
// [RowThreads](D); each thread holds its row elements in registers, so every
// value is computed once and every tensor is read and written once. A thread
// moves its elements in chunks of up to 16 bytes of its widest data type, and
// consecutive threads move consecutive chunks.
//
// Rows are numbered r = 0..rows-1 at run time. A row tensor addresses row r,
// column c at
//
//	Offset + g·GroupStride + (r mod Group)·RowStride + c,  g = r / Group
//
// (Group 0 means 1), so the q heads of a fused [T, 2304] projection are
// {Group: 16, GroupStride: 2304, RowStride: 64}, and an output with an Index
// tensor writes group g at Index[g] instead (skipping negative indices).
//
// A RowScalar output stores one F32 row scalar, such as a quantization scale,
// at T[Offset + r]; one thread of the row writes it.
type RowKernel struct {
	Name    string
	D       int
	Inputs  []RowTensor
	Values  []RowValue
	Outputs []RowTensor

	// Threads, when > 0, is the block size of a kernel with D > 1024: a
	// warp-aligned count in [192, 1024] dividing D/2. Megakernel stages and
	// skinny gemm tails run in their host kernel's blocks, so there zero
	// means that block size.
	Threads int

	// Cluster emits <Name>_cluster (an 8-CTA DSMEM cluster kernel launched
	// for rows <= ClusterMaxRows) and <Name>_wide (one wide block per row,
	// reducing the 8 warp-groups in the cluster's exact floating-point
	// association order, launched for rows > ClusterMaxRows). D must be a
	// multiple of 256.
	Cluster        bool
	ClusterMaxRows int // 0 means ClusterMaxRows (64)

	// Slots, when > 0, makes each output row r accumulate over Slots
	// consecutive input rows r*Slots+k (0 <= k < Slots), skipping slots
	// where SlotIDs[r*Slots+k] < 0.
	Slots   int
	SlotIDs string

	// PDL emits Hopper/Blackwell Programmatic Dependent Launch barriers
	// (eg_pdl_wait strictly before loading dynamic row/scalar inputs, allowing
	// static ColVector weights to prefetch ahead of the wait, and
	// eg_pdl_launch_dependents before exit) and launches via cudaLaunchKernelEx
	// with cudaLaunchAttributeProgrammaticStreamSerialization = 1.
	PDL bool
}

// A RowKind says how a tensor is indexed by row r and column c.
type RowKind uint8

const (
	RowData   RowKind = iota + 1 // a row of D values per r (see RowKernel)
	ColVector                    // [D], shared by all rows (norm weights, inverse frequencies)
	RowScalar                    // one value per row group: T[r / Group] (positions, gates)
	Scalar                       // T[0] (per-tensor scales)
)

// A RowTensor is a kernel input or output.
type RowTensor struct {
	Name  string
	DType DType // F32, BF16 or E4M3 data; I32/I64 allowed for RowScalar inputs
	Kind  RowKind
	Value string // outputs: the value stored

	Offset, Group, GroupStride, RowStride int    // RowData addressing; zero strides mean D (or Padded)
	Padded                                int    // RowData inputs: when > 0, valid columns before zero-padding to D
	Index                                 string // outputs: optional I64 or I32 row-group index tensor
	IndexDType                            DType

	// Buffer is the kernel parameter holding the data; empty means Name.
	// Several inputs may view one buffer (the q and gate columns of a
	// fused projection). Non-row kinds index from Offset too.
	Buffer string

	// Dynamic marks an input (notably a ColVector) backed by a plan temporary
	// written by an earlier kernel rather than a static plan input. Under PDL,
	// Dynamic ColVectors are loaded strictly after eg_pdl_wait() instead of
	// being prefetched in the PDL preamble.
	Dynamic bool
}

func (t RowTensor) buffer() string {
	if t.Buffer != "" {
		return t.Buffer
	}
	return t.Name
}

// A RowValue defines a named value. A map is a vector over the row's D
// columns; a reduction ("sum" or "max" of a map body over the row) is a row
// scalar that later values may use.
//
// Args name inputs or earlier values, or one of:
//
//	col   the column index c
//	sgn   -1 for even c, +1 for odd c (RoPE)
//	~v    vector v at column c^1, the other element of c's pair (RoPE)
type RowValue struct {
	Name   string
	Reduce string // "", "sum" or "max"
	Body   Lambda
	Args   []string
}

// rowReserved are names the emitted kernel uses for itself.
var rowReserved = map[string]bool{"col": true, "sgn": true, "rows": true, "r": true, "lane": true,
	"p": true, "g": true, "j": true, "PER": true, "VEC": true, "THREADS": true, "stream": true}

type rowSym struct {
	vector bool
	tensor *RowTensor
	value  *RowValue
}

func (k RowKernel) check() (map[string]rowSym, error) {
	if !cIdent(k.Name) {
		return nil, fmt.Errorf("row kernel: bad name %q", k.Name)
	}
	if k.D < 64 || k.D%64 != 0 || k.D > 1024 && RowThreads(k.D) == 0 {
		return nil, fmt.Errorf("row kernel %s: unsupported width %d", k.Name, k.D)
	}
	if t := k.Threads; t != 0 && (k.D <= 1024 || t < 192 || t > 1024 || t%32 != 0 || k.D%(2*t) != 0) {
		return nil, fmt.Errorf("row kernel %s: %d threads cannot hold rows of %d values", k.Name, t, k.D)
	}
	syms := make(map[string]rowSym)
	define := func(name string, s rowSym) error {
		if !cIdent(name) || rowReserved[name] {
			return fmt.Errorf("row kernel %s: bad name %q", k.Name, name)
		}
		if _, dup := syms[name]; dup {
			return fmt.Errorf("row kernel %s: %q defined twice", k.Name, name)
		}
		syms[name] = s
		return nil
	}
	buffers := make(map[string]DType)
	for i := range k.Inputs {
		in := &k.Inputs[i]
		if d, ok := buffers[in.buffer()]; ok && d != in.DType || !cIdent(in.buffer()) || rowReserved[in.buffer()] {
			return nil, fmt.Errorf("row kernel %s: bad buffer %q for input %s", k.Name, in.buffer(), in.Name)
		}
		buffers[in.buffer()] = in.DType
		switch in.DType {
		case F32, BF16, E4M3:
		case I32, I64:
			if in.Kind != RowScalar && in.Kind != Scalar {
				return nil, fmt.Errorf("row kernel %s: integer input %s must be a scalar", k.Name, in.Name)
			}
		default:
			return nil, fmt.Errorf("row kernel %s: input %s has dtype %v", k.Name, in.Name, in.DType)
		}
		if in.Kind < RowData || in.Kind > Scalar {
			return nil, fmt.Errorf("row kernel %s: input %s has no kind", k.Name, in.Name)
		}
		if in.Padded < 0 || in.Padded > k.D || in.Padded != 0 && in.Kind != RowData {
			return nil, fmt.Errorf("row kernel %s: bad padded width %d for input %s", k.Name, in.Padded, in.Name)
		}
		if err := define(in.Name, rowSym{vector: in.Kind == RowData || in.Kind == ColVector, tensor: in}); err != nil {
			return nil, err
		}
	}
	for i := range k.Values {
		v := &k.Values[i]
		if v.Body.root == nil {
			return nil, fmt.Errorf("row kernel %s: value %s has no body", k.Name, v.Name)
		}
		if v.Body.Arity() > len(v.Args) {
			return nil, fmt.Errorf("row kernel %s: value %s: %s uses %d args, have %d", k.Name, v.Name, v.Body, v.Body.Arity(), len(v.Args))
		}
		vector := false
		for _, a := range v.Args {
			switch {
			case a == "col" || a == "sgn":
				vector = true
			case strings.HasPrefix(a, "~"):
				s, ok := syms[a[1:]]
				if !ok || !s.vector {
					return nil, fmt.Errorf("row kernel %s: value %s: %q is not a vector", k.Name, v.Name, a)
				}
				vector = true
			default:
				s, ok := syms[a]
				if !ok {
					return nil, fmt.Errorf("row kernel %s: value %s: unknown arg %q", k.Name, v.Name, a)
				}
				vector = vector || s.vector
			}
		}
		switch v.Reduce {
		case "":
		case "sum", "max":
			vector = false
		default:
			return nil, fmt.Errorf("row kernel %s: value %s: unknown reduction %q", k.Name, v.Name, v.Reduce)
		}
		if err := define(v.Name, rowSym{vector: vector, value: v}); err != nil {
			return nil, err
		}
	}
	if len(k.Outputs) == 0 {
		return nil, fmt.Errorf("row kernel %s: no outputs", k.Name)
	}
	_, _, vec := k.geometry()
	for _, t := range append(append([]RowTensor(nil), k.Inputs...), k.Outputs...) {
		gs, rs := t.strides(k.D)
		if t.Kind == RowData && (t.Offset%vec != 0 || gs%vec != 0 || rs%vec != 0 || t.Padded%vec != 0) {
			return nil, fmt.Errorf("row kernel %s: %s offset and strides must be multiples of %d", k.Name, t.Name, vec)
		}
	}
	for i := range k.Outputs {
		o := &k.Outputs[i]
		if o.Buffer != "" {
			return nil, fmt.Errorf("row kernel %s: output %s cannot name a buffer", k.Name, o.Name)
		}
		if o.Padded != 0 {
			return nil, fmt.Errorf("row kernel %s: output %s cannot be padded", k.Name, o.Name)
		}
		if _, ok := buffers[o.Name]; ok {
			return nil, fmt.Errorf("row kernel %s: output %s is also an input buffer", k.Name, o.Name)
		}
		s, ok := syms[o.Value]
		if !ok {
			return nil, fmt.Errorf("row kernel %s: output %s stores unknown value %q", k.Name, o.Name, o.Value)
		}
		switch {
		case o.Kind == RowScalar:
			if o.DType != F32 {
				return nil, fmt.Errorf("row kernel %s: row scalar output %s must be F32", k.Name, o.Name)
			}
			if s.vector {
				return nil, fmt.Errorf("row kernel %s: row scalar output %s stores vector %q", k.Name, o.Name, o.Value)
			}
			if o.group() != 1 || o.Index != "" {
				return nil, fmt.Errorf("row kernel %s: row scalar output %s cannot be grouped or indexed", k.Name, o.Name)
			}
			if k.Cluster || k.Slots > 0 {
				return nil, fmt.Errorf("row kernel %s: row scalar output %s needs the plain schedule", k.Name, o.Name)
			}
		case o.Kind != RowData || o.DType != F32 && o.DType != BF16 && o.DType != E4M3:
			return nil, fmt.Errorf("row kernel %s: output %s must be F32, BF16 or E4M3 row data, or an F32 row scalar", k.Name, o.Name)
		case !s.vector:
			return nil, fmt.Errorf("row kernel %s: output %s stores scalar %q", k.Name, o.Name, o.Value)
		}
		if o.Index != "" && o.IndexDType != I32 && o.IndexDType != I64 {
			return nil, fmt.Errorf("row kernel %s: output %s index must be i32 or i64", k.Name, o.Name)
		}
		if err := define(o.Name, rowSym{tensor: o}); err != nil {
			return nil, err
		}
		if o.Index != "" {
			if err := define(o.Index, rowSym{tensor: &RowTensor{Name: o.Index, DType: o.IndexDType, Kind: RowScalar}}); err != nil {
				return nil, err
			}
		}
	}
	if err := k.checkCluster(syms); err != nil {
		return nil, err
	}
	if k.PDL && (k.Cluster || k.Slots > 0) {
		return nil, fmt.Errorf("row kernel %s: PDL requires the plain schedule", k.Name)
	}
	return syms, nil
}

func (t RowTensor) group() int {
	if t.Group <= 0 {
		return 1
	}
	return t.Group
}

func (t RowTensor) strides(d int) (gs, rs int) {
	gs, rs = t.GroupStride, t.RowStride
	if rs == 0 {
		if t.Padded > 0 {
			rs = t.Padded
		} else {
			rs = d
		}
	}
	if gs == 0 {
		gs = rs * t.group()
	}
	return gs, rs
}

// RowThreads returns the block size of a row kernel over rows of d > 1024
// values when Threads is zero. For multiples of 512 it starts at 256 threads
// and doubles up to 1024 while a thread would hold more than 16 values and
// could hold an even number at twice the threads (rows of 8192 take 512
// threads, as ServeSwiGLUFP8 does). For other multiples of 64 above 1024 it
// picks a warp-aligned block size in [192, 1024] dividing d/2, preferring
// <= 16 values per thread, wider power-of-two vector chunks (up to 8), and
// block sizes <= 512. It returns 0 if no valid block size exists.
func RowThreads(d int) int {
	if d <= 1024 || d%64 != 0 {
		return 0
	}
	if d%512 == 0 {
		t := 256
		for t < 1024 && d/t > 16 && d%(4*t) == 0 {
			t *= 2
		}
		return t
	}
	bestT := 0
	bestFit := false
	bestVec := 0
	bestOcc := false
	for t := 192; t <= 1024; t += 32 {
		if d%(2*t) != 0 {
			continue
		}
		per := d / t
		fit := per <= 16
		vec := 8
		for vec > per || per%vec != 0 {
			vec /= 2
		}
		occ := t <= 512
		better := bestT == 0 ||
			fit != bestFit && fit ||
			fit == bestFit && vec != bestVec && vec > bestVec ||
			fit == bestFit && vec == bestVec && occ != bestOcc && occ ||
			fit == bestFit && vec == bestVec && occ == bestOcc && t > bestT
		if better {
			bestT, bestFit, bestVec, bestOcc = t, fit, vec, occ
		}
	}
	return bestT
}

// widest returns the size in bytes of k's widest row or column element.
func (k RowKernel) widest() int {
	w := 1
	for _, t := range append(append([]RowTensor(nil), k.Inputs...), k.Outputs...) {
		if t.Kind == RowData || t.Kind == ColVector {
			w = max(w, t.DType.Bits()/8)
		}
	}
	return w
}

// geometry: threads per row, values per thread, contiguous chunk per thread.
// A chunk is a power of two of at most 8 values and 16 bytes of k's widest
// type, so a warp's loads of an F32 row are 512 contiguous bytes, as float4
// loads are.
func (k RowKernel) geometry() (threads, per, vec int) {
	threads = 32
	if k.D > 1024 {
		threads = k.Threads
		if threads == 0 {
			threads = RowThreads(k.D)
		}
	}
	per = k.D / threads
	vec = min(8, 16/k.widest())
	for vec > per || per%vec != 0 {
		vec /= 2
	}
	return threads, per, vec
}

// block returns the threads per block of k's plain kernel.
func (k RowKernel) block() int {
	threads, _, _ := k.geometry()
	if threads == 32 {
		return 256
	}
	return threads
}

// inBlock returns k as it runs in another kernel's blocks of threads threads.
func (k RowKernel) inBlock(threads int) RowKernel {
	if k.Threads == 0 && k.D > 1024 {
		k.Threads = threads
	}
	k.PDL = false
	return k
}

// Grid returns the launch grid and block of k's plain kernel for rows rows.
func (k RowKernel) Grid(rows int) (grid, block [3]int) {
	threads, _, _ := k.geometry()
	if threads == 32 {
		return [3]int{(rows + 7) / 8, 1, 1}, [3]int{256, 1, 1}
	}
	return [3]int{rows, 1, 1}, [3]int{threads, 1, 1}
}

// A RowLaunch is the kernel a row kernel's launcher runs and its shape.
type RowLaunch struct {
	Kernel      string // Name, Name_cluster or Name_wide
	Grid, Block [3]int
}

// Launch returns what k's launcher runs over rows rows: with Cluster, the
// 8-CTA cluster kernel for rows <= ClusterMaxRows and otherwise the wide
// kernel (or, without one, the plain kernel); without Cluster, the plain
// kernel, whose block size follows from D (see [RowThreads]).
func (k RowKernel) Launch(rows int) RowLaunch {
	l := RowLaunch{Kernel: k.Name}
	switch {
	case k.Cluster && rows <= k.maxClusterRows():
		l.Kernel = k.Name + "_cluster"
		l.Grid, l.Block = k.ClusterGrid(rows)
	case k.Cluster && k.HasWide():
		l.Kernel = k.Name + "_wide"
		l.Grid, l.Block = k.WideGrid(rows)
	default:
		l.Grid, l.Block = k.Grid(rows)
	}
	return l
}

func (k RowKernel) params() []string {
	p := []string{"int rows"}
	seen := make(map[string]bool)
	for _, in := range k.Inputs {
		if !seen[in.buffer()] {
			seen[in.buffer()] = true
			p = append(p, "const "+in.DType.cType()+"* __restrict__ "+in.buffer())
		}
	}
	for _, o := range k.Outputs {
		p = append(p, o.DType.cType()+"* __restrict__ "+o.Name)
		if o.Index != "" {
			p = append(p, "const "+o.IndexDType.cType()+"* __restrict__ "+o.Index)
		}
	}
	return p
}

// CUDA returns the kernel source (without [Prelude]).
func (k RowKernel) CUDA() (string, error) {
	body, err := k.body()
	if err != nil {
		return "", err
	}
	return mega.EmitCUDALowerRowKernelCUDA(
		k.Name, k.D, k.block(), k.Slots, k.Cluster, k.HasWide(),
		k.params(), body, k.ClusterCUDA, k.WideCUDA,
	)
}

// body emits the statements of one row-kernel instance, assuming rows and
// the tensor parameters are in scope; it computes the row from blockIdx.x.
func (k RowKernel) body() (string, error) {
	syms, err := k.check()
	if err != nil {
		return "", err
	}
	if k.Slots > 0 {
		return k.slotBody(syms, 0)
	}
	threads, per, vec := k.geometry()
	var b strings.Builder
	if threads == 32 {
		b.WriteString("    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;\n    if (r >= rows) return;\n")
	} else {
		fmt.Fprintf(&b, "    const int r = blockIdx.x, lane = threadIdx.x;\n    __shared__ float eg_red[%d];\n", threads/32)
	}
	fmt.Fprintf(&b, "    constexpr int PER = %d, VEC = %d, THREADS = %d;\n", per, vec, threads)
	b.WriteString("    // Element j of this thread is column c(j).\n")
	b.WriteString("#define EG_COL(j) (((j) / VEC) * (THREADS * VEC) + lane * VEC + (j) % VEC)\n")
	// Row tensor base offsets.
	addr := func(t RowTensor, group string) string {
		gs, rs := t.strides(k.D)
		return fmt.Sprintf("(size_t)%d + (size_t)(%s) * %d + (size_t)(r %% %d) * %d", t.Offset, group, gs, t.group(), rs)
	}
	emitInput := func(in RowTensor) {
		switch in.Kind {
		case RowData:
			if in.Padded > 0 {
				fmt.Fprintf(&b, "    float %s_v[PER] = {};\n    {\n        const %s* p = %s + %s;\n", in.Name, in.DType.cType(), in.buffer(), addr(in, fmt.Sprintf("r / %d", in.group())))
				fmt.Fprintf(&b, "#pragma unroll\n        for (int j = 0; j < PER; j += VEC) if (EG_COL(j) < %d) eg_load<VEC>(p + EG_COL(j), &%s_v[j]);\n    }\n", in.Padded, in.Name)
			} else {
				fmt.Fprintf(&b, "    float %s_v[PER];\n    {\n        const %s* p = %s + %s;\n", in.Name, in.DType.cType(), in.buffer(), addr(in, fmt.Sprintf("r / %d", in.group())))
				b.WriteString("#pragma unroll\n        for (int j = 0; j < PER; j += VEC) eg_load<VEC>(p + EG_COL(j), &" + in.Name + "_v[j]);\n    }\n")
			}
		case ColVector:
			fmt.Fprintf(&b, "    float %s_v[PER];\n", in.Name)
			fmt.Fprintf(&b, "#pragma unroll\n    for (int j = 0; j < PER; j += VEC) eg_load<VEC>(%s + %d + EG_COL(j), &%s_v[j]);\n", in.buffer(), in.Offset, in.Name)
		case RowScalar:
			fmt.Fprintf(&b, "    const float %s_s = %s;\n", in.Name, scalarLoad(in.DType, fmt.Sprintf("%s[%d + r / %d]", in.buffer(), in.Offset, in.group())))
		case Scalar:
			fmt.Fprintf(&b, "    const float %s_s = %s;\n", in.Name, scalarLoad(in.DType, fmt.Sprintf("%s[%d]", in.buffer(), in.Offset)))
		}
	}
	if k.PDL {
		// Prefetch only static (plan-input) ColVector inputs (e.g. norm weights)
		// in the PDL preamble before waiting on upstream producer writes; any
		// Dynamic ColVector produced by an earlier kernel is loaded post-wait.
		for _, in := range k.Inputs {
			if in.Kind == ColVector && !in.Dynamic {
				emitInput(in)
			}
		}
		b.WriteString("    eg_pdl_wait();\n")
		for _, in := range k.Inputs {
			if in.Kind != ColVector || in.Dynamic {
				emitInput(in)
			}
		}
	} else {
		for _, in := range k.Inputs {
			emitInput(in)
		}
	}
	// Store each output as soon as its value is computed, so the stores
	// overlap the reductions that follow.
	computed := make(map[string]bool)
	for _, in := range k.Inputs {
		computed[in.Name] = true
	}
	stored := make([]bool, len(k.Outputs))
	flush := func() {
		for i, o := range k.Outputs {
			if stored[i] || !computed[o.Value] {
				continue
			}
			stored[i] = true
			if o.Kind == RowScalar {
				fmt.Fprintf(&b, "    if (lane == 0) %s[%d + r] = %s_s;\n", o.Name, o.Offset, o.Value)
				continue
			}
			group := fmt.Sprintf("r / %d", o.group())
			if o.Index != "" {
				fmt.Fprintf(&b, "    {\n        const long long g = (long long)%s[r / %d];\n        if (g >= 0) {\n", o.Index, o.group())
				group = "g"
			} else {
				b.WriteString("    {\n        {\n")
			}
			fmt.Fprintf(&b, "            %s* p = %s + %s;\n", o.DType.cType(), o.Name, addr(o, group))
			fmt.Fprintf(&b, "#pragma unroll\n            for (int j = 0; j < PER; j += VEC) eg_store<VEC>(p + EG_COL(j), &%s_v[j]);\n", o.Value)
			b.WriteString("        }\n    }\n")
		}
	}
	flush()
	ref := func(a string) (string, error) {
		switch a {
		case "col":
			return "(float)EG_COL(j)", nil
		case "sgn":
			return "((EG_COL(j) & 1) ? 1.0f : -1.0f)", nil
		}
		if strings.HasPrefix(a, "~") {
			return a[1:] + "_v[j ^ 1]", nil
		}
		if syms[a].vector {
			return a + "_v[j]", nil
		}
		return a + "_s", nil
	}
	for _, v := range k.Values {
		args := make([]string, len(v.Args))
		for i, a := range v.Args {
			if args[i], err = ref(a); err != nil {
				return "", err
			}
		}
		expr, err := v.Body.CUDA(args...)
		if err != nil {
			return "", err
		}
		switch {
		case v.Reduce != "":
			init, comb, warp := "0.0f", "%s += %s", "eg_warp_sum"
			if v.Reduce == "max" {
				init, comb, warp = "-__uint_as_float(0x7f800000u)", "%s = fmaxf(%s, %s)", "eg_warp_max"
			}
			fmt.Fprintf(&b, "    float %s_s = %s;\n#pragma unroll\n    for (int j = 0; j < PER; ++j) ", v.Name, init)
			if v.Reduce == "max" {
				fmt.Fprintf(&b, comb+";\n", v.Name+"_s", v.Name+"_s", expr)
			} else {
				fmt.Fprintf(&b, comb+";\n", v.Name+"_s", expr)
			}
			fmt.Fprintf(&b, "    %s_s = %s(%s_s);\n", v.Name, warp, v.Name)
			if threads > 32 {
				op := 0
				if v.Reduce == "max" {
					op = 1
				}
				fmt.Fprintf(&b, "    %s_s = eg_block_combine<%d>(%s_s, eg_red);\n", v.Name, op, v.Name)
			}
		case syms[v.Name].vector:
			fmt.Fprintf(&b, "    float %s_v[PER];\n#pragma unroll\n    for (int j = 0; j < PER; ++j) %s_v[j] = %s;\n", v.Name, v.Name, expr)
		default:
			fmt.Fprintf(&b, "    const float %s_s = %s;\n", v.Name, expr)
		}
		computed[v.Name] = true
		flush()
	}
	if k.PDL {
		b.WriteString("    eg_pdl_launch_dependents();\n")
	}
	b.WriteString("#undef EG_COL\n")
	return b.String(), nil
}

func scalarLoad(d DType, e string) string {
	switch d {
	case BF16:
		return "eg_bf16_to_f32(" + e + ")"
	case E4M3:
		return "eg_e4m3_to_f32(" + e + ")"
	}
	return "(float)" + e
}

// Launcher returns a host function
//
//	void Name_launch(<params...>, cudaStream_t stream)
func (k RowKernel) Launcher() (string, error) {
	if _, err := k.check(); err != nil {
		return "", err
	}
	if k.Cluster {
		return k.clusterLauncher(), nil
	}
	grid := func(b *strings.Builder) {
		threads, _, _ := k.geometry()
		if threads == 32 {
			b.WriteString("    const dim3 grid((rows + 7) / 8), block(256);\n")
		} else {
			fmt.Fprintf(b, "    const dim3 grid(rows), block(%d);\n", threads)
		}
	}
	if k.PDL {
		return pdlLauncher(k.Name, k.params(), grid), nil
	}
	return launcher(k.Name, k.params(), grid), nil
}

func pdlLauncher(name string, params []string, grid func(*strings.Builder)) string {
	names := make([]string, len(params))
	for i, p := range params {
		f := strings.Fields(p)
		names[i] = f[len(f)-1]
	}
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream) {\n", name, strings.Join(params, ", "))
	grid(&b)
	b.WriteString("    if (grid.x > 0) {\n")
	b.WriteString("#if defined(EG_HOST_EMU)\n")
	fmt.Fprintf(&b, "        EG_LAUNCH(%s, grid, block, 0, stream, %s);\n", name, strings.Join(names, ", "))
	b.WriteString("#else\n")
	b.WriteString("        cudaLaunchAttribute eg_pdl_attr[1];\n")
	b.WriteString("        eg_pdl_attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n")
	b.WriteString("        eg_pdl_attr[0].val.programmaticStreamSerializationAllowed = 1;\n")
	b.WriteString("        cudaLaunchConfig_t eg_pdl_cfg = {};\n")
	b.WriteString("        eg_pdl_cfg.gridDim = grid;\n")
	b.WriteString("        eg_pdl_cfg.blockDim = block;\n")
	b.WriteString("        eg_pdl_cfg.dynamicSmemBytes = 0;\n")
	b.WriteString("        eg_pdl_cfg.stream = stream;\n")
	b.WriteString("        eg_pdl_cfg.attrs = eg_pdl_attr;\n")
	b.WriteString("        eg_pdl_cfg.numAttrs = 1;\n")
	fmt.Fprintf(&b, "        (void)cudaLaunchKernelEx(&eg_pdl_cfg, %s, %s);\n", name, strings.Join(names, ", "))
	b.WriteString("#endif\n")
	b.WriteString("    }\n}\n")
	return b.String()
}

func launcher(name string, params []string, grid func(*strings.Builder)) string {
	names := make([]string, len(params))
	for i, p := range params {
		f := strings.Fields(p)
		names[i] = f[len(f)-1]
	}
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream) {\n", name, strings.Join(params, ", "))
	grid(&b)
	fmt.Fprintf(&b, "    if (grid.x > 0) EG_LAUNCH(%s, grid, block, 0, stream, %s);\n}\n", name, strings.Join(names, ", "))
	return b.String()
}

// Source returns a complete load_inline translation unit: [Prelude], the
// kernel and its launcher.
func (k RowKernel) Source() (string, error) {
	src, err := k.CUDA()
	if err != nil {
		return "", err
	}
	l, err := k.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// Reference runs k on the CPU. bufs maps every input, output and index
// tensor name to its full buffer as float64 (low-precision data as the
// values it encodes); outputs are written in place, rounded to their dtype.
// Reductions accumulate in float64.
func (k RowKernel) Reference(rows int, bufs map[string][]float64) error {
	syms, err := k.check()
	if err != nil {
		return err
	}
	for _, s := range syms {
		if s.tensor != nil && bufs[s.tensor.buffer()] == nil {
			return fmt.Errorf("row kernel %s reference: missing buffer %s", k.Name, s.tensor.buffer())
		}
	}
	D := k.D
	evalRow := func(sr int) (map[string][]float32, map[string]float32) {
		vec := make(map[string][]float32)
		sca := make(map[string]float32)
		for _, in := range k.Inputs {
			buf := bufs[in.buffer()]
			switch in.Kind {
			case RowData:
				gs, rs := in.strides(D)
				base := in.Offset + sr/in.group()*gs + sr%in.group()*rs
				v := make([]float32, D)
				valid := D
				if in.Padded > 0 {
					valid = in.Padded
				}
				for c := 0; c < valid; c++ {
					v[c] = float32(buf[base+c])
				}
				vec[in.Name] = v
			case ColVector:
				v := make([]float32, D)
				for c := range v {
					v[c] = float32(buf[in.Offset+c])
				}
				vec[in.Name] = v
			case RowScalar:
				sca[in.Name] = float32(buf[in.Offset+sr/in.group()])
			case Scalar:
				sca[in.Name] = float32(buf[in.Offset])
			}
		}
		arg := func(a string, c int) float32 {
			switch {
			case a == "col":
				return float32(c)
			case a == "sgn":
				return float32(2*(c&1) - 1)
			case strings.HasPrefix(a, "~"):
				return vec[a[1:]][c^1]
			}
			if v, ok := vec[a]; ok {
				return v[c]
			}
			return sca[a]
		}
		for _, v := range k.Values {
			at := func(c int) float32 {
				args := make([]float32, len(v.Args))
				for i, a := range v.Args {
					args[i] = arg(a, c)
				}
				return v.Body.Eval(args...)
			}
			switch {
			case v.Reduce == "sum":
				var s float64
				for c := 0; c < D; c++ {
					s += float64(at(c))
				}
				sca[v.Name] = float32(s)
			case v.Reduce == "max":
				m := math.Inf(-1)
				for c := 0; c < D; c++ {
					m = math.Max(m, float64(at(c)))
				}
				sca[v.Name] = float32(m)
			case syms[v.Name].vector:
				out := make([]float32, D)
				for c := range out {
					out[c] = at(c)
				}
				vec[v.Name] = out
			default:
				sca[v.Name] = at(0)
			}
		}
		return vec, sca
	}
	for r := 0; r < rows; r++ {
		var vec map[string][]float32
		var sca map[string]float32
		if k.Slots > 0 {
			vec = make(map[string][]float32)
			for _, o := range k.Outputs {
				vec[o.Value] = make([]float32, D)
			}
			for slot := 0; slot < k.Slots; slot++ {
				sr := r*k.Slots + slot
				if k.SlotIDs != "" {
					idIn := syms[k.SlotIDs].tensor
					if bufs[idIn.buffer()][idIn.Offset+sr/idIn.group()] < 0 {
						continue
					}
				}
				sv, _ := evalRow(sr)
				for _, o := range k.Outputs {
					for c, f := range sv[o.Value] {
						vec[o.Value][c] += f
					}
				}
			}
		} else {
			vec, sca = evalRow(r)
		}
		for _, o := range k.Outputs {
			if o.Kind == RowScalar {
				bufs[o.Name][o.Offset+r] = float64(sca[o.Value])
				continue
			}
			g := r / o.group()
			if o.Index != "" {
				g = int(bufs[o.Index][g])
				if g < 0 {
					continue
				}
			}
			gs, rs := o.strides(D)
			base := o.Offset + g*gs + r%o.group()*rs
			for c, f := range vec[o.Value] {
				bufs[o.Name][base+c] = float64(o.DType.Round(f))
			}
		}
	}
	return nil
}
