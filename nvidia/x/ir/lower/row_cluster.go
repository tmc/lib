package lower

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

const (
	ClusterSize    = mega.ClusterSize
	ClusterMaxRows = mega.ClusterMaxRows
	ClusterPrelude = mega.ClusterPrelude
)

func (k RowKernel) maxClusterRows() int {
	if k.ClusterMaxRows > 0 {
		return k.ClusterMaxRows
	}
	return ClusterMaxRows
}

// clusterGeometry returns the per-CTA thread count, wide-block thread count,
// elements per thread, and vector width for k's cluster and wide variants.
func (k RowKernel) clusterGeometry() (ctaThreads, wideThreads, per, vec int) {
	if k.D >= 2048 && k.D%2048 == 0 && k.D <= 8192 {
		ctaThreads = k.D / 64
		wideThreads = ClusterSize * ctaThreads
		return ctaThreads, wideThreads, 8, 8
	}
	if k.D > 8192 && k.D%2048 == 0 {
		ctaThreads = 128
		wideThreads = 1024
		return ctaThreads, wideThreads, k.D / 1024, 8
	}
	ctaThreads = 32
	for _, t := range []int{128, 96, 64, 32} {
		if k.D%(ClusterSize*t*2) == 0 && k.D/(ClusterSize*t) <= 8 {
			ctaThreads = t
			break
		}
	}
	wideThreads = ClusterSize * ctaThreads
	per = k.D / wideThreads
	vec = per
	if vec > 8 {
		vec = 8
	}
	for per%vec != 0 {
		vec /= 2
	}
	return ctaThreads, wideThreads, per, vec
}

// CanCluster reports whether k can be emitted as an 8-CTA cluster kernel.
func (k RowKernel) CanCluster() bool {
	c := k
	c.Cluster = true
	_, err := c.check()
	return err == nil
}

// HasWide reports whether k has a single-block wide variant (8*ctaThreads <= 1024).
func (k RowKernel) HasWide() bool {
	if !k.CanCluster() {
		return false
	}
	_, wideThreads, _, _ := k.clusterGeometry()
	return wideThreads <= 1024
}

// ClusterGrid returns the grid and block for k's 8-CTA cluster variant.
func (k RowKernel) ClusterGrid(rows int) (grid, block [3]int) {
	ctaThreads, _, _, _ := k.clusterGeometry()
	return [3]int{ClusterSize, rows, 1}, [3]int{ctaThreads, 1, 1}
}

// WideGrid returns the grid and block for k's single-block wide variant.
func (k RowKernel) WideGrid(rows int) (grid, block [3]int) {
	_, wideThreads, _, _ := k.clusterGeometry()
	return [3]int{rows, 1, 1}, [3]int{wideThreads, 1, 1}
}

func (k RowKernel) checkCluster(syms map[string]rowSym) error {
	if k.Slots < 0 || k.Slots > 32 {
		return fmt.Errorf("row kernel %s: slots %d must be in 0..32", k.Name, k.Slots)
	}
	if k.SlotIDs != "" && k.Slots == 0 {
		return fmt.Errorf("row kernel %s: SlotIDs set without Slots", k.Name)
	}
	if k.SlotIDs != "" {
		s, ok := syms[k.SlotIDs]
		if !ok || s.tensor == nil || s.tensor.Kind != RowScalar || (s.tensor.DType != I32 && s.tensor.DType != I64) {
			return fmt.Errorf("row kernel %s: SlotIDs %q must be an I32 or I64 RowScalar input", k.Name, k.SlotIDs)
		}
	}
	if k.Slots > 0 {
		reds := 0
		for _, v := range k.Values {
			if v.Reduce != "" {
				reds++
				if v.Reduce != "sum" {
					return fmt.Errorf("row kernel %s: slot reduction %s must be sum", k.Name, v.Name)
				}
			}
		}
		if reds > 1 {
			return fmt.Errorf("row kernel %s: at most one reduction supported with Slots", k.Name)
		}
	}
	if !k.Cluster {
		return nil
	}
	// Each of the 8·32 or more threads holds an even number of values.
	if k.D%512 != 0 {
		return fmt.Errorf("row kernel %s: cluster width %d must be a multiple of 512", k.Name, k.D)
	}
	_, _, _, cvec := k.clusterGeometry()
	for _, t := range append(append([]RowTensor(nil), k.Inputs...), k.Outputs...) {
		gs, rs := t.strides(k.D)
		if t.Kind == RowData && (t.Offset%cvec != 0 || gs%cvec != 0 || rs%cvec != 0 || t.Padded%cvec != 0) {
			return fmt.Errorf("row kernel %s: %s offset and strides must be multiples of %d", k.Name, t.Name, cvec)
		}
	}
	return nil
}

// ClusterCUDA returns k's 8-CTA cluster kernel (<Name>_cluster).
func (k RowKernel) ClusterCUDA() (string, error) {
	return k.emitSplit(false)
}

// WideCUDA returns k's single-block wide kernel (<Name>_wide).
func (k RowKernel) WideCUDA() (string, error) {
	return k.emitSplit(true)
}

func (k RowKernel) emitSplit(wide bool) (string, error) {
	c := k
	c.Cluster = true
	syms, err := c.check()
	if err != nil {
		return "", err
	}
	ctaThreads, wideThreads, per, vec := c.clusterGeometry()
	if wide && wideThreads > 1024 {
		return "", fmt.Errorf("row kernel %s: wide block %d exceeds 1024 threads", k.Name, wideThreads)
	}
	var b strings.Builder
	b.WriteString(mega.EmitCUDALowerRowSplitHeader(k.Name, k.params(), wide, ctaThreads, wideThreads))
	if k.Slots > 0 {
		mode := 1
		if wide {
			mode = 2
		}
		body, err := c.slotBody(syms, mode)
		if err != nil {
			return "", err
		}
		b.WriteString(body)
		b.WriteString("}\n")
		if !wide {
			fmt.Fprintf(&b, "EG_REGISTER_CLUSTER(%s_cluster)\n", k.Name)
		}
		return b.String(), nil
	}
	b.WriteString("    EG_SHARED(float, eg_red, [2][32]);\n")
	if wide {
		b.WriteString("    const int r = blockIdx.x, g = threadIdx.x;\n")
	} else {
		b.WriteString("    const int r = blockIdx.y, g = blockIdx.x * blockDim.x + threadIdx.x;\n")
	}
	fmt.Fprintf(&b, "    constexpr int PER = %d, VEC = %d;\n", per, vec)
	b.WriteString("#define EG_COL(j) (g * PER + (j))\n")

	addr := func(t RowTensor, group string) string {
		gs, rs := t.strides(k.D)
		return fmt.Sprintf("(size_t)%d + (size_t)(%s) * %d + (size_t)(r %% %d) * %d",
			t.Offset, group, gs, t.group(), rs)
	}
	// Hoist every global load before the first reduction / cluster barrier so
	// no load stalls behind a cluster barrier.
	for _, in := range k.Inputs {
		switch in.Kind {
		case RowData:
			grp := fmt.Sprintf("r / %d", in.group())
			if in.Padded > 0 {
				fmt.Fprintf(&b, "    float %s_v[PER] = {};\n    {\n        const %s* p = %s + %s;\n",
					in.Name, in.DType.cType(), in.buffer(), addr(in, grp))
				fmt.Fprintf(&b, "#pragma unroll\n        for (int j = 0; j < PER; j += VEC) {\n")
				fmt.Fprintf(&b, "            if (EG_COL(j) < %d) eg_load<VEC>(p + EG_COL(j), &%s_v[j]);\n        }\n    }\n",
					in.Padded, in.Name)
			} else {
				fmt.Fprintf(&b, "    float %s_v[PER];\n    {\n        const %s* p = %s + %s;\n",
					in.Name, in.DType.cType(), in.buffer(), addr(in, grp))
				fmt.Fprintf(&b, "#pragma unroll\n        for (int j = 0; j < PER; j += VEC) {\n")
				fmt.Fprintf(&b, "            eg_load<VEC>(p + EG_COL(j), &%s_v[j]);\n        }\n    }\n", in.Name)
			}
		case ColVector:
			fmt.Fprintf(&b, "    float %s_v[PER];\n#pragma unroll\n", in.Name)
			fmt.Fprintf(&b, "    for (int j = 0; j < PER; j += VEC) {\n")
			fmt.Fprintf(&b, "        eg_load<VEC>(%s + %d + EG_COL(j), &%s_v[j]);\n    }\n",
				in.buffer(), in.Offset, in.Name)
		case RowScalar:
			ld := scalarLoad(in.DType, fmt.Sprintf("%s[%d + r / %d]", in.buffer(), in.Offset, in.group()))
			fmt.Fprintf(&b, "    const float %s_s = %s;\n", in.Name, ld)
		case Scalar:
			ld := scalarLoad(in.DType, fmt.Sprintf("%s[%d]", in.buffer(), in.Offset))
			fmt.Fprintf(&b, "    const float %s_s = %s;\n", in.Name, ld)
		}
	}
	for _, o := range k.Outputs {
		if o.Index != "" {
			fmt.Fprintf(&b, "    const long long %s_idx = (long long)%s[r / %d];\n",
				o.Name, o.Index, o.group())
		}
	}

	computed := make(map[string]bool)
	for _, in := range k.Inputs {
		computed[in.Name] = true
	}
	stored := make([]bool, len(k.Outputs))
	// Emit each output store as soon as its value is computed (e.g. stream_out
	// before the second cluster reduction).
	flushStores := func() {
		for i, o := range k.Outputs {
			if stored[i] || !computed[o.Value] {
				continue
			}
			stored[i] = true
			group := fmt.Sprintf("r / %d", o.group())
			if o.Index != "" {
				fmt.Fprintf(&b, "    if (%s_idx >= 0) {\n", o.Name)
				group = o.Name + "_idx"
			} else {
				b.WriteString("    {\n")
			}
			fmt.Fprintf(&b, "        %s* p = %s + %s;\n", o.DType.cType(), o.Name, addr(o, group))
			fmt.Fprintf(&b, "#pragma unroll\n        for (int j = 0; j < PER; j += VEC) {\n")
			fmt.Fprintf(&b, "            eg_store_wb<VEC>(p + EG_COL(j), &%s_v[j]);\n        }\n    }\n", o.Value)
		}
	}

	ref := func(a string) string {
		switch a {
		case "col":
			return "(float)EG_COL(j)"
		case "sgn":
			return "((EG_COL(j) & 1) ? 1.0f : -1.0f)"
		}
		if strings.HasPrefix(a, "~") {
			return a[1:] + "_v[j ^ 1]"
		}
		if syms[a].vector {
			return a + "_v[j]"
		}
		return a + "_s"
	}

	slot := 0
	for _, v := range k.Values {
		args := make([]string, len(v.Args))
		for i, a := range v.Args {
			args[i] = ref(a)
		}
		expr, err := v.Body.CUDA(args...)
		if err != nil {
			return "", err
		}
		switch {
		case v.Reduce != "":
			sumFn := "eg_cluster_sum"
			if wide {
				sumFn = "eg_block_sum8"
			}
			if v.Reduce == "max" {
				maxFn := "eg_cluster_max"
				if wide {
					maxFn = "eg_block_max8"
				}
				fmt.Fprintf(&b, "    float %s_s = -__uint_as_float(0x7f800000u);\n#pragma unroll\n", v.Name)
				fmt.Fprintf(&b, "    for (int j = 0; j < PER; ++j) %s_s = fmaxf(%s_s, %s);\n",
					v.Name, v.Name, expr)
				fmt.Fprintf(&b, "    %s_s = %s(%s_s, eg_red, %d);\n", v.Name, maxFn, v.Name, slot)
			} else {
				fmt.Fprintf(&b, "    float %s_s = 0.0f;\n#pragma unroll\n", v.Name)
				fmt.Fprintf(&b, "    for (int j = 0; j < PER; ++j) %s_s += %s;\n", v.Name, expr)
				fmt.Fprintf(&b, "    %s_s = %s(%s_s, eg_red, %d);\n", v.Name, sumFn, v.Name, slot)
			}
			slot ^= 1
		case syms[v.Name].vector:
			fmt.Fprintf(&b, "    float %s_v[PER];\n#pragma unroll\n", v.Name)
			fmt.Fprintf(&b, "    for (int j = 0; j < PER; ++j) {\n        %s_v[j] = %s;\n    }\n",
				v.Name, expr)
		default:
			fmt.Fprintf(&b, "    const float %s_s = %s;\n", v.Name, expr)
		}
		computed[v.Name] = true
		flushStores()
	}
	flushStores()
	b.WriteString("#undef EG_COL\n")
	if !wide {
		b.WriteString("    eg_cluster_sync();\n")
	}
	b.WriteString("}\n")
	if !wide {
		fmt.Fprintf(&b, "EG_REGISTER_CLUSTER(%s_cluster)\n", k.Name)
	}
	return b.String(), nil
}

// slotBody emits the body of a multi-slot RowKernel (Slots > 0).
// mode is 0 for the 256-thread block kernel, 1 for cluster, 2 for wide.
func (k RowKernel) slotBody(syms map[string]rowSym, mode int) (string, error) {
	var b strings.Builder
	K := k.Slots
	var per, vec, nw int
	switch mode {
	case 0:
		threads, p, v := k.geometry()
		per, vec = p, v
		b.WriteString("    const int r = blockIdx.x, lane = threadIdx.x;\n")
		fmt.Fprintf(&b, "    __shared__ float eg_red[%d];\n", max(threads, 256)/32)
		fmt.Fprintf(&b, "    __shared__ float eg_tot[%d];\n", K)
		fmt.Fprintf(&b, "    constexpr int PER = %d, VEC = %d, THREADS = %d;\n", per, vec, threads)
		b.WriteString("#define EG_COL(j) (((j) / VEC) * (THREADS * VEC) + lane * VEC + (j) % VEC)\n")
	case 1:
		ctaThreads, _, p, v := k.clusterGeometry()
		per, vec, nw = p, v, ctaThreads/32
		b.WriteString("    EG_SHARED(float, eg_red, [2][32]);\n")
		fmt.Fprintf(&b, "    EG_SHARED(float, eg_part, [%d][%d]);\n", nw, K)
		fmt.Fprintf(&b, "    EG_SHARED(float, eg_tot, [%d]);\n", K)
		b.WriteString("    const int r = blockIdx.y, g = blockIdx.x * blockDim.x + threadIdx.x;\n")
		fmt.Fprintf(&b, "    constexpr int PER = %d, VEC = %d;\n", per, vec)
		b.WriteString("#define EG_COL(j) (g * PER + (j))\n")
	case 2:
		ctaThreads, _, p, v := k.clusterGeometry()
		per, vec, nw = p, v, ctaThreads/32
		b.WriteString("    EG_SHARED(float, eg_red, [2][32]);\n")
		fmt.Fprintf(&b, "    EG_SHARED(float, eg_part, [%d][%d]);\n", ClusterSize*nw, K)
		fmt.Fprintf(&b, "    EG_SHARED(float, eg_tot, [%d]);\n", K)
		b.WriteString("    const int r = blockIdx.x, g = threadIdx.x;\n")
		fmt.Fprintf(&b, "    constexpr int PER = %d, VEC = %d;\n", per, vec)
		b.WriteString("#define EG_COL(j) (g * PER + (j))\n")
	}

	// Hoist ColVector, Scalar, and per-slot RowScalar loads before the slot
	// loop so all global loads complete before the first barrier.
	for _, in := range k.Inputs {
		switch in.Kind {
		case ColVector:
			fmt.Fprintf(&b, "    float %s_v[PER];\n#pragma unroll\n", in.Name)
			fmt.Fprintf(&b, "    for (int j = 0; j < PER; j += VEC) {\n")
			fmt.Fprintf(&b, "        eg_load<VEC>(%s + %d + EG_COL(j), &%s_v[j]);\n    }\n",
				in.buffer(), in.Offset, in.Name)
		case Scalar:
			ld := scalarLoad(in.DType, fmt.Sprintf("%s[%d]", in.buffer(), in.Offset))
			fmt.Fprintf(&b, "    const float %s_s = %s;\n", in.Name, ld)
		case RowScalar:
			if in.Name == k.SlotIDs {
				fmt.Fprintf(&b, "    int64_t %s_slot[%d];\n#pragma unroll\n", in.Name, K)
				fmt.Fprintf(&b, "    for (int k = 0; k < %d; ++k) {\n", K)
				fmt.Fprintf(&b, "        %s_slot[k] = (int64_t)%s[%d + (r * %d + k) / %d];\n    }\n",
					in.Name, in.buffer(), in.Offset, K, in.group())
			} else {
				fmt.Fprintf(&b, "    float %s_slot[%d];\n#pragma unroll\n", in.Name, K)
				fmt.Fprintf(&b, "    for (int k = 0; k < %d; ++k) {\n", K)
				ld := scalarLoad(in.DType, fmt.Sprintf("%s[%d + (r * %d + k) / %d]",
					in.buffer(), in.Offset, K, in.group()))
				fmt.Fprintf(&b, "        %s_slot[k] = %s;\n    }\n", in.Name, ld)
			}
		}
	}

	redIdx := -1
	for i, v := range k.Values {
		if v.Reduce != "" {
			redIdx = i
			break
		}
	}

	// Find pre-reduction vector values used after redIdx.
	needAfter := make(map[string]bool)
	for _, v := range k.Values[redIdx+1:] {
		for _, a := range v.Args {
			needAfter[strings.TrimPrefix(a, "~")] = true
		}
	}
	for _, o := range k.Outputs {
		needAfter[o.Value] = true
	}
	savedVec := make(map[string]bool)
	if redIdx >= 0 {
		for _, in := range k.Inputs {
			if in.Kind == RowData && needAfter[in.Name] {
				savedVec[in.Name] = true
				fmt.Fprintf(&b, "    float %s_slot[%d][PER];\n", in.Name, K)
			}
		}
		for _, v := range k.Values[:redIdx] {
			if syms[v.Name].vector && needAfter[v.Name] {
				savedVec[v.Name] = true
				fmt.Fprintf(&b, "    float %s_slot[%d][PER];\n", v.Name, K)
			}
		}
		fmt.Fprintf(&b, "    float %s_slot[%d];\n", k.Values[redIdx].Name, K)
	}

	addrSlot := func(t RowTensor, rowVar string) string {
		gs, rs := t.strides(k.D)
		return fmt.Sprintf("(size_t)%d + (size_t)(%s / %d) * %d + (size_t)(%s %% %d) * %d",
			t.Offset, rowVar, t.group(), gs, rowVar, t.group(), rs)
	}

	ref := func(a string, postRed bool) string {
		switch a {
		case "col":
			return "(float)EG_COL(j)"
		case "sgn":
			return "((EG_COL(j) & 1) ? 1.0f : -1.0f)"
		}
		if strings.HasPrefix(a, "~") {
			name := a[1:]
			if postRed && savedVec[name] {
				return name + "_slot[k][j ^ 1]"
			}
			return name + "_v[j ^ 1]"
		}
		if syms[a].vector {
			if postRed && savedVec[a] {
				return a + "_slot[k][j]"
			}
			return a + "_v[j]"
		}
		return a + "_s"
	}

	if redIdx >= 0 {
		redVal := k.Values[redIdx]
		fmt.Fprintf(&b, "#pragma unroll\n    for (int k = 0; k < %d; ++k) {\n", K)
		fmt.Fprintf(&b, "        %s_slot[k] = 0.0f;\n", redVal.Name)
		if k.SlotIDs != "" {
			fmt.Fprintf(&b, "        if (%s_slot[k] < 0) continue;\n", k.SlotIDs)
		}
		fmt.Fprintf(&b, "        const int sr = r * %d + k;\n", K)
		for _, in := range k.Inputs {
			switch in.Kind {
			case RowData:
				if in.Padded > 0 {
					fmt.Fprintf(&b, "        float %s_v[PER] = {};\n        {\n            const %s* p = %s + %s;\n",
						in.Name, in.DType.cType(), in.buffer(), addrSlot(in, "sr"))
					fmt.Fprintf(&b, "#pragma unroll\n            for (int j = 0; j < PER; j += VEC) {\n")
					fmt.Fprintf(&b, "                if (EG_COL(j) < %d) eg_load<VEC>(p + EG_COL(j), &%s_v[j]);\n            }\n        }\n",
						in.Padded, in.Name)
				} else {
					fmt.Fprintf(&b, "        float %s_v[PER];\n        {\n            const %s* p = %s + %s;\n",
						in.Name, in.DType.cType(), in.buffer(), addrSlot(in, "sr"))
					fmt.Fprintf(&b, "#pragma unroll\n            for (int j = 0; j < PER; j += VEC) {\n")
					fmt.Fprintf(&b, "                eg_load<VEC>(p + EG_COL(j), &%s_v[j]);\n            }\n        }\n", in.Name)
				}
				if savedVec[in.Name] {
					fmt.Fprintf(&b, "#pragma unroll\n        for (int j = 0; j < PER; ++j) %s_slot[k][j] = %s_v[j];\n",
						in.Name, in.Name)
				}
			case RowScalar:
				fmt.Fprintf(&b, "        const float %s_s = (float)%s_slot[k];\n", in.Name, in.Name)
			}
		}
		for _, v := range k.Values[:redIdx] {
			args := make([]string, len(v.Args))
			for i, a := range v.Args {
				args[i] = ref(a, false)
			}
			expr, err := v.Body.CUDA(args...)
			if err != nil {
				return "", err
			}
			if syms[v.Name].vector {
				fmt.Fprintf(&b, "        float %s_v[PER];\n#pragma unroll\n", v.Name)
				fmt.Fprintf(&b, "        for (int j = 0; j < PER; ++j) {\n            %s_v[j] = %s;\n", v.Name, expr)
				if savedVec[v.Name] {
					fmt.Fprintf(&b, "            %s_slot[k][j] = %s_v[j];\n", v.Name, v.Name)
				}
				b.WriteString("        }\n")
			} else {
				fmt.Fprintf(&b, "        const float %s_s = %s;\n", v.Name, expr)
			}
		}
		rargs := make([]string, len(redVal.Args))
		for i, a := range redVal.Args {
			rargs[i] = ref(a, false)
		}
		rexpr, err := redVal.Body.CUDA(rargs...)
		if err != nil {
			return "", err
		}
		fmt.Fprintf(&b, "#pragma unroll\n        for (int j = 0; j < PER; ++j) %s_slot[k] += %s;\n",
			redVal.Name, rexpr)
		b.WriteString("    }\n")

		switch mode {
		case 0:
			fmt.Fprintf(&b, "    for (int k = 0; k < %d; ++k) {\n", K)
			fmt.Fprintf(&b, "        float v = eg_warp_sum(%s_slot[k]);\n", redVal.Name)
			b.WriteString("        eg_tot[k] = eg_block_combine<0>(v, eg_red);\n    }\n")
		case 1:
			fmt.Fprintf(&b, "    eg_cluster_sum_slots<%d, %d>(%s_slot, eg_red[0], eg_part, eg_tot);\n",
				K, nw, redVal.Name)
		case 2:
			fmt.Fprintf(&b, "    eg_block_sum8_slots<%d, %d>(%s_slot, eg_part, eg_tot);\n",
				K, nw, redVal.Name)
		}
	}

	for _, o := range k.Outputs {
		fmt.Fprintf(&b, "    float %s_acc[PER] = {};\n", o.Name)
	}
	fmt.Fprintf(&b, "#pragma unroll\n    for (int k = 0; k < %d; ++k) {\n", K)
	if k.SlotIDs != "" {
		fmt.Fprintf(&b, "        if (%s_slot[k] < 0) continue;\n", k.SlotIDs)
	}
	if redIdx < 0 {
		fmt.Fprintf(&b, "        const int sr = r * %d + k;\n", K)
		for _, in := range k.Inputs {
			if in.Kind == RowData {
				fmt.Fprintf(&b, "        float %s_v[PER];\n        {\n            const %s* p = %s + %s;\n",
					in.Name, in.DType.cType(), in.buffer(), addrSlot(in, "sr"))
				fmt.Fprintf(&b, "#pragma unroll\n            for (int j = 0; j < PER; j += VEC) {\n")
				fmt.Fprintf(&b, "                eg_load<VEC>(p + EG_COL(j), &%s_v[j]);\n            }\n        }\n", in.Name)
			}
		}
	} else {
		fmt.Fprintf(&b, "        const float %s_s = eg_tot[k];\n", k.Values[redIdx].Name)
	}
	for _, in := range k.Inputs {
		if in.Kind == RowScalar {
			fmt.Fprintf(&b, "        const float %s_s = (float)%s_slot[k];\n", in.Name, in.Name)
		}
	}
	for _, v := range k.Values[redIdx+1:] {
		args := make([]string, len(v.Args))
		for i, a := range v.Args {
			args[i] = ref(a, redIdx >= 0)
		}
		expr, err := v.Body.CUDA(args...)
		if err != nil {
			return "", err
		}
		if syms[v.Name].vector {
			fmt.Fprintf(&b, "        float %s_v[PER];\n#pragma unroll\n", v.Name)
			fmt.Fprintf(&b, "        for (int j = 0; j < PER; ++j) %s_v[j] = %s;\n", v.Name, expr)
		} else {
			fmt.Fprintf(&b, "        const float %s_s = %s;\n", v.Name, expr)
		}
	}
	for _, o := range k.Outputs {
		valExpr := ref(o.Value, redIdx >= 0)
		fmt.Fprintf(&b, "#pragma unroll\n        for (int j = 0; j < PER; ++j) %s_acc[j] += %s;\n",
			o.Name, valExpr)
	}
	b.WriteString("    }\n")

	storeFn := "eg_store_wb"
	if mode == 0 {
		storeFn = "eg_store"
	}
	for _, o := range k.Outputs {
		gs, rs := o.strides(k.D)
		group := fmt.Sprintf("r / %d", o.group())
		if o.Index != "" {
			fmt.Fprintf(&b, "    {\n        const long long g = (long long)%s[r / %d];\n        if (g >= 0) {\n",
				o.Index, o.group())
			group = "g"
		} else {
			b.WriteString("    {\n        {\n")
		}
		fmt.Fprintf(&b, "            %s* p = %s + (size_t)%d + (size_t)(%s) * %d + (size_t)(r %% %d) * %d;\n",
			o.DType.cType(), o.Name, o.Offset, group, gs, o.group(), rs)
		fmt.Fprintf(&b, "#pragma unroll\n            for (int j = 0; j < PER; j += VEC) {\n")
		fmt.Fprintf(&b, "                %s<VEC>(p + EG_COL(j), &%s_acc[j]);\n            }\n        }\n    }\n",
			storeFn, o.Name)
	}
	b.WriteString("#undef EG_COL\n")
	if mode == 1 {
		b.WriteString("    eg_cluster_sync();\n")
	}
	return b.String(), nil
}

func (k RowKernel) clusterLauncher() string {
	params := k.params()
	names := paramNames(params)
	ctaThreads, wideThreads, _, _ := k.clusterGeometry()
	maxRows := k.maxClusterRows()
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(\n    %s,\n    cudaStream_t stream) {\n",
		k.Name, strings.Join(params, ",\n    "))
	b.WriteString("    if (rows <= 0) return;\n")
	fmt.Fprintf(&b, "    if (rows <= %d) {\n", maxRows)
	fmt.Fprintf(&b, "        const dim3 grid(%d, rows), block(%d);\n", ClusterSize, ctaThreads)
	fmt.Fprintf(&b, "        EG_LAUNCH(%s_cluster, grid, block, 0, stream, %s);\n",
		k.Name, strings.Join(names, ", "))
	if k.HasWide() {
		b.WriteString("    } else {\n")
		fmt.Fprintf(&b, "        const dim3 grid(rows), block(%d);\n", wideThreads)
		fmt.Fprintf(&b, "        EG_LAUNCH(%s_wide, grid, block, 0, stream, %s);\n    }\n",
			k.Name, strings.Join(names, ", "))
	} else {
		b.WriteString("    } else {\n")
		fmt.Fprintf(&b, "        const dim3 grid(rows), block(%d);\n", k.block())
		fmt.Fprintf(&b, "        EG_LAUNCH(%s, grid, block, 0, stream, %s);\n    }\n",
			k.Name, strings.Join(names, ", "))
	}
	b.WriteString("}\n")
	return b.String()
}
