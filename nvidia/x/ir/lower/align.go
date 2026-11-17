package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/nn/moe"
	"strings"
)

// ExpertAlign sorts a step's (token, slot) routes by local expert, the
// layout [TileGEMM] reads with Grouped and Gather. Route i = t·K + k goes
// to expert ids[i]; it is local when e = (ids[i] - local_start) mod Experts
// is below Local (moe8_decode_layer/reference.py:466). A negative id, the
// empty slot of a [RowTopK] row with fewer than K selectable keys, goes to
// no expert. The kernel writes
//
//	offsets [Local+1]  expert e's routes are sorted rows offsets[e] .. offsets[e+1]
//	rows    [T·K]      sorted row j reads token rows[j] (first offsets[Local] used)
//	slots   [T·K]      route i's sorted row, or -1 when its expert is not local
//
// Within an expert, routes keep their order (stable), so the result does
// not depend on scheduling. One block counts with warp ballots.
type ExpertAlign struct {
	Name    string
	K       int // routes per token
	Experts int // global expert count
	Local   int // local experts, at most 32
	Warps   int // per block; 0 means 32
}

func (a ExpertAlign) norm() (ExpertAlign, error) {
	if !cIdent(a.Name) {
		return a, fmt.Errorf("expert align: bad name %q", a.Name)
	}
	if a.Warps == 0 {
		a.Warps = 32
	}
	if a.K < 1 || a.Local < 1 || a.Local > 32 || a.Experts < a.Local || a.Warps < 1 || a.Warps > 32 {
		return a, fmt.Errorf("expert align %s: unsupported K %d, %d of %d experts, %d warps", a.Name, a.K, a.Local, a.Experts, a.Warps)
	}
	return a, nil
}

func (a ExpertAlign) params() []string {
	return []string{"int tokens", "const int32_t* __restrict__ ids", "const int32_t* __restrict__ local_start",
		"int32_t* __restrict__ offsets", "int32_t* __restrict__ rows", "int32_t* __restrict__ slots"}
}

// CUDA returns the kernel source.
func (a ExpertAlign) CUDA() (string, error) {
	a, err := a.norm()
	if err != nil {
		return "", err
	}
	return moe.CUDALowerAlignOpts{
		Name: a.Name, K: a.K, Experts: a.Experts, Local: a.Local, Warps: a.Warps,
		Params: a.params(),
	}.CUDA()
}

// Launcher returns void Name_launch(<params...>, cudaStream_t stream).
func (a ExpertAlign) Launcher() (string, error) {
	a, err := a.norm()
	if err != nil {
		return "", err
	}
	return launcher(a.Name, a.params(), func(b *strings.Builder) {
		fmt.Fprintf(b, "    const dim3 grid(tokens > 0 ? 1 : 0), block(%d);\n", 32*a.Warps)
	}), nil
}

// Source returns [Prelude], the kernel and its launcher.
func (a ExpertAlign) Source() (string, error) {
	src, err := a.CUDA()
	if err != nil {
		return "", err
	}
	l, err := a.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// Reference returns offsets, rows (offsets[Local] entries) and slots for
// ids [tokens·K].
func (a ExpertAlign) Reference(ids []int32, localStart int32) (offsets, rows, slots []int32, err error) {
	a, err = a.norm()
	if err != nil {
		return nil, nil, nil, err
	}
	if len(ids)%a.K != 0 {
		return nil, nil, nil, fmt.Errorf("expert align %s reference: %d ids for top-%d", a.Name, len(ids), a.K)
	}
	byExpert := make([][]int, a.Local)
	for i, id := range ids {
		if id < 0 {
			continue
		}
		e := ((int(id-localStart))%a.Experts + a.Experts) % a.Experts
		if e < a.Local {
			byExpert[e] = append(byExpert[e], i)
		}
	}
	slots = make([]int32, len(ids))
	for i := range slots {
		slots[i] = -1
	}
	offsets = []int32{0}
	for _, routes := range byExpert {
		for _, i := range routes {
			slots[i] = int32(len(rows))
			rows = append(rows, int32(i/a.K))
		}
		offsets = append(offsets, int32(len(rows)))
	}
	return offsets, rows, slots, nil
}
