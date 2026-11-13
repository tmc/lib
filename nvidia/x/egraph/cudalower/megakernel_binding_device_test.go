package cudalower

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// measuredPlacement is the block placement and instruction-cache groups
// of one device, an NVIDIA GB10 (sm_121, 48 SMs), as recorded by the
// smtopology probe of commit 407bc742d (with uncommitted changes) on
// 2026-11-12 under CUDA driver 13050 and NVRTC 13.0: the record's
// placement.block_order, the same in 85230 of 85230 launches of one block
// per SM, and the sets of its instruction-cache level icache-100+100,
// numbered in order of their least SM. It holds for that device alone.
func measuredPlacement() BlockPlacement {
	order := []int{
		0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41,
		2, 3, 10, 11, 18, 19, 26, 27, 34, 35, 42, 43,
		4, 5, 12, 13, 20, 21, 28, 29, 36, 37, 44, 45,
		6, 7, 14, 15, 22, 23, 30, 31, 38, 39, 46, 47,
	}
	sets := [][]int{
		{0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41},
		{2, 3, 10, 11, 18, 19, 26, 27, 34, 35, 42, 43},
		{4, 5, 12, 13, 20, 21, 28, 29, 36, 37, 44, 45},
		{6, 7, 14, 15, 22, 23, 30, 31, 38, 39, 46, 47},
	}
	p := BlockPlacement{SMOrder: order, SMGroup: make([]int, 48)}
	for g, set := range sets {
		for _, sm := range set {
			p.SMGroup[sm] = g
		}
	}
	return p
}

// bindDeviceRecord is one launch of a bound megakernel on the device, as
// TestBindDevice writes it.
type bindDeviceRecord struct {
	Megakernel string  `json:"megakernel"`
	Binding    string  `json:"binding"`
	Groups     [][]int `json:"groups"` // of each stage
	BlockBase  []int   `json:"block_base"`
	Grid       int     `json:"grid"`
	Launch     int     `json:"launch"`
	SM         []int   `json:"sm"`    // SM each block ran on, -1 if it wrote nothing
	Stage      []int   `json:"stage"` // stage each block ran, -1 for an idle block
	Predicted  []int   `json:"predicted_sm"`
	Moved      int     `json:"blocks_not_on_predicted_sm"`
	Strays     int     `json:"stage_blocks_outside_bound_groups"`
	WrongStage int     `json:"blocks_running_another_stage"`
}

// TestBindDevice launches bound megakernels on a device whose placement
// is measuredPlacement, each block stamping the SM it ran on and the stage
// it ran, and compares that with what the placement record and the
// binding predict: every block on the SM the record names, and every
// stage's blocks in its groups. A difference is reported as a failure,
// and every launch is written to $CUDALOWER_BIND_OUT when set.
func TestBindDevice(t *testing.T) {
	dev := cudatest.Require(t)
	defer dev.Close()
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(name, "GB10") || sms != 48 {
		t.Skipf("the placement record is of a 48-SM GB10, not of %s with %d SMs", name, sms)
	}
	var out *os.File
	if dir := os.Getenv("CUDALOWER_BIND_OUT"); dir != "" {
		if out, err = os.Create(filepath.Join(dir, "bind.jsonl")); err != nil {
			t.Fatal(err)
		}
		defer out.Close()
	}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.WithContext(stream.Close)

	const launches = 20
	for _, base := range bindDeviceMegakernels(t) {
		base.Placement = measuredPlacement()
		variants, refused := base.ImplVariants(ImplAxes{BindRuns: len(base.Stages)})
		t.Logf("%s: %d bindings, %d refused", base.Name, len(variants)-1, len(refused))
		for _, r := range refused {
			t.Logf("%s: refused %v", base.Name, r)
		}
		// Every stage in group 0, which they share; and the first stage
		// in group 3, numbered after the stages that wait for it.
		shared := make([][]int, len(base.Stages))
		last := make([][]int, len(base.Stages))
		for i := range shared {
			shared[i], last[i] = []int{0}, []int{0, 1, 2}
		}
		last[0] = []int{3}
		for _, groups := range [][][]int{shared, last} {
			if m, err := withGroups(base, groups...).Bind(); err == nil {
				variants = append(variants, m)
			} else {
				t.Logf("%s: %v", base.Name, err)
			}
		}
		for _, m := range variants {
			binding := bindingOf(m)
			grid, _ := m.Grid()
			fn := bindDeviceCompile(t, dev, m)
			for launch := range launches {
				rec := bindDeviceLaunch(t, dev, stream, fn, m)
				rec.Binding, rec.Launch = binding, launch
				if out != nil {
					data, _ := json.Marshal(rec)
					fmt.Fprintf(out, "%s\n", data)
				}
				if !m.bound() {
					// The record says nothing of a launch of other than
					// one block per SM; where this one lands is data.
					if launch == 0 {
						t.Logf("%s unbound, %d blocks: %d blocks not on the SM block b of a %d-block launch lands on; sm %v",
							m.Name, grid[0], rec.Moved, len(m.Placement.SMOrder), rec.SM)
					}
					continue
				}
				if rec.Moved != 0 || rec.Strays != 0 || rec.WrongStage != 0 {
					t.Errorf("%s bound %s, launch %d of %d blocks: %d blocks not on the SM the record names, %d stage blocks outside their groups, %d running another stage; sm %v",
						m.Name, binding, launch, grid[0], rec.Moved, rec.Strays, rec.WrongStage, rec.SM)
				}
			}
		}
	}
}

// bindDeviceMegakernels returns the megakernels TestBindDevice binds.
func bindDeviceMegakernels(t *testing.T) []Megakernel {
	return []Megakernel{implRowGEMM(t), implMoE(t)}
}

// stampTensor is the temp each block of a stamped megakernel writes: the
// SM it ran on plus one, and the stage it ran plus one.
const stampTensor = "eg_stamp"

var stageEntry = regexp.MustCompile(`(?m)^        const int eg_local = eg_bid - (\d+);\n`)

// stampedSource returns the source of m with each block stamping where it
// ran into stampTensor, which it adds to m's temps.
func stampedSource(t *testing.T, m Megakernel) (Megakernel, string) {
	t.Helper()
	grid, _ := m.Grid()
	m.Temps = append(slices.Clone(m.Temps), Tensor{stampTensor, I32, []int{2 * grid[0]}})
	src, err := m.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	stage := map[int]int{}
	for i, st := range m.Stages {
		if st.Blocks > 0 {
			stage[st.BlockBase] = i
		}
	}
	n := 0
	src = stageEntry.ReplaceAllStringFunc(src, func(s string) string {
		base, _ := strconv.Atoi(stageEntry.FindStringSubmatch(s)[1])
		n++
		return s + fmt.Sprintf("        if (threadIdx.x == 0) %s[2 * eg_bid + 1] = %d;\n", stampTensor, stage[base]+1)
	})
	entry := "    const int eg_bid = blockIdx.x;\n"
	if n != len(stage) || strings.Count(src, entry) != 1 {
		t.Fatalf("stamping %s: %d stage entries for %d stages", m.Name, n, len(stage))
	}
	src = strings.Replace(src, entry, entry+
		"    if (threadIdx.x == 0) { unsigned eg_sm; asm volatile(\"mov.u32 %0, %%smid;\" : \"=r\"(eg_sm)); "+stampTensor+"[2 * eg_bid] = (int)eg_sm + 1; }\n", 1)
	kernel := fmt.Sprintf("__global__ void __launch_bounds__(256) %s(", m.Name)
	if strings.Count(src, kernel) != 1 {
		t.Fatalf("stamping %s: no single kernel entry", m.Name)
	}
	return m, Prelude + strings.Replace(src, kernel, `extern "C" `+kernel, 1)
}

// A bindDeviceKernel is a compiled stamped megakernel.
type bindDeviceKernel struct {
	fn     driver.Function
	m      Megakernel // with stampTensor
	shared int
}

// bindDeviceCompile compiles m stamped. Each binding is its own kernel:
// its block numbers are compiled in.
func bindDeviceCompile(t *testing.T, dev *cuda.Device, m Megakernel) bindDeviceKernel {
	t.Helper()
	sm, src := stampedSource(t, m)
	compiled, err := nvrtcx.Compile(src, nvrtcx.WithName(m.Name+".cu"), nvrtcx.WithDeviceArch(dev), nvrtcx.WithNoCache())
	if err != nil {
		t.Fatalf("compile %s: %v", m.Name, err)
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(mod.Close) })
	fn, err := mod.Function(m.Name)
	if err != nil {
		t.Fatal(err)
	}
	return bindDeviceKernel{fn: fn, m: sm, shared: m.SharedBytes()}
}

// bindDeviceLaunch launches k once on zeroed buffers and returns where its
// blocks ran, against what m's placement and binding predict.
func bindDeviceLaunch(t *testing.T, dev *cuda.Device, stream *cuda.Stream, k bindDeviceKernel, m Megakernel) bindDeviceRecord {
	t.Helper()
	var args []any
	var stamp cudamem.Slice[byte]
	tensors := append(append(slices.Clone(k.m.Inputs), k.m.Temps...), k.m.Output)
	for _, ten := range tensors {
		n := max(size(ten.Shape)*ten.DType.Bits()/8, 8)
		s, err := cudamem.Alloc[byte](dev, n)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { dev.WithContext(s.Free) })
		if err := s.CopyFromHost(make([]byte, n)); err != nil {
			t.Fatal(err)
		}
		args = append(args, s)
		if ten.Name == stampTensor {
			stamp = s
		}
	}
	ready, err := cudamem.Alloc[uint64](dev, m.ReadyWords())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(ready.Free) })
	if err := ready.CopyFromHost(make([]uint64, m.ReadyWords())); err != nil {
		t.Fatal(err)
	}
	args = append(args, ready, uint32(1))

	grid, block := m.Grid()
	l := cudalaunch.Kernel(k.fn).Grid(uint32(grid[0]), 1, 1).Block(uint32(block[0]), 1, 1).On(stream)
	if k.shared > 0 {
		l = l.SharedMem(uint32(k.shared))
		if err := l.PrepareSharedMem(dev); err != nil {
			t.Fatal(err)
		}
	}
	if err := l.Launch(args...); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	raw := make([]byte, 8*grid[0])
	if err := stamp.CopyToHost(raw); err != nil {
		t.Fatal(err)
	}
	got := make([]int32, 2*grid[0])
	for i := range got {
		got[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
	}

	rec := bindDeviceRecord{
		Megakernel: m.Name, Grid: grid[0],
		SM: make([]int, grid[0]), Stage: make([]int, grid[0]), Predicted: make([]int, grid[0]),
	}
	want := make([]int, grid[0]) // stage of each block, or -1
	for b := range want {
		want[b] = -1
	}
	for i, st := range m.Stages {
		rec.Groups = append(rec.Groups, st.Impl.Groups)
		rec.BlockBase = append(rec.BlockBase, st.BlockBase)
		for b := st.BlockBase; b < st.BlockBase+st.Blocks; b++ {
			want[b] = i
		}
	}
	for b := range grid[0] {
		rec.SM[b], rec.Stage[b] = int(got[2*b])-1, int(got[2*b+1])-1
		rec.Predicted[b] = m.Placement.SMOrder[b%len(m.Placement.SMOrder)]
		if rec.SM[b] != rec.Predicted[b] {
			rec.Moved++
		}
		if rec.Stage[b] != want[b] {
			rec.WrongStage++
		}
		if s := rec.Stage[b]; s >= 0 && m.bound() && (rec.SM[b] < 0 || !slices.Contains(m.Stages[s].Impl.Groups, m.Placement.SMGroup[rec.SM[b]])) {
			rec.Strays++
		}
	}
	return rec
}
