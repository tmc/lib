package lower

import (
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// launchBounds returns the threads per block that src's __launch_bounds__
// declares for the kernel named name.
func launchBounds(t *testing.T, src, name string) int {
	t.Helper()
	m := regexp.MustCompile(`__launch_bounds__\((\d+)(?:, \d+)?\) ` + regexp.QuoteMeta(name) + `\(`).FindStringSubmatch(src)
	if m == nil {
		t.Fatalf("no __launch_bounds__ for %s in the source", name)
	}
	n, _ := strconv.Atoi(m[1])
	return n
}

// kernelSource returns k's CUDA source.
func kernelSource(k PlanKernel) (string, error) {
	switch {
	case k.GEMM != nil:
		return k.GEMM.CUDA()
	case k.MMA != nil:
		return k.MMA.CUDA()
	case k.Tile != nil:
		return k.Tile.CUDA()
	case k.UMMA != nil:
		return k.UMMA.CUDA()
	case k.Quant != nil:
		return k.Quant.CUDA()
	case k.RoPE != nil:
		return k.RoPE.CUDA()
	case k.Attention != nil:
		return k.Attention.CUDA()
	case k.TopK != nil:
		return k.TopK.CUDA()
	case k.Align != nil:
		return k.Align.CUDA()
	case k.ExpertSum != nil:
		return k.ExpertSum.CUDA()
	}
	return k.Row.CUDA()
}

func rmsNorm(name string, d int, out DType) *RowKernel {
	return &RowKernel{
		Name:   name,
		D:      d,
		Inputs: []RowTensor{{Name: "x", DType: F32, Kind: RowData}, {Name: "w", DType: F32, Kind: ColVector}},
		Values: []RowValue{
			{Name: "sq", Body: MustLambda("(mul $0 $0)"), Args: []string{"x"}},
			{Name: "ss", Reduce: "sum", Body: MustLambda("$0"), Args: []string{"sq"}},
			{Name: "y", Body: MustLambda("(mul (mul $0 (rsqrt (add (div $1 4096) 1e-05))) $2)"), Args: []string{"x", "ss", "w"}},
		},
		Outputs: []RowTensor{{Name: "out", DType: out, Kind: RowData, Value: "y"}},
	}
}

// TestPlanKernelLaunch checks the launch of a step of each kind. The
// shapes of the skinny gemm, row, top-k, align, expert sum, quant, rope
// and decode umma kernels are worked out by hand from their schedules;
// those of the skinny mma, tile and attention kernels forward to their
// own Grid. Every block is checked against the __launch_bounds__ the
// kernel's source declares.
func TestPlanKernelLaunch(t *testing.T) {
	cluster := *rmsNorm("cnorm", 4096, BF16)
	cluster.Cluster = true
	mma := &SkinnyMMA{Name: "mma", N: 64, K: 256, MaxM: 32, Out: F32, Warps: 2, Chunks: 1, SplitK: 1}
	mmaGrid, mmaBlock, err := mma.Grid()
	if err != nil {
		t.Fatal(err)
	}
	tile := &TileGEMM{Name: "tile", N: 4096, K: 4096, Weight: WeightBF16, Out: BF16}
	tileGrid, tileBlock := tile.Grid(128, 1)
	attn := &PagedAttention{Name: "attn", Hq: 32, Hkv: 8, QLen: 1, Page: 16, Q: BF16, Out: F32, Chunk: 64}
	attnGrid, attnBlock := attn.Grid(2, 1024)
	umma := &UMMAGEMM{Name: "umma", N: 256, K: 192, Weight: WeightBF16, Out: F32, MaxM: 3}
	rope := &QKNormRoPEKVAppend{Name: "rope", NumHeads: 32, KVHeads: 8, HeadDim: 128, RotaryDim: 128, PageSize: 16, MaxPages: 64, DType: BF16}
	tests := []struct {
		name   string
		k      PlanKernel
		want   KernelLaunch
		bounds string // the kernel the source declares bounds for
	}{
		{"skinny gemm", PlanKernel{GEMM: &SkinnyGEMM{Name: "proj", N: 64, K: 256, MaxM: 4, Weight: WeightBF16, Out: F32}, M: 3},
			KernelLaunch{Kernel: "proj<3>", Grid: [3]int{64, 1, 1}, Block: [3]int{256, 1, 1}}, "proj"},
		{"block row", PlanKernel{Row: rmsNorm("norm", 4096, BF16), Rows: 5},
			KernelLaunch{Kernel: "norm", Grid: [3]int{5, 1, 1}, Block: [3]int{256, 1, 1}}, "norm"},
		{"warp row", PlanKernel{Row: rmsNorm("small", 256, BF16), Rows: 20},
			KernelLaunch{Kernel: "small", Grid: [3]int{3, 1, 1}, Block: [3]int{256, 1, 1}}, "small"},
		{"cluster row", PlanKernel{Row: &cluster, Rows: 4},
			KernelLaunch{Kernel: "cnorm_cluster", Grid: [3]int{ClusterSize, 4, 1}, Block: [3]int{cluster.Launch(4).Block[0], 1, 1}}, "cnorm_cluster"},
		{"top-k", PlanKernel{TopK: &RowTopK{Name: "top", D: 256, K: 8, X: F32}, Rows: 64},
			KernelLaunch{Kernel: "top", Grid: [3]int{8, 1, 1}, Block: [3]int{256, 1, 1}}, "top"},
		{"expert align", PlanKernel{Align: &ExpertAlign{Name: "align", K: 8, Experts: 256, Local: 32, Warps: 4}, Rows: 5},
			KernelLaunch{Kernel: "align", Grid: [3]int{1, 1, 1}, Block: [3]int{128, 1, 1}}, "align"},
		{"expert sum", PlanKernel{ExpertSum: &ExpertSum{Name: "esum", Width: 4096, K: 8, Y: BF16, Out: BF16}, Rows: 5},
			KernelLaunch{Kernel: "esum", Grid: [3]int{5, 1, 1}, Block: [3]int{256, 1, 1}}, "esum"},
		{"nvfp4 quant", PlanKernel{Quant: &NVFP4Quant{Name: "quant", K: 4096}, M: 4},
			KernelLaunch{Kernel: "quant", Grid: [3]int{4, 1, 1}, Block: [3]int{256, 1, 1}}, "quant"},
		{"rope", PlanKernel{RoPE: rope, M: 4},
			KernelLaunch{Kernel: "rope", Grid: [3]int{4, 8, 1}, Block: [3]int{128, 1, 1}}, "rope"},
		{"decode umma", PlanKernel{UMMA: umma, M: 3},
			KernelLaunch{Kernel: "umma", Grid: [3]int{2, 1, 1}, Block: [3]int{128, 1, 1}, DynamicShared: umma.SharedBytes()}, "umma"},
		{"skinny mma", PlanKernel{MMA: mma, M: 32},
			KernelLaunch{Kernel: "mma", Grid: mmaGrid, Block: mmaBlock, DynamicShared: mma.SharedBytes()}, "mma"},
		{"tile gemm", PlanKernel{Tile: tile, M: 128},
			KernelLaunch{Kernel: "tile", Grid: tileGrid, Block: tileBlock, DynamicShared: tile.SharedBytes()}, "tile"},
		{"paged attention", PlanKernel{Attention: attn, Batch: 2, MaxKeys: 1024},
			KernelLaunch{Kernel: "attn", Grid: attnGrid, Block: attnBlock}, "attn"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.k.Launch()
			if err != nil {
				t.Fatal(err)
			}
			if got != tt.want {
				t.Errorf("Launch = %+v, want %+v", got, tt.want)
			}
			src, err := kernelSource(tt.k)
			if err != nil {
				t.Fatal(err)
			}
			if b := launchBounds(t, src, tt.bounds); b != got.Block[0]*got.Block[1]*got.Block[2] {
				t.Errorf("block %v, source declares __launch_bounds__(%d)", got.Block, b)
			}
		})
	}
}

// TestPlanKernelLaunchRefuses checks the launches Launch does not state.
func TestPlanKernelLaunchRefuses(t *testing.T) {
	split := &PagedAttention{Name: "attn", Hq: 32, Hkv: 8, QLen: 1, Page: 16, Q: BF16, Out: F32, Chunk: 64, DeviceSplits: true}
	tests := []struct {
		name, want string
		k          PlanKernel
	}{
		{"gemm rows over MaxM", "M 5 outside 1..4", PlanKernel{GEMM: &SkinnyGEMM{Name: "proj", N: 64, K: 256, MaxM: 4, Weight: WeightBF16, Out: F32}, M: 5}},
		{"no rows", "launches nothing", PlanKernel{Row: rmsNorm("norm", 4096, BF16), Rows: 0}},
		{"device splits", "sizes the grid on the device", PlanKernel{Attention: split, Batch: 2, MaxKeys: 1024}},
		{"empty", "no kernel", PlanKernel{}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if l, err := tt.k.Launch(); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Launch = %+v, %v; want an error naming %q", l, err, tt.want)
			}
		})
	}
}

// TestEntrySourceName checks the names entry points are matched by.
func TestEntrySourceName(t *testing.T) {
	for _, tt := range []struct{ sym, want string }{
		{"bounded", "bounded"},
		{"_Z4normiPKfS0_Pt", "norm"},
		{"_Z4projILi4EEvPKtS1_Pf", "proj<4>"},
	} {
		if got := entrySourceName(tt.sym); got != tt.want {
			t.Errorf("entrySourceName(%q) = %q, want %q", tt.sym, got, tt.want)
		}
	}
}
