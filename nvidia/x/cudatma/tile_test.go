package cudatma

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
)

func TestTMATileSpecFormatPTX(t *testing.T) {
	hint := &L2CachePolicySpec{PrimaryPolicy: L2EvictLast, Fraction: 1}
	tests := []struct {
		name string
		spec TMATileSpec
		want string
	}{
		{
			name: "1d load",
			spec: TMATileSpec{Target: TargetSM90a, Rank: 1, Direction: GlobalToShared},
			want: "cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];",
		},
		{
			name: "3d load with cache hint",
			spec: TMATileSpec{Target: TargetSM121a, Rank: 3, Direction: GlobalToShared, L2Policy: hint},
			want: "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;",
		},
		{
			name: "5d multicast load with cache hint",
			spec: TMATileSpec{Target: TargetSM100a, Rank: 5, Direction: GlobalToShared, Multicast: true, L2Policy: hint},
			want: "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8, %9;",
		},
		{
			name: "2d multicast load",
			spec: TMATileSpec{Target: TargetSM90a, Rank: 2, Direction: GlobalToShared, Multicast: true},
			want: "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;",
		},
		{
			name: "2d store",
			spec: TMATileSpec{Target: TargetSM121a, Rank: 2, Direction: SharedToGlobal},
			want: "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];",
		},
		{
			name: "4d store with cache hint",
			spec: TMATileSpec{Target: TargetSM120a, Rank: 4, Direction: SharedToGlobal, L2Policy: hint},
			want: "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.spec.FormatPTX()
			if err != nil {
				t.Fatalf("FormatPTX: %v", err)
			}
			if got != tt.want {
				t.Errorf("FormatPTX =\n%s\nwant\n%s", got, tt.want)
			}
		})
	}
}

func TestTMATileSpecValidate(t *testing.T) {
	tests := []struct {
		name string
		spec TMATileSpec
		ok   bool
	}{
		{"load", TMATileSpec{Target: TargetSM90a, Rank: 2, Direction: GlobalToShared}, true},
		{"store", TMATileSpec{Target: TargetSM90a, Rank: 2, Direction: SharedToGlobal}, true},
		{"multicast load sm_100a", TMATileSpec{Target: TargetSM100a, Rank: 2, Direction: GlobalToShared, Multicast: true}, true},
		{"multicast load sm_121a refused", TMATileSpec{Target: TargetSM121a, Rank: 2, Direction: GlobalToShared, Multicast: true}, false},
		{"multicast load sm_120a refused", TMATileSpec{Target: TargetSM120a, Rank: 2, Direction: GlobalToShared, Multicast: true}, false},
		{"multicast store refused", TMATileSpec{Target: TargetSM90a, Rank: 2, Direction: SharedToGlobal, Multicast: true}, false},
		{"tmem direction refused", TMATileSpec{Target: TargetSM100a, Rank: 2, Direction: GlobalToTMEM}, false},
		{"zero direction refused", TMATileSpec{Target: TargetSM100a, Rank: 2}, false},
		{"rank 0", TMATileSpec{Target: TargetSM90a, Rank: 0, Direction: GlobalToShared}, false},
		{"rank 6", TMATileSpec{Target: TargetSM90a, Rank: 6, Direction: GlobalToShared}, false},
		{"sm_89 refused", TMATileSpec{Target: "sm_89", Rank: 2, Direction: GlobalToShared}, false},
		{"bad policy", TMATileSpec{Target: TargetSM90a, Rank: 2, Direction: GlobalToShared, L2Policy: &L2CachePolicySpec{Fraction: 2}}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.spec.Validate()
			if (err == nil) != tt.ok {
				t.Errorf("Validate() = %v, want ok=%v", err, tt.ok)
			}
		})
	}
}

func TestBulkWaitGroup(t *testing.T) {
	tests := []struct {
		pending int
		read    bool
		want    string
		ok      bool
	}{
		{0, true, "cp.async.bulk.wait_group.read 0;", true},
		{3, false, "cp.async.bulk.wait_group 3;", true},
		{63, true, "cp.async.bulk.wait_group.read 63;", true},
		{64, false, "", false},
		{-1, true, "", false},
	}
	for _, tt := range tests {
		got, err := BulkWaitGroup(tt.pending, tt.read)
		if (err == nil) != tt.ok {
			t.Errorf("BulkWaitGroup(%d, %v) error = %v, want ok=%v", tt.pending, tt.read, err, tt.ok)
			continue
		}
		if got != tt.want {
			t.Errorf("BulkWaitGroup(%d, %v) = %q, want %q", tt.pending, tt.read, got, tt.want)
		}
	}
}

// tmaTileFixture returns a CUDA source with one kernel that issues every load
// and store form FormatPTX emits for target, followed by the bulk-group
// commit and both BulkWaitGroup forms.
func tmaTileFixture(t *testing.T, target string) string {
	t.Helper()
	var b strings.Builder
	b.WriteString(`#include <cuda.h>
#include <cstdint>

extern "C" __global__ void tma_tile(const __grid_constant__ CUtensorMap tmap) {
  __shared__ alignas(128) unsigned char tile[1024];
  __shared__ alignas(8) uint64_t bar;
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
  uint32_t mbar = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  uint64_t policy = 0;
  uint16_t mask = 0x3;
  int c = threadIdx.x;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
`)
	hint := &L2CachePolicySpec{PrimaryPolicy: L2EvictLast, Fraction: 1}
	for rank := 1; rank <= MaxRank; rank++ {
		for _, dir := range []Direction{GlobalToShared, SharedToGlobal} {
			for _, mc := range []bool{false, true} {
				if mc && (dir == SharedToGlobal || target == TargetSM120a || target == TargetSM121a) {
					continue
				}
				for _, p := range []*L2CachePolicySpec{nil, hint} {
					s := TMATileSpec{Target: target, Rank: rank, Direction: dir, Multicast: mc, L2Policy: p}
					asm, err := s.FormatPTX()
					if err != nil {
						t.Fatalf("%+v: %v", s, err)
					}
					var ops []string
					coords := func() {
						for range rank {
							ops = append(ops, `"r"(c)`)
						}
					}
					if dir == GlobalToShared {
						if mc {
							if !strings.Contains(asm, ".shared::cluster.global.tile.") || !strings.Contains(asm, ".multicast::cluster") {
								t.Fatalf("multicast load missing .shared::cluster/.multicast::cluster: %s", asm)
							}
						} else {
							if !strings.Contains(asm, ".shared::cta.global.tile.") || strings.Contains(asm, ".shared::cluster") || strings.Contains(asm, ".multicast::cluster") {
								t.Fatalf("unicast load must use .shared::cta without multicast: %s", asm)
							}
						}
						ops = append(ops, `"r"(smem)`, `"l"(&tmap)`)
						coords()
						ops = append(ops, `"r"(mbar)`)
						if mc {
							ops = append(ops, `"h"(mask)`)
						}
					} else {
						ops = append(ops, `"l"(&tmap)`)
						coords()
						ops = append(ops, `"r"(smem)`)
					}
					if p != nil {
						ops = append(ops, `"l"(policy)`)
					}
					fmt.Fprintf(&b, "  asm volatile(%q :: %s : \"memory\");\n", asm, strings.Join(ops, ", "))
				}
			}
		}
	}
	b.WriteString("  asm volatile(\"cp.async.bulk.commit_group;\" ::: \"memory\");\n")
	for _, read := range []bool{true, false} {
		w, err := BulkWaitGroup(0, read)
		if err != nil {
			t.Fatal(err)
		}
		fmt.Fprintf(&b, "  asm volatile(%q ::: \"memory\");\n", w)
	}
	b.WriteString("}\n")
	return b.String()
}

// TestCompileTMATileFixture requires ptxas to accept every load and store
// form FormatPTX emits, at every rank, across sm_90a, sm_100a and sm_121a,
// and checks that they lower to UTMALDG and UTMASTG without a syscall fallback.
// It also checks that raw .multicast::cluster on sm_121a still lowers to a
// CALL instruction so the Validate refusal is re-evaluated if a future ptxas
// adds hardware multicast lowering for sm_121a.
func TestCompileTMATileFixture(t *testing.T) {
	targets := []struct {
		target    string
		wantLoads int
		wantStore int
	}{
		{TargetSM90a, 20, 10},
		{TargetSM100a, 20, 10},
		{TargetSM121a, 10, 10},
	}
	for _, tt := range targets {
		t.Run(tt.target, func(t *testing.T) {
			src := tmaTileFixture(t, tt.target)
			nvcc := nvccOrSkip(t)
			cudatest.SkipUnlessTarget(t, nvcc, tt.target)
			compileFixture(t, nvcc, tt.target, src, "-c")
			cubin := compileFixture(t, nvcc, tt.target, src, "-cubin")
			d, err := cudasass.DisassembleCUBIN([]byte(cubin))
			if err != nil {
				t.Skipf("nvdisasm: %v", err)
			}
			var loads, stores, calls int
			for _, f := range d.Functions {
				s := f.Summary()
				loads += s.Count("UTMALDG")
				stores += s.Count("UTMASTG")
				calls += s.Count("CALL")
			}
			if loads != tt.wantLoads {
				t.Errorf("%s: %d UTMALDG, want %d", tt.target, loads, tt.wantLoads)
			}
			if stores != tt.wantStore {
				t.Errorf("%s: %d UTMASTG, want %d", tt.target, stores, tt.wantStore)
			}
			if calls != 0 {
				t.Errorf("%s: %d CALL instructions in tile fixture, want 0 (no syscall fallback)", tt.target, calls)
			}
		})
	}
	t.Run("sm_121a_multicast_syscall", func(t *testing.T) {
		nvcc := nvccOrSkip(t)
		cudatest.SkipUnlessTarget(t, nvcc, TargetSM121a)
		const mcSrc = `#include <cuda.h>
#include <cstdint>
extern "C" __global__ void tma_mc_probe(const __grid_constant__ CUtensorMap tmap) {
  __shared__ alignas(128) unsigned char tile[1024];
  __shared__ alignas(8) uint64_t bar;
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
  uint32_t mbar = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  uint16_t mask = 0x3;
  int c = threadIdx.x;
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
    :: "r"(smem), "l"(&tmap), "r"(c), "r"(c), "r"(mbar), "h"(mask) : "memory");
}
`
		cubin := compileFixture(t, nvcc, TargetSM121a, mcSrc, "-cubin")
		d, err := cudasass.DisassembleCUBIN([]byte(cubin))
		if err != nil {
			t.Skipf("nvdisasm: %v", err)
		}
		var loads, calls int
		for _, f := range d.Functions {
			s := f.Summary()
			loads += s.Count("UTMALDG")
			calls += s.Count("CALL")
		}
		if calls == 0 || loads != 0 {
			t.Errorf("sm_121a multicast lowered to %d UTMALDG and %d CALL, want 0 UTMALDG and >=1 CALL", loads, calls)
		}
	})
}
