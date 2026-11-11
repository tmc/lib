package cudalower

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

func TestSweepMetadata(t *testing.T) {
	skinny, err := SweepSkinnyGEMM(SkinnyGEMM{Name: "qkv", N: 2304, K: 8192, MaxM: 8, Weight: WeightBF16, Out: BF16})
	if err != nil {
		t.Fatal(err)
	}
	tile, err := SweepTileGEMM(TileGEMM{Name: "qkv", N: 2304, K: 8192, Weight: WeightBF16, Out: BF16})
	if err != nil {
		t.Fatal(err)
	}
	attn, err := SweepPagedAttention(PagedAttention{Name: "attn", Hq: 16, Hkv: 2, QLen: 1, Window: 2048, Page: 1, Q: E4M3, Out: F32})
	if err != nil {
		t.Fatal(err)
	}
	if len(tile) != 21 { // 12 mma.sync, 9 wgmma
		t.Errorf("%d tile variants, want 21", len(tile))
	}
	if len(attn) != 16 {
		t.Errorf("%d attention variants, want 16", len(attn))
	}
	deep, err := SweepPagedAttention(PagedAttention{Name: "attn", Hq: 16, Hkv: 2, QLen: 1, Page: 1, Q: E4M3, Out: F32, Stages: 4})
	if err != nil {
		t.Fatal(err)
	}
	if len(deep) != 8 { // 4 stages of 128 keys need 80 KiB
		t.Errorf("%d 4-stage attention variants, want 8", len(deep))
	}
	fp8, err := SweepPagedAttention(PagedAttention{Name: "attn", Hq: 16, Hkv: 2, QLen: 1, Page: 1, Q: E4M3, Out: F32, QKFP8: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(fp8) != 16 {
		t.Errorf("%d FP8 attention variants, want 16", len(fp8))
	}
	wgmmaAttn, err := SweepPagedAttention(PagedAttention{Name: "attn", Hq: 16, Hkv: 2, QLen: 8, Page: 1, Q: E4M3, Out: F32, WGMMA: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(wgmmaAttn) != 32 { // 16 mma.sync + 16 wgmma
		t.Errorf("%d WGMMA attention variants, want 32", len(wgmmaAttn))
	}
	attnWG, err := PagedAttention{Name: "attn_wg", Hq: 16, Hkv: 2, QLen: 8, Page: 1, Q: E4M3, Out: F32, WGMMA: true, Swizzle: true}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	if attnWG.Launch.MMA != "wgmma" || !attnWG.Launch.Swizzle {
		t.Errorf("attn_wg launch = %+v, want MMA=wgmma, Swizzle=true", attnWG.Launch)
	}
	if want := "block=128,warps=4,stages=4,split_kv=256,kv_depth=1,mma=wgmma,swizzle"; attnWG.Config != want {
		t.Errorf("attn_wg config = %q, want %q", attnWG.Config, want)
	}
	skinnyPF, err := SweepSkinnyGEMM(SkinnyGEMM{Name: "qkv", N: 2304, K: 8192, MaxM: 8, Weight: WeightBF16, Out: BF16, Prefetch: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(skinnyPF) <= len(skinny) {
		t.Errorf("opt-in prefetch sweep produced %d variants, want more than %d", len(skinnyPF), len(skinny))
	}
	attnTA, err := PagedAttention{Name: "attn_ta", Hq: 16, Hkv: 2, QLen: 1, Page: 1, Q: E4M3, Out: F32, Stages: 4, TableAhead: 3, Swizzle: true, ClusterCombine: true}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	if attnTA.Launch.TableAhead != 3 || !attnTA.Launch.Swizzle || !attnTA.Launch.ClusterCombine {
		t.Errorf("attn_ta launch = %+v, want TableAhead=3, Swizzle=true, ClusterCombine=true", attnTA.Launch)
	}
	if want := "block=128,warps=4,stages=4,table_ahead=3,split_kv=256,kv_depth=1,swizzle,cluster_combine"; attnTA.Config != want {
		t.Errorf("attn_ta config = %q, want %q", attnTA.Config, want)
	}
	for _, set := range [][]Variant{skinny, skinnyPF, tile, attn} {
		configs := make(map[string]bool)
		for _, v := range set {
			if v.Key != set[0].Key {
				t.Errorf("%s: key %q differs from %q", v.Name, v.Key, set[0].Key)
			}
			if configs[v.Config] {
				t.Errorf("%s: duplicate config %q", v.Name, v.Config)
			}
			configs[v.Config] = true
			sum := sha256.Sum256([]byte(v.Source))
			if v.SHA256 != hex.EncodeToString(sum[:]) {
				t.Errorf("%s: stale hash", v.Name)
			}
			if v.Launch.Block == 0 || v.Launch.Warps*32 != v.Launch.Block {
				t.Errorf("%s: launch %+v", v.Name, v.Launch)
			}
		}
	}
	if tile[0].Key != skinny[0].Key {
		t.Errorf("skinny and tile GEMM of one shape have keys %q and %q", skinny[0].Key, tile[0].Key)
	}
	dir := t.TempDir()
	if err := WriteVariants(dir, append(skinny, attn...)); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var back []Variant
	if err := json.Unmarshal(data, &back); err != nil {
		t.Fatal(err)
	}
	if len(back) != len(skinny)+len(attn) {
		t.Fatalf("manifest has %d variants", len(back))
	}
	src, err := os.ReadFile(filepath.Join(dir, back[0].Name+".cu"))
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(src); hex.EncodeToString(sum[:]) != back[0].SHA256 {
		t.Errorf("%s.cu does not match its manifest hash", back[0].Name)
	}
}

// TestDispatcherEmulated routes small m to a split-K SkinnyGEMM and large m
// to a TileGEMM through the generated dispatcher and launchers.
func TestDispatcherEmulated(t *testing.T) {
	const n, k = 64, 512
	small, err := SkinnyGEMM{Name: "proj_small", N: n, K: k, MaxM: 16, Weight: WeightBF16, Out: F32, SplitK: 2, RowsPerBlock: 2}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	large, err := TileGEMM{Name: "proj_large", N: n, K: k, Weight: WeightBF16, Out: F32, BM: 64, BN: 64}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	src, err := Dispatcher("proj", []Route{{Max: 16, Variant: small}, {Variant: large}})
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(61, 62))
	w := GEMMWeights{BF16: randBF16(r, n*k, 0.05)}
	ws := SkinnyGEMM{Name: "s", N: n, K: k, MaxM: 16, Weight: WeightBF16, Out: F32, SplitK: 2, RowsPerBlock: 2}.WorkspaceBytes()
	for _, m := range []int{5, 40} {
		x := randBF16(r, m*k, 1)
		res := runEmu(t, src, fmt.Sprintf("proj(%d, x, w, out, ws, nullptr)", m),
			emuBuf{"x", "uint16_t", u16Bytes(x)},
			emuBuf{"w", "uint16_t", u16Bytes(w.BF16)},
			emuBuf{"out", "float", poison(4 * m * n)},
			emuBuf{"ws", "float", make([]byte, ws)})
		want, err := TileGEMM{Name: "ref", N: n, K: k, Weight: WeightBF16, Out: F32, BN: 64}.Reference(m, x, nil, nil, []GEMMWeights{w}, nil)
		if err != nil {
			t.Fatal(err)
		}
		got := bytesF32(res["out"])
		if i, ok := closeTo(got, want, 1e-5, 1e-6); !ok {
			t.Fatalf("m=%d: out[%d] = %g, want %g", m, i, got[i], want[i])
		}
	}
}

func TestDispatcherErrors(t *testing.T) {
	a, err := TileGEMM{Name: "a", N: 64, K: 64, Weight: WeightBF16, Out: F32, BN: 64}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	b, err := PagedAttention{Name: "b", Hq: 2, Hkv: 1, QLen: 1, Page: 1, Q: E4M3, Out: F32}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Dispatcher("d", []Route{{Variant: a}, {Max: 4, Variant: a}}); err == nil {
		t.Error("unbounded route before a bounded one: no error")
	}
	if _, err := Dispatcher("d", []Route{{Max: 4, Variant: a}, {Variant: b}}); err == nil {
		t.Error("mismatched parameters: no error")
	}
}

func ExampleSweepTileGEMM() {
	vs, _ := SweepTileGEMM(TileGEMM{Name: "proj", N: 8192, K: 1024, Weight: WeightBF16, Out: BF16})
	fmt.Println(len(vs), vs[0].Name, vs[0].Key)
	fmt.Println(vs[0].Config)
	// Output:
	// 21 proj_wg_n64s2 gemm/N=8192/K=1024/w=bf16/out=bf16/epi=$0
	// block=256,warps=8,stages=2,bm=128,bn=64,mma=wgmma
}

// TestDispatcherBoundedRoutes requires every m a dispatcher accepts to
// reach a kernel that handles it: a SkinnyGEMM instantiated for m <= 8 may
// not take an unbounded route or a bound above 8, and the last route must be
// unbounded so no m falls through without a launch.
func TestDispatcherBoundedRoutes(t *testing.T) {
	skinny, err := SkinnyGEMM{Name: "s", N: 64, K: 256, MaxM: 8, Weight: WeightBF16, Out: F32}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	tile, err := TileGEMM{Name: "t", N: 64, K: 256, Weight: WeightBF16, Out: F32, BN: 64}.Variant()
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name   string
		routes []Route
		ok     bool
	}{
		{"bounded_then_tile", []Route{{Max: 8, Variant: skinny}, {Variant: tile}}, true},
		{"below_bound", []Route{{Max: 4, Variant: skinny}, {Variant: tile}}, true},
		{"skinny_unbounded", []Route{{Variant: skinny}}, false},
		{"skinny_last_unbounded", []Route{{Max: 1, Variant: tile}, {Variant: skinny}}, false},
		{"above_bound", []Route{{Max: 16, Variant: skinny}, {Variant: tile}}, false},
		{"no_fallback", []Route{{Max: 8, Variant: skinny}}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Dispatcher("d", tt.routes)
			if (err == nil) != tt.ok {
				t.Fatalf("Dispatcher = %v, want ok %v", err, tt.ok)
			}
		})
	}
}
