package lower

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	mxfp4 "github.com/tmc/lib/nvidia/x/nn/quant"
)

// invalidUE4M3BlockScale matches a block-scaled MMA that pairs .ue4m3 scales
// with .scale_vec::1X or ::2X, or with no scale vector at all. PTX ISA
// Table 45 allows .ue4m3 only with .scale_vec::4X, and .kind::mxf4nvf4 has
// no default vector size.
var invalidUE4M3BlockScale = regexp.MustCompile(`block_scale(\.scale_vec::[12]X)?\.f32\.\S*?\.ue4m3`)

func TestInvalidUE4M3BlockScalePattern(t *testing.T) {
	for _, tt := range []struct {
		s    string
		want bool
	}{
		{"mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3", false},
		{"mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue4m3", true},
		{"mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::1X.f32.e2m1.e2m1.f32.ue4m3", true},
		{"mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.f32.e2m1.e2m1.f32.ue4m3", true},
		{"mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0", false},
	} {
		if got := invalidUE4M3BlockScale.MatchString(tt.s); got != tt.want {
			t.Errorf("match(%q) = %v, want %v", tt.s, got, tt.want)
		}
	}
}

// TestNoUE4M3WithoutScaleVec4X rejects an invalid UE4M3 block-scaled MMA
// anywhere cudalower can produce one: the package's Go sources (every
// emitter's string literals), its golden outputs, and the generated CUDA of
// the sm_120 GEMM and every multi-architecture megakernel target.
func TestNoUE4M3WithoutScaleVec4X(t *testing.T) {
	check := func(name, src string) {
		t.Helper()
		for _, m := range invalidUE4M3BlockScale.FindAllString(src, -1) {
			t.Errorf("%s: %q: .ue4m3 requires .scale_vec::4X (PTX ISA Table 45)", name, m)
		}
	}

	var files int
	for _, root := range []string{".", "testdata"} {
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				if root == "." && path != "." {
					return fs.SkipDir
				}
				return nil
			}
			if root == "." && (!strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go")) {
				return nil
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			files++
			check(path, string(data))
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	if files < 10 {
		t.Fatalf("scanned %d files; the walk is not reaching the sources and goldens", files)
	}

	for _, target := range []string{"sm_120a", "sm_120f", "sm_121a"} {
		g := SM120BlockScaledGEMM{Name: "g", M: 32, N: 32, K: 64, BM: 16, BN: 16, BK: 64,
			Target: target, Epilogue: TileSiLU, Out: F32}
		src, err := g.CUDA()
		if err != nil {
			t.Fatal(err)
		}
		check("SM120BlockScaledGEMM "+target, src)
		const want = "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
		if !strings.Contains(src, want) {
			t.Errorf("SM120BlockScaledGEMM %s: mma operands are not %q (bare scale registers)", target, want)
		}
		if n := strings.Count(src, mxfp4.NVFP4MMAAsm); n != 1 {
			t.Errorf("SM120BlockScaledGEMM %s: source has %d copies of mxfp4.NVFP4MMAAsm, want 1", target, n)
		}
		// GB10 is sm_121a (__CUDA_ARCH__ 1210); the PTX ISA gives the whole
		// sm_120 family mma.sync .block_scale, so the asm must not be fenced
		// to 1200 alone.
		if !strings.Contains(src, "defined(__CUDA_ARCH_FEAT_SM121_ALL)") || strings.Contains(src, "__CUDA_ARCH__ == 1200") {
			t.Errorf("SM120BlockScaledGEMM %s: hardware path is not guarded for the whole sm_120 family", target)
		}
	}

	mk := MultiArchMegakernel{Name: "mk", Hidden: 16, Intermediate: 32, NumHeads: 2, HeadDim: 8}
	all, err := mk.EmitAllTargets()
	if err != nil {
		t.Fatal(err)
	}
	for target, src := range all {
		check("MultiArchMegakernel "+target, src)
	}
}
