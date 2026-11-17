package spec

import (
	"encoding/binary"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// The tests in this file check the shared-memory layout that
// MTPPagedAttention emits, for every head dimension norm accepts. They read
// the emitted CUDA text (the swizzle lambda, the region offsets, the
// __shared__ declarations) and evaluate it with the host compiler, so they
// check what the kernel does, not a Go copy of it.

// mtpStaticSmemLimit is the static __shared__ limit of every CUDA target.
const mtpStaticSmemLimit = 48 << 10

// mtpOptInSmemLimit is the smallest opt-in shared memory per block among the
// targets the MTP kernels run on (sm_120/sm_121: 99 KiB; sm_90 and sm_100
// allow 227 KiB).
const mtpOptInSmemLimit = 99 << 10

// mtpHeadDims returns every HeadDim norm accepts.
func mtpHeadDims(t *testing.T) []int {
	t.Helper()
	var dims []int
	for d := 0; d <= 512; d++ {
		a := MTPPagedAttention{NumHeads: 1, KVHeads: 1, HeadDim: d, PageSize: 16, MaxPages: 1, QTokensPerSeq: 1}
		if _, err := a.norm(); err == nil {
			dims = append(dims, d)
		}
	}
	if len(dims) == 0 {
		t.Fatal("norm accepts no head dimension")
	}
	return dims
}

// mtpWGMMAHeadDims returns every HeadDim norm accepts with WGMMA.
func mtpWGMMAHeadDims(t *testing.T) []int {
	t.Helper()
	var dims []int
	for _, d := range mtpHeadDims(t) {
		a := MTPPagedAttention{NumHeads: 8, KVHeads: 1, HeadDim: d, PageSize: 16, MaxPages: 1, QTokensPerSeq: 1, KVFP8: true, WGMMA: true}
		if _, err := a.norm(); err == nil {
			dims = append(dims, d)
		}
	}
	if len(dims) == 0 {
		t.Fatal("norm accepts no WGMMA head dimension")
	}
	return dims
}

var (
	mtpSwzLambda     = regexp.MustCompile(`auto swz = (\[\]\(int tk, int d\) \{[^\n]*\});`)
	mtpKcoreLambda   = regexp.MustCompile(`auto kcore = (\[\]\(int ks_idx, int r, int ch\) \{[^\n]*\});`)
	mtpConstexprInt  = regexp.MustCompile(`(?m)^\s*constexpr int [^;]*;$`)
	mtpRegionPointer = regexp.MustCompile(`(?m)^\s*(?:unsigned char|float)\* const (?:sq|sk|sv) = [^;]*;$`)
)

// runMTPProbe compiles and runs body as a one-thread kernel writing n int32
// values to out, and returns them.
func runMTPProbe(t *testing.T, helpers, body string, n int) []int32 {
	t.Helper()
	src := nvrtc.Prelude + "\n" + helpers + `
__global__ void mtp_probe(int32_t* out) {
` + body + `
}
inline void mtp_probe_launch(int32_t* out) {
    EG_LAUNCH(mtp_probe, dim3(1, 1, 1), dim3(1, 1, 1), 0, nullptr, out);
}
`
	res, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
		Source:  src,
		Launch:  "mtp_probe_launch(out)",
		Buffers: []hostemu.Buffer{{Name: "out", CType: "int32_t", Data: make([]byte, 4*n)}},
	})
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler; probe not run")
	}
	if err != nil {
		t.Fatalf("probe: %v\n--- source ---\n%s", err, src)
	}
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(res["out"][4*i:]))
	}
	return out
}

// TestMTPSwizzleIsPermutation checks that the warp path's K/V swizzle maps
// row tk's D elements onto D distinct slots of that row, for every HeadDim.
// A collision makes two K (or V) elements share one slot, so one is lost.
func TestMTPSwizzleIsPermutation(t *testing.T) {
	dims := mtpHeadDims(t)
	var body strings.Builder
	off := 0
	for _, d := range dims {
		a := MTPPagedAttention{NumHeads: 1, KVHeads: 1, HeadDim: d, PageSize: 16, MaxPages: 1, QTokensPerSeq: 1, Swizzle: true}
		src, err := a.CUDA()
		if err != nil {
			t.Fatalf("HeadDim %d: %v", d, err)
		}
		m := mtpSwzLambda.FindStringSubmatch(src)
		if m == nil {
			t.Fatalf("HeadDim %d: no swz lambda in emitted source", d)
		}
		fmt.Fprintf(&body, "    {\n        constexpr int D = %d;\n        auto swz = %s;\n", d, m[1])
		fmt.Fprintf(&body, "        for (int tk = 0; tk < 16; ++tk)\n            for (int d = 0; d < D; ++d) out[%d + tk * D + d] = swz(tk, d);\n    }\n", off)
		off += 16 * d
	}
	got := runMTPProbe(t, "", body.String(), off)

	off = 0
	for _, d := range dims {
		for tk := range 16 {
			row := got[off+tk*d : off+(tk+1)*d]
			seen := make(map[int32]int, d)
			for dd, slot := range row {
				if slot < int32(tk*d) || slot >= int32((tk+1)*d) {
					t.Errorf("HeadDim %d: swz(%d, %d) = %d, outside row [%d, %d)", d, tk, dd, slot, tk*d, (tk+1)*d)
					continue
				}
				if prev, ok := seen[slot]; ok {
					t.Errorf("HeadDim %d: swz(%d, %d) = swz(%d, %d) = %d", d, tk, prev, tk, dd, slot)
				}
				seen[slot] = dd
			}
		}
		off += 16 * d
	}
}

// TestMTPWGMMASharedLayout checks the WGMMA path's dynamic shared memory: the
// 16-byte E4M3 chunks of the Q (and K) tile do not overlap one another, the
// Q tile ends at or before sk, the K tile at or before sv, and the FP32 V
// tile within SharedBytes.
func TestMTPWGMMASharedLayout(t *testing.T) {
	for _, swizzle := range []bool{false, true} {
		for _, d := range mtpWGMMAHeadDims(t) {
			t.Run(fmt.Sprintf("swizzle=%v/D=%d", swizzle, d), func(t *testing.T) {
				t.Parallel()
				a := MTPPagedAttention{NumHeads: 8, KVHeads: 1, HeadDim: d, PageSize: 16, MaxPages: 1, QTokensPerSeq: 1, KVFP8: true, WGMMA: true, Swizzle: swizzle}
				src, err := a.CUDA()
				if err != nil {
					t.Fatal(err)
				}
				kcore := mtpKcoreLambda.FindStringSubmatch(src)
				if kcore == nil {
					t.Fatal("no kcore lambda in emitted source")
				}
				ptrs := mtpRegionPointer.FindAllString(src, -1)
				if len(ptrs) != 3 {
					t.Fatalf("found %d region pointers in emitted source, want 3 (sq, sk, sv)", len(ptrs))
				}
				helpers := ""
				if swizzle {
					helpers = wgmmaSwizzleHelpers
				}
				ksteps := d / 32
				n := 2 + 64*ksteps*2
				body := "    static unsigned char arena[1];\n    unsigned char* const dsmem = arena;\n" +
					strings.Join(mtpConstexprInt.FindAllString(src, -1), "\n") + "\n" +
					strings.Join(ptrs, "\n") + "\n" +
					"    auto kcore = " + kcore[1] + ";\n" +
					"    out[0] = (int32_t)(sk - dsmem);\n" +
					"    out[1] = (int32_t)(reinterpret_cast<unsigned char*>(sv) - dsmem);\n" +
					"    int i = 2;\n" +
					"    for (int r = 0; r < MROWS; ++r)\n" +
					"        for (int ks_idx = 0; ks_idx < KSTEPS; ++ks_idx)\n" +
					"            for (int ch = 0; ch < 2; ++ch) out[i++] = kcore(ks_idx, r, ch);\n"
				got := runMTPProbe(t, helpers, body, n)
				skOff, svOff := int(got[0]), int(got[1])

				chunks := make([]int, 0, n-2)
				for _, c := range got[2:] {
					chunks = append(chunks, int(c))
				}
				slices.Sort(chunks)
				if chunks[0] < 0 {
					t.Fatalf("Q/K chunk at negative offset %d", chunks[0])
				}
				for i := 1; i < len(chunks); i++ {
					if chunks[i] < chunks[i-1]+16 {
						t.Fatalf("Q/K 16-byte chunks at %d and %d overlap", chunks[i-1], chunks[i])
					}
				}
				qkEnd := chunks[len(chunks)-1] + 16
				vEnd := svOff + 64*d*4
				shared := a.SharedBytes()
				if qkEnd > skOff {
					t.Errorf("Q tile ends at %d, past sk at %d", qkEnd, skOff)
				}
				if skOff+qkEnd > svOff {
					t.Errorf("K tile [%d, %d) runs past sv at %d", skOff, skOff+qkEnd, svOff)
				}
				if vEnd > shared {
					t.Errorf("V tile [%d, %d) runs past SharedBytes %d", svOff, vEnd, shared)
				}
				if skOff%1024 != 0 || svOff%16 != 0 {
					t.Errorf("sk at %d (want 1024-aligned), sv at %d (want 16-aligned)", skOff, svOff)
				}
			})
		}
	}
}

// TestMTPWarpSharedLayout checks the warp path's dynamic shared memory: sq
// [ROWS, D] ends at or before sk, sk [TILE_K, D] at or before sv, and sv
// [TILE_K, D] within SharedBytes.
func TestMTPWarpSharedLayout(t *testing.T) {
	var body strings.Builder
	type cfg struct {
		a          MTPPagedAttention
		rows, d, i int
	}
	var cfgs []cfg
	for _, d := range mtpHeadDims(t) {
		for _, gq := range [][2]int{{1, 1}, {8, 8}} {
			a := MTPPagedAttention{NumHeads: gq[0], KVHeads: 1, HeadDim: d, PageSize: 16, MaxPages: 1, QTokensPerSeq: gq[1], Swizzle: true}
			src, err := a.CUDA()
			if err != nil {
				t.Fatalf("HeadDim %d: %v", d, err)
			}
			ptrs := mtpRegionPointer.FindAllString(src, -1)
			if len(ptrs) != 2 {
				t.Fatalf("HeadDim %d: found %d region pointers derived from sq, want 2 (sk, sv)", d, len(ptrs))
			}
			c := cfg{a: a, rows: gq[0] * gq[1], d: d, i: 3 * len(cfgs)}
			cfgs = append(cfgs, c)
			fmt.Fprintf(&body, "    {\n        static float arena[1];\n        float* const sq = arena;\n%s\n%s\n", strings.Join(mtpConstexprInt.FindAllString(src, -1), "\n"), strings.Join(ptrs, "\n"))
			fmt.Fprintf(&body, "        out[%d] = (int32_t)(sk - sq);\n        out[%d] = (int32_t)(sv - sq);\n        out[%d] = TILE_K;\n    }\n", c.i, c.i+1, c.i+2)
		}
	}
	got := runMTPProbe(t, "", body.String(), 3*len(cfgs))
	for _, c := range cfgs {
		sk, sv, tileK := int(got[c.i]), int(got[c.i+1]), int(got[c.i+2])
		if sk < c.rows*c.d {
			t.Errorf("HeadDim %d rows %d: sq [0, %d) runs past sk at %d floats", c.d, c.rows, c.rows*c.d, sk)
		}
		if sv < sk+tileK*c.d {
			t.Errorf("HeadDim %d rows %d: sk [%d, %d) runs past sv at %d floats", c.d, c.rows, sk, sk+tileK*c.d, sv)
		}
		if end, shared := 4*(sv+tileK*c.d), c.a.SharedBytes(); end > shared {
			t.Errorf("HeadDim %d rows %d: sv ends at byte %d, past SharedBytes %d", c.d, c.rows, end, shared)
		}
	}
}

var (
	mtpSharedDecl = regexp.MustCompile(`__shared__\s+(float|uint64_t|uint32_t|uint8_t|unsigned char)\s+(\w+)\[([^\]]+)\];`)
	mtpIntConst   = regexp.MustCompile(`(\w+) = (-?\d+)\b`)
)

// mtpStaticShared returns the bytes of static __shared__ arrays declared in
// src, evaluating each length as a product of literals and constexpr ints.
func mtpStaticShared(src string) (int, error) {
	consts := make(map[string]int)
	for _, line := range mtpConstexprInt.FindAllString(src, -1) {
		for _, m := range mtpIntConst.FindAllStringSubmatch(line, -1) {
			v, _ := strconv.Atoi(m[2])
			consts[m[1]] = v
		}
	}
	size := map[string]int{"float": 4, "uint64_t": 8, "uint32_t": 4, "uint8_t": 1, "unsigned char": 1}
	total := 0
	for _, m := range mtpSharedDecl.FindAllStringSubmatch(src, -1) {
		n := 1
		for f := range strings.SplitSeq(m[3], "*") {
			f = strings.TrimSpace(f)
			v, err := strconv.Atoi(f)
			if err != nil {
				var ok bool
				if v, ok = consts[f]; !ok {
					return 0, fmt.Errorf("__shared__ %s: unknown length factor %q", m[2], f)
				}
			}
			n *= v
		}
		total += n * size[m[1]]
	}
	return total, nil
}

// TestMTPSharedLimits checks, for every HeadDim and the extreme row counts
// norm accepts, that static __shared__ arrays fit the 48 KiB static limit and
// that static plus dynamic shared memory fits 99 KiB.
func TestMTPSharedLimits(t *testing.T) {
	for _, d := range mtpHeadDims(t) {
		for _, gq := range [][2]int{{1, 1}, {8, 1}, {8, 8}, {1, 64}} {
			for _, fp8 := range []bool{false, true} {
				for _, wgmma := range []bool{false, true} {
					a := MTPPagedAttention{NumHeads: gq[0], KVHeads: 1, HeadDim: d, PageSize: 16, MaxPages: 1, QTokensPerSeq: gq[1], KVFP8: fp8, WGMMA: wgmma, Swizzle: true}
					if _, err := a.norm(); err != nil {
						continue
					}
					src, err := a.CUDA()
					if err != nil {
						t.Fatal(err)
					}
					static, err := mtpStaticShared(src)
					if err != nil {
						t.Fatalf("%+v: %v", a, err)
					}
					if static > mtpStaticSmemLimit {
						t.Errorf("HeadDim %d G %d QTOK %d fp8 %v wgmma %v: %d bytes static __shared__, limit %d", d, gq[0], gq[1], fp8, wgmma, static, mtpStaticSmemLimit)
					}
					if total := static + a.SharedBytes(); total > mtpOptInSmemLimit {
						t.Errorf("HeadDim %d G %d QTOK %d fp8 %v wgmma %v: %d bytes shared, limit %d", d, gq[0], gq[1], fp8, wgmma, total, mtpOptInSmemLimit)
					}
				}
			}
		}
	}
}
