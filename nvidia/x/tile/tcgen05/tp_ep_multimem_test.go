package tcgen05

import (
	"crypto/sha256"
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

var emitMultimemUMMA = flag.String("emit-multimem-umma", "", "write the multimem UMMA CUDA sources used to regenerate SM100a PTX fixtures")

// TestBlockFP8MultimemMultiRankLagLane verifies 2-rank row-parallel TP
// BlockFP8GEMM with the multimem reduction epilogue under EG_EMU_LAG_LANE=1.
// Both ranks reduce their K/2 shards into a single zero-initialized multicast
// buffer, which must match the unsharded scalar reference bit-for-bit.
func TestBlockFP8MultimemMultiRankLagLane(t *testing.T) {
	const m, n, kLocal, ranks = 129, 192, 128, 2
	const kTotal = kLocal * ranks
	g := BlockFP8GEMM{Name: "w22_block_fp8_multimem", N: n, K: kLocal, Multimem: true}
	src, err := g.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(src, "multimem.red.relaxed.sys.global.add.f32") {
		t.Fatal("emitted CUDA missing multimem.red.relaxed.sys.global.add.f32")
	}

	rng := rand.New(rand.NewPCG(22, 100))
	codes := []byte{0xc0, 0xb8, 0xb0, 0x00, 0x30, 0x38, 0x40}
	values := []float32{-2, -1, -0.5, 0, 0.5, 1, 2}
	makeShard := func(rows int) ([]byte, []float32) {
		buf, ref := make([]byte, rows*kLocal), make([]float32, rows*kLocal)
		for i := range buf {
			j := rng.IntN(len(codes))
			buf[i], ref[i] = codes[j], values[j]
		}
		return buf, ref
	}
	makeScales := func(rows int) ([]byte, []float32) {
		buf, ref := make([]byte, 0, rows*4), make([]float32, rows)
		for i := range ref {
			ref[i] = []float32{0.5, 1, 2}[rng.IntN(3)]
			buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(ref[i]))
		}
		return buf, ref
	}

	a0, av0 := makeShard(m)
	b0, bv0 := makeShard(n)
	sa0, sav0 := makeScales(m)
	sb0, sbv0 := makeScales((n + 127) / 128)

	a1, av1 := makeShard(m)
	b1, bv1 := makeShard(n)
	sa1, sav1 := makeScales(m)
	sb1, sbv1 := makeScales((n + 127) / 128)

	// Launch rank 0 then rank 1 into the same zero-initialized multicast buffer.
	launch := fmt.Sprintf(`
	    eg_emu_launch(dim3(%[1]d,%[2]d),dim3(128),%[3]d,w22_block_fp8_multimem,%[4]d,a0,b0,sa0,sb0,out);
	    eg_emu_launch(dim3(%[1]d,%[2]d),dim3(128),%[3]d,w22_block_fp8_multimem,%[4]d,a1,b1,sa1,sb1,out);
	`, n/64, (m+127)/128, g.SharedBytes(), m)

	out := runEmuFlags(t, []string{"-DEG_EMU_LAG_LANE=1"}, src, launch,
		emuBuf{"a0", "uint8_t", a0}, emuBuf{"b0", "uint8_t", b0},
		emuBuf{"sa0", "float", sa0}, emuBuf{"sb0", "float", sb0},
		emuBuf{"a1", "uint8_t", a1}, emuBuf{"b1", "uint8_t", b1},
		emuBuf{"sa1", "float", sa1}, emuBuf{"sb1", "float", sb1},
		emuBuf{"out", "float", make([]byte, 4*m*n)},
	)["out"]

	for i := range m {
		for j := range n {
			var p0, p1 float32
			for x := range kLocal {
				p0 += av0[i*kLocal+x] * bv0[j*kLocal+x]
				p1 += av1[i*kLocal+x] * bv1[j*kLocal+x]
			}
			want := p0*(sav0[i]*sbv0[j/128]) + p1*(sav1[i]*sbv1[j/128])
			if got := binary.LittleEndian.Uint32(out[4*(i*n+j):]); got != math.Float32bits(want) {
				t.Fatalf("out[%d,%d] (K_total=%d) = %g, want %g", i, j, kTotal, math.Float32frombits(got), want)
			}
		}
	}
}

// TestBlockNVFP4MultimemMultiRankLagLane verifies 2-rank row-parallel TP
// BlockNVFP4GEMM (both UE4M3 and UE8M0 scales) with the multimem reduction
// epilogue under EG_EMU_LAG_LANE=1 against an exact scalar reference.
func TestBlockNVFP4MultimemMultiRankLagLane(t *testing.T) {
	for _, tc := range []struct {
		format string
		kernel string
		ue8m0  bool
		scales [3]byte
	}{
		{"UE4M3", "w22_nvfp4_ue4m3_multimem", false, [3]byte{0x30, 0x38, 0x40}},
		{"UE8M0", "w22_nvfp4_ue8m0_multimem", true, [3]byte{126, 127, 128}},
	} {
		t.Run(tc.format, func(t *testing.T) {
			const m, n, kLocal = 129, 128, 256
			opts := BlockNVFP4GEMM{Name: tc.kernel, N: n, K: kLocal, UE8M0: tc.ue8m0, Multimem: true}
			src, err := opts.CUDA()
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(src, "multimem.red.relaxed.sys.global.add.f32") {
				t.Fatal("emitted CUDA missing multimem.red.relaxed.sys.global.add.f32")
			}

			rng := rand.New(rand.NewPCG(22, 42))
			packed := func(rows int) []byte {
				buf := make([]byte, rows*kLocal/2)
				for i := range buf {
					buf[i] = byte(rng.Uint32())
				}
				return buf
			}
			scales := func(rows int) []byte {
				buf := make([]byte, rows*kLocal/16)
				for i := range buf {
					buf[i] = tc.scales[rng.IntN(3)]
				}
				return buf
			}

			a0, b0, sa0, sb0 := packed(m), packed(n), scales(m), scales(n)
			a1, b1, sa1, sb1 := packed(m), packed(n), scales(m), scales(n)
			gs := binary.LittleEndian.AppendUint32(nil, math.Float32bits(0.5))

			launch := fmt.Sprintf(`
			    eg_tmap ta0, tb0, tsa0, tsb0, ta1, tb1, tsa1, tsb1;
			    if (eg_umma_tmap_2d(&ta0, a0, 1, %[2]d/2, %[1]d, %[2]d/2, 128, 128, true) != cudaSuccess) return 1;
			    if (eg_umma_tmap_2d(&tb0, b0, 1, %[2]d/2, %[3]d, %[2]d/2, 128, 128, true) != cudaSuccess) return 1;
			    if (eg_umma_tmap_2d(&tsa0, sa0, 1, %[2]d/16, %[1]d, %[2]d/16, 16, 128, false) != cudaSuccess) return 1;
			    if (eg_umma_tmap_2d(&tsb0, sb0, 1, %[2]d/16, %[3]d, %[2]d/16, 16, 128, false) != cudaSuccess) return 1;
			    if (eg_umma_tmap_2d(&ta1, a1, 1, %[2]d/2, %[1]d, %[2]d/2, 128, 128, true) != cudaSuccess) return 1;
			    if (eg_umma_tmap_2d(&tb1, b1, 1, %[2]d/2, %[3]d, %[2]d/2, 128, 128, true) != cudaSuccess) return 1;
			    if (eg_umma_tmap_2d(&tsa1, sa1, 1, %[2]d/16, %[1]d, %[2]d/16, 16, 128, false) != cudaSuccess) return 1;
			    if (eg_umma_tmap_2d(&tsb1, sb1, 1, %[2]d/16, %[3]d, %[2]d/16, 16, 128, false) != cudaSuccess) return 1;
			    eg_emu_launch(dim3(1, 2), dim3(128), %[4]d, %[5]s, %[1]d, ta0, tb0, tsa0, tsb0, gs, out);
			    eg_emu_launch(dim3(1, 2), dim3(128), %[4]d, %[5]s, %[1]d, ta1, tb1, tsa1, tsb1, gs, out);
			`, m, kLocal, n, opts.SharedBytes(), opts.Name)

			got := runEmuFlags(t, []string{"-DEG_EMU_LAG_LANE=1"}, src, launch,
				emuBuf{"a0", "uint8_t", a0}, emuBuf{"b0", "uint8_t", b0},
				emuBuf{"sa0", "uint8_t", sa0}, emuBuf{"sb0", "uint8_t", sb0},
				emuBuf{"a1", "uint8_t", a1}, emuBuf{"b1", "uint8_t", b1},
				emuBuf{"sa1", "uint8_t", sa1}, emuBuf{"sb1", "uint8_t", sb1},
				emuBuf{"gs", "float", gs}, emuBuf{"out", "float", make([]byte, 4*m*n)},
			)["out"]

			magnitude := [...]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6}
			var scaleValue [256]float32
			for i, code := range tc.scales {
				scaleValue[code] = [...]float32{0.5, 1, 2}[i]
			}
			decode := func(buf, sc []byte, row, col int) float32 {
				code := buf[(row*kLocal+col)/2] >> (4 * (col % 2))
				v := magnitude[code&7]
				if code&8 != 0 {
					v = -v
				}
				return v * scaleValue[sc[row*kLocal/16+col/16]]
			}
			for i := range m {
				for j := range n {
					var sum0, sum1 float32
					for x := range kLocal {
						sum0 += decode(a0, sa0, i, x) * decode(b0, sb0, j, x)
						sum1 += decode(a1, sa1, i, x) * decode(b1, sb1, j, x)
					}
					want := sum0*0.5 + sum1*0.5
					if v := binary.LittleEndian.Uint32(got[4*(i*n+j):]); v != math.Float32bits(want) {
						t.Fatalf("out[%d,%d] = %g, want %g", i, j, math.Float32frombits(v), want)
					}
				}
			}
		})
	}
}

func TestBlockScaledMultimemCheckSync(t *testing.T) {
	const f8 = "w22_block_fp8_multimem_param_"
	const f4 = "_Z24w22_nvfp4_ue4m3_multimemi14CUtensorMap_stS_S_S_PKfPf_param_"
	const f4e8 = "_Z24w22_nvfp4_ue8m0_multimemi14CUtensorMap_stS_S_S_PKfPf_param_"
	for _, tc := range []struct {
		name   string
		cuda   func() (string, error)
		sha    string
		launch layout.SyncLaunch
	}{
		{
			"blockfp8_multimem",
			(BlockFP8GEMM{Name: "w22_block_fp8_multimem", N: 192, K: 384, Multimem: true}).CUDA,
			"ba8a89f70b57aae835100b6f7bb7a017219dc6a883d414ea1d3998fb5e8495b2",
			layout.SyncLaunch{Block: [3]int{128, 1, 1}, Grid: [3]int{3, 2, 1}, Args: map[string]int64{f8 + "0": 129}},
		},
		{
			"nvfp4_multimem",
			(BlockNVFP4GEMM{Name: "w22_nvfp4_ue4m3_multimem", N: 128, K: 768, Multimem: true}).CUDA,
			"68102ed4d1ba9d90afcc7f546209e3357b1ad48f7ebe00add3a8d7d87381a754",
			layout.SyncLaunch{Block: [3]int{128, 1, 1}, Grid: [3]int{1, 2, 1}, Args: map[string]int64{f4 + "0": 129}, TensorBytes: map[string]int64{f4 + "1": 16384, f4 + "2": 16384, f4 + "3": 2048, f4 + "4": 2048}},
		},
		{
			"nvfp4e8_multimem",
			(BlockNVFP4GEMM{Name: "w22_nvfp4_ue8m0_multimem", N: 128, K: 768, UE8M0: true, Multimem: true}).CUDA,
			"3137623bde314f785d3fed7f9322033b6aed17a37504dd5a4cf8935c46f05eca",
			layout.SyncLaunch{Block: [3]int{128, 1, 1}, Grid: [3]int{1, 2, 1}, Args: map[string]int64{f4e8 + "0": 129}, TensorBytes: map[string]int64{f4e8 + "1": 16384, f4e8 + "2": 16384, f4e8 + "3": 2048, f4e8 + "4": 2048}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cuda, err := tc.cuda()
			if err != nil {
				t.Fatal(err)
			}
			cuda = nvrtc.Prelude + cuda
			if *emitMultimemUMMA != "" {
				if err := os.WriteFile(filepath.Join(*emitMultimemUMMA, tc.name+".cu"), []byte(cuda), 0o644); err != nil {
					t.Fatal(err)
				}
				return
			}
			if got := fmt.Sprintf("%x", sha256.Sum256([]byte(cuda))); got != tc.sha {
				t.Fatalf("emitted CUDA changed: got SHA256 %s, want %s", got, tc.sha)
			}
			src, err := os.ReadFile("testdata/wellsync/" + tc.name + ".ptx")
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(string(src), "multimem.red.relaxed.sys.global.add.f32") {
				t.Fatal("compiled PTX missing multimem.red.relaxed.sys.global.add.f32")
			}
			m, err := ptx.ParseString(string(src))
			if err != nil {
				t.Fatal(err)
			}
			if len(m.Kernels) != 1 {
				t.Fatalf("got %d kernels, want 1", len(m.Kernels))
			}
			r, err := layout.CheckSync(m.Kernels[0], tc.launch)
			if err != nil {
				t.Fatal(err)
			}
			if r.Verdict != layout.SyncAccepted || len(r.Assumptions) != 0 {
				t.Fatalf("verdict %s, witness %+v, assumptions %v", r.Verdict, r.Witness, r.Assumptions)
			}
			// Negative control: strip tcgen05.commit. so mbarrier phases never complete.
			var broken strings.Builder
			for line := range strings.SplitSeq(string(src), "\n") {
				if !strings.Contains(line, "tcgen05.commit.") {
					broken.WriteString(line + "\n")
				}
			}
			mutant, err := ptx.ParseString(broken.String())
			if err != nil {
				t.Fatal(err)
			}
			bad, err := layout.CheckSync(mutant.Kernels[0], tc.launch)
			if err != nil {
				t.Fatal(err)
			}
			if bad.Verdict != layout.SyncRejected {
				t.Fatalf("missing commit: got %s (%+v), want rejection", bad.Verdict, bad.Witness)
			}
		})
	}
}
