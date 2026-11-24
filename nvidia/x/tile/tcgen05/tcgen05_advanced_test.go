package tcgen05

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func TestTCGen05Cluster2GEMM(t *testing.T) {
	k := TCGen05Cluster2GEMM{
		Name: "test_tcgen05_cluster2_gemm",
		M:    256,
		N:    128,
		K:    32,
	}

	sum, err := layout.VerifyTrace(layout.SM100A, k.TraceEvents())
	if err != nil {
		t.Fatalf("VerifyTrace failed: %v", err)
	}
	if sum.CTAs != 2 || sum.CTAGroup != 2 || sum.MaxAllocatedColumns != 128 || sum.MMAs != 1 || sum.Loads != 8 || sum.ClusterSyncs != 2 {
		t.Fatalf("unexpected trace summary: %+v", sum)
	}

	src, err := k.CUDA()
	if err != nil {
		t.Fatalf("CUDA() failed: %v", err)
	}
	for _, want := range []string{
		"__cluster_dims__(2, 1, 1)",
		"tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32",
		"tcgen05.mma.cta_group::2.kind::tf32",
		"tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64",
		"tcgen05.ld.sync.aligned.32x32b.x1.b32",
		"tcgen05.dealloc.cta_group::2.sync.aligned.b32",
		"elect.sync",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("emitted CUDA missing %q", want)
		}
	}

	rng := rand.New(rand.NewPCG(42, 100))
	a := make([]float32, k.M*k.K)
	b := make([]float32, k.K*k.N)
	for i := range a {
		a[i] = float32(rng.IntN(9)-4) * 0.25
	}
	for i := range b {
		b[i] = float32(rng.IntN(9)-4) * 0.125
	}

	l, err := k.Launcher()
	if err != nil {
		t.Fatal(err)
	}
	src += "\n" + l
	launch := k.Name + "_launch(a, b, out)"
	res := runEmu(t, src, launch,
		emuBuf{"a", "float", f32Bytes(a)},
		emuBuf{"b", "float", f32Bytes(b)},
		emuBuf{"out", "float", poison(4 * k.M * k.N)},
	)
	got := bytesF32(res["out"])

	for r := range k.M {
		for c := range k.N {
			var want float64
			for kk := range k.K {
				want += float64(a[r*k.K+kk]) * float64(b[kk*k.N+c])
			}
			diff := math.Abs(float64(got[r*k.N+c]) - want)
			if math.IsNaN(float64(got[r*k.N+c])) || diff > 1e-4 {
				t.Fatalf("out[%d, %d] = %g, want %g (diff %g)", r, c, got[r*k.N+c], want, diff)
			}
		}
	}
}

func TestTCGen05BlockScaledGEMM(t *testing.T) {
	k := TCGen05BlockScaledGEMM{
		Name: "test_tcgen05_block_scaled_gemm",
		M:    128,
		N:    128,
		K:    64,
	}

	sum, err := layout.VerifyTrace(layout.SM100A, k.TraceEvents())
	if err != nil {
		t.Fatalf("VerifyTrace failed: %v", err)
	}
	if sum.CTAs != 1 || sum.CTAGroup != 1 || sum.MaxAllocatedColumns != 160 || sum.Copies != 2 || sum.MMAs != 1 || sum.Loads != 4 {
		t.Fatalf("unexpected trace summary: %+v", sum)
	}

	src, err := k.CUDA()
	if err != nil {
		t.Fatalf("CUDA() failed: %v", err)
	}
	for _, want := range []string{
		"tcgen05.cp.cta_group::1.32x128b",
		"tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale",
		"tcgen05.ld.sync.aligned.32x32b.x1.b32",
		"elect.sync",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("emitted CUDA missing %q", want)
		}
	}

	rng := rand.New(rand.NewPCG(7, 77))
	kBytes := k.K / 2
	kBlocks := k.K / 16
	aPacked := make([]uint8, k.M*kBytes)
	bPacked := make([]uint8, k.N*kBytes)
	aScales := make([]uint8, k.M*kBlocks)
	bScales := make([]uint8, k.N*kBlocks)

	for i := range aPacked {
		c0 := uint8(rng.IntN(16))
		c1 := uint8(rng.IntN(16))
		aPacked[i] = (c0 & 0xf) | ((c1 & 0xf) << 4)
	}
	for i := range bPacked {
		c0 := uint8(rng.IntN(16))
		c1 := uint8(rng.IntN(16))
		bPacked[i] = (c0 & 0xf) | ((c1 & 0xf) << 4)
	}
	scaleChoices := []float32{0.25, 0.5, 1.0, 1.5, 2.0}
	for i := range aScales {
		aScales[i] = cuda.E4M3bits(scaleChoices[rng.IntN(len(scaleChoices))])
	}
	for i := range bScales {
		bScales[i] = cuda.E4M3bits(scaleChoices[rng.IntN(len(scaleChoices))])
	}

	grid, block := k.Grid()
	launch := fmt.Sprintf("eg_emu_launch(dim3(%d, %d, %d), dim3(%d, %d, %d), 0, %s, a_packed, a_scales, b_packed, b_scales, out)",
		grid[0], grid[1], grid[2], block[0], block[1], block[2], k.Name)
	res := runEmu(t, src, launch,
		emuBuf{"a_packed", "uint8_t", aPacked},
		emuBuf{"a_scales", "uint8_t", aScales},
		emuBuf{"b_packed", "uint8_t", bPacked},
		emuBuf{"b_scales", "uint8_t", bScales},
		emuBuf{"out", "float", poison(4 * k.M * k.N)},
	)
	got := bytesF32(res["out"])

	for r := range k.M {
		for c := range k.N {
			var want float64
			for kb := range kBlocks {
				sa := float64(cuda.E4M3frombits(aScales[r*kBlocks+kb]))
				sb := float64(cuda.E4M3frombits(bScales[c*kBlocks+kb]))
				var blockDot float64
				for j := range 8 {
					ba := aPacked[r*kBytes+kb*8+j]
					bb := bPacked[c*kBytes+kb*8+j]
					a0 := float64(FromE2M1(ba & 0xf))
					a1 := float64(FromE2M1((ba >> 4) & 0xf))
					b0 := float64(FromE2M1(bb & 0xf))
					b1 := float64(FromE2M1((bb >> 4) & 0xf))
					blockDot += a0*b0 + a1*b1
				}
				want += blockDot * sa * sb
			}
			diff := math.Abs(float64(got[r*k.N+c]) - want)
			if math.IsNaN(float64(got[r*k.N+c])) || diff > 1e-3 {
				t.Fatalf("out[%d, %d] = %g, want %g (diff %g)", r, c, got[r*k.N+c], want, diff)
			}
		}
	}
}

func TestTCGen05TMEMFlashAttention(t *testing.T) {
	k := TCGen05TMEMFlashAttention{
		Name: "test_tcgen05_tmem_flash_attention",
		M:    128,
		KV:   64,
		D:    64,
	}

	sum, err := layout.VerifyTrace(layout.SM100A, k.TraceEvents())
	if err != nil {
		t.Fatalf("VerifyTrace failed: %v", err)
	}
	if sum.CTAs != 1 || sum.CTAGroup != 1 || sum.MaxAllocatedColumns != 128 || sum.MMAs != 2 || sum.Loads != 8 || sum.Stores != 4 {
		t.Fatalf("unexpected trace summary: %+v", sum)
	}

	src, err := k.CUDA()
	if err != nil {
		t.Fatalf("CUDA() failed: %v", err)
	}
	for _, want := range []string{
		"tcgen05.mma.cta_group::1.kind::tf32 [%0], [%1], %2, %3, p;",
		"tcgen05.st.sync.aligned.32x32b.x1.b32",
		"tcgen05.ld.sync.aligned.32x32b.x1.b32",
		"elect.sync",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("emitted CUDA missing %q", want)
		}
	}

	rng := rand.New(rand.NewPCG(99, 123))
	q := make([]float32, k.M*k.D)
	keys := make([]float32, k.KV*k.D)
	vals := make([]float32, k.KV*k.D)
	for i := range q {
		q[i] = float32(rng.NormFloat64() * 0.25)
	}
	for i := range keys {
		keys[i] = float32(rng.NormFloat64() * 0.25)
	}
	for i := range vals {
		vals[i] = float32(rng.NormFloat64() * 0.25)
	}

	l, err := k.Launcher()
	if err != nil {
		t.Fatal(err)
	}
	src += "\n" + l
	launch := k.Name + "_launch(q, k, v, out)"
	res := runEmu(t, src, launch,
		emuBuf{"q", "float", f32Bytes(q)},
		emuBuf{"k", "float", f32Bytes(keys)},
		emuBuf{"v", "float", f32Bytes(vals)},
		emuBuf{"out", "float", poison(4 * k.M * k.D)},
	)
	got := bytesF32(res["out"])

	scale := 1.0 / math.Sqrt(float64(k.D))
	for r := range k.M {
		logits := make([]float64, k.KV)
		maxLogit := math.Inf(-1)
		for j := range k.KV {
			var dot float64
			for d := range k.D {
				dot += float64(q[r*k.D+d]) * float64(keys[j*k.D+d])
			}
			logits[j] = dot * scale
			if logits[j] > maxLogit {
				maxLogit = logits[j]
			}
		}
		var sumExp float64
		probs := make([]float64, k.KV)
		for j := range k.KV {
			probs[j] = math.Exp(logits[j] - maxLogit)
			sumExp += probs[j]
		}
		for j := range k.KV {
			probs[j] /= sumExp
		}
		for d := range k.D {
			var want float64
			for j := range k.KV {
				want += probs[j] * float64(vals[j*k.D+d])
			}
			diff := math.Abs(float64(got[r*k.D+d]) - want)
			if math.IsNaN(float64(got[r*k.D+d])) || diff > 1e-4 {
				t.Fatalf("out[%d, %d] = %g, want %g (diff %g)", r, d, got[r*k.D+d], want, diff)
			}
		}
	}
}

// hwGuard opens the hardware arm of the advanced prelude's device helpers.
const hwGuard = "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && !defined(EG_EMU)"

// hwArm returns the hardware arm of device function fn in src: the text
// between the first guard after fn's definition and the #else that ends it.
// The emulation arm is excluded because it models the result without
// issuing the instructions under test.
func hwArm(t *testing.T, src, fn, guard string) string {
	t.Helper()
	i := strings.Index(src, " "+fn+"(")
	if i < 0 {
		t.Fatalf("source has no definition of %s", fn)
	}
	rest := src[i:]
	g := strings.Index(rest, guard)
	if g < 0 {
		t.Fatalf("%s has no hardware arm %q", fn, guard)
	}
	rest = rest[g+len(guard):]
	e := strings.Index(rest, "\n#else")
	if e < 0 {
		t.Fatalf("%s hardware arm has no #else", fn)
	}
	return rest[:e]
}

// TestBlockScaledCopiesBothScales checks that the hardware arm of the scale
// copy writes the B scales to the TMEM column the block-scaled MMA reads them
// from. Without the B copy the MMA reads unwritten TMEM as its B scales.
func TestBlockScaledCopiesBothScales(t *testing.T) {
	cp := hwArm(t, TCGen05AdvancedPrelude, "eg_tcgen05_cp_scales_32x128b", hwGuard)
	if strings.Contains(cp, "(void)smem_b_scales") {
		t.Errorf("scale copy discards smem_b_scales:\n%s", cp)
	}
	for _, fn := range []string{"eg_tcgen05_mma_block_scale_nvfp4", "eg_tcgen05_mma_block_scale_nvfp4_4x"} {
		mma := hwArm(t, TCGen05AdvancedPrelude, fn, hwGuard)
		if !strings.Contains(mma, "sfb_taddr = scale_taddr + 16u") {
			t.Fatalf("%s no longer reads B scales at scale_taddr + 16u:\n%s", fn, mma)
		}
	}
	for _, want := range []string{"smem_a_scales", "smem_b_scales", "scale_taddr + 16u"} {
		if !strings.Contains(cp, want) {
			t.Errorf("scale copy hardware arm does not use %q:\n%s", want, cp)
		}
	}
	if n := strings.Count(cp, "tcgen05.cp.cta_group::1.32x128b.warpx4"); n < 2 {
		t.Errorf("scale copy issues %d tcgen05.cp sites, want one for A and one for B:\n%s", n, cp)
	}
}

// TestBlockScaledFirstMMAOverwrites checks that the first block-scaled MMA of
// the tile does not accumulate. tcgen05.alloc does not clear TMEM, so an
// accumulating first MMA adds the product to whatever the columns held.
func TestBlockScaledFirstMMAOverwrites(t *testing.T) {
	for _, fn := range []string{"eg_tcgen05_mma_block_scale_nvfp4", "eg_tcgen05_mma_block_scale_nvfp4_4x"} {
		mma := hwArm(t, TCGen05AdvancedPrelude, fn, hwGuard)
		if strings.Contains(mma, "setp.ne.b32 p, 1, 0") {
			t.Errorf("%s always accumulates (enable-input-d predicate is constant true):\n%s", fn, mma)
		}
		if !strings.Contains(mma, "setp.ne.b32 p, %6, 0") || !strings.Contains(mma, "accumulate") {
			t.Errorf("%s does not take its enable-input-d predicate from accumulate:\n%s", fn, mma)
		}
	}
	for _, k := range []TCGen05BlockScaledGEMM{{K: 64}, {K: 128, ScaleVec4X: true}} {
		src, err := k.CUDA()
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(src, "M, N, K, 0, IDESC);") {
			t.Errorf("K=%d ScaleVec4X=%v: kernel does not issue its MMA with accumulate = 0", k.K, k.ScaleVec4X)
		}
	}
}

// TestBlockScaledIssuesK checks that the block-scaled GEMM issues as many
// MMAs as its K needs. The instruction descriptor's K is the reduction extent
// of one MMA; K = 128 for mxf4nvf4 is not encodable on sm_100a or sm_103a, so
// a K = 128 tile must issue two K = 64 MMAs, each with its own scale columns.
func TestBlockScaledIssuesK(t *testing.T) {
	if err := (InstDesc{Kind: KindMXF4NVF4, AType: ElemE2M1, BType: ElemE2M1, M: 128, N: 128, K: 128, ScaleType: ScaleUE4M3}).ValidateForTarget("sm_103a"); err == nil {
		t.Fatal("mxf4nvf4 K=128 validates for sm_103a; one MMA could cover K=128")
	}
	for _, k := range []TCGen05BlockScaledGEMM{{K: 64}, {K: 128, ScaleVec4X: true}, {K: 256, ScaleVec4X: true}} {
		src, err := k.CUDA()
		if err != nil {
			t.Fatal(err)
		}
		var w uint32
		i := strings.Index(src, "constexpr uint32_t IDESC = ")
		if i < 0 {
			t.Fatal("kernel has no IDESC")
		}
		if _, err := fmt.Sscanf(src[i:], "constexpr uint32_t IDESC = 0x%xu;", &w); err != nil {
			t.Fatalf("parse IDESC: %v", err)
		}
		d, err := DecodeInstDesc(KindMXF4NVF4, w)
		if err != nil {
			t.Fatal(err)
		}
		if err := d.ValidateForTarget("sm_103a"); err != nil {
			t.Errorf("K=%d: IDESC 0x%08x invalid for sm_103a: %v", k.K, w, err)
		}
		if k.K%d.K != 0 {
			t.Fatalf("K=%d is not a multiple of the IDESC K %d", k.K, d.K)
		}
		fn := "eg_tcgen05_mma_block_scale_nvfp4"
		if k.ScaleVec4X {
			fn += "_4x"
		}
		mma := hwArm(t, TCGen05AdvancedPrelude, fn, hwGuard)
		for _, want := range []string{
			fmt.Sprintf("ks < k_dim / %d", d.K),
			"sfa_taddr = scale_taddr + 4u * ks",
			"sfb_taddr = scale_taddr + 16u + 4u * ks",
			"ks > 0 || accumulate",
		} {
			if !strings.Contains(mma, want) {
				t.Errorf("K=%d: %s hardware arm lacks %q:\n%s", k.K, fn, want, mma)
			}
		}
		sum, err := layout.VerifyTrace(layout.SM103A, k.TraceEvents())
		if err != nil {
			t.Fatalf("K=%d: VerifyTrace: %v", k.K, err)
		}
		if steps := k.K / d.K; sum.MMAs != steps || sum.Copies != 2*steps {
			t.Errorf("K=%d: trace has %d MMAs and %d copies, want %d and %d", k.K, sum.MMAs, sum.Copies, steps, 2*steps)
		}
	}
	cp := hwArm(t, TCGen05AdvancedPrelude, "eg_tcgen05_cp_scales_32x128b", hwGuard)
	for _, want := range []string{"ks < k_blocks / 4", "scale_taddr + 4u * ks", "scale_taddr + 16u + 4u * ks"} {
		if !strings.Contains(cp, want) {
			t.Errorf("scale copy hardware arm lacks %q:\n%s", want, cp)
		}
	}
}

// TestBlockScaledDescriptorVersion checks that the shared-memory descriptors
// the block-scaled path hands to tcgen05.cp and tcgen05.mma set the version
// field (bits 46..48 = 0b001) that SharedDesc.Encode always sets. The wgmma
// descriptor helper eg_wgmma_desc leaves it zero.
func TestBlockScaledDescriptorVersion(t *testing.T) {
	w, err := SharedDesc{StrideByteOffset: 128}.Encode()
	if err != nil {
		t.Fatal(err)
	}
	if w>>46&7 != 1 {
		t.Fatalf("SharedDesc.Encode version bits = %03b, want 001", w>>46&7)
	}
	for _, fn := range []string{"eg_tcgen05_cp_scales_32x128b", "eg_tcgen05_mma_block_scale_nvfp4", "eg_tcgen05_mma_block_scale_nvfp4_4x"} {
		arm := hwArm(t, TCGen05AdvancedPrelude, fn, hwGuard)
		if strings.Contains(arm, "eg_wgmma_desc(") || !strings.Contains(arm, "eg_tcgen05_sdesc(") {
			t.Errorf("%s builds descriptors without the version bit (eg_wgmma_desc, not eg_tcgen05_sdesc):\n%s", fn, arm)
		}
	}
	const def = "EG_DEV uint64_t eg_tcgen05_sdesc("
	i := strings.Index(TCGen05AdvancedPrelude, def)
	if i < 0 {
		t.Fatal("prelude does not define eg_tcgen05_sdesc")
	}
	body := TCGen05AdvancedPrelude[i:]
	body = body[:strings.Index(body, "\n}\n")]
	if !strings.Contains(body, "(1ull << 46)") {
		t.Errorf("eg_tcgen05_sdesc does not set descriptor bit 46:\n%s", body)
	}
}

// TestBlockScaledWaitsForCommit checks that the block-scaled GEMM initializes
// the mbarrier its tcgen05.commit arrives on before any thread can use it,
// and that every thread waits on that barrier before reading the accumulator.
// __syncthreads alone does not wait for the asynchronous MMA.
func TestBlockScaledWaitsForCommit(t *testing.T) {
	src, err := TCGen05BlockScaledGEMM{K: 128, ScaleVec4X: true}.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	body := src[strings.Index(src, "__global__"):]
	pos := func(s string) int {
		i := strings.Index(body, s)
		if i < 0 {
			t.Errorf("kernel lacks %q", s)
		}
		return i
	}
	init := pos("eg_tcgen05_commit_bar_init(&mbar[0]);")
	firstSync := pos("__syncthreads();")
	commit := pos("eg_tcgen05_commit_cta1(&mbar[0]);")
	wait := pos("eg_tcgen05_commit_bar_wait(&mbar[0], 0);")
	ld := pos("eg_tcgen05_ld_row(")
	if t.Failed() {
		return
	}
	if init > firstSync {
		t.Errorf("mbarrier initialized after the first __syncthreads")
	}
	if !(commit < wait && wait < ld) {
		t.Errorf("want commit < wait < tcgen05.ld, got offsets %d, %d, %d", commit, wait, ld)
	}
	for fn, wants := range map[string][]string{
		"eg_tcgen05_commit_bar_init": {"mbarrier.init.shared::cta.b64", "fence.mbarrier_init.release.cluster"},
		"eg_tcgen05_commit_bar_wait": {"mbarrier.try_wait.parity.shared::cta.b64", "tcgen05.fence::after_thread_sync"},
	} {
		arm := hwArm(t, TCGen05AdvancedPrelude, fn, hwGuard)
		for _, w := range wants {
			if !strings.Contains(arm, w) {
				t.Errorf("%s hardware arm lacks %q:\n%s", fn, w, arm)
			}
		}
	}
}

// TestBlockScaledFences checks the fences the block-scaled GEMM needs around
// its thread synchronizations: a proxy fence between the generic-proxy
// shared-memory staging and the tcgen05.cp and tcgen05.mma that read it,
// and tcgen05.fence::before_thread_sync / after_thread_sync around the
// barriers that order tcgen05.alloc before use and tcgen05.ld before
// tcgen05.dealloc.
func TestBlockScaledFences(t *testing.T) {
	src, err := TCGen05BlockScaledGEMM{K: 128, ScaleVec4X: true}.CUDA()
	if err != nil {
		t.Fatal(err)
	}
	body := src[strings.Index(src, "__global__"):]
	// inOrder reports whether each of seq occurs in body[from:to] in order.
	inOrder := func(from, to string, seq ...string) bool {
		i, j := strings.Index(body, from), strings.Index(body, to)
		if i < 0 || j < i {
			t.Fatalf("kernel lacks %q before %q", from, to)
		}
		s := body[i:j]
		for _, x := range seq {
			k := strings.Index(s, x)
			if k < 0 {
				return false
			}
			s = s[k+len(x):]
		}
		return true
	}
	const before, sync, after = "eg_tcgen05_fence_before();", "__syncthreads();", "eg_tcgen05_fence_after();"
	if !inOrder("eg_tcgen05_alloc_cta1(tmem, &slot_s[0]", "const uint32_t d_taddr", before, sync, after) {
		t.Error("tcgen05.alloc is not fenced before and after the CTA barrier")
	}
	if !inOrder("smem_b_scales[i] = b_scales[i];", "eg_tcgen05_cp_scales_32x128b(", "eg_fence_proxy_async();", sync, after) {
		t.Error("shared-memory staging is not proxy-fenced and tcgen05-fenced before tcgen05.cp")
	}
	if !inOrder("eg_tcgen05_wait_ld();", "eg_tcgen05_dealloc_cta1(d_taddr", before, sync, after) {
		t.Error("tcgen05.ld is not fenced before and after the barrier that precedes tcgen05.dealloc")
	}
	for fn, want := range map[string]string{
		"eg_tcgen05_fence_before": "tcgen05.fence::before_thread_sync",
		"eg_tcgen05_fence_after":  "tcgen05.fence::after_thread_sync",
	} {
		i := strings.Index(TCGen05AdvancedPrelude, "EG_DEV void "+fn+"() {")
		if i < 0 {
			t.Errorf("prelude does not define %s", fn)
			continue
		}
		body := TCGen05AdvancedPrelude[i:]
		body = body[:strings.Index(body, "\n}\n")]
		if !strings.Contains(body, hwGuard) || !strings.Contains(body, want) {
			t.Errorf("%s does not issue %q on hardware:\n%s", fn, want, body)
		}
	}
}
