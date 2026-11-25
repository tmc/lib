//go:build !tpu

package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// serveMegaEmuLaunch builds every buffer of a one-layer toy model and
// launches ServePersistentDecodeMegakernel on ctas CTAs. With cluster set
// the CTAs run at once; otherwise cudahostemu runs them one after another,
// so CTA 0 waits at its first grid barrier for a peer that is not running:
// a stalled peer. %s is replaced by code run concurrently with the launch.
const serveMegaEmuLaunch = `
    const int H = 64, INTER = 128, QH = 2, KVH = 1, HD = 32, LAYERS = 1, MAXSEQ = 8, M = 1;
    const int QKV = (QH + 2 * KVH) * HD;
    auto bf = [](size_t n, unsigned short v) { return std::vector<unsigned short>(n, v); };
    auto embed = bf(4 * H, 0x3f80);
    auto in_norm = bf(H, 0x3f80), post_norm = bf(H, 0x3f80), final_norm = bf(H, 0x3f80);
    auto w_qkv = bf((size_t)QKV * H, 0x3c24), w_o = bf((size_t)H * QH * HD, 0x3c24);
    auto w_gate_up = bf((size_t)2 * INTER * H, 0x3c24), w_down = bf((size_t)H * INTER, 0x3c24);
    auto k_cache = bf(1 << 16, 0), v_cache = bf(1 << 16, 0);
    auto attn = bf((size_t)M * QH * HD, 0), act = bf((size_t)M * INTER, 0);
    std::vector<float> inv_freq(HD / 2, 1.0f), x((size_t)M * H, 0.0f), qkv((size_t)M * QKV, 0.0f);
    std::vector<int> tokens(M, 1), slots(M, 0), pos(M, 0), out_idx(M, 0);
    ServeMegaLayerDesc desc{in_norm.data(), post_norm.data(), nullptr, nullptr, nullptr, w_qkv.data(), w_o.data(), w_gate_up.data(), w_down.data()};
    const auto t0 = std::chrono::steady_clock::now();
    std::thread host([&] { %s });
    auto run = [&](auto launch) {
        launch(dim3(%d), dim3(256), 0, ServePersistentDecodeMegakernel,
            embed.data(), tokens.data(), slots.data(), pos.data(), out_idx.data(), &desc,
            final_norm.data(), inv_freq.data(), k_cache.data(), v_cache.data(), x.data(), qkv.data(),
            attn.data(), act.data(), norm_x, ready, (unsigned long long*)nullptr, abort_word, %dull,
            (const unsigned short*)nullptr, 0, (unsigned long long*)nullptr, (int*)nullptr,
            M, M, H, INTER, QH, KVH, HD, MAXSEQ, LAYERS, 1e-5f, 0.17677669f, 0, 0,
            (const unsigned short*)nullptr, (const unsigned short*)nullptr, (const int*)nullptr, 0);
    };
    %s
    host.join();
    elapsed[0] = (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count();
`

type serveMegaEmuRun struct {
	ctas    int
	cluster bool
	budget  time.Duration
	abort   uint32 // the abort word before the launch
	host    string // C++ run on a host thread during the launch
}

type serveMegaEmuResult struct {
	abort   uint32
	err     error // the abort record, as takeAbort reports it
	ready   uint64
	elapsed time.Duration
	normX   []byte
}

func runServeMegaEmu(t *testing.T, r serveMegaEmuRun) serveMegaEmuResult {
	t.Helper()
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	launch := "run([](auto... a) { eg_emu_launch(a...); });"
	if r.cluster {
		launch = fmt.Sprintf("run([](dim3 g, dim3 b, size_t s, auto k, auto... a) { eg_emu_launch_cluster(g, b, s, %d, k, a...); });", r.ctas)
	}
	// The compile alone takes minutes on a loaded host. Bound compile and
	// run by the test's deadline: the waits under test end on their own
	// budgets, which the result's abort word and elapsed time check.
	ctx := testDeadlineContext(t)
	abort := binary.LittleEndian.AppendUint32(make([]byte, 0, 4*(serveMegaAbortCTA0+r.ctas)), r.abort)[:4*(serveMegaAbortCTA0+r.ctas)]
	out, err := hostemu.Run(ctx, t.TempDir(), hostemu.Program{
		Source: "#include <thread>\n" + serveMegakernelSource,
		Launch: fmt.Sprintf(serveMegaEmuLaunch, r.host, r.ctas, uint64(r.budget), launch),
		Buffers: []hostemu.Buffer{
			{Name: "abort_word", CType: "unsigned int", Data: abort},
			{Name: "ready", CType: "unsigned long long", Data: make([]byte, 8)},
			{Name: "elapsed", CType: "unsigned long long", Data: make([]byte, 8)},
			{Name: "norm_x", CType: "unsigned short", Data: hostemu.Poison(64 * 2)},
		},
	})
	if ctx.Err() != nil {
		t.Fatalf("host emulation timed out before the go test deadline: %v", err)
	}
	if err != nil {
		t.Fatalf("host emulation: %v", err)
	}
	words := make([]uint32, len(out["abort_word"])/4)
	for i := range words {
		words[i] = binary.LittleEndian.Uint32(out["abort_word"][4*i:])
	}
	return serveMegaEmuResult{
		abort:   words[0],
		err:     serveMegaAbort(words, r.ctas),
		ready:   binary.LittleEndian.Uint64(out["ready"]),
		elapsed: time.Duration(binary.LittleEndian.Uint64(out["elapsed"])),
		normX:   out["norm_x"],
	}
}

// TestServeMegakernelHostEmuStalledPeer runs two CTAs one after another, so
// CTA 0 waits at its first barrier for a CTA that is not running. It must
// give up after its budget with AbortDeadline, and CTA 1, finding the word
// set, must stop without arriving. A host thread bounds the run itself,
// not its compile: if no abort is stored within a minute of the launch,
// the wait ignored its budget, and the program exits naming that.
func TestServeMegakernelHostEmuStalledPeer(t *testing.T) {
	t.Parallel()
	const budget = 50 * time.Millisecond
	host := `
        const auto limit = std::chrono::steady_clock::now() + std::chrono::minutes(1);
        while (std::atomic_ref<unsigned>(*abort_word).load() == 0u) {
            if (std::chrono::steady_clock::now() > limit) {
                std::fprintf(stderr, "stalled peer: no abort within 1m of the launch\n");
                std::_Exit(3);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }`
	got := runServeMegaEmu(t, serveMegaEmuRun{ctas: 2, budget: budget, host: host})
	if got.abort != mega.AbortDeadline {
		t.Fatalf("abort word %d, want AbortDeadline (%d)", got.abort, mega.AbortDeadline)
	}
	if got.ready != 1 {
		t.Errorf("ready counter %#x, want 1: one arrival, no release and no later barrier", got.ready)
	}
	if got.elapsed < budget || got.elapsed > budget+10*time.Second {
		t.Errorf("launch took %v, want at least the %v budget and not much more", got.elapsed, budget)
	}
	// CTA 1 never ran while CTA 0 waited: the record must say so.
	e, ok := got.err.(*serveMegaAbortError)
	if !ok || e.Barrier != 1 || e.Arrived != 1 || !slices.Equal(e.Missing, [][2]uint32{{1, 0}}) {
		t.Errorf("abort record %v, want barrier 1 with 1 of 2 arrived and CTA 1 missing at barrier 0", got.err)
	}
}

// TestServeMegakernelHostEmuAbortMidRun stores AbortHostRequest while CTA 0
// waits at its first barrier for a peer that is not running. The budget is
// an hour, so a barrier that ignored the abort word would hold the run past
// the test's deadline instead of exiting with the host's cause.
func TestServeMegakernelHostEmuAbortMidRun(t *testing.T) {
	t.Parallel()
	host := `
        std::atomic_ref<unsigned long long> r(*ready);
        while ((r.load() & 0xffffffffull) == 0) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::atomic_ref<unsigned>(*abort_word).store(1u);`
	got := runServeMegaEmu(t, serveMegaEmuRun{ctas: 2, budget: time.Hour, host: host})
	if got.abort != mega.AbortHostRequest {
		t.Fatalf("abort word %d, want AbortHostRequest (%d)", got.abort, mega.AbortHostRequest)
	}
	if got.ready != 1 {
		t.Errorf("ready counter %#x, want 1: one arrival, no release and no later barrier", got.ready)
	}
}

// TestServeMegakernelHostEmuAbortBeforeLaunch sets the word before the
// launch: no CTA may do any work or arrive at a barrier.
func TestServeMegakernelHostEmuAbortBeforeLaunch(t *testing.T) {
	t.Parallel()
	got := runServeMegaEmu(t, serveMegaEmuRun{ctas: 2, cluster: true, budget: time.Hour, abort: 42})
	if got.abort != 42 || got.ready != 0 {
		t.Fatalf("abort word %d, ready %#x; want 42 and 0", got.abort, got.ready)
	}
}

// TestServeMegakernelHostEmuHealthy is the control: two CTAs running at
// once pass every barrier of a one-layer model with no abort, so the
// bounded wait does not fire on a run whose peers arrive.
func TestServeMegakernelHostEmuHealthy(t *testing.T) {
	t.Parallel()
	got := runServeMegaEmu(t, serveMegaEmuRun{ctas: 2, cluster: true, budget: 30 * time.Second})
	if got.abort != 0 {
		t.Fatalf("abort word %d, want 0", got.abort)
	}
	// One barrier after the embedding and eight per layer, each advancing
	// the epoch with the count reset.
	if want := uint64(9) << 32; got.ready != want {
		t.Errorf("ready counter %#x, want %#x", got.ready, want)
	}
	for i := 0; i < len(got.normX); i += 2 {
		if v := binary.LittleEndian.Uint16(got.normX[i:]); v == 0xffff {
			t.Fatalf("final norm element %d never written", i/2)
		}
	}
}

// serveMegaEmuRowsLaunch runs one launch of m rows and then each row alone,
// on one CTA, over a two-layer toy model with varied weights and a KV
// cache already holding earlier positions. Rows are independent, so the
// m-row launch must write every row's final norm exactly as the one-row
// launches do.
const serveMegaEmuRowsLaunch = `
    const int H = 64, INTER = 128, QH = 2, KVH = 1, HD = 32, LAYERS = 2, MAXSEQ = 8, SLOTS = 16, VOCAB = 32;
    const int QKV = (QH + 2 * KVH) * HD, M = %d;
    auto bf = [](size_t n, float scale, unsigned seed) {
        std::vector<unsigned short> v(n);
        for (size_t i = 0; i < n; ++i) {
            float f = scale * std::sin(0.37f * (float)i + (float)seed);
            unsigned u; std::memcpy(&u, &f, 4);
            v[i] = (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        return v;
    };
    auto embed = bf((size_t)VOCAB * H, 1.0f, 1), final_norm = bf(H, 1.0f, 2);
    std::vector<std::vector<unsigned short>> w;
    std::vector<ServeMegaLayerDesc> desc(LAYERS);
    for (int l = 0; l < LAYERS; ++l) {
        w.push_back(bf(H, 1.0f, 10 + l)); w.push_back(bf(H, 1.0f, 20 + l));
        w.push_back(bf((size_t)QKV * H, 0.08f, 30 + l)); w.push_back(bf((size_t)H * QH * HD, 0.08f, 40 + l));
        w.push_back(bf((size_t)2 * INTER * H, 0.08f, 50 + l)); w.push_back(bf((size_t)H * INTER, 0.08f, 60 + l));
        w.push_back(bf(HD, 1.25f, 90 + l)); w.push_back(bf(HD, 1.25f, 100 + l));
    }
    const bool qk_norm = %d != 0;
    for (int l = 0; l < LAYERS; ++l) {
        auto* p = &w[8 * l];
        const unsigned short* qn = qk_norm ? p[6].data() : nullptr;
        const unsigned short* kn = qk_norm ? p[7].data() : nullptr;
        desc[l] = ServeMegaLayerDesc{p[0].data(), p[1].data(), qn, kn, nullptr, p[2].data(), p[3].data(), p[4].data(), p[5].data()};
    }
    const size_t cache = (size_t)SLOTS * LAYERS * MAXSEQ * KVH * HD;
    auto k_init = bf(cache, 0.5f, 70), v_init = bf(cache, 0.5f, 80);
    std::vector<float> inv_freq(HD / 2);
    for (int i = 0; i < HD / 2; ++i) inv_freq[i] = std::pow(10000.0f, -2.0f * i / HD);
    std::vector<int> tokens(M), slots(M), pos(M), out_idx(M);
    for (int r = 0; r < M; ++r) { tokens[r] = (5 * r + 3) %% VOCAB; slots[r] = r; pos[r] = r %% MAXSEQ; out_idx[r] = r; }
    unsigned long long ready = 0;
    // With HEAD the m-row launch also runs the in-kernel LM head; its
    // tokens are checked against a double-precision argmax over the
    // final norms it wrote. Rows 2k and 2k+1 of the head are equal, so
    // every argmax is an exact tie that the smaller index must win, and
    // best starts all ones so the kernel must zero it.
    auto lm = bf((size_t)VOCAB * H, 0.5f, 90);
    for (int c = 1; c < VOCAB; c += 2) std::memcpy(&lm[(size_t)c * H], &lm[(size_t)(c - 1) * H], H * sizeof(lm[0]));
    std::vector<unsigned long long> best(16, ~0ull);
    auto launch = [&](int m, const int* tok, const int* sl, const int* ps, const int* oi, unsigned short* k, unsigned short* v, unsigned short* out, bool head) {
        std::vector<float> x((size_t)m * H), qkv((size_t)m * QKV);
        std::vector<unsigned short> attn((size_t)m * QH * HD), act((size_t)m * INTER);
        eg_emu_launch(dim3(1), dim3(256), 0, ServePersistentDecodeMegakernel,
            embed.data(), tok, sl, ps, oi, desc.data(), final_norm.data(), inv_freq.data(), k, v,
            x.data(), qkv.data(), attn.data(), act.data(), out, &ready, (unsigned long long*)nullptr, abort_word,
            1000000000ull, head ? lm.data() : nullptr, head ? VOCAB : 0, best.data(), head_tokens,
            m, m, H, INTER, QH, KVH, HD, MAXSEQ, LAYERS, 1e-5f, 0.17677669f, 0, 0,
            (const unsigned short*)nullptr, (const unsigned short*)nullptr, (const int*)nullptr, 0);
    };
    {
        auto k = k_init, v = v_init;
        launch(M, tokens.data(), slots.data(), pos.data(), out_idx.data(), k.data(), v.data(), batch, HEAD);
    }
    for (int r = 0; r < M; ++r) {
        auto k = k_init, v = v_init;
        int zero = 0;
        launch(1, &tokens[r], &slots[r], &pos[r], &zero, k.data(), v.data(), single + (size_t)r * H, false);
    }
    auto f32 = [](unsigned short b) { unsigned u = (unsigned)b << 16; float f; std::memcpy(&f, &u, 4); return (double)f; };
    for (int r = 0; r < M && HEAD; ++r) {
        double top = -1e300, second = -1e300; int arg = -1;
        for (int c = 0; c < VOCAB; ++c) {
            double z = 0;
            for (int i = 0; i < H; ++i) z += f32(batch[(size_t)r * H + i]) * f32(lm[(size_t)c * H + i]);
            if (z > top) { second = c %% 2 ? second : top; top = z; arg = c; } else if (z > second && c %% 2 == 0) { second = z; }
        }
        ref_tokens[r] = arg;
        margin[r] = (float)(top - second);
    }
`

// TestServeMegakernelHostEmuRowsMatchSingleRows checks every row count the
// kernel instantiates against one-row launches, and that a row count past
// serveMegaMaxRows is refused with AbortBadLaunch rather than run as a
// smaller M.
func TestServeMegakernelHostEmuRowsMatchSingleRows(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	t.Parallel()
	runCase := func(t *testing.T, m, qkNorm, head int) []byte {
		t.Helper()
		// The m=16 emulations take minutes on a loaded host; bound them by
		// the test's deadline, not a fixed timeout.
		ctx := testDeadlineContext(t)
		const h = 64
		out, err := hostemu.Run(ctx, t.TempDir(), hostemu.Program{
			Source: "#include <cmath>\n#include <cstring>\n" + serveMegakernelSource,
			Launch: fmt.Sprintf("#define HEAD %d\n", head) + fmt.Sprintf(serveMegaEmuRowsLaunch, m, qkNorm),
			Buffers: []hostemu.Buffer{
				{Name: "abort_word", CType: "unsigned int", Data: make([]byte, 4)},
				{Name: "batch", CType: "unsigned short", Data: hostemu.Poison(m * h * 2)},
				{Name: "single", CType: "unsigned short", Data: hostemu.Poison(m * h * 2)},
				{Name: "head_tokens", CType: "int", Data: hostemu.Poison(m * 4)},
				{Name: "ref_tokens", CType: "int", Data: hostemu.Poison(m * 4)},
				{Name: "margin", CType: "float", Data: make([]byte, m*4)},
			},
		})
		if ctx.Err() != nil {
			t.Fatalf("m=%d qkNorm=%d head=%d: host emulation timed out before the go test deadline: %v", m, qkNorm, head, err)
		}
		if err != nil {
			t.Fatal(err)
		}
		abort := binary.LittleEndian.Uint32(out["abort_word"])
		if m > serveMegaMaxRows {
			if abort != mega.AbortBadLaunch {
				t.Fatalf("m=%d: abort word %d, want AbortBadLaunch (%d)", m, abort, mega.AbortBadLaunch)
			}
			for i := 0; i < m*h*2; i++ {
				if out["batch"][i] != 0xff {
					t.Fatalf("m=%d: refused launch wrote output byte %d", m, i)
				}
			}
			return nil
		}
		if abort != 0 {
			t.Fatalf("m=%d qkNorm=%d: abort word %d", m, qkNorm, abort)
		}
		batch, single := out["batch"], out["single"]
		for r := range m {
			row := func(b []byte) []byte { return b[r*h*2 : (r+1)*h*2] }
			if !bytes.Equal(row(batch), row(single)) {
				t.Fatalf("m=%d qkNorm=%d row %d: batched final norm differs from the one-row launch", m, qkNorm, r)
			}
			if bytes.Equal(row(batch), hostemu.Poison(h*2)) {
				t.Fatalf("m=%d qkNorm=%d row %d: never written", m, qkNorm, r)
			}
		}
		if m > 1 && bytes.Equal(batch[:h*2], batch[h*2:2*h*2]) {
			t.Fatalf("m=%d qkNorm=%d: rows 0 and 1 are identical; the fixture cannot tell rows apart", m, qkNorm)
		}
		if head != 0 {
			distinct := map[int32]bool{}
			for r := range m {
				got := int32(binary.LittleEndian.Uint32(out["head_tokens"][4*r:]))
				want := int32(binary.LittleEndian.Uint32(out["ref_tokens"][4*r:]))
				margin := math.Float32frombits(binary.LittleEndian.Uint32(out["margin"][4*r:]))
				if margin < 1e-4 {
					t.Fatalf("m=%d qkNorm=%d row %d: reference top-2 margin %g is too small to compare float orders", m, qkNorm, r, margin)
				}
				if got != want {
					t.Errorf("m=%d qkNorm=%d row %d: in-kernel head chose token %d, reference argmax %d (margin %g)", m, qkNorm, r, got, want, margin)
				}
				distinct[got] = true
			}
			if m >= 5 && len(distinct) < 2 {
				t.Errorf("m=%d qkNorm=%d: every row chose the same token; the fixture cannot tell rows apart", m, qkNorm)
			}
		}
		return batch
	}
	var mu sync.Mutex
	saved := map[[2]int][]byte{}
	t.Run("cases", func(t *testing.T) {
		for _, tc := range []struct{ m, qkNorm, head int }{
			{2, 0, 0}, {5, 0, 0}, {16, 0, 0}, {17, 0, 0},
			{1, 0, 1}, {5, 0, 1}, {16, 0, 1},
			{2, 1, 0}, {5, 1, 1}, {16, 1, 1},
		} {
			m, qkNorm, head := tc.m, tc.qkNorm, tc.head
			t.Run(fmt.Sprintf("m=%d/qknorm=%d/head=%d", m, qkNorm, head), func(t *testing.T) {
				t.Parallel()
				b := runCase(t, m, qkNorm, head)
				if b != nil {
					mu.Lock()
					saved[[2]int{m, qkNorm}] = b
					mu.Unlock()
				}
			})
		}
	})
	for _, m := range []int{2, 5, 16} {
		noNorm, ok0 := saved[[2]int{m, 0}]
		withNorm, ok1 := saved[[2]int{m, 1}]
		if ok0 && ok1 && bytes.Equal(noNorm, withNorm) {
			t.Fatalf("m=%d: q_norm/k_norm output equals nullptr output", m)
		}
	}
}

// serveMegaEmuFP8Launch quantizes a two-layer toy model's projections to
// float8_e4m3fn with SmoothQuant norm folding (min_w = 0.24 on layer 0,
// min_w = 0.0 on layer 1), optional per-head QK-RMSNorm (QKNORM), and
// per-row scales; runs either ServePersistentDecodeMegakernel (256 threads)
// or ServePersistentDecodeMegakernelM8 (512 threads, USE_M8=1) at M rows
// with in-kernel LM head and at 1 row per sequence; and compares against a
// host float32 FP8 reference implementation.
const serveMegaEmuFP8Launch = `
    const int H = 64, INTER = 128, QH = 2, KVH = 1, HD = 32, LAYERS = 2, MAXSEQ = 8, SLOTS = 16, VOCAB = 32;
    const int QKV = (QH + 2 * KVH) * HD, M = %d;
    auto to_bf = [](float f) -> unsigned short {
        unsigned u; std::memcpy(&u, &f, 4);
        if ((u & 0x7f800000u) == 0x7f800000u) return (unsigned short)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
        u += 0x7fffu + ((u >> 16) & 1u);
        return (unsigned short)(u >> 16);
    };
    auto from_bf = [](unsigned short b) -> float {
        unsigned u = (unsigned)b << 16;
        float f; std::memcpy(&f, &u, 4);
        return f;
    };
    auto to_fp8 = [](float f) -> unsigned char {
        unsigned b; std::memcpy(&b, &f, 4);
        unsigned char sign = (unsigned char)((b >> 24) & 0x80u);
        b &= 0x7fffffffu;
        if (b > 0x7f800000u) return sign | 0x7fu;
        if (b >= 0x43e00000u) return sign | 0x7eu;
        unsigned exp = b >> 23, mant = b & 0x7fffffu;
        if (exp >= 121u) {
            unsigned code = ((exp - 120u) << 3) | (mant >> 20);
            unsigned rem = mant & 0xfffffu;
            if (rem > 0x80000u || (rem == 0x80000u && (code & 1u))) code++;
            return sign | (unsigned char)code;
        }
        unsigned shift = 141u - exp;
        if (shift >= 25u) return sign;
        unsigned full = mant | 0x800000u;
        unsigned m = full >> shift;
        unsigned rem = full & ((1u << shift) - 1u);
        unsigned half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (m & 1u))) m++;
        return sign | (unsigned char)m;
    };
    auto from_fp8 = [](unsigned char b) -> float {
        unsigned sign = ((unsigned)(b & 0x80u)) << 24;
        unsigned exp = (b >> 3) & 0xfu;
        unsigned mant = b & 0x7u;
        if (exp == 0u) {
            if (mant == 0u) { float f; std::memcpy(&f, &sign, 4); return f; }
            float v = (float)mant * 0.001953125f;
            return sign ? -v : v;
        }
        unsigned bits = sign | ((exp + 120u) << 23) | (mant << 20);
        float f; std::memcpy(&f, &bits, 4);
        return f;
    };
    auto bf = [&](size_t n, float scale, unsigned seed) {
        std::vector<unsigned short> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = to_bf(scale * std::sin(0.37f * (float)i + (float)seed));
        }
        return v;
    };
    auto quant_rows = [&](const std::vector<unsigned short>& src, const std::vector<unsigned short>* col_norm, float min_w,
                          int rows, int cols, std::vector<unsigned char>& dst, std::vector<float>& scales) {
        dst.resize((size_t)rows * cols);
        scales.resize(rows);
        for (int r = 0; r < rows; ++r) {
            float amax = 0.0f;
            for (int c = 0; c < cols; ++c) {
                float v = from_bf(src[(size_t)r * cols + c]);
                if (col_norm && min_w > 0.0f) v *= std::max(std::fabs(from_bf((*col_norm)[c])), min_w);
                amax = std::max(amax, std::fabs(v));
            }
            float max_v = std::max(amax, 1e-12f);
            scales[r] = max_v * (1.0f / 448.0f);
            float inv = 448.0f / max_v;
            for (int c = 0; c < cols; ++c) {
                float v = from_bf(src[(size_t)r * cols + c]);
                if (col_norm && min_w > 0.0f) v *= std::max(std::fabs(from_bf((*col_norm)[c])), min_w);
                dst[(size_t)r * cols + c] = to_fp8(v * inv);
            }
        }
    };

    auto embed = bf((size_t)VOCAB * H, 1.0f, 1), final_norm = bf(H, 1.0f, 2);
    std::vector<std::vector<unsigned short>> norms(LAYERS * 4);
    std::vector<std::vector<unsigned char>> qweights(LAYERS * 4);
    std::vector<std::vector<float>> qscales(LAYERS * 4);
    float layer_min_w[LAYERS] = {0.24f, 0.0f};
    std::vector<ServeMegaLayerDesc> desc(LAYERS);
    for (int l = 0; l < LAYERS; ++l) {
        norms[4 * l + 0] = bf(H, 1.0f, 10 + l);
        norms[4 * l + 1] = bf(H, 1.0f, 20 + l);
        norms[4 * l + 2] = bf(HD, 1.0f, 110 + l);
        norms[4 * l + 3] = bf(HD, 1.0f, 120 + l);
        auto w_qkv = bf((size_t)QKV * H, 0.08f, 30 + l);
        auto w_o = bf((size_t)H * QH * HD, 0.08f, 40 + l);
        auto w_gu = bf((size_t)2 * INTER * H, 0.08f, 50 + l);
        auto w_down = bf((size_t)H * INTER, 0.08f, 60 + l);
        quant_rows(w_qkv, &norms[4 * l + 0], layer_min_w[l], QKV, H, qweights[4 * l + 0], qscales[4 * l + 0]);
        quant_rows(w_o, nullptr, 0.0f, H, QH * HD, qweights[4 * l + 1], qscales[4 * l + 1]);
        quant_rows(w_gu, &norms[4 * l + 1], layer_min_w[l], 2 * INTER, H, qweights[4 * l + 2], qscales[4 * l + 2]);
        quant_rows(w_down, nullptr, 0.0f, H, INTER, qweights[4 * l + 3], qscales[4 * l + 3]);
    }
    for (int l = 0; l < LAYERS; ++l) {
        desc[l] = ServeMegaLayerDesc{
            norms[4 * l + 0].data(), norms[4 * l + 1].data(),
            QKNORM ? norms[4 * l + 2].data() : nullptr,
            QKNORM ? norms[4 * l + 3].data() : nullptr,
            nullptr,
            qweights[4 * l + 0].data(), qweights[4 * l + 1].data(),
            qweights[4 * l + 2].data(), qweights[4 * l + 3].data(),
            qscales[4 * l + 0].data(), qscales[4 * l + 1].data(),
            qscales[4 * l + 2].data(), qscales[4 * l + 3].data(),
            layer_min_w[l], layer_min_w[l]
        };
    }
    auto lm_bf = bf((size_t)VOCAB * H, 0.5f, 90);
    std::vector<unsigned char> lm_q;
    std::vector<float> lm_s;
    quant_rows(lm_bf, nullptr, 0.0f, VOCAB, H, lm_q, lm_s);

    const size_t cache = (size_t)SLOTS * LAYERS * MAXSEQ * KVH * HD;
    auto k_init = bf(cache, 0.5f, 70), v_init = bf(cache, 0.5f, 80);
    std::vector<float> inv_freq(HD / 2);
    for (int i = 0; i < HD / 2; ++i) inv_freq[i] = std::pow(10000.0f, -2.0f * i / HD);
    std::vector<int> tokens(M), slots(M), pos(M), out_idx(M);
    for (int r = 0; r < M; ++r) { tokens[r] = (5 * r + 3) %% VOCAB; slots[r] = r; pos[r] = r %% MAXSEQ; out_idx[r] = r; }
    unsigned long long ready = 0;
    std::vector<unsigned long long> best(16, ~0ull);
    auto launch = [&](int m, bool use_m8, const int* tok, const int* sl, const int* ps, const int* oi, unsigned short* k, unsigned short* v, unsigned short* out, bool head) {
        std::vector<float> x((size_t)m * H), qkv((size_t)m * QKV);
        std::vector<unsigned short> attn((size_t)m * QH * HD), act((size_t)m * INTER);
        if (use_m8) {
            eg_emu_launch(dim3(1), dim3(512), 0, ServePersistentDecodeMegakernelM8,
                embed.data(), tok, sl, ps, oi, desc.data(), final_norm.data(), inv_freq.data(), k, v,
                x.data(), qkv.data(), attn.data(), act.data(), out, &ready, (unsigned long long*)nullptr, abort_word,
                1000000000ull, head ? lm_q.data() : nullptr, head ? lm_s.data() : nullptr, head ? VOCAB : 0, best.data(), head_tokens,
                m, m, H, INTER, QH, KVH, HD, MAXSEQ, LAYERS, 1e-5f, 0.17677669f, 0, 0,
                (const unsigned short*)nullptr, (const unsigned short*)nullptr, (const int*)nullptr, 0);
        } else {
            eg_emu_launch(dim3(1), dim3(256), 0, ServePersistentDecodeMegakernel,
                embed.data(), tok, sl, ps, oi, desc.data(), final_norm.data(), inv_freq.data(), k, v,
                x.data(), qkv.data(), attn.data(), act.data(), out, &ready, (unsigned long long*)nullptr, abort_word,
                1000000000ull, head ? lm_q.data() : nullptr, head ? lm_s.data() : nullptr, head ? VOCAB : 0, best.data(), head_tokens,
                m, m, H, INTER, QH, KVH, HD, MAXSEQ, LAYERS, 1e-5f, 0.17677669f, 0, 0,
                (const unsigned short*)nullptr, (const unsigned short*)nullptr, (const int*)nullptr, 0);
        }
    };
    {
        auto k = k_init, v = v_init;
        launch(M, USE_M8 != 0, tokens.data(), slots.data(), pos.data(), out_idx.data(), k.data(), v.data(), batch, true);
    }
    for (int r = 0; r < M; ++r) {
        auto k = k_init, v = v_init;
        int zero = 0;
        launch(1, false, &tokens[r], &slots[r], &pos[r], &zero, k.data(), v.data(), single + (size_t)r * H, false);
    }

    // Host FP8 reference forward pass (dequantized FP8 weights * scales, BF16 activations, SmoothQuant, optional QK-RMSNorm).
    auto k_ref = k_init, v_ref = v_init;
    auto rmsnorm_ref = [&](const std::vector<float>& xr, const std::vector<unsigned short>& wn, float min_w) {
        float ss = 0.0f;
        for (int c = 0; c < H; ++c) ss += xr[c] * xr[c];
        float sc = 1.0f / std::sqrt(ss / (float)H + 1e-5f);
        std::vector<unsigned short> out(H);
        for (int c = 0; c < H; ++c) {
            float w = from_bf(wn[c]);
            float sx = min_w > 0.0f ? (w / std::max(std::fabs(w), min_w)) : w;
            out[c] = to_bf(xr[c] * sc * sx);
        }
        return out;
    };
    auto linear_fp8_ref = [&](const std::vector<unsigned short>& x_bf, const std::vector<unsigned char>& w_q,
                              const std::vector<float>& w_s, int in_d, int out_d) {
        std::vector<float> y(out_d, 0.0f);
        for (int o = 0; o < out_d; ++o) {
            double acc = 0.0;
            for (int c = 0; c < in_d; ++c) {
                acc += (double)from_bf(x_bf[c]) * (double)from_fp8(w_q[(size_t)o * in_d + c]);
            }
            y[o] = (float)(acc * (double)w_s[o]);
        }
        return y;
    };
    for (int r = 0; r < M; ++r) {
        std::vector<float> x(H);
        for (int c = 0; c < H; ++c) x[c] = from_bf(embed[(size_t)tokens[r] * H + c]);
        for (int l = 0; l < LAYERS; ++l) {
            auto nx = rmsnorm_ref(x, norms[4 * l + 0], layer_min_w[l]);
            auto qkv = linear_fp8_ref(nx, qweights[4 * l + 0], qscales[4 * l + 0], H, QKV);
            int half = HD / 2;
            size_t kv_off = (((size_t)slots[r] * LAYERS + l) * MAXSEQ + pos[r]) * KVH * HD;
            for (int hd = 0; hd < QH + KVH; ++hd) {
                float rms = 1.0f;
                if (QKNORM) {
                    float ss = 0.0f;
                    for (int d = 0; d < HD; ++d) ss += qkv[hd * HD + d] * qkv[hd * HD + d];
                    rms = 1.0f / std::sqrt(ss / (float)HD + 1e-5f);
                }
                const auto& qkn = (hd < QH) ? norms[4 * l + 2] : norms[4 * l + 3];
                for (int i = 0; i < half; ++i) {
                    float ang = (float)pos[r] * inv_freq[i];
                    float s_v = std::sin(ang), c_v = std::cos(ang);
                    float a = qkv[hd * HD + i], b = qkv[hd * HD + i + half];
                    if (QKNORM) {
                        a *= rms * from_bf(qkn[i]);
                        b *= rms * from_bf(qkn[i + half]);
                    }
                    float ra = a * c_v - b * s_v, rb = b * c_v + a * s_v;
                    if (hd < QH) { qkv[hd * HD + i] = ra; qkv[hd * HD + i + half] = rb; }
                    else {
                        int kh = hd - QH;
                        k_ref[kv_off + kh * HD + i] = to_bf(ra);
                        k_ref[kv_off + kh * HD + i + half] = to_bf(rb);
                    }
                }
            }
            for (int c = 0; c < KVH * HD; ++c) v_ref[kv_off + c] = to_bf(qkv[(QH + KVH) * HD + c]);
            std::vector<unsigned short> attn(QH * HD);
            int group = QH / KVH;
            for (int qh = 0; qh < QH; ++qh) {
                int kh = qh / group;
                size_t kv_base = ((size_t)slots[r] * LAYERS + l) * MAXSEQ * KVH * HD + kh * HD;
                std::vector<float> scores(pos[r] + 1);
                float mx = -1e30f;
                for (int t = 0; t <= pos[r]; ++t) {
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qkv[qh * HD + d] * 0.17677669f * from_bf(k_ref[kv_base + (size_t)t * KVH * HD + d]);
                    scores[t] = dot;
                    mx = std::max(mx, dot);
                }
                float lsum = 0.0f;
                for (int t = 0; t <= pos[r]; ++t) { scores[t] = std::exp(scores[t] - mx); lsum += scores[t]; }
                for (int d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (int t = 0; t <= pos[r]; ++t) acc += scores[t] * from_bf(v_ref[kv_base + (size_t)t * KVH * HD + d]);
                    attn[qh * HD + d] = to_bf(acc / lsum);
                }
            }
            auto o_out = linear_fp8_ref(attn, qweights[4 * l + 1], qscales[4 * l + 1], QH * HD, H);
            for (int c = 0; c < H; ++c) x[c] += o_out[c];
            auto pnx = rmsnorm_ref(x, norms[4 * l + 1], layer_min_w[l]);
            auto gu = linear_fp8_ref(pnx, qweights[4 * l + 2], qscales[4 * l + 2], H, 2 * INTER);
            std::vector<unsigned short> act(INTER);
            for (int i = 0; i < INTER; ++i) {
                float g = gu[i], u = gu[INTER + i];
                act[i] = to_bf((g / (1.0f + std::exp(-g))) * u);
            }
            auto d_out = linear_fp8_ref(act, qweights[4 * l + 3], qscales[4 * l + 3], INTER, H);
            for (int c = 0; c < H; ++c) x[c] += d_out[c];
        }
        auto fnx = rmsnorm_ref(x, final_norm, 0.0f);
        float max_e = 0.0f;
        for (int c = 0; c < H; ++c) {
            float e = std::fabs(from_bf(batch[(size_t)r * H + c]) - from_bf(fnx[c]));
            max_e = std::max(max_e, e);
        }
        max_err[r] = max_e;
        auto logits = linear_fp8_ref(fnx, lm_q, lm_s, H, VOCAB);
        int arg = 0;
        for (int c = 1; c < VOCAB; ++c) if (logits[c] > logits[arg]) arg = c;
        ref_tokens[r] = arg;
    }
`

// TestServeMegakernelFP8HostEmuParity verifies that both
// ServePersistentDecodeMegakernel (C=1, C=8) and ServePersistentDecodeMegakernelM8
// (C=8, 512 threads) in FP8 (e4m3fn) weight-streaming mode match single-row
// launches (bit-exact) and a host FP8 reference with and without QK-RMSNorm.
func TestServeMegakernelFP8HostEmuParity(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	cases := []struct {
		name   string
		m      int
		useM8  int
		qkNorm int
	}{
		{name: "m=1/qknorm=0", m: 1, useM8: 0, qkNorm: 0},
		{name: "m=8/qknorm=0", m: 8, useM8: 0, qkNorm: 0},
		{name: "m=8/m8/qknorm=0", m: 8, useM8: 1, qkNorm: 0},
		{name: "m=8/m8/qknorm=1", m: 8, useM8: 1, qkNorm: 1},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := testDeadlineContext(t)
			const h = 64
			out, err := hostemu.Run(ctx, t.TempDir(), hostemu.Program{
				Source: "#include <algorithm>\n#include <cmath>\n#include <cstring>\n" + serveMegakernelSourceFor(true),
				Launch: fmt.Sprintf("#define USE_M8 %d\n#define QKNORM %d\n", tc.useM8, tc.qkNorm) + fmt.Sprintf(serveMegaEmuFP8Launch, tc.m),
				Buffers: []hostemu.Buffer{
					{Name: "abort_word", CType: "unsigned int", Data: make([]byte, 4)},
					{Name: "batch", CType: "unsigned short", Data: hostemu.Poison(tc.m * h * 2)},
					{Name: "single", CType: "unsigned short", Data: hostemu.Poison(tc.m * h * 2)},
					{Name: "head_tokens", CType: "int", Data: hostemu.Poison(tc.m * 4)},
					{Name: "ref_tokens", CType: "int", Data: hostemu.Poison(tc.m * 4)},
					{Name: "max_err", CType: "float", Data: make([]byte, tc.m*4)},
				},
			})
			if ctx.Err() != nil {
				t.Fatalf("%s: host emulation timed out: %v", tc.name, err)
			}
			if err != nil {
				t.Fatal(err)
			}
			if abort := binary.LittleEndian.Uint32(out["abort_word"]); abort != 0 {
				t.Fatalf("%s: abort word %d", tc.name, abort)
			}
			batch, single := out["batch"], out["single"]
			var worstErr float32
			for r := range tc.m {
				row := func(b []byte) []byte { return b[r*h*2 : (r+1)*h*2] }
				if !bytes.Equal(row(batch), row(single)) {
					t.Fatalf("%s row %d: batched FP8 final norm differs from one-row launch", tc.name, r)
				}
				e := math.Float32frombits(binary.LittleEndian.Uint32(out["max_err"][4*r:]))
				if e > worstErr {
					worstErr = e
				}
				if e > 5e-2 {
					t.Errorf("%s row %d: max_err=%g exceeds 5e-2", tc.name, r, e)
				}
				got := int32(binary.LittleEndian.Uint32(out["head_tokens"][4*r:]))
				want := int32(binary.LittleEndian.Uint32(out["ref_tokens"][4*r:]))
				if got != want {
					t.Errorf("%s row %d: FP8 megakernel token %d != reference token %d", tc.name, r, got, want)
				}
			}
			t.Logf("%s: FP8 megakernel parity PASS (batch==single bit-exact, max_err=%.6g, %d/%d greedy tokens exact)", tc.name, worstErr, tc.m, tc.m)
		})
	}
}
