//go:build !tpu

package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/stepdesc"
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
    ServeMegaLayerDesc desc{in_norm.data(), post_norm.data(), w_qkv.data(), w_o.data(), w_gate_up.data(), w_down.data()};
    const auto t0 = std::chrono::steady_clock::now();
    std::thread host([&] { %s });
    auto run = [&](auto launch) {
        launch(dim3(%d), dim3(256), 0, ServePersistentDecodeMegakernel,
            embed.data(), tokens.data(), slots.data(), pos.data(), out_idx.data(), &desc,
            final_norm.data(), inv_freq.data(), k_cache.data(), v_cache.data(), x.data(), qkv.data(),
            attn.data(), act.data(), norm_x, ready, (unsigned long long*)nullptr, abort_word, %dull,
            M, M, H, INTER, QH, KVH, HD, MAXSEQ, LAYERS, 1e-5f, 0.17677669f, 0, 0);
    };
    %s
    host.join();
    elapsed[0] = (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count();
`

type serveMegaEmuRun struct {
	ctas     int
	cluster  bool
	budget   time.Duration
	abort    uint32 // the abort word before the launch
	host     string // C++ run on a host thread during the launch
	deadline time.Duration
}

type serveMegaEmuResult struct {
	abort   uint32
	ready   uint64
	elapsed time.Duration
	normX   []byte
}

func runServeMegaEmu(t *testing.T, r serveMegaEmuRun) serveMegaEmuResult {
	t.Helper()
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	launch := "run([](auto... a) { eg_emu_launch(a...); });"
	if r.cluster {
		launch = fmt.Sprintf("run([](dim3 g, dim3 b, size_t s, auto k, auto... a) { eg_emu_launch_cluster(g, b, s, %d, k, a...); });", r.ctas)
	}
	ctx, cancel := context.WithTimeout(context.Background(), r.deadline)
	defer cancel()
	abort := binary.LittleEndian.AppendUint32(nil, r.abort)
	out, err := cudahostemu.Run(ctx, t.TempDir(), cudahostemu.Program{
		Source: "#include <thread>\n" + serveMegakernelSource,
		Launch: fmt.Sprintf(serveMegaEmuLaunch, r.host, r.ctas, uint64(r.budget), launch),
		Buffers: []cudahostemu.Buffer{
			{Name: "abort_word", CType: "unsigned int", Data: abort},
			{Name: "ready", CType: "unsigned long long", Data: make([]byte, 8)},
			{Name: "elapsed", CType: "unsigned long long", Data: make([]byte, 8)},
			{Name: "norm_x", CType: "unsigned short", Data: cudahostemu.Poison(64 * 2)},
		},
	})
	if err != nil {
		t.Fatalf("host emulation (limit %v): %v", r.deadline, err)
	}
	return serveMegaEmuResult{
		abort:   binary.LittleEndian.Uint32(out["abort_word"]),
		ready:   binary.LittleEndian.Uint64(out["ready"]),
		elapsed: time.Duration(binary.LittleEndian.Uint64(out["elapsed"])),
		normX:   out["norm_x"],
	}
}

// TestServeMegakernelHostEmuStalledPeer runs two CTAs one after another, so
// CTA 0 waits at its first barrier for a CTA that is not running. It must
// give up after its budget with AbortDeadline, and CTA 1, finding the word
// set, must stop without arriving.
func TestServeMegakernelHostEmuStalledPeer(t *testing.T) {
	t.Parallel()
	const budget = 50 * time.Millisecond
	got := runServeMegaEmu(t, serveMegaEmuRun{ctas: 2, budget: budget, deadline: time.Minute})
	if got.abort != stepdesc.AbortDeadline {
		t.Fatalf("abort word %d, want AbortDeadline (%d)", got.abort, stepdesc.AbortDeadline)
	}
	if got.ready != 1 {
		t.Errorf("ready counter %#x, want 1: one arrival, no release and no later barrier", got.ready)
	}
	if got.elapsed < budget || got.elapsed > budget+10*time.Second {
		t.Errorf("launch took %v, want at least the %v budget and not much more", got.elapsed, budget)
	}
}

// TestServeMegakernelHostEmuAbortMidRun stores AbortHostRequest while CTA 0
// waits at its first barrier for a peer that is not running. The budget is
// an hour, so a barrier that ignored the abort word would hold the run past
// the test's limit instead of exiting with the host's cause.
func TestServeMegakernelHostEmuAbortMidRun(t *testing.T) {
	t.Parallel()
	host := `
        std::atomic_ref<unsigned long long> r(*ready);
        while ((r.load() & 0xffffffffull) == 0) std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::atomic_ref<unsigned>(*abort_word).store(1u);`
	got := runServeMegaEmu(t, serveMegaEmuRun{ctas: 2, budget: time.Hour, host: host, deadline: time.Minute})
	if got.abort != stepdesc.AbortHostRequest {
		t.Fatalf("abort word %d, want AbortHostRequest (%d)", got.abort, stepdesc.AbortHostRequest)
	}
	if got.ready != 1 {
		t.Errorf("ready counter %#x, want 1: one arrival, no release and no later barrier", got.ready)
	}
}

// TestServeMegakernelHostEmuAbortBeforeLaunch sets the word before the
// launch: no CTA may do any work or arrive at a barrier.
func TestServeMegakernelHostEmuAbortBeforeLaunch(t *testing.T) {
	t.Parallel()
	got := runServeMegaEmu(t, serveMegaEmuRun{ctas: 2, cluster: true, budget: time.Hour, abort: 42, deadline: 2 * time.Minute})
	if got.abort != 42 || got.ready != 0 {
		t.Fatalf("abort word %d, ready %#x; want 42 and 0", got.abort, got.ready)
	}
}

// TestServeMegakernelHostEmuHealthy is the control: two CTAs running at
// once pass every barrier of a one-layer model with no abort, so the
// bounded wait does not fire on a run whose peers arrive.
func TestServeMegakernelHostEmuHealthy(t *testing.T) {
	t.Parallel()
	got := runServeMegaEmu(t, serveMegaEmuRun{ctas: 2, cluster: true, budget: 30 * time.Second, deadline: 2 * time.Minute})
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
