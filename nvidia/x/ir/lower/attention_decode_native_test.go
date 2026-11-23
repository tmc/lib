package lower

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/internal/testdeadline"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

const decodeAttnNativeEnv = "CUDA_EGRAPH_DECODE_ATTN_NATIVE"

// decodeAttnHarness is main for a native DecodeAttention run: it reads the
// inputs from dir, launches the kernel with the plan's split, and writes
// the output and the counters back.
const decodeAttnHarness = `
#include <cstdio>
#include <cstdlib>
#include <vector>
static std::vector<unsigned char> rd(const char* dir, const char* name) {
    char p[4096]; snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> b(n); if (fread(b.data(), 1, n, f) != (size_t)n) exit(2); fclose(f); return b;
}
static void wr(const char* dir, const char* name, const void* d, size_t n) {
    char p[4096]; snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE* f = fopen(p, "wb"); if (!f || fwrite(d, 1, n, f) != n) exit(2); fclose(f);
}
template <class T> static T* dev(const std::vector<unsigned char>& h) {
    void* p; if (cudaMalloc(&p, h.size() ? h.size() : 1) != cudaSuccess) exit(3);
    cudaMemcpy(p, h.data(), h.size(), cudaMemcpyHostToDevice); return (T*)p;
}
int main(int argc, char** argv) {
    if (argc != 7) return 2;
    const char* dir = argv[1];
    const int batch = atoi(argv[2]), splits = atoi(argv[3]), chunk = atoi(argv[4]), max_pages = atoi(argv[5]), launches = atoi(argv[6]);
    auto q = rd(dir, "q"), k = rd(dir, "k"), v = rd(dir, "v"), tab = rd(dir, "table"), sl = rd(dir, "seqlens"), ws = rd(dir, "ws");
    std::vector<unsigned char> out(q.size(), 0xff);
    auto dq = dev<uint16_t>(q); auto dk = dev<uint16_t>(k); auto dv = dev<uint16_t>(v);
    auto dt = dev<int32_t>(tab); auto ds = dev<int32_t>(sl); auto dws = dev<unsigned char>(ws); auto dout = dev<uint16_t>(out);
    for (int i = 0; i < launches; ++i) KERNEL_launch(batch, splits, dq, dk, dv, dt, max_pages, ds, chunk, dout, dws, 0);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "%s\n", cudaGetErrorString(err)); return 4; }
    cudaMemcpy(out.data(), dout, out.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(ws.data(), dws, ws.size(), cudaMemcpyDeviceToHost);
    wr(dir, "out", out.data(), out.size());
    wr(dir, "ws.out", ws.data(), ws.size());
    return 0;
}
`

// TestDecodeAttentionNative runs DecodeAttention on the GPU at the lane's
// decode cells (Llama-3.2-1B layout, the cost model's split) against the
// float64 reference, and checks that the head-scaling mutant fails the same
// gate there. It runs only with CUDA_EGRAPH_DECODE_ATTN_NATIVE=1 under
// gpu-lock; CUDA_EGRAPH_DECODE_ATTN_DEVICE names the device for the plan
// (default "NVIDIA L4").
func TestDecodeAttentionNative(t *testing.T) {
	if os.Getenv(decodeAttnNativeEnv) != "1" {
		t.Skip("native decode attention: " + decodeAttnNativeEnv + "=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	nvcc, cudaVer := cudatest.NVCC(t)
	target := hopperNativeArch(t)
	device := os.Getenv("CUDA_EGRAPH_DECODE_ATTN_DEVICE")
	if device == "" {
		device = "NVIDIA L4"
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	base := filepath.Join(home, "tmp", "nvidia-native")
	if err := os.MkdirAll(base, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, a := range []DecodeAttention{
		{Name: "dattn_native", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16},
		// Eight query heads per KV head: the kernel's register cap.
		{Name: "dattn_native_g8", NumHeads: 16, KVHeads: 2, HeadDim: 128, PageSize: 16},
	} {
		t.Run(a.Name, func(t *testing.T) { decodeAttentionNative(t, a, nvcc, cudaVer, target, device, base) })
	}
}

// decodeAttentionNative runs a on the GPU at each decode cell.
func decodeAttentionNative(t *testing.T, a DecodeAttention, nvcc string, cudaVer cudatool.Version, target, device, base string) {
	dir, err := os.MkdirTemp(base, "decode-attn-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })

	src, err := a.Source()
	if err != nil {
		t.Fatal(err)
	}
	const scaled = "eg_pack_bf16x2(acc.x / sum * (kvh * G + h == 0 ? 1.01f : 1.0f), acc.y / sum * (kvh * G + h == 0 ? 1.01f : 1.0f))"
	build := func(name, src string) string {
		cu := filepath.Join(dir, name+".cu")
		bin := filepath.Join(dir, name)
		harness := strings.ReplaceAll(decodeAttnHarness, "KERNEL_launch", a.Name+"_launch")
		if err := os.WriteFile(cu, []byte(src+harness), 0o600); err != nil {
			t.Fatal(err)
		}
		ctx := testdeadline.Context(t)
		if out, err := testdeadline.Command(ctx, nvcc, "-std=c++17", "-O2", "-arch="+target, cu, "-o", bin).CombinedOutput(); err != nil {
			t.Fatalf("nvcc (%s, CUDA %s): %v\n%s", target, cudaVer, testdeadline.Err(ctx, err), out)
		}
		return bin
	}
	good := build("good", src)
	mutSrc := strings.Replace(src, "eg_pack_bf16x2(acc.x / sum, acc.y / sum)", scaled, 1)
	if mutSrc == src {
		t.Fatal("mutant target not in source")
	}
	mutant := build("mutant", mutSrc)

	uniform := func(b, n int) []int32 {
		s := make([]int32, b)
		for i := range s {
			s[i] = int32(n)
		}
		return s
	}
	cells := []struct {
		name    string
		seqlens []int32
	}{
		{"b1_ctx512", uniform(1, 512)},
		{"b1_ctx2048", uniform(1, 2048)},
		{"b4_ctx2048", uniform(4, 2048)},
		{"b16_ctx512", uniform(16, 512)},
		{"b16_mixed", append(uniform(15, 128), 2048)},
		{"b64_ctx512", uniform(64, 512)},
	}
	for _, cell := range cells {
		t.Run(cell.name, func(t *testing.T) {
			p, err := a.Plan(cell.seqlens, CostConfig{Device: device})
			if err != nil {
				t.Fatal(err)
			}
			c := newDecodeCase(t, a, cell.seqlens, 5)
			want, err := c.reference()
			if err != nil {
				t.Fatal(err)
			}
			batch := len(cell.seqlens)
			ws := poison(a.WorkspaceBytes(batch, p.Splits))
			clear(ws[:a.counterBytes(batch)])
			for name, data := range map[string][]byte{
				"q": toBF16Buf(c.q), "k": toBF16Buf(c.k), "v": toBF16Buf(c.v),
				"table": i32Bytes(c.table), "seqlens": i32Bytes(c.seqlens), "ws": ws,
			} {
				if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			run := func(bin string) float64 {
				// Two launches: the second reuses the counters the first left.
				cmd := exec.CommandContext(t.Context(), bin, dir, fmt.Sprint(batch), fmt.Sprint(p.Splits), fmt.Sprint(p.Chunk), fmt.Sprint(c.maxPages), "2")
				if out, err := cmd.CombinedOutput(); err != nil {
					t.Fatalf("%s: %v\n%s", bin, err, out)
				}
				out, err := os.ReadFile(filepath.Join(dir, "out"))
				if err != nil {
					t.Fatal(err)
				}
				wsOut, err := os.ReadFile(filepath.Join(dir, "ws.out"))
				if err != nil {
					t.Fatal(err)
				}
				for i, b := range wsOut[:a.counterBytes(batch)] {
					if b != 0 {
						t.Fatalf("counter byte %d = %d after launch, want 0", i, b)
					}
				}
				return worstHeadErr(decode(BF16, out), want, a.HeadDim)
			}
			e := run(good)
			if !(e <= decodeTol) {
				t.Errorf("%s: worst head relative L2 error %.2e, want <= %.0e", p.Signature(a.Name), e, decodeTol)
			}
			t.Logf("%s: worst head relative L2 error %.2e, predicted %.0f ns", p.Signature(a.Name), e, p.PredictedNs)
			if p.Splits > 1 {
				if me := run(mutant); me <= decodeTol {
					t.Errorf("head-scaling mutant survived: %.2e", me)
				}
			}
		})
	}
}
