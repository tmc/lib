// Dattnbench writes the CUDA sources and launch plans for the lane 71
// decode attention table: the generated [cudalower.DecodeAttention]
// kernel, its parity mutant and timing control, and the hand-written
// ServeAttention kernels of examples/llama-infer/serve.cu, each behind
// extern "C" entry points a benchmark loads from a shared library.
//
// Usage:
//
//	dattnbench -serve examples/llama-infer/serve.cu -out dir
//
// It writes gen.cu, gen_mut.cu, gen_spin.cu, gen_tail.cu, hw.cu and
// plans.json to dir.
// Build each source with nvcc -shared -Xcompiler -fPIC.
//
// The shape is Llama-3.2-1B attention: 32 query heads over 8 KV heads of
// 64, BF16, 16-token pages. gen_mut.cu scales head 0's output by 1.01 on
// both output paths, so a parity gate must reject it at every cell.
// gen_spin.cu makes every block with keys wait -spin-ns on %globaltimer
// before its first load; in a bandwidth-bound kernel the other resident
// blocks hide part of that wait. gen_tail.cu leaves the kernel body as it
// is and has the last block to finish wait -spin-ns, so the kernel must
// take spin-ns longer at every cell.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

const name = "dattn_gen"

var attn = cudalower.DecodeAttention{Name: name, NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16}

// A cell is one decode step of the table.
type cell struct {
	Name    string  `json:"name"`
	Seqlens []int32 `json:"seqlens"`
	Gate    bool    `json:"gate"` // decides gate I-1

	Splits      int     `json:"splits"`
	Chunk       int     `json:"chunk"`
	Blocks      int     `json:"blocks"`
	Slots       int     `json:"slots"`
	PredictedNs float64 `json:"predicted_ns"`
	Signature   string  `json:"signature"`
	WSBytes     int     `json:"ws_bytes"`

	// HWSplits is the hand-written step's split for the cell's rows.
	HWSplits int `json:"hw_splits"`
}

func main() {
	log.SetFlags(0)
	log.SetPrefix("dattnbench: ")
	serve := flag.String("serve", "examples/llama-infer/serve.cu", "hand-written kernel `file`")
	out := flag.String("out", ".", "output `dir`")
	device := flag.String("device", "NVIDIA L4", "device the plan is for")
	spinNs := flag.Int("spin-ns", 20000, "timing control's wait per block, in ns")
	flag.Parse()
	if err := run(*serve, *out, *device, *spinNs); err != nil {
		log.Fatal(err)
	}
}

func run(serve, out, device string, spinNs int) error {
	src, err := attn.Source()
	if err != nil {
		return err
	}
	mut, err := mutant(src)
	if err != nil {
		return err
	}
	spin, err := spinControl(src, spinNs)
	if err != nil {
		return err
	}
	tail, err := tailControl(src, spinNs)
	if err != nil {
		return err
	}
	hw, err := os.ReadFile(serve)
	if err != nil {
		return err
	}
	cells, err := plan(device)
	if err != nil {
		return err
	}
	js, err := json.MarshalIndent(cells, "", "  ")
	if err != nil {
		return err
	}
	files := map[string]string{
		"gen.cu":      src + genEntry,
		"gen_mut.cu":  mut + genEntry,
		"gen_spin.cu": spin + genEntry,
		"gen_tail.cu": tail + genEntry,
		"hw.cu":       "#define CUDAPROFILE_DISABLE 1\n" + string(hw) + hwEntry,
		"plans.json":  string(js) + "\n",
	}
	for f, data := range files {
		if err := os.WriteFile(filepath.Join(out, f), []byte(data), 0o644); err != nil {
			return err
		}
	}
	return nil
}

// mutant scales head 0's output by 1.01 on the one-split and the merge
// paths.
func mutant(src string) (string, error) {
	for _, r := range [][2]string{
		{"eg_pack_bf16x2(acc / sum, 0.0f)", "eg_pack_bf16x2(acc / sum * (kvh * G + h == 0 ? 1.01f : 1.0f), 0.0f)"},
		{"eg_pack_bf16x2(acc.x / sum, acc.y / sum)", "eg_pack_bf16x2(acc.x / sum * (kvh * G + h == 0 ? 1.01f : 1.0f), acc.y / sum * (kvh * G + h == 0 ? 1.01f : 1.0f))"},
	} {
		if strings.Count(src, r[0]) != 1 {
			return "", fmt.Errorf("mutant: %q occurs %d times, want 1", r[0], strings.Count(src, r[0]))
		}
		src = strings.Replace(src, r[0], r[1], 1)
	}
	return src, nil
}

// spinControl makes every block with keys wait ns on %globaltimer first.
func spinControl(src string, ns int) (string, error) {
	const at = "if (split >= nsplit) return;\n"
	if strings.Count(src, at) != 1 {
		return "", fmt.Errorf("spin control: %q occurs %d times, want 1", at, strings.Count(src, at))
	}
	wait := fmt.Sprintf(`    { unsigned long long t0, t1; asm volatile("mov.u64 %%0, %%%%globaltimer;" : "=l"(t0));
      do { asm volatile("mov.u64 %%0, %%%%globaltimer;" : "=l"(t1)); } while (t1 - t0 < %dull); }
`, ns)
	return strings.Replace(src, at, at+wait, 1), nil
}

// tailControl wraps the kernel so that after its body each block takes a
// grid-wide ticket and the block taking the last one waits ns on
// %globaltimer. Every other block has passed its ticket by then, so the
// kernel ends ns later however many waves it runs.
func tailControl(src string, ns int) (string, error) {
	head := "__global__ void __launch_bounds__(128) " + name + "("
	if strings.Count(src, head) != 1 {
		return "", fmt.Errorf("tail control: %q occurs %d times, want 1", head, strings.Count(src, head))
	}
	src = strings.Replace(src, head, "static __device__ __forceinline__ void "+name+"_body(", 1)
	const at = "inline void " + name + "_launch("
	if strings.Count(src, at) != 1 {
		return "", fmt.Errorf("tail control: %q occurs %d times, want 1", at, strings.Count(src, at))
	}
	wrap := fmt.Sprintf(`__device__ unsigned int %[1]s_ticket;
__global__ void __launch_bounds__(128) %[1]s(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache, const int32_t* __restrict__ block_table, int max_pages,
    const int32_t* __restrict__ seqlens, int chunk, uint16_t* __restrict__ out, unsigned char* __restrict__ ws) {
    %[1]s_body(q, k_cache, v_cache, block_table, max_pages, seqlens, chunk, out, ws);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&%[1]s_ticket, 1u) == gridDim.x * gridDim.y * gridDim.z - 1) {
            %[1]s_ticket = 0;
            unsigned long long t0, t1;
            asm volatile("mov.u64 %%0, %%%%globaltimer;" : "=l"(t0));
            do { asm volatile("mov.u64 %%0, %%%%globaltimer;" : "=l"(t1)); } while (t1 - t0 < %[2]dull);
        }
    }
}

`, name, ns)
	return strings.Replace(src, at, wrap+at, 1), nil
}

func uniform(b, n int) []int32 {
	s := make([]int32, b)
	for i := range s {
		s[i] = int32(n)
	}
	return s
}

func plan(device string) ([]cell, error) {
	var cells []cell
	for _, b := range []int{1, 4, 16, 64} {
		for _, n := range []int{512, 2048, 8192} {
			cells = append(cells, cell{Name: fmt.Sprintf("b%d_ctx%d", b, n), Seqlens: uniform(b, n), Gate: b == 16 || b == 64})
		}
	}
	cells = append(cells,
		cell{Name: "b16_mixed", Seqlens: append(uniform(15, 128), 2048)},
		cell{Name: "b64_mixed", Seqlens: append(uniform(63, 512), 8192)},
	)
	for i := range cells {
		c := &cells[i]
		p, err := attn.Plan(c.Seqlens, cudalower.CostConfig{Device: device})
		if err != nil {
			return nil, err
		}
		c.Splits, c.Chunk, c.Blocks, c.Slots, c.PredictedNs = p.Splits, p.Chunk, p.Blocks, p.Slots, p.PredictedNs
		c.Signature = p.Signature(name)
		c.WSBytes = attn.WorkspaceBytes(len(c.Seqlens), p.Splits)
		c.HWSplits = hwSplits(len(c.Seqlens))
	}
	return cells, nil
}

// hwSplits is serveStep.attentionSplits in examples/llama-infer/serve_cuda.go
// for a BF16 step of m rows: serveSplitBlocks 512, serveMaxSplits 16.
func hwSplits(m int) int {
	return min(16, max(1, 512/(attn.KVHeads*m)))
}

// genEntry exposes the generated kernel, its occupancy and an L2 flush.
const genEntry = `
extern "C" int dattn_gen_run(int batch, int splits, const void* q, const void* k, const void* v,
    const void* table, int max_pages, const void* seqlens, int chunk, void* out, void* ws, void* stream) {
    dattn_gen_launch(batch, splits, (const uint16_t*)q, (const uint16_t*)k, (const uint16_t*)v,
        (const int32_t*)table, max_pages, (const int32_t*)seqlens, chunk, (uint16_t*)out, (unsigned char*)ws, (cudaStream_t)stream);
    return (int)cudaGetLastError();
}

extern "C" int dattn_gen_occupancy(void) {
    int n = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, dattn_gen, 128, 0) != cudaSuccess) return -1;
    return n;
}

__global__ void l2flush(uint4* p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = make_uint4(i, 0, 0, 0);
}

extern "C" int dattn_l2flush(void* p, size_t bytes, void* stream) {
    l2flush<<<232, 256, 0, (cudaStream_t)stream>>>((uint4*)p, bytes / 16);
    return (int)cudaGetLastError();
}
`

// hwEntry launches the hand-written step's attention as serveStep does:
// ServeAttention4 on grid (kv_heads, rows, splits) of 128 threads, then
// ServeAttentionCombine on (kv_heads, rows) of 256 when splits > 1.
const hwEntry = `
extern "C" int serve_attn_run(const void* qkv, const void* k, const void* v, const void* rows, const void* slots,
    const void* pos, void* out, void* partial, int nrows, int splits, int q_heads, int kv_heads, int head_dim,
    int max_seq, float scale, void* stream) {
    cudaStream_t s = (cudaStream_t)stream;
    ServeAttention4<<<dim3(kv_heads, nrows, splits), 128, 0, s>>>((const float*)qkv, (const bf16*)k, (const bf16*)v,
        (const int*)rows, (const int*)slots, (const int*)pos, (bf16*)out, (float*)partial,
        q_heads, kv_heads, head_dim, max_seq, 0, 1, scale);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    if (splits > 1)
        ServeAttentionCombine<<<dim3(kv_heads, nrows), 256, 0, s>>>((const float*)partial, (const int*)rows, (bf16*)out,
            q_heads, kv_heads, head_dim, splits);
    return (int)cudaGetLastError();
}
`
