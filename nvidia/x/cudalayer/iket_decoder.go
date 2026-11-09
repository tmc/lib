package cudalayer

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// Canonical IKET region and marker names for a single-GPU transformer decoder layer.
const (
	RegionRMSNorm   = "rmsnorm"
	RegionQKV       = "qkv"
	RegionRoPE      = "rope"
	RegionAttn      = "attn"
	RegionOProj     = "o_proj"
	RegionMLP       = "mlp"
	MarkerTokenDone = "token_done"
)

// Canonical cudaprofile event IDs for [InstrumentDecoderKernelSource].
const (
	EventIDRMSNorm   uint16 = 1
	EventIDQKV       uint16 = 2
	EventIDRoPE      uint16 = 3
	EventIDAttn      uint16 = 4
	EventIDOProj     uint16 = 5
	EventIDMLP       uint16 = 6
	EventIDTokenDone uint16 = 10
)

// DecoderIKETRegions returns the six ordered causal regions of a single-rank
// transformer decoder layer (without collective all-reduce).
func DecoderIKETRegions() []string {
	return []string{
		RegionRMSNorm,
		RegionQKV,
		RegionRoPE,
		RegionAttn,
		RegionOProj,
		RegionMLP,
	}
}

// DecoderIKETEventNames returns the event-ID-to-name mapping used by
// [InstrumentDecoderKernelSource] and [TraceDecoderLayer].
func DecoderIKETEventNames() map[uint16]string {
	return map[uint16]string{
		EventIDRMSNorm:   RegionRMSNorm,
		EventIDQKV:       RegionQKV,
		EventIDRoPE:      RegionRoPE,
		EventIDAttn:      RegionAttn,
		EventIDOProj:     RegionOProj,
		EventIDMLP:       RegionMLP,
		EventIDTokenDone: MarkerTokenDone,
	}
}

// DecoderIKETDAG constructs the six-stage causal dependency DAG
// (rmsnorm -> qkv -> rope -> attn -> o_proj -> mlp) for a decoder layer.
func DecoderIKETDAG() (*iket.DAG, error) {
	dag, err := iket.NewDAG("decoder_layer")
	if err != nil {
		return nil, err
	}
	edges := [][4]string{
		{RegionRMSNorm, RegionQKV, "norm_act", "smem_sync"},
		{RegionQKV, RegionRoPE, "qk_proj", "smem_sync"},
		{RegionRoPE, RegionAttn, "qk_rot", "kv_cache"},
		{RegionAttn, RegionOProj, "attn_out", "smem_sync"},
		{RegionOProj, RegionMLP, "post_attn_resid", "smem_sync"},
	}
	for _, e := range edges {
		if err := dag.AddEdge(e[0], e[1], e[2], e[3]); err != nil {
			return nil, err
		}
	}
	return dag, nil
}

const instrumentedDecoderTemplate = `#include "cudaprofile.cuh"
#if defined(CUDALAYER_USE_IKET_DEVICE)
#include "iket.cuh"
#endif

CUDAPROFILE_DEV void cudalayer_range_end(void* prof, cudaprofile_token tok) {
    if (prof == nullptr || tok.active == 0)
        return;
    unsigned long long end = cudaprofile_now();
    if (end <= tok.start) {
        cudaprofile_record(prof, tok.id, tok.start, tok.start + 1ull);
        return;
    }
    cudaprofile_range_end(prof, tok);
}

#ifndef CUDALAYER_IKET_PAYLOAD_EXPR
#define CUDALAYER_IKET_PAYLOAD_EXPR(tok) ((unsigned int)(tok))
#endif

extern "C" __global__ void InstrumentedDecoderLayer(
    unsigned char* __restrict__ prof,
    const float* __restrict__ input,
    const float* __restrict__ norm_weight,
    const float* __restrict__ q_weight,
    const float* __restrict__ k_weight,
    const float* __restrict__ v_weight,
    const float* __restrict__ o_weight,
    const float* __restrict__ ffn_norm_weight,
    const float* __restrict__ gate_weight,
    const float* __restrict__ up_weight,
    const float* __restrict__ down_weight,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    float* __restrict__ output,
    int num_tokens,
    float epsilon
) {
    constexpr int DIM = %d;
    constexpr int THREADS = %d;
    __shared__ float reduce[THREADS];
    __shared__ float norm_x[DIM];
    __shared__ float q_vec[DIM];
    __shared__ float attn_out[DIM];
    __shared__ float hidden[DIM];
    __shared__ float ffn_norm[DIM];
    __shared__ float scores[256];

    void* wprof = (threadIdx.x < 32) ? (void*)prof : nullptr;

#if defined(CUDALAYER_USE_IKET_DEVICE)
    if (threadIdx.x < 32) iket_warp_begin(wprof);
#endif

    for (int tok = 0; tok < num_tokens; tok++) {
        const float* x = input + tok * DIM;
        float* k_row = k_cache + tok * DIM;
        float* v_row = v_cache + tok * DIM;
        float* out_row = output + tok * DIM;
        const unsigned int tok_payload = (unsigned int)(CUDALAYER_IKET_PAYLOAD_EXPR(tok));
        (void)tok_payload;

        // Stage 1: rmsnorm (pre-attention RMSNorm).
#if defined(CUDALAYER_USE_IKET_DEVICE)
        iket_range_token tok_rms = iket_sentinel_token(1);
        if (threadIdx.x < 32) tok_rms = iket_range_start(wprof, 1, tok_payload);
#else
        cudaprofile_token tok_rms = cudaprofile_range_start(1);
#endif
        float sq = 0.0f;
        for (int i = threadIdx.x; i < DIM; i += blockDim.x) {
            sq += x[i] * x[i];
        }
        reduce[threadIdx.x] = sq;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                reduce[threadIdx.x] += reduce[threadIdx.x + stride];
            }
            __syncthreads();
        }
        float inv_rms = rsqrtf(reduce[0] / (float)DIM + epsilon);
        for (int i = threadIdx.x; i < DIM; i += blockDim.x) {
            norm_x[i] = x[i] * inv_rms * norm_weight[i];
        }
        __syncthreads();
#if defined(CUDALAYER_USE_IKET_DEVICE)
        if (threadIdx.x < 32) iket_range_end(wprof, tok_rms, tok_payload);
#else
        cudalayer_range_end(wprof, tok_rms);
#endif

        // Stage 2: qkv projection.
#if defined(CUDALAYER_USE_IKET_DEVICE)
        iket_range_token tok_qkv = iket_sentinel_token(2);
        if (threadIdx.x < 32) tok_qkv = iket_range_start(wprof, 2, tok_payload);
#else
        cudaprofile_token tok_qkv = cudaprofile_range_start(2);
#endif
        for (int d = threadIdx.x; d < DIM; d += blockDim.x) {
            float sq_val = 0.0f, sk_val = 0.0f, sv_val = 0.0f;
            for (int in = 0; in < DIM; in++) {
                float v = norm_x[in];
                sq_val += v * q_weight[d * DIM + in];
                sk_val += v * k_weight[d * DIM + in];
                sv_val += v * v_weight[d * DIM + in];
            }
            q_vec[d] = sq_val;
            k_row[d] = sk_val;
            v_row[d] = sv_val;
        }
        __syncthreads();
#if defined(CUDALAYER_USE_IKET_DEVICE)
        if (threadIdx.x < 32) iket_range_end(wprof, tok_qkv, tok_payload);
#else
        cudalayer_range_end(wprof, tok_qkv);
#endif

        // Stage 3: rope rotary embedding over (2*p, 2*p+1) pairs.
#if defined(CUDALAYER_USE_IKET_DEVICE)
        iket_range_token tok_rope = iket_sentinel_token(3);
        if (threadIdx.x < 32) tok_rope = iket_range_start(wprof, 3, tok_payload);
#else
        cudaprofile_token tok_rope = cudaprofile_range_start(3);
#endif
        for (int p = threadIdx.x; p < DIM / 2; p += blockDim.x) {
            float freq = 1.0f / powf(10000.0f, (float)(2 * p) / (float)DIM);
            float angle = (float)tok * freq;
            float c = cosf(angle);
            float s = sinf(angle);
            float q0 = q_vec[2 * p];
            float q1 = q_vec[2 * p + 1];
            q_vec[2 * p]     = q0 * c - q1 * s;
            q_vec[2 * p + 1] = q0 * s + q1 * c;
            float k0 = k_row[2 * p];
            float k1 = k_row[2 * p + 1];
            k_row[2 * p]     = k0 * c - k1 * s;
            k_row[2 * p + 1] = k0 * s + k1 * c;
        }
        __syncthreads();
#if defined(CUDALAYER_USE_IKET_DEVICE)
        if (threadIdx.x < 32) iket_range_end(wprof, tok_rope, tok_payload);
#else
        cudalayer_range_end(wprof, tok_rope);
#endif

        // Stage 4: attn causal scaled dot-product attention over [0..tok].
#if defined(CUDALAYER_USE_IKET_DEVICE)
        iket_range_token tok_attn = iket_sentinel_token(4);
        if (threadIdx.x < 32) tok_attn = iket_range_start(wprof, 4, tok_payload);
#else
        cudaprofile_token tok_attn = cudaprofile_range_start(4);
#endif
        int seq_len = tok + 1;
        if (seq_len > 256) seq_len = 256;
        float inv_sqrt_d = rsqrtf((float)DIM);
        for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
            const float* kt = k_cache + t * DIM;
            float dot = 0.0f;
            for (int d = 0; d < DIM; d++) {
                dot += q_vec[d] * kt[d];
            }
            scores[t] = dot * inv_sqrt_d;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float max_s = scores[0];
            for (int t = 1; t < seq_len; t++) {
                if (scores[t] > max_s) max_s = scores[t];
            }
            float sum_exp = 0.0f;
            for (int t = 0; t < seq_len; t++) {
                float e = expf(scores[t] - max_s);
                scores[t] = e;
                sum_exp += e;
            }
            float inv_sum = 1.0f / (sum_exp + 1e-12f);
            for (int t = 0; t < seq_len; t++) {
                scores[t] *= inv_sum;
            }
        }
        __syncthreads();
        for (int d = threadIdx.x; d < DIM; d += blockDim.x) {
            float acc = 0.0f;
            for (int t = 0; t < seq_len; t++) {
                acc += scores[t] * v_cache[t * DIM + d];
            }
            attn_out[d] = acc;
        }
        __syncthreads();
#if defined(CUDALAYER_USE_IKET_DEVICE)
        if (threadIdx.x < 32) iket_range_end(wprof, tok_attn, tok_payload);
#else
        cudalayer_range_end(wprof, tok_attn);
#endif

        // Stage 5: o_proj output projection + residual + post-attention RMSNorm.
#if defined(CUDALAYER_USE_IKET_DEVICE)
        iket_range_token tok_oproj = iket_sentinel_token(5);
        if (threadIdx.x < 32) tok_oproj = iket_range_start(wprof, 5, tok_payload);
#else
        cudaprofile_token tok_oproj = cudaprofile_range_start(5);
#endif
        float ffn_sq = 0.0f;
        for (int d = threadIdx.x; d < DIM; d += blockDim.x) {
            float sum = x[d];
            for (int in = 0; in < DIM; in++) {
                sum += attn_out[in] * o_weight[d * DIM + in];
            }
            hidden[d] = sum;
            ffn_sq += sum * sum;
        }
        reduce[threadIdx.x] = ffn_sq;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                reduce[threadIdx.x] += reduce[threadIdx.x + stride];
            }
            __syncthreads();
        }
        float ffn_inv_rms = rsqrtf(reduce[0] / (float)DIM + epsilon);
        for (int d = threadIdx.x; d < DIM; d += blockDim.x) {
            ffn_norm[d] = hidden[d] * ffn_inv_rms * ffn_norm_weight[d];
        }
        __syncthreads();
#if defined(CUDALAYER_USE_IKET_DEVICE)
        if (threadIdx.x < 32) iket_range_end(wprof, tok_oproj, tok_payload);
#else
        cudalayer_range_end(wprof, tok_oproj);
#endif

        // Stage 6: mlp SwiGLU (gate/up SiLU + down projection + residual).
#if defined(CUDALAYER_USE_IKET_DEVICE)
        iket_range_token tok_mlp = iket_sentinel_token(6);
        if (threadIdx.x < 32) tok_mlp = iket_range_start(wprof, 6, tok_payload);
#else
        cudaprofile_token tok_mlp = cudaprofile_range_start(6);
#endif
        for (int h = threadIdx.x; h < DIM; h += blockDim.x) {
            float g = 0.0f, u = 0.0f;
            for (int in = 0; in < DIM; in++) {
                float v = ffn_norm[in];
                g += v * gate_weight[h * DIM + in];
                u += v * up_weight[h * DIM + in];
            }
            norm_x[h] = (g / (1.0f + expf(-g))) * u;
        }
        __syncthreads();
        for (int d = threadIdx.x; d < DIM; d += blockDim.x) {
            float sum = hidden[d];
            for (int h = 0; h < DIM; h++) {
                sum += norm_x[h] * down_weight[d * DIM + h];
            }
            out_row[d] = sum;
        }
        __syncthreads();
#if defined(CUDALAYER_USE_IKET_DEVICE)
        if (threadIdx.x < 32) iket_range_end(wprof, tok_mlp, tok_payload);
        if (threadIdx.x < 32) iket_mark(wprof, 10, tok_payload);
#else
        cudalayer_range_end(wprof, tok_mlp);

        cudaprofile_mark(wprof, 10);
#endif
    }

#if defined(CUDALAYER_USE_IKET_DEVICE)
    if (threadIdx.x < 32) iket_warp_end(wprof);
#endif
}
`

// InstrumentDecoderKernelSource emits a CUDA C++ kernel that executes a
// transformer decoder layer instrumented with cudaprofile.cuh range tokens
// across the six canonical regions (rmsnorm, qkv, rope, attn, o_proj, mlp).
func InstrumentDecoderKernelSource(cfg ProjectionNormConfig) (source, entry string, err error) {
	if err := cfg.Validate(); err != nil {
		return "", "", err
	}
	return fmt.Sprintf(instrumentedDecoderTemplate, cfg.Dim, cfg.Threads), "InstrumentedDecoderLayer", nil
}

// TraceDecoderLayer executes the instrumented decoder-layer kernel across the
// given number of tokens under cudahostemu, recording each region range and
// marker with its token_id payload (0..tokens-1) directly on the device via
// iket.cuh, and returns the resulting IKET trace and output activations.
func TraceDecoderLayer(ctx context.Context, cfg ProjectionNormConfig, tokens int) (*iket.Trace, []float32, error) {
	return traceDecoderLayerWithPayloadExpr(ctx, cfg, tokens, "((unsigned int)(tok))", true)
}

func traceDecoderLayerWithPayloadExpr(ctx context.Context, cfg ProjectionNormConfig, tokens int, payloadExpr string, useDeviceIKET bool) (*iket.Trace, []float32, error) {
	if err := cfg.Validate(); err != nil {
		return nil, nil, err
	}
	if tokens <= 0 || tokens > 256 {
		return nil, nil, ErrInvalidConfig
	}
	src, entry, err := InstrumentDecoderKernelSource(cfg)
	if err != nil {
		return nil, nil, err
	}
	if payloadExpr != "" {
		src = fmt.Sprintf("#define CUDALAYER_IKET_PAYLOAD_EXPR(tok) (%s)\n", payloadExpr) + src
	}
	if useDeviceIKET {
		src = "#define CUDALAYER_USE_IKET_DEVICE 1\n" + src
	}

	dir, err := os.MkdirTemp("", "cudalayer-iket-*")
	if err != nil {
		return nil, nil, fmt.Errorf("cudalayer: temp dir: %w", err)
	}
	defer os.RemoveAll(dir)

	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(cudaprofile.Header), 0o644); err != nil {
		return nil, nil, fmt.Errorf("cudalayer: write cudaprofile.cuh: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "iket.cuh"), []byte(iket.Header), 0o644); err != nil {
		return nil, nil, fmt.Errorf("cudalayer: write iket.cuh: %w", err)
	}

	var profBuf []byte
	if useDeviceIKET {
		profBuf, err = iket.NewBuffer(iket.Config{
			Grid:             [3]int{1, 1, 1},
			Block:            [3]int{cfg.Threads, 1, 1},
			MaxEventsPerWarp: max(256, tokens*32),
		})
	} else {
		profBuf, err = cudaprofile.NewBuffer(cudaprofile.Config{
			Rings:    1,
			Capacity: tokens * 16,
		})
	}
	if err != nil {
		return nil, nil, err
	}

	dim := cfg.Dim
	makeFloats := func(n int, scale, bias float32) []byte {
		b := make([]byte, n*4)
		for i := 0; i < n; i++ {
			v := bias + scale*float32((i%13)-6)/6.0
			binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
		}
		return b
	}

	matSize := dim * dim
	seqSize := tokens * dim
	launch := fmt.Sprintf(
		"eg_emu_launch(dim3(1), dim3(%d), 0, %s, prof, input, norm_weight, q_weight, k_weight, v_weight, o_weight, ffn_norm_weight, gate_weight, up_weight, down_weight, k_cache, v_cache, output, %d, %gf)",
		cfg.Threads, entry, tokens, cfg.Epsilon,
	)

	res, err := cudahostemu.Run(ctx, dir, cudahostemu.Program{
		Source: src,
		Flags:  []string{"-I", dir},
		Launch: launch,
		Buffers: []cudahostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: profBuf},
			{Name: "input", CType: "float", Data: makeFloats(seqSize, 0.25, 0.1)},
			{Name: "norm_weight", CType: "float", Data: makeFloats(dim, 0.05, 1.0)},
			{Name: "q_weight", CType: "float", Data: makeFloats(matSize, 0.08, 0.0)},
			{Name: "k_weight", CType: "float", Data: makeFloats(matSize, 0.08, 0.0)},
			{Name: "v_weight", CType: "float", Data: makeFloats(matSize, 0.08, 0.0)},
			{Name: "o_weight", CType: "float", Data: makeFloats(matSize, 0.08, 0.0)},
			{Name: "ffn_norm_weight", CType: "float", Data: makeFloats(dim, 0.05, 1.0)},
			{Name: "gate_weight", CType: "float", Data: makeFloats(matSize, 0.08, 0.0)},
			{Name: "up_weight", CType: "float", Data: makeFloats(matSize, 0.08, 0.0)},
			{Name: "down_weight", CType: "float", Data: makeFloats(matSize, 0.08, 0.0)},
			{Name: "k_cache", CType: "float", Data: make([]byte, seqSize*4)},
			{Name: "v_cache", CType: "float", Data: make([]byte, seqSize*4)},
			{Name: "output", CType: "float", Data: cudahostemu.Poison(seqSize * 4)},
		},
	})
	if err != nil {
		return nil, nil, fmt.Errorf("cudalayer: hostemu: %w", err)
	}

	var it *iket.Trace
	if useDeviceIKET {
		it, err = iket.Decode(res["prof"], iket.LaunchInfo{
			ContextID:  0,
			GridID:     1,
			KernelName: entry,
			Grid:       [3]int{1, 1, 1},
			Block:      [3]int{cfg.Threads, 1, 1},
			Names:      DecoderIKETEventNames(),
		})
		if err != nil {
			return nil, nil, fmt.Errorf("cudalayer: decode IKET trace: %w", err)
		}
	} else {
		rawTrace, err := cudaprofile.Decode(res["prof"])
		if err != nil {
			return nil, nil, fmt.Errorf("cudalayer: decode trace: %w", err)
		}
		it, err = iket.FromSpanTrace(
			rawTrace,
			entry,
			[3]int{1, 1, 1},
			[3]int{cfg.Threads, 1, 1},
			DecoderIKETEventNames(),
		)
		if err != nil {
			return nil, nil, fmt.Errorf("cudalayer: build IKET trace: %w", err)
		}
		regionsPerToken := len(DecoderIKETRegions())
		for i := range it.Launches[0].Ranges {
			tok := uint64(i / regionsPerToken)
			if err := it.SetRangePayload(0, i, iket.PayloadUI32, iket.Uint64Payload(tok)); err != nil {
				return nil, nil, err
			}
		}
		for i := range it.Launches[0].Markers {
			if err := it.SetMarkerPayload(0, i, iket.PayloadUI32, iket.Uint64Payload(uint64(i))); err != nil {
				return nil, nil, err
			}
		}
	}

	outBytes := res["output"]
	out := make([]float32, seqSize)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(outBytes[i*4:]))
	}
	return it, out, nil
}

// LaunchDecoderLayerIKET compiles and executes the instrumented decoder-layer
// kernel on dev for the given number of tokens, returning the decoded GPU IKET
// trace (with token_id payloads 0..tokens-1 recorded directly on the device)
// and output activations.
func LaunchDecoderLayerIKET(ctx context.Context, dev *cuda.Device, cfg ProjectionNormConfig, tokens int) (*iket.Trace, []float32, error) {
	return launchDecoderLayerWithPayloadExpr(ctx, dev, cfg, tokens, "((unsigned int)(tok))", true)
}

func launchDecoderLayerWithPayloadExpr(ctx context.Context, dev *cuda.Device, cfg ProjectionNormConfig, tokens int, payloadExpr string, useDeviceIKET bool) (*iket.Trace, []float32, error) {
	if err := cfg.Validate(); err != nil {
		return nil, nil, err
	}
	if tokens <= 0 || tokens > 256 {
		return nil, nil, ErrInvalidConfig
	}
	if dev == nil {
		return nil, nil, errors.New("cudalayer: nil CUDA device")
	}

	src, entry, err := InstrumentDecoderKernelSource(cfg)
	if err != nil {
		return nil, nil, err
	}
	if payloadExpr != "" {
		src = fmt.Sprintf("#define CUDALAYER_IKET_PAYLOAD_EXPR(tok) (%s)\n", payloadExpr) + src
	}
	if useDeviceIKET {
		src = "#define CUDALAYER_USE_IKET_DEVICE 1\n" + src
	}

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, nil, fmt.Errorf("cudalayer: query compute capability: %w", err)
	}
	arch := fmt.Sprintf("sm_%d%d", major, minor)
	if major >= 9 {
		arch += "a"
	}

	cm, err := nvrtcx.Compile(
		src,
		nvrtcx.WithContext(ctx),
		nvrtcx.WithName("iket_decoder_layer.cu"),
		nvrtcx.WithHeader("cudaprofile.cuh", cudaprofile.Header),
		nvrtcx.WithHeader("iket.cuh", iket.Header),
		nvrtcx.WithPhysicalArchTarget(arch),
		nvrtcx.WithStandard("c++17"),
	)
	if err != nil {
		return nil, nil, fmt.Errorf("cudalayer: compile for %s: %w", arch, err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		return nil, nil, fmt.Errorf("cudalayer: load module: %w", err)
	}
	defer func() { _ = mod.Close() }()

	fn, err := mod.Function(entry)
	if err != nil {
		return nil, nil, fmt.Errorf("cudalayer: lookup %s: %w", entry, err)
	}

	stream, err := dev.NewStream()
	if err != nil {
		return nil, nil, fmt.Errorf("cudalayer: create stream: %w", err)
	}
	defer func() { _ = stream.Close() }()

	var profBuf []byte
	if useDeviceIKET {
		profBuf, err = iket.NewBuffer(iket.Config{
			Grid:             [3]int{1, 1, 1},
			Block:            [3]int{cfg.Threads, 1, 1},
			MaxEventsPerWarp: max(256, tokens*32),
		})
	} else {
		profBuf, err = cudaprofile.NewBuffer(cudaprofile.Config{
			Rings:    48,
			Capacity: tokens * 16,
		})
	}
	if err != nil {
		return nil, nil, err
	}
	dProf, err := cudamem.Alloc[byte](dev, len(profBuf))
	if err != nil {
		return nil, nil, err
	}
	defer func() { _ = dProf.Free() }()
	if err := dProf.CopyFromHost(profBuf); err != nil {
		return nil, nil, err
	}

	dim := cfg.Dim
	matSize := dim * dim
	seqSize := tokens * dim

	allocFloatBuf := func(n int, scale, bias float32) (cudamem.Slice[float32], error) {
		host := make([]float32, n)
		for i := range host {
			host[i] = bias + scale*float32((i%13)-6)/6.0
		}
		d, err := cudamem.Alloc[float32](dev, n)
		if err != nil {
			return cudamem.Slice[float32]{}, err
		}
		if err := d.CopyFromHost(host); err != nil {
			_ = d.Free()
			return cudamem.Slice[float32]{}, err
		}
		return d, nil
	}

	var toFree []func()
	defer func() {
		for _, f := range toFree {
			f()
		}
	}()
	mustAlloc := func(n int, scale, bias float32) (uint64, error) {
		d, err := allocFloatBuf(n, scale, bias)
		if err != nil {
			return 0, err
		}
		toFree = append(toFree, func() { _ = d.Free() })
		return uint64(d.Ptr()), nil
	}

	pProf := uint64(dProf.Ptr())
	pInput, err := mustAlloc(seqSize, 0.25, 0.1)
	if err != nil {
		return nil, nil, err
	}
	pNormW, err := mustAlloc(dim, 0.05, 1.0)
	if err != nil {
		return nil, nil, err
	}
	pQW, err := mustAlloc(matSize, 0.08, 0.0)
	if err != nil {
		return nil, nil, err
	}
	pKW, err := mustAlloc(matSize, 0.08, 0.0)
	if err != nil {
		return nil, nil, err
	}
	pVW, err := mustAlloc(matSize, 0.08, 0.0)
	if err != nil {
		return nil, nil, err
	}
	pOW, err := mustAlloc(matSize, 0.08, 0.0)
	if err != nil {
		return nil, nil, err
	}
	pFFNNormW, err := mustAlloc(dim, 0.05, 1.0)
	if err != nil {
		return nil, nil, err
	}
	pGateW, err := mustAlloc(matSize, 0.08, 0.0)
	if err != nil {
		return nil, nil, err
	}
	pUpW, err := mustAlloc(matSize, 0.08, 0.0)
	if err != nil {
		return nil, nil, err
	}
	pDownW, err := mustAlloc(matSize, 0.08, 0.0)
	if err != nil {
		return nil, nil, err
	}
	pKCache, err := mustAlloc(seqSize, 0.0, 0.0)
	if err != nil {
		return nil, nil, err
	}
	pVCache, err := mustAlloc(seqSize, 0.0, 0.0)
	if err != nil {
		return nil, nil, err
	}
	dOutput, err := cudamem.Alloc[float32](dev, seqSize)
	if err != nil {
		return nil, nil, err
	}
	defer func() { _ = dOutput.Free() }()
	pOutput := uint64(dOutput.Ptr())

	nTok := int32(tokens)
	eps := cfg.Epsilon
	args := []unsafe.Pointer{
		unsafe.Pointer(&pProf),
		unsafe.Pointer(&pInput),
		unsafe.Pointer(&pNormW),
		unsafe.Pointer(&pQW),
		unsafe.Pointer(&pKW),
		unsafe.Pointer(&pVW),
		unsafe.Pointer(&pOW),
		unsafe.Pointer(&pFFNNormW),
		unsafe.Pointer(&pGateW),
		unsafe.Pointer(&pUpW),
		unsafe.Pointer(&pDownW),
		unsafe.Pointer(&pKCache),
		unsafe.Pointer(&pVCache),
		unsafe.Pointer(&pOutput),
		unsafe.Pointer(&nTok),
		unsafe.Pointer(&eps),
	}

	if err := stream.WithHandle(func(raw driver.Stream) error {
		return fn.Launch([3]uint32{1, 1, 1}, [3]uint32{uint32(cfg.Threads), 1, 1}, 0, raw, args)
	}); err != nil {
		return nil, nil, fmt.Errorf("cudalayer: launch %s: %w", entry, err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, nil, fmt.Errorf("cudalayer: synchronize: %w", err)
	}
	if err := dProf.CopyToHost(profBuf); err != nil {
		return nil, nil, err
	}
	out := make([]float32, seqSize)
	if err := dOutput.CopyToHost(out); err != nil {
		return nil, nil, err
	}

	var it *iket.Trace
	if useDeviceIKET {
		it, err = iket.Decode(profBuf, iket.LaunchInfo{
			ContextID:  0,
			GridID:     1,
			KernelName: entry,
			Grid:       [3]int{1, 1, 1},
			Block:      [3]int{cfg.Threads, 1, 1},
			Names:      DecoderIKETEventNames(),
		})
		if err != nil {
			return nil, nil, fmt.Errorf("cudalayer: decode IKET trace: %w", err)
		}
	} else {
		rawTrace, err := cudaprofile.Decode(profBuf)
		if err != nil {
			return nil, nil, fmt.Errorf("cudalayer: decode trace: %w", err)
		}
		it, err = iket.FromSpanTrace(
			rawTrace,
			entry,
			[3]int{1, 1, 1},
			[3]int{cfg.Threads, 1, 1},
			DecoderIKETEventNames(),
		)
		if err != nil {
			return nil, nil, fmt.Errorf("cudalayer: build IKET trace: %w", err)
		}

		regionsPerToken := len(DecoderIKETRegions())
		for i := range it.Launches[0].Ranges {
			tok := uint64(i / regionsPerToken)
			if err := it.SetRangePayload(0, i, iket.PayloadUI32, iket.Uint64Payload(tok)); err != nil {
				return nil, nil, err
			}
		}
		for i := range it.Launches[0].Markers {
			if err := it.SetMarkerPayload(0, i, iket.PayloadUI32, iket.Uint64Payload(uint64(i))); err != nil {
				return nil, nil, err
			}
		}
	}
	if it.ResolveTimerResolutionNs() == 0 {
		it.TimerResolutionNs = iket.DefaultGlobalTimerToleranceNs
	}

	return it, out, nil
}
