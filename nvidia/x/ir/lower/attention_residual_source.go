package lower

import (
	"crypto/sha256"
	"errors"
	"fmt"
	attn "github.com/tmc/lib/nvidia/x/nn/attn"
	"reflect"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

// AttentionResidualConfig specifies contiguous FP32 candidates [C,R,D], actual
// normalization multipliers g[D], and pseudo-query weights w[D]. Candidates
// include the current partial block last. The finite implementation admits
// 1<=C<=8, 1<=R<=4, 1<=D<=129 and positive finite epsilon. FP32 accumulation
// uses 32-thread reductions, increasing candidate order and no contraction.
// A sole candidate preserves its raw FP32 bits; additive multi-candidate mixing
// may change zero signs. Subnormals are not flushed; nonfinite intermediates
// produce a resident diagnostic instead of an admitted output.
type AttentionResidualConfig struct {
	Candidates, Rows, Width int
	Epsilon                 float32
}

func (c AttentionResidualConfig) validate() error {
	if c.Candidates < 1 || c.Candidates > 8 || c.Rows < 1 || c.Rows > 4 || c.Width < 1 || c.Width > 129 || !attentionResidualFinite(c.Epsilon) || c.Epsilon <= 0 {
		return errors.New("cudafuse: unsupported attention residual extent or epsilon")
	}
	return nil
}

// AttentionResidualPath selects four composed kernels or one bounded fused
// kernel. Both use one ordinary, independently synchronized CTA per row.
type AttentionResidualPath int

const (
	AttentionResidualComposed AttentionResidualPath = iota + 1
	AttentionResidualFused
)

func attentionResidualHeader(full string) (string, error) {
	const anchor = "// Block-level cooperative 2D"
	if strings.Count(full, anchor) != 1 || strings.Count(full, "#endif") != 1 || !strings.Contains(full, "#ifndef CUDABLOCK_CUH") || !strings.Contains(full, "#define CUDABLOCK_CUH") {
		return "", errors.New("cudafuse: unsupported collective header form")
	}
	h := full[:strings.Index(full, anchor)]
	for _, include := range []string{"#include <cuda_fp16.h>", "#include <cuda_bf16.h>"} {
		if strings.Count(h, include) != 1 {
			return "", errors.New("cudafuse: collective include form changed")
		}
		h = strings.Replace(h, include, "", 1)
	}
	if strings.Contains(h, "#include") || strings.Contains(h, "#endif") || !strings.Contains(h, "T block_reduce_sum(T val, T* shared_scratch)") || !strings.Contains(h, "T block_reduce_max(T val, T* shared_scratch)") {
		return "", errors.New("cudafuse: incomplete collective fragment")
	}
	return h + "\n#endif // CUDABLOCK_CUH\n", nil
}

func attentionResidualDigest(s string) string { return fmt.Sprintf("%x", sha256.Sum256([]byte(s))) }

// AttentionResidualSchema defines seven naturally aligned pointer argument
// slots. FP32 data pointers need only four-byte alignment, independently of
// the eight-byte host ABI slots. Shapes and epsilon are source-specialized.
func AttentionResidualSchema() (cudakernel.Schema, error) {
	var p []cudakernel.Param
	for _, n := range []string{"values", "multiplier", "query", "scores", "probabilities", "temporary", "status"} {
		p = append(p, cudakernel.Param{Name: n, Type: "ptr", ByteWidth: 8, Alignment: 8, IsPointer: true})
	}
	return cudakernel.NewSchema(p...)
}

// AttentionResidualSource returns the source-specialized composed or fused
// ordinary CUDA entries. Resident validation and intermediate overflow status
// precede publication. The reused FP32 collective bodies are unchanged; unused
// half/BF16 and tile helpers are excluded by a checked private header trim.
func AttentionResidualSource(c AttentionResidualConfig, path AttentionResidualPath) ([]FusedKernel, error) {
	if err := c.validate(); err != nil {
		return nil, err
	}
	h, err := attentionResidualHeader(layout.Header)
	if err != nil {
		return nil, err
	}
	prefix := fmt.Sprintf("#define AR_C %d\n#define AR_R %d\n#define AR_D %d\n#define AR_EPS %.9ef\n#define AR_MUTANT 0\n", c.Candidates, c.Rows, c.Width, c.Epsilon)
	entries := []string{"ar_validate", "ar_score", "ar_softmax", "ar_contract"}
	if path == AttentionResidualFused {
		entries = []string{"ar_fused"}
	} else if path != AttentionResidualComposed {
		return nil, errors.New("cudafuse: invalid attention residual path")
	}
	var out []FusedKernel
	for _, entry := range entries {
		out = append(out, FusedKernel{Name: entry, Source: prefix + h + attentionResidualCUDA, Inputs: []string{"values", "multiplier", "query"}, Outputs: []string{"scores", "probabilities", "temporary", "status"}})
	}
	return out, nil
}

// CompileAttentionResidual performs offline NVRTC compilation only. All
// supplied source/header dependencies and conservative numerical flags are
// retained in each immutable artifact. It does not initialize the CUDA driver.
func CompileAttentionResidual(c AttentionResidualConfig, path AttentionResidualPath, major, minor int) ([]*cudakernel.Artifact, error) {
	sources, err := AttentionResidualSource(c, path)
	if err != nil {
		return nil, err
	}
	return compileAttentionResidualSources(sources, major, minor)
}

func compileAttentionResidualSources(sources []FusedKernel, major, minor int) ([]*cudakernel.Artifact, error) {
	h, err := attentionResidualHeader(layout.Header)
	if err != nil {
		return nil, err
	}
	schema, err := AttentionResidualSchema()
	if err != nil {
		return nil, err
	}
	var out []*cudakernel.Artifact
	for _, s := range sources {
		flags := []string{"--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"}
		opts := []nvrtc.Option{nvrtc.WithArch(major, minor), nvrtc.WithNoCache()}
		for _, f := range flags {
			opts = append(opts, nvrtc.WithFlag(f))
		}
		cm, err := nvrtc.Compile(s.Source, opts...)
		if err != nil {
			return nil, fmt.Errorf("cudafuse: compile attention residual %s: %w", s.Name, err)
		}
		a, err := cm.ToArtifact(s.Name, schema, fmt.Sprintf("compute_%d%d", major, minor))
		if err != nil {
			return nil, err
		}
		// ToArtifact does not retain compiler flags. These are the exact
		// required numerical flags supplied above, not an invented compiler
		// report. The real compiler key binds all effective flags and tools.
		spec := a.Spec()
		spec.CompilerOpts = append([]string(nil), flags...)
		spec.Toolchain = "nvrtc compiler-key=" + cm.Key()
		spec.Dependencies = append(spec.Dependencies, cudakernel.Dependency{Path: "attention_residual.cu", Digest: attentionResidualDigest(s.Source), Tracked: true}, cudakernel.Dependency{Path: "cudablock-owner.cuh", Digest: attentionResidualDigest(layout.Header), Tracked: true}, cudakernel.Dependency{Path: "cudablock-fp32.cuh", Digest: attentionResidualDigest(h), Tracked: true})
		if err := a.Validate(); err != nil {
			return nil, err
		}
		a, err = cudakernel.NewArtifactFromSpec(spec)
		if err != nil {
			return nil, err
		}
		out = append(out, a)
	}
	return out, nil
}

func attentionResidualArtifact(a *cudakernel.Artifact, s FusedKernel) (*cudakernel.Artifact, error) {
	if err := a.Validate(); err != nil {
		return nil, err
	}
	schema, err := AttentionResidualSchema()
	if err != nil {
		return nil, err
	}
	if a.EntryPoint() != s.Name || !reflect.DeepEqual(a.Schema(), schema) || a.Kind() != cudakernel.KindPTX && a.Kind() != cudakernel.KindCUBIN {
		return nil, errors.New("cudafuse: attention residual artifact ABI differs")
	}
	h, err := attentionResidualHeader(layout.Header)
	if err != nil {
		return nil, err
	}
	for p, want := range map[string]string{"attention_residual.cu": attentionResidualDigest(s.Source), "cudablock-owner.cuh": attentionResidualDigest(layout.Header), "cudablock-fp32.cuh": attentionResidualDigest(h)} {
		count := 0
		for _, d := range a.Dependencies() {
			if d.Path == p {
				count++
				if !d.Tracked || d.ErrorMsg != "" || d.Digest != want {
					return nil, errors.New("cudafuse: attention residual source binding differs")
				}
			}
		}
		if count != 1 {
			return nil, errors.New("cudafuse: missing or duplicate attention residual dependency")
		}
	}
	for _, flag := range []string{"--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"} {
		count := 0
		for _, v := range a.CompilerOptions() {
			key := strings.Split(strings.TrimPrefix(flag, "--"), "=")[0]
			if strings.Contains(v, key) && v != flag {
				return nil, errors.New("cudafuse: contradictory numerical compiler identity")
			}
			if v == flag {
				count++
			}
			if strings.Contains(v, "use_fast_math") {
				return nil, errors.New("cudafuse: unsupported fast math")
			}
		}
		if count != 1 {
			return nil, errors.New("cudafuse: missing numerical compiler identity")
		}
	}
	owned := *a
	return &owned, nil
}

const attentionResidualCUDA = attn.AttentionResidualCUDA
