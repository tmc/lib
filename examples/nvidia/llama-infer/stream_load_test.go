package main

import (
	"errors"
	"strings"
	"testing"
)

const (
	streamLoadAsm  = `ld.global.nc.L1::no_allocate.v4.u16`
	streamLoadCall = `ushort4 wb = ldg_stream_bf16x4(&w_row4[i]);`
)

// checkStreamLoads reports whether LinearGEMVBF16 in src reads its weights
// through ldg_stream_bf16x4 and whether that helper loads with
// L1::no_allocate. Without it the lm_head weight stream evicts the logits
// before the argmax reads them.
func checkStreamLoads(src string) error {
	helper, ok := cudaFunc(src, "__device__ __forceinline__ ushort4 ldg_stream_bf16x4(")
	if !ok {
		return errors.New("ldg_stream_bf16x4 not found")
	}
	if !strings.Contains(helper, streamLoadAsm) {
		return errors.New("ldg_stream_bf16x4 does not load with " + streamLoadAsm)
	}
	gemv, ok := cudaFunc(src, `extern "C" __global__ void LinearGEMVBF16(`)
	if !ok {
		return errors.New("LinearGEMVBF16 not found")
	}
	if !strings.Contains(gemv, streamLoadCall) {
		return errors.New("LinearGEMVBF16 does not load weights with ldg_stream_bf16x4")
	}
	return nil
}

// cudaFunc returns the text of the function whose declaration starts with
// decl, through the brace that closes its body.
func cudaFunc(src, decl string) (string, bool) {
	i := strings.Index(src, decl)
	if i < 0 {
		return "", false
	}
	open := strings.IndexByte(src[i:], '{')
	if open < 0 {
		return "", false
	}
	depth := 0
	for j := i + open; j < len(src); j++ {
		switch src[j] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return src[i : j+1], true
			}
		}
	}
	return "", false
}

func TestLinearGEMVBF16StreamsWeights(t *testing.T) {
	if err := checkStreamLoads(forwardBF16CUDA); err != nil {
		t.Error(err)
	}
}

// TestLinearGEMVBF16StreamsWeightsMutants checks that checkStreamLoads
// rejects each way of losing the streaming load.
func TestLinearGEMVBF16StreamsWeightsMutants(t *testing.T) {
	for _, tt := range []struct {
		name     string
		old, new string
	}{
		{"drop no_allocate", streamLoadAsm, `ld.global.nc.v4.u16`},
		{"plain load", streamLoadCall, `ushort4 wb = w_row4[i];`},
		{"rename helper", "ldg_stream_bf16x4(const", "ldg_bf16x4(const"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if n := strings.Count(forwardBF16CUDA, tt.old); n != 1 {
				t.Fatalf("%q occurs %d times in forward_bf16.cu, want 1", tt.old, n)
			}
			src := strings.Replace(forwardBF16CUDA, tt.old, tt.new, 1)
			if err := checkStreamLoads(src); err == nil {
				t.Errorf("checkStreamLoads accepted the mutant")
			}
		})
	}
}
