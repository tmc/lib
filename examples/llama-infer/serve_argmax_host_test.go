//go:build !tpu

package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// These tests compile the actual per-thread scan cut from ServeArgmax.
// A host reduction combines candidates by value and lowest index. CUDA
// shuffles, block reduction, compiler behavior and device execution are
// not emulated or qualified here. The Go reference alone is not a kernel
// test; native qualification remains a separate gate.
const serveArgmaxHostPrelude = `
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <vector>
#define SERVE_IKET_SUB_BEGIN(id)
#define SERVE_IKET_SUB_END()
#define SERVE_PDL_WAIT()
#define SERVE_PDL_LAUNCH_DEPENDENTS()
#define SERVE_RESTRICT __restrict__
#define SERVE_LDG(p) __ldg(p)
struct alignas(16) float4 { float x, y, z, w; };
struct dim { int x; };
struct candidate { float value; int index; };
static candidate scan(const float* logits, const float* w_scale, int vocab, int r, int thread) {
    dim threadIdx{thread}, blockDim{1024};
`
const serveArgmaxHostMain = `
    return {best, index};
}
template <typename T> static void readAll(T* p, size_t n) {
    if (fread(p, sizeof(T), n, stdin) != n) { fprintf(stderr, "short input\n"); exit(2); }
}
int main() {
    int32_t hdr[5]; readAll(hdr,5);
    int rows=hdr[0], vocab=hdr[1], ro=hdr[2], so=hdr[3];
    if (rows<=0 || vocab<=0 || ro<0 || ro>3 || so<0 || so>3) return 2;
    std::vector<float4> ls(((size_t)rows*vocab+ro+3)/4), ss(((size_t)vocab+so+3)/4);
    float* logits=reinterpret_cast<float*>(ls.data())+ro;
    float* scales=reinterpret_cast<float*>(ss.data())+so;
    readAll(logits,(size_t)rows*vocab); readAll(scales,vocab);
    if (((uintptr_t)ls.data()&15) || ((uintptr_t)ss.data()&15)) return 2;
    for (int r=0;r<rows;r++) {
        candidate best{-3.402823466e+38f,INT_MAX};
        for (int t=0;t<1024;t++) {
            candidate v=scan(logits,hdr[4]?scales:nullptr,vocab,r,t);
            if (v.value>best.value || (v.value==best.value && v.index<best.index)) best=v;
        }
        int32_t token=best.index==INT_MAX?0:best.index;
        fwrite(&token,sizeof(token),1,stdout);
    }
}
`

func serveArgmaxSourceScan(t *testing.T) string {
	t.Helper()
	src, err := os.ReadFile("serve.cu")
	if err != nil {
		t.Fatal(err)
	}
	kernel, err := cutCUDAFunc(string(src), `extern "C" __global__ void ServeArgmax(`)
	if err != nil {
		t.Fatal(err)
	}
	const start = "    const float* row = logits"
	const end = " SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_ARGMAX_WARP_BLOCK_REDUCE)"
	if strings.Count(kernel, start) != 1 || strings.Count(kernel, end) != 1 {
		t.Fatal("ServeArgmax scan boundaries are not unique")
	}
	a, b := strings.Index(kernel, start), strings.Index(kernel, end)
	if b <= a {
		t.Fatal("ServeArgmax scan boundaries are inverted")
	}
	return kernel[a:b]
}

func buildServeArgmaxHost(t *testing.T, scan string) string {
	t.Helper()
	cxx, err := exec.LookPath("clang++")
	if err != nil {
		cxx, err = exec.LookPath("g++")
	}
	if err != nil {
		t.Skip("no C++ compiler; source-scan host emulation skipped")
	}
	dir := t.TempDir()
	src, bin := filepath.Join(dir, "argmax.cc"), filepath.Join(dir, "argmax")
	if err := os.WriteFile(src, []byte(serveArgmaxHostPrelude+scan+serveArgmaxHostMain), 0o644); err != nil {
		t.Fatal(err)
	}
	// float4 aliases the float buffer as in CUDA. Disable the host compiler's
	// strict-aliasing assumptions without enabling fast math.
	out, err := exec.Command(cxx, "-std=c++17", "-O1", "-fno-strict-aliasing", "-ffp-contract=off", "-o", bin, src).CombinedOutput()
	if err != nil {
		t.Fatalf("compile argmax source scan for host: %v\n%s", err, out)
	}
	return bin
}

func runServeArgmaxHost(t *testing.T, bin string, logits, scales []float32, vocab, rowOffset, scaleOffset int) []int32 {
	t.Helper()
	rows := len(logits) / vocab
	var scaled int32
	if scales != nil {
		scaled = 1
	} else {
		scales = make([]float32, vocab)
	}
	var input bytes.Buffer
	for _, v := range []any{[]int32{int32(rows), int32(vocab), int32(rowOffset), int32(scaleOffset), scaled}, logits, scales} {
		if err := binary.Write(&input, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
	}
	cmd := exec.Command(bin)
	cmd.Stdin = &input
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("run argmax source scan: %v\n%s", err, stderr.String())
	}
	if len(out) != rows*4 {
		t.Fatalf("source scan wrote %d bytes, want %d", len(out), rows*4)
	}
	got := make([]int32, rows)
	if err := binary.Read(bytes.NewReader(out), binary.LittleEndian, got); err != nil {
		t.Fatal(err)
	}
	return got
}

func TestServeArgmaxHostScan(t *testing.T) {
	bin := buildServeArgmaxHost(t, serveArgmaxSourceScan(t))
	for _, vocab := range []int{255, 256, 257, 4099, 4100, 50257, 50260, 128256} {
		logits, scales, _, _ := serveArgmaxEdges(vocab)
		if vocab == 128256 {
			logits, scales = serveArgmaxNormal(vocab)
		}
		for _, ro := range []int{0, 1} {
			for _, so := range []int{0, 1} {
				for _, ws := range [][]float32{nil, scales} {
					t.Run(fmt.Sprintf("vocab%d/row%d/scale%d/scaled%t", vocab, ro, so, ws != nil), func(t *testing.T) {
						want := serveArgmaxReference(logits, ws, vocab)
						got := runServeArgmaxHost(t, bin, logits, ws, vocab, ro, so)
						if !slices.Equal(got, want) {
							t.Fatalf("source scan = %v, reference = %v", got, want)
						}
					})
				}
			}
		}
	}
}

func TestServeArgmaxHostScanMutants(t *testing.T) {
	scan := serveArgmaxSourceScan(t)
	for _, test := range []struct {
		name, old, new string
		vocab          int
	}{
		{"drop-vector-scale", "if (w_scale) {", "if (false) {", 50260},
		{"drop-scalar-scale", "if (w_scale) v *= w_scale[i];", "", 50257},
		{"drop-fourth-component", "j < 4", "j < 3", 50260},
		{"drop-last-vector", "i < vocab / 4", "i < vocab / 4 - 1", 50260},
		{"drop-last-scalar", "i < vocab;", "i < vocab - 1;", 50257},
		{"last-scalar-tie", "v == best && i < index", "v == best && i > index", 50257},
		{"last-vector-tie", "values[j] == best && c < index", "values[j] == best && c > index", 50260},
		{"wrong-scale-component", "v.w *= w.w", "v.w *= w.z", 128256},
	} {
		t.Run(test.name, func(t *testing.T) {
			if strings.Count(scan, test.old) != 1 {
				t.Fatalf("mutation target %q is not unique", test.old)
			}
			bin := buildServeArgmaxHost(t, strings.Replace(scan, test.old, test.new, 1))
			logits, scales, _, _ := serveArgmaxEdges(test.vocab)
			if test.vocab == 128256 {
				logits, scales = serveArgmaxNormal(test.vocab)
			}
			want := serveArgmaxReference(logits, scales, test.vocab)
			if got := runServeArgmaxHost(t, bin, logits, scales, test.vocab, 0, 0); slices.Equal(got, want) {
				t.Fatalf("source-scan mutant survived: %v", got)
			}
		})
	}
}

// Once a winner is selected the scalar tie clause is redundant because
// each thread scans ascending columns. It also handles an unset index
// whose initial best is already the lowest finite float32 value.
func TestServeArgmaxHostScanLowestFinite(t *testing.T) {
	const vocab = 4099
	logits := make([]float32, vocab)
	for i := range logits {
		logits[i] = float32(math.Inf(-1))
	}
	logits[vocab-1] = -math.MaxFloat32
	scan := serveArgmaxSourceScan(t)
	bin := buildServeArgmaxHost(t, scan)
	want := serveArgmaxReference(logits, nil, vocab)
	if got := runServeArgmaxHost(t, bin, logits, nil, vocab, 0, 0); !slices.Equal(got, want) {
		t.Fatalf("lowest finite source scan = %v, reference = %v", got, want)
	}
	const old = "v > best || (v == best && i < index)"
	if strings.Count(scan, old) != 1 {
		t.Fatal("scalar tie target is not unique")
	}
	mutant := buildServeArgmaxHost(t, strings.Replace(scan, old, "v > best", 1))
	if got := runServeArgmaxHost(t, mutant, logits, nil, vocab, 0, 0); slices.Equal(got, want) {
		t.Fatalf("dropped scalar sentinel clause survived: %v", got)
	}
}
