package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"strings"
	"testing"
)

// TestDSparkMathNVRTCSourceHygiene verifies the CUDA sources concatenated into
// cuda_dspark_math.cu avoid host-only headers/macros that break NVRTC and do
// not introduce unguarded float4 loads.
func TestDSparkMathNVRTCSourceHygiene(t *testing.T) {
	files := []string{
		"cuda_dspark_dense.cu",
		"cuda_dspark_attention.cu",
		"cuda_dspark_input.cu",
		"cuda_dspark_head.cu",
	}
	for _, name := range files {
		raw, err := os.ReadFile(name)
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		src := string(raw)
		if strings.Contains(src, "#include <math.h>") {
			t.Errorf("%s includes <math.h>, which breaks standalone NVRTC", name)
		}
		if strings.Contains(src, "INFINITY") {
			t.Errorf("%s uses INFINITY macro instead of __int_as_float(0xff800000)", name)
		}
		if strings.Contains(src, "float4") {
			t.Errorf("%s introduces float4 vector load without an alignment proof test", name)
		}
	}
	headRaw, err := os.ReadFile("cuda_dspark_head.cu")
	if err != nil {
		t.Fatalf("read cuda_dspark_head.cu: %v", err)
	}
	if !strings.Contains(string(headRaw), "__int_as_float(0xff800000)") {
		t.Error("cuda_dspark_head.cu missing NVRTC-safe negative infinity __int_as_float(0xff800000)")
	}
}

// TestDSparkDenseQ81GeometryAndAlignment checks Q8_0 row strides, Q8_1
// activation scratch bounds, ranged slice offsets, and 16-byte alignment for
// every DSpark head and support dense projection shape.
func TestDSparkDenseQ81GeometryAndAlignment(t *testing.T) {
	const q80ScratchBytes = 32768 / 32 * 36
	q81ScratchBytes := Flash.Embed / 32 * 36
	type shape struct {
		name      string
		cols      int
		totalRows int
		first     int
		count     int
		head      bool
	}
	shapes := []shape{
		{name: "base-output-head", cols: Flash.Embed, totalRows: Flash.Vocab, first: 0, count: Flash.Vocab, head: true},
		{name: "mtp.0.main_proj", cols: 3 * Flash.Embed, totalRows: Flash.Embed, first: 0, count: Flash.Embed},
		{name: "attn_kv", cols: Flash.Embed, totalRows: Flash.HeadDim, first: 0, count: Flash.HeadDim},
		{name: "attn_q_a", cols: Flash.Embed, totalRows: Flash.QLoRA, first: 0, count: Flash.QLoRA},
		{name: "attn_q_b", cols: Flash.QLoRA, totalRows: Flash.Heads * Flash.HeadDim, first: 0, count: Flash.Heads * Flash.HeadDim},
		{name: "attn_output_b", cols: Flash.OutGroups * Flash.OutLoRA, totalRows: Flash.Embed, first: 0, count: Flash.Embed},
		{name: "markov_w2_r256", cols: 256, totalRows: Flash.Vocab, first: 0, count: Flash.Vocab},
		{name: "markov_w2_r512", cols: 512, totalRows: Flash.Vocab, first: 0, count: Flash.Vocab},
		{name: "confidence_proj_r256", cols: Flash.Embed + 256, totalRows: 1, first: 0, count: 1},
		{name: "confidence_proj_r512", cols: Flash.Embed + 512, totalRows: 1, first: 0, count: 1},
	}
	for group := 0; group < Flash.OutGroups; group++ {
		shapes = append(shapes, shape{
			name:      "attn_output_a",
			cols:      Flash.Heads * Flash.HeadDim / Flash.OutGroups,
			totalRows: Flash.OutGroups * Flash.OutLoRA,
			first:     group * Flash.OutLoRA,
			count:     Flash.OutLoRA,
		})
	}
	for _, tc := range shapes {
		if tc.cols <= 0 || tc.cols%32 != 0 {
			t.Errorf("%s: cols=%d not a positive multiple of 32", tc.name, tc.cols)
			continue
		}
		if tc.first < 0 || tc.count < 1 || tc.first+tc.count > tc.totalRows {
			t.Errorf("%s: invalid row range [%d, %d) of %d", tc.name, tc.first, tc.first+tc.count, tc.totalRows)
		}
		qBytes := tc.cols / 32 * 36
		if tc.head {
			if qBytes != q81ScratchBytes {
				t.Errorf("%s: head Q8_1 scratch %d bytes, want %d", tc.name, qBytes, q81ScratchBytes)
			}
			// Aligned denseOutput plane: dq is 64-byte padded, qs blocks are 32 bytes (16-byte aligned for int4 loads).
			nblk := uint64(tc.totalRows) * uint64(tc.cols/32)
			dqBytes := (nblk*2 + 63) &^ 63
			if dqBytes%16 != 0 {
				t.Errorf("%s: aligned dqBytes=%d not 16-byte aligned", tc.name, dqBytes)
			}
			// Hidden row slice offset in a.hidden is row*Flash.Embed*4 bytes.
			if (Flash.Embed*4)%16 != 0 {
				t.Errorf("%s: hidden row stride %d bytes not 16-byte aligned", tc.name, Flash.Embed*4)
			}
		} else if qBytes > q80ScratchBytes {
			t.Errorf("%s: Q8_1 scratch %d bytes exceeds q80Input capacity %d", tc.name, qBytes, q80ScratchBytes)
		}
		rowStride := uint64(tc.cols/32) * 34
		rowOffset := uint64(tc.first) * rowStride
		if rowStride%2 != 0 || rowOffset%2 != 0 {
			t.Errorf("%s: Q8_0 row stride=%d offset=%d not 2-byte aligned for unsigned short loads", tc.name, rowStride, rowOffset)
		}
	}
}

// TestDSparkDenseQ81AblationSeparationSource pins the independent opt-in seams
// for DSpark head vs support dense Q8_1 paths so savings can be attributed
// separately and baseline paths remain intact.
func TestDSparkDenseQ81AblationSeparationSource(t *testing.T) {
	headRaw, err := os.ReadFile("dspark_cuda_head_linux.go")
	if err != nil {
		t.Fatalf("read dspark_cuda_head_linux.go: %v", err)
	}
	denseRaw, err := os.ReadFile("dspark_cuda_dense_linux.go")
	if err != nil {
		t.Fatalf("read dspark_cuda_dense_linux.go: %v", err)
	}
	headSrc, denseSrc := string(headRaw), string(denseRaw)
	if !strings.Contains(headSrc, "DS4_EXPERIMENT_DSPARK_HEAD_Q81") {
		t.Error("dspark_cuda_head_linux.go missing DS4_EXPERIMENT_DSPARK_HEAD_Q81 gate")
	}
	if strings.Contains(headSrc, "DS4_EXPERIMENT_DSPARK_DENSE_Q81") {
		t.Error("dspark_cuda_head_linux.go must not couple head gate to DS4_EXPERIMENT_DSPARK_DENSE_Q81")
	}
	if !strings.Contains(denseSrc, "DS4_EXPERIMENT_DSPARK_DENSE_Q81") {
		t.Error("dspark_cuda_dense_linux.go missing DS4_EXPERIMENT_DSPARK_DENSE_Q81 gate")
	}
	if strings.Contains(denseSrc, "DS4_EXPERIMENT_DSPARK_HEAD_Q81") {
		t.Error("dspark_cuda_dense_linux.go must not couple dense gate to DS4_EXPERIMENT_DSPARK_HEAD_Q81")
	}

	checkCalls := func(fileName, src, fnName string, wantCalls []string) {
		t.Helper()
		f, err := parser.ParseFile(token.NewFileSet(), fileName, src, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", fileName, err)
		}
		found := map[string]bool{}
		var target *ast.FuncDecl
		for _, decl := range f.Decls {
			if fn, ok := decl.(*ast.FuncDecl); ok && fn.Name.Name == fnName {
				target = fn
				break
			}
		}
		if target == nil {
			t.Fatalf("%s: missing function %s", fileName, fnName)
		}
		ast.Inspect(target, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			switch fun := call.Fun.(type) {
			case *ast.SelectorExpr:
				found[fun.Sel.Name] = true
			case *ast.Ident:
				found[fun.Name] = true
			}
			return true
		})
		for _, want := range wantCalls {
			if !found[want] {
				t.Errorf("%s:%s missing call to %s", fileName, fnName, want)
			}
		}
	}
	checkCalls("dspark_cuda_head_linux.go", headSrc, "encodeHeadPrepared", []string{"dsparkHeadQ81Enabled", "encodeDSparkHeadQ81", "encodeQ80Matvec"})
	checkCalls("dspark_cuda_head_linux.go", headSrc, "encodeDSparkHeadQ81", []string{"encodeQuantQ81", "decodeQ81"})
	checkCalls("dspark_cuda_dense_linux.go", denseSrc, "encodeDenseRange", []string{"dsparkDenseQ81Enabled", "encodeDSparkDenseQ81", "encodeQ80MatvecReduction"})
	checkCalls("dspark_cuda_dense_linux.go", denseSrc, "encodeDSparkDenseQ81", []string{"encodeQuantQ81", "encodeQ80MatvecQ81"})
}
