//go:build !tpu

package main

import (
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// servePDLDefines are the preprocessor definitions of the serve.pdl build.
var servePDLDefines = []string{"CUDAPROFILE_DISABLE=1", servePDLDefine, "__CUDA_ARCH__=900"}

// serveEntryRE matches each kernel entry point in preprocessed serve.cu.
var serveEntryRE = regexp.MustCompile(`extern "C" __global__ void (?:__launch_bounds__\([\d, ]+\)\s*)?(\w+)\s*\(`)

// deriveServeKernelEffects reads, from preprocessed serve.cu source, how
// each kernel accesses its parameters, and which kernels wait. It is a
// source reading, not a compilation:
//   - A const pointer is read and any other pointer read and written.
//   - A const pointer is non-coherent if it is __restrict__ or its kernel
//     uses __ldg, since either lets the compiler issue ld.global.nc.
//   - A pointer is accessed after the wait unless it, or a local declared
//     from it, is indexed before griddepcontrol.wait. Address arithmetic
//     and prefetches before the wait access nothing.
func deriveServeKernelEffects(t *testing.T, src string) (map[string][]serveParamEffect, map[string]bool) {
	t.Helper()
	effects, waits := map[string][]serveParamEffect{}, map[string]bool{}
	for _, m := range serveEntryRE.FindAllStringSubmatchIndex(src, -1) {
		name := src[m[2]:m[3]]
		end := strings.Index(src[m[1]:], ")")
		if end < 0 {
			t.Fatalf("%s: unterminated parameter list", name)
		}
		body := serveCUFunction(t, src, servePDLBody(name))
		wait := strings.Index(body, "griddepcontrol.wait")
		waits[name] = wait >= 0
		pre := body
		if wait >= 0 {
			pre = body[:wait]
		}
		var list []serveParamEffect
		for _, p := range strings.Split(src[m[1]:m[1]+end], ",") {
			p = strings.TrimSpace(p)
			words := regexp.MustCompile(`\w+`).FindAllString(p, -1)
			if !strings.Contains(p, "*") {
				list = append(list, serveParamEffect{})
				continue
			}
			e := serveParamEffect{access: sRW, afterWait: waits[name] && !indexedBefore(pre, words[len(words)-1])}
			if strings.HasPrefix(p, "const ") {
				e.access = sR
				e.nonCoherent = strings.Contains(p, "__restrict__") || strings.Contains(body, "__ldg(")
			}
			list = append(list, e)
		}
		effects[name] = list
	}
	return effects, waits
}

// indexedBefore reports whether pre indexes param, or a local declared
// from it, as in "x[i]" or "const float* row = x + n; row[i]".
func indexedBefore(pre, param string) bool {
	names := []string{param}
	decl := regexp.MustCompile(`(\w+)\s*=([^;=][^;]*);`)
	for _, m := range decl.FindAllStringSubmatch(pre, -1) {
		for _, n := range names {
			if regexp.MustCompile(`\b` + n + `\b`).MatchString(m[2]) {
				names = append(names, m[1])
				break
			}
		}
	}
	for _, n := range names {
		if regexp.MustCompile(`\b` + n + `\s*\[`).MatchString(pre) {
			return true
		}
	}
	return false
}

// TestServeKernelEffects checks serveKernelEffects against serve.cu in the
// serve.pdl build, and that the kernels that wait are servePDLKernels.
func TestServeKernelEffects(t *testing.T) {
	got, waits := deriveServeKernelEffects(t, preprocessServeCU(t, servePDLDefines...))
	if !maps.EqualFunc(got, serveKernelEffects, slices.Equal) {
		t.Errorf("serveKernelEffects differs from serve.cu; want\n%s", formatServeKernelEffects(got))
	}
	var waiting []string
	for name, w := range waits {
		if w {
			waiting = append(waiting, name)
		}
	}
	slices.Sort(waiting)
	if want := slices.Sorted(slices.Values(servePDLKernels)); !slices.Equal(waiting, want) {
		t.Errorf("kernels that wait: %v, want servePDLKernels %v", waiting, want)
	}
}

func formatServeKernelEffects(effects map[string][]serveParamEffect) string {
	var b strings.Builder
	b.WriteString("var serveKernelEffects = map[string][]serveParamEffect{\n")
	for _, name := range slices.Sorted(maps.Keys(effects)) {
		fmt.Fprintf(&b, "\t%q: {", name)
		for i, e := range effects[name] {
			if i > 0 {
				b.WriteString(", ")
			}
			switch e.access {
			case mega.AccessNone:
				b.WriteString("{}")
			case sR:
				fmt.Fprintf(&b, "{sR, %v, %v}", e.afterWait, e.nonCoherent)
			default:
				fmt.Fprintf(&b, "{sRW, %v, %v}", e.afterWait, e.nonCoherent)
			}
		}
		b.WriteString("},\n")
	}
	b.WriteString("}\n")
	return b.String()
}

// serveBuffer is a device buffer for a host-only trace: an address, a size
// and an allocation of its own.
type serveBuffer struct {
	ptr   driver.DevicePtr
	bytes uintptr
}

func (b serveBuffer) Ptr() driver.DevicePtr { return b.ptr }
func (b serveBuffer) Len() int              { return int(b.bytes) }
func (b serveBuffer) SizeBytes() uintptr    { return b.bytes }
func (b serveBuffer) Allocation() (driver.DevicePtr, uint64) {
	return b.ptr, uint64(b.bytes)
}

// traceServeLayer records, as serveStep.ops launches them, the kernels of
// a bf16 step through one layer and the head, programmatic as serve.pdl
// launches them. Device addresses are made up; each buffer is its own
// allocation, and weights are raw pointers as the step passes them.
func traceServeLayer() *serveTrace {
	var next driver.DevicePtr = 0x100000
	buf := func() serveBuffer { next += 0x100000; return serveBuffer{next, 0x10000} }
	embed, tokens, x, normX, qkv, invFreq, slots, pos := buf(), buf(), buf(), buf(), buf(), buf(), buf(), buf()
	kCache, vCache, single, attn, partial, gu, act, logits, outIdx, outTokens := buf(), buf(), buf(), buf(), buf(), buf(), buf(), buf(), buf(), buf()
	weight := func() driver.DevicePtr { next += 0x100000; return next }
	inNorm, qNorm, kNorm, wqkv, wo, postNorm, wgu, wdown, norm, lmHead := weight(), weight(), weight(), weight(), weight(), weight(), weight(), weight(), weight(), weight()
	var noRows serveBuffer

	t := &serveTrace{}
	k := func(name string, args ...any) { t.kernel(name, slices.Contains(servePDLKernels, name), args) }
	i32, f32 := int32(0), float32(0)
	k("ServeEmbed", embed, tokens, x, i32)
	k("ServeRMSNorm", x, noRows, inNorm, normX, i32, f32)
	t.gemm(normX.ptr, wqkv, qkv.ptr, false)
	k("ServeRoPEStore", qkv, invFreq, slots, pos, driver.DevicePtr(0), driver.DevicePtr(0), qNorm, kNorm, driver.DevicePtr(0), f32, kCache, vCache, i32, i32, i32, i32, i32, i32)
	k("ServeAttention4", qkv, kCache, vCache, single, slots, pos, attn, partial, i32, i32, i32, i32, i32, i32, f32, driver.DevicePtr(0), driver.DevicePtr(0), driver.DevicePtr(0), i32)
	k("ServeAttentionCombine", partial, single, attn, i32, i32, i32, i32)
	t.gemm(attn.ptr, wo, x.ptr, true)
	k("ServeRMSNorm", x, noRows, postNorm, normX, i32, f32)
	t.gemm(normX.ptr, wgu, gu.ptr, false)
	k("ServeSwiGLU", gu, act, i32)
	t.gemm(act.ptr, wdown, x.ptr, true)
	k("ServeRMSNorm", x, outIdx, norm, normX, i32, f32)
	t.gemm(normX.ptr, lmHead, logits.ptr, false)
	k("ServeArgmax", logits, driver.DevicePtr(0), outTokens, i32)
	return t
}

// TestServeTraceHazards is the positive control for the serve.pdl check.
// The serve.pdl build before lane 12 dropped its read-only promises, with
// __restrict__ and __ldg left in, is the same build with the PDL branch of
// SERVE_RESTRICT and SERVE_LDG spelled as in the default one. Through
// one layer, CheckStream must find hazards in it and none in the build
// today.
func TestServeTraceHazards(t *testing.T) {
	const fixed = "#define SERVE_RESTRICT\n#define SERVE_LDG(p) (*(p))\n"
	if strings.Count(serveKernelsCUDA, fixed) != 1 {
		t.Fatalf("serve.cu does not define SERVE_RESTRICT and SERVE_LDG once as %q", fixed)
	}
	prefix := strings.Replace(serveKernelsCUDA, fixed, "#define SERVE_RESTRICT __restrict__\n#define SERVE_LDG(p) __ldg(p)\n", 1)
	before, _ := deriveServeKernelEffects(t, preprocessCU(t, prefix, servePDLDefines...))

	trace := traceServeLayer()
	if err := trace.check(); err != nil {
		t.Errorf("serve.pdl: %v", err)
	}

	saved := serveKernelEffects
	defer func() { serveKernelEffects = saved }()
	serveKernelEffects = before
	launches := trace.stream()
	hazards := mega.CheckStream(launches)
	readers := map[string]bool{}
	for _, h := range hazards {
		if !strings.Contains(h.Reason, "non-coherent path") {
			t.Errorf("before lane 12: %s, want only non-coherent reads", h)
		}
		readers[launches[h.Earlier].Name+" -> "+launches[h.Later].Name] = true
	}
	// The attention kernel reads qkv as RoPE leaves it, and RMSNorm reads
	// the residual the embedding and down projection write.
	for _, want := range []string{"ServeRoPEStore -> ServeAttention4", "ServeEmbed -> ServeRMSNorm", "cublaslt_gemm -> ServeRMSNorm"} {
		if !readers[want] {
			t.Errorf("before lane 12: no hazard %s; found %v", want, slices.Sorted(maps.Keys(readers)))
		}
	}
}

func TestServeTraceStream(t *testing.T) {
	x := serveBuffer{0x10000, 0x1000}
	y := serveBuffer{0x20000, 0x1000}
	var tr serveTrace
	tr.gemm(x.ptr+0x100, 0x90000, y.ptr, false)                   // raw pointers into x and y
	tr.gemm(x.ptr, 0x90000, y.ptr, true)                          // accumulates into y
	tr.kernel("ServeSwiGLU", true, []any{y, x, int32(4)})         // listed
	tr.kernel("ServeSwiGLU", true, []any{y, x})                   // wrong parameter count
	tr.kernel("SampleRows", false, []any{x, driver.DevicePtr(0)}) // not listed
	tr.kernel("ServeSwiGLU", true, []any{serveBuffer{}, x, int32(4)})
	tr.kernel("ServeEmbed", false, []any{x, y, x, int32(4)}) // listed, does not wait
	type acc struct {
		ptr, alloc driver.DevicePtr
		bytes      uint64
		mode       mega.AccessMode
		afterWait  bool
	}
	want := []struct {
		waits bool
		accs  []acc
	}{
		{false, []acc{{0x10100, 0x10000, 0xf00, sR, false}, {0x90000, 0, 0, sR, false}, {0x20000, 0x20000, 0x1000, mega.AccessWrite, false}}},
		{false, []acc{{0x10000, 0x10000, 0x1000, sR, false}, {0x90000, 0, 0, sR, false}, {0x20000, 0x20000, 0x1000, sRW, false}}},
		{true, []acc{{0x20000, 0x20000, 0x1000, sR, true}, {0x10000, 0x10000, 0x1000, sRW, true}}},
		{false, []acc{{0x20000, 0x20000, 0x1000, sRW, false}, {0x10000, 0x10000, 0x1000, sRW, false}}},
		{false, []acc{{0x10000, 0x10000, 0x1000, sRW, false}}},
		{true, []acc{{0x10000, 0x10000, 0x1000, sRW, true}}},
		{false, []acc{{0x10000, 0x10000, 0x1000, sR, false}, {0x20000, 0x20000, 0x1000, sR, false}, {0x10000, 0x10000, 0x1000, sRW, false}}},
	}
	got := tr.stream()
	if len(got) != len(want) {
		t.Fatalf("stream has %d launches, want %d", len(got), len(want))
	}
	for i, l := range got {
		if l.Waits != want[i].waits || l.Programmatic != tr.launches[i].programmatic {
			t.Errorf("launch %d %s: waits %v, programmatic %v", i, l.Name, l.Waits, l.Programmatic)
		}
		var accs []acc
		for _, a := range l.Accesses {
			accs = append(accs, acc{a.Range.Ptr, a.Range.Alloc, a.Range.Bytes, a.Access, a.AfterWait})
		}
		if !slices.Equal(accs, want[i].accs) {
			t.Errorf("launch %d %s: accesses %+v, want %+v", i, l.Name, accs, want[i].accs)
		}
	}
}
