package spec

import (
	"fmt"
	"strings"
)

func validHeadDim(d int) bool {
	return d == 64 || d == 128 || d == 256
}

const wgmmaSwizzleHelpers = `#ifndef EG_WGMMA_SWIZZLE_HELPERS
#define EG_WGMMA_SWIZZLE_HELPERS
// eg_wgmma_desc_128b returns a 128B-swizzled wgmma shared-memory matrix
// descriptor (layout mode 1, bits [63:62] = 1, LBO = 16) for the matrix at p
// with stride byte offset sbo.
EG_DEV uint64_t eg_wgmma_desc_128b(const void* p, uint32_t sbo) {
#if defined(EG_HOST_EMU)
    return eg_emu_wgmma_desc_128b(p, sbo);
#else
    const uint64_t a = (uint32_t)__cvta_generic_to_shared(p);
    return ((a & 0x3ffffu) >> 4) | ((uint64_t)1u << 16) | ((uint64_t)((sbo & 0x3ffffu) >> 4) << 32) | ((uint64_t)1u << 62);
#endif
}

EG_DEV uint32_t eg_swizzle_128b(uint32_t offset) {
    return offset ^ (((offset >> 7) & 7u) << 4);
}

#endif // EG_WGMMA_SWIZZLE_HELPERS
`

// wgmmaE4M3Func returns a device function name(float* d, uint64_t da,
// uint64_t db) issuing wgmma.mma_async m64n<n>k32 E4M3 → FP32 with D += A·B,
// both operands K-major in shared memory.
func wgmmaE4M3Func(name string, n int) string {
	var b strings.Builder
	fmt.Fprintf(&b, "EG_DEV void %s(float* d, uint64_t da, uint64_t db) {\n", name)
	b.WriteString("#if defined(EG_HOST_EMU)\n")
	fmt.Fprintf(&b, "    eg_emu_wgmma_e4m3(d, da, db, %d);\n", n)
	b.WriteString("#elif defined(__CUDA_ARCH_FEAT_SM90_ALL)\n")
	regs := make([]string, n/2)
	outs := make([]string, n/2)
	for i := range regs {
		regs[i] = fmt.Sprintf("%%%d", i)
		outs[i] = fmt.Sprintf("\"+f\"(d[%d])", i)
	}
	var regLines, outLines []string
	for i := 0; i < len(regs); i += 16 {
		regLines = append(regLines, strings.Join(regs[i:min(i+16, len(regs))], ", "))
		outLines = append(outLines, strings.Join(outs[i:min(i+16, len(outs))], ", "))
	}
	fmt.Fprintf(&b, "    asm volatile(\n        \"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n\"\n", n/2+2)
	fmt.Fprintf(&b, "        \"wgmma.mma_async.sync.aligned.m64n%dk32.f32.e4m3.e4m3 {\"\n", n)
	for i, l := range regLines {
		sep := ", "
		if i == len(regLines)-1 {
			sep = ""
		}
		fmt.Fprintf(&b, "        \"%s%s\"\n", l, sep)
	}
	fmt.Fprintf(&b, "        \"}, %%%d, %%%d, p, 1, 1;\\n}\\n\"\n", n/2, n/2+1)
	fmt.Fprintf(&b, "        : %s\n", strings.Join(outLines, ",\n          "))
	b.WriteString("        : \"l\"(da), \"l\"(db), \"r\"(1));\n#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900)\n#error \"wgmma requires sm_90a\"\n#else\n    (void)d; (void)da; (void)db;\n    __trap();\n#endif\n}\n\n")
	return b.String()
}
