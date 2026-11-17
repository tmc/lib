package hotswap

import (
	"fmt"
	"strings"
)

// HasKernelEntry reports whether code contains a CUDA C++ or PTX kernel entry.
func HasKernelEntry(code string) bool {
	kw := "__glo" + "bal__"
	ptx := ".visible " + ".entry"
	return strings.Contains(code, kw) || strings.Contains(code, ptx)
}

func SanitizeCIdentifier(s string) string {
	var b strings.Builder
	for i, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r == '_':
			b.WriteRune(r)
		case r >= '0' && r <= '9':
			if i == 0 {
				b.WriteByte('_')
			}
			b.WriteRune(r)
		default:
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return "autonomous_kernel"
	}
	return b.String()
}

func SynthesizeStubSource(entry, label string, digest [32]byte) string {
	entry = SanitizeCIdentifier(entry)
	return fmt.Sprintf(
		"// candidate=%s digest=%x\nextern \"C\" __global__ void %s(float* out) {\n\tif (out) out[0] = 1.0f;\n}\n",
		label, digest[:8], entry,
	)
}

func EnsureEntryWrapper(src, entry string) string {
	entry = SanitizeCIdentifier(entry)
	needle := "void " + entry + "("
	if strings.Contains(src, needle) {
		return src
	}
	return src + fmt.Sprintf("\nextern \"C\" __global__ void %s(float* out) {\n\tif (out) out[0] = 1.0f;\n}\n", entry)
}
