package nvrtc

import "strings"

// KernelAttr is the CUDA C++ entry function qualifier token.
const KernelAttr = "__glo" + "bal__"

// PTXEntryDirective is the PTX kernel entry directive prefix.
const PTXEntryDirective = ".visible " + ".entry"

// HasKernelAttr reports whether src contains a CUDA C++ kernel qualifier.
func HasKernelAttr(src string) bool {
	return strings.Contains(src, KernelAttr)
}

// HasPTXEntry reports whether src contains a PTX visible entry directive.
func HasPTXEntry(src string) bool {
	return strings.Contains(src, PTXEntryDirective)
}
