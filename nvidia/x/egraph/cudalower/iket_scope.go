package cudalower

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// IKETScopeEvent is the IKET event ID of the range every kernel rewritten by
// [AddIKETScope] records. Each kernel records into its own buffer, and each
// range's UI32 payload is the kernel's slot, so a buffer read for the wrong
// kernel shows up on the host.
const IKETScopeEvent uint16 = 1

// An IKETScope says how [AddIKETScope] times one kernel.
type IKETScope struct {
	// Slot indexes the module global eg_iket_prof: the kernel records into
	// the IKET buffer eg_iket_prof[Slot], or nothing when it is null.
	Slot int
	// DelayNs, if not zero, is how long thread 0 busy-waits on
	// %globaltimer at the end of the timed region of every CTA: a planted
	// delay of known size for a positive control.
	DelayNs uint64
}

// iketScopeSlots is the macro IKETScopePrelude defines to its slot count.
const iketScopeSlots = "EG_IKET_SCOPE_SLOTS "

// IKETScopePrelude returns the device code the kernels [AddIKETScope]
// rewrites need: iket.cuh ([iket.Header]) and the module global
//
//	extern "C" __device__ void* eg_iket_prof[slots];
//
// whose entries the host sets, with cuModuleGetGlobal, to one IKET buffer
// ([iket.NewBuffer]) per rewritten kernel. A buffer for a kernel launched
// over g CTAs n times in a capture needs g segments of one warp each
// (Config.Warps g, Config.Block {32, 1, 1}) of 2n events.
func IKETScopePrelude(slots int) string {
	var b strings.Builder
	b.WriteString("#ifndef EG_IKET_SCOPE_PRELUDE\n#define EG_IKET_SCOPE_PRELUDE\n")
	b.WriteString("#if defined(EG_HOST_EMU) && !defined(CUDAHOSTEMU)\n#define CUDAHOSTEMU 1\n#endif\n")
	b.WriteString("#pragma push_macro(\"asm\")\n#pragma push_macro(\"volatile\")\n#undef asm\n#undef volatile\n")
	b.WriteString(iket.Header)
	if !strings.HasSuffix(iket.Header, "\n") {
		b.WriteString("\n")
	}
	b.WriteString("#pragma pop_macro(\"volatile\")\n#pragma pop_macro(\"asm\")\n")
	fmt.Fprintf(&b, "#define %s%d\n", iketScopeSlots, slots)
	b.WriteString("extern \"C\" __device__ void* eg_iket_prof[EG_IKET_SCOPE_SLOTS] = {};\n")
	b.WriteString("#endif // EG_IKET_SCOPE_PRELUDE\n")
	return b.String()
}

// AddIKETScope returns src with each __global__ kernel definition that
// scopes names timing every CTA it runs, and the names of the kernels it
// rewrote, in source order. src must contain [IKETScopePrelude] with more
// slots than any scope uses, unless no kernel is rewritten: then src is
// returned unchanged.
//
// A rewritten kernel reads its buffer pointer from eg_iket_prof at entry.
// When it is not null, thread 0 pushes an IKET range, the original body runs
// as a lambda (so that its return statements still reach the end), then all
// threads meet at __syncthreads and thread 0 pops the range. Each CTA thus
// records one range, from thread 0's entry to the last thread's exit, in its
// own one-warp segment. The barrier is uniform: a CTA whose threads leave the
// body at different points waits for the last of them. When the pointer is
// null the kernel skips the barrier and records nothing.
//
// AddIKETScope runs before [AddPDLEntry], so a programmatic dependent's wait
// stays the first statement and the timed region starts after it.
func AddIKETScope(src string, scopes map[string]IKETScope) (string, []string, error) {
	slots := -1
	if i := strings.Index(src, "#define "+iketScopeSlots); i >= 0 {
		line := src[i+len("#define "+iketScopeSlots):]
		if j := strings.IndexByte(line, '\n'); j >= 0 {
			line = line[:j]
		}
		n, err := strconv.Atoi(strings.TrimSpace(line))
		if err != nil {
			return "", nil, fmt.Errorf("iket scope: bad slot count %q", line)
		}
		slots = n
	}
	var b strings.Builder
	var names []string
	rest := src
	for {
		i := globalIndex(rest)
		if i < 0 {
			b.WriteString(rest)
			break
		}
		name, open, err := kernelHeader(rest[i:])
		if err != nil {
			return "", nil, fmt.Errorf("iket scope: %w", err)
		}
		sc, ok := scopes[name]
		if open < 0 || !ok {
			b.WriteString(rest[:i+len("__global__")])
			rest = rest[i+len("__global__"):]
			continue
		}
		if slots < 0 {
			return "", nil, fmt.Errorf("iket scope: source lacks the IKET scope prelude")
		}
		if sc.Slot < 0 || sc.Slot >= slots {
			return "", nil, fmt.Errorf("iket scope: kernel %s: slot %d outside the prelude's %d", name, sc.Slot, slots)
		}
		open += i
		end, err := closeBrace(rest, open)
		if err != nil {
			return "", nil, fmt.Errorf("iket scope: kernel %s: %w", name, err)
		}
		b.WriteString(rest[:open+1])
		writeIKETScope(&b, sc, rest[open+1:end])
		b.WriteString("}")
		names = append(names, name)
		rest = rest[end+1:]
	}
	for name := range scopes {
		if !slices.Contains(names, name) {
			return "", nil, fmt.Errorf("iket scope: no definition of kernel %s", name)
		}
	}
	if len(names) == 0 {
		return src, nil, nil
	}
	return b.String(), names, nil
}

// writeIKETScope writes body, the text between a kernel's braces, wrapped
// in sc's timed region.
func writeIKETScope(b *strings.Builder, sc IKETScope, body string) {
	fmt.Fprintf(b, "\n    void* const eg_iket_p = eg_iket_prof[%d];\n", sc.Slot)
	b.WriteString("    const bool eg_iket_t0 = eg_iket_p != nullptr && threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0;\n")
	fmt.Fprintf(b, "    if (eg_iket_t0) iket_range_push(eg_iket_p, (iket_u16)%d, (iket_u32)%d);\n", IKETScopeEvent, sc.Slot)
	b.WriteString("    [&]() {")
	b.WriteString(body)
	b.WriteString("}();\n")
	b.WriteString("    if (eg_iket_p != nullptr) {\n")
	if sc.DelayNs > 0 {
		b.WriteString("        if (eg_iket_t0) {\n")
		b.WriteString("            const iket_u64 eg_iket_d0 = iket_now();\n")
		fmt.Fprintf(b, "            while (iket_now() - eg_iket_d0 < %dull) __nanosleep(256);\n", sc.DelayNs)
		b.WriteString("        }\n")
	}
	b.WriteString("        __syncthreads();\n")
	b.WriteString("        if (eg_iket_t0) iket_range_pop(eg_iket_p);\n")
	b.WriteString("    }\n")
}

// closeBrace returns the index in s of the brace that closes the one at
// open, skipping comments, string and character literals, and preprocessor
// directives.
func closeBrace(s string, open int) (int, error) {
	depth := 0
	bol := false // at the start of a line, before any token
	for i := open; i < len(s); i++ {
		c := s[i]
		switch {
		case c == '\n':
			bol = true
			continue
		case c == ' ' || c == '\t':
			continue
		case bol && c == '#':
			// A directive runs to the first newline not escaped by a
			// backslash.
			for i < len(s) && (s[i] != '\n' || s[i-1] == '\\') {
				i++
			}
			i--
			continue
		}
		bol = false
		switch {
		case c == '/' && i+1 < len(s) && s[i+1] == '/':
			for i < len(s) && s[i] != '\n' {
				i++
			}
			i--
		case c == '/' && i+1 < len(s) && s[i+1] == '*':
			j := strings.Index(s[i+2:], "*/")
			if j < 0 {
				return 0, fmt.Errorf("unterminated comment")
			}
			i += j + 3
		case c == '"' || c == '\'':
			j := i + 1
			for ; j < len(s) && s[j] != c; j++ {
				if s[j] == '\\' {
					j++
				} else if s[j] == '\n' {
					return 0, fmt.Errorf("unterminated literal")
				}
			}
			if j >= len(s) {
				return 0, fmt.Errorf("unterminated literal")
			}
			i = j
		case c == '{':
			depth++
		case c == '}':
			depth--
			if depth == 0 {
				return i, nil
			}
		}
	}
	return 0, fmt.Errorf("unbalanced braces")
}
