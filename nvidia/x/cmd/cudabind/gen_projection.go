package main

import "strings"

// blankRanges returns half-open byte ranges to erase. Join across spaces
// and line breaks, which the loader preserves, but never across a retained
// token or directive. The filter only replaces bytes with spaces.
func blankRanges(raw []byte, filtered string) [][2]int {
	var spans [][2]int
	for i := 0; i < len(raw); {
		if raw[i] == filtered[i] {
			i++
			continue
		}
		start := i
		for i < len(raw) && (filtered[i] == ' ' || filtered[i] == '\r' || filtered[i] == '\n') {
			i++
		}
		spans = append(spans, [2]int{start, i})
	}
	return spans
}

// deviceProjection emits the edits computed at generation time. The loader
// checks the digest of the original files before applying any edits.
func (g *gen) deviceProjection(t string, files []fileDigest) {
	g.p("func %sDeviceOnly(name string, b []byte) (string, error) {", t)
	g.p("var spans [][2]int")
	g.p("switch name {")
	for _, f := range files {
		if len(f.spans) == 0 {
			continue
		}
		g.p("case %q:", f.path)
		g.p("spans = [][2]int{")
		for _, span := range f.spans {
			g.p("{%d,%d},", span[0], span[1])
		}
		g.p("}")
	}
	g.p("}")
	g.p("for _, s := range spans {")
	g.p("if s[1] > len(b) { return \"\", fmt.Errorf(\"%%s: invalid device-only range %%v\", name, s) }")
	g.p("for i := s[0]; i < s[1]; i++ {")
	g.p(`if b[i] != '\r' && b[i] != '\n' { b[i] = ' ' }`)
	g.p("}")
	g.p("}")
	for _, f := range files {
		if len(f.insertions) == 0 {
			continue
		}
		g.p("if name == %q {", f.path)
		g.p("if len(b) != %d { return \"\", fmt.Errorf(\"%%s: invalid source length\",name) }", f.bytes)
		g.p("var out strings.Builder")
		prev := 0
		for _, ins := range f.insertions {
			g.p("out.Write(b[%d:%d]); out.WriteString(%q)", prev, ins.pos, ins.text)
			prev = ins.pos
		}
		g.p("out.Write(b[%d:]);return out.String(),nil", prev)
		g.p("}")
	}
	g.p("return string(b), nil")
	g.p("}")
	g.p("")
}

// deviceHeaders registers each virtual path once, in include search order.
// Multiple paths can share the same projected string.
func (g *gen) deviceHeaders(files []fileDigest, includes []string) {
	for _, f := range files {
		if f.once {
			guard := "__CUDABIND_ONCE_" + f.sha256[:16] + "__"
			g.p("sources[%q] = %q + sources[%q] + %q", f.path, "#ifndef "+guard+"\n#define "+guard+"\n#line 1\n", f.path, "\n#endif\n")
		}
	}
	seen := make(map[string]bool)
	for _, dir := range append([]string{"."}, includes...) {
		prefix := ""
		if dir != "." {
			prefix = dir + "/"
		}
		for _, f := range files {
			file := f.path
			name, ok := strings.CutPrefix(file, prefix)
			if !ok || seen[name] {
				continue
			}
			seen[name] = true
			g.p("o = append(o, nvrtc.WithHeader(%q, sources[%q]))", name, file)
		}
	}
}

// NVRTC does not search the host C and C++ standard libraries. Forward
// the common C header spellings to the device versions shipped in CCCL.
// Register project headers last so an explicit header takes precedence.
func deviceStdHeaders() [][2]string {
	headers := [][2]string{{"type_traits", `#pragma once
#include <cuda/std/type_traits>
#if __cplusplus >= 201703L
namespace std { using cuda::std::is_same_v; }
#endif
`}}
	for _, name := range []string{"assert", "float", "limits", "math", "stddef", "stdint", "string"} {
		src := "#include <cuda/std/c" + name + ">\n"
		headers = append(headers, [2]string{"c" + name, src}, [2]string{name + ".h", src})
	}
	// bool, true and false are language keywords in C++.
	return append(headers, [2]string{"stdbool.h", "#pragma once\n"})
}

func hasPragmaOnce(src string) bool {
	for line := range strings.Lines(src) {
		if rest, ok := strings.CutPrefix(strings.TrimSpace(line), "#"); ok {
			words := strings.Fields(rest)
			if len(words) >= 2 && words[0] == "pragma" && words[1] == "once" {
				return true
			}
		}
	}
	return false
}
