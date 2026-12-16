package cudacallgraph

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

var cudaFunction = regexp.MustCompile(`\b(__global__|__device__)\s+[^;{}]*?\b([A-Za-z_][A-Za-z_0-9]*)\s*\([^;{}]*\)[^;{}]*\{`)
var cudaInclude = regexp.MustCompile(`(?m)^\s*#\s*include\s*([<"][^>"\n]+[>"])`)

func readCUDA(g *Graph, in Input, data []byte) error {
	mask := maskCUDA(data)
	includes := []string(nil)
	for _, m := range cudaInclude.FindAllSubmatch(data, -1) {
		includes = append(includes, string(m[1]))
	}
	for _, m := range cudaFunction.FindAllSubmatchIndex(mask, -1) {
		start, end := m[0], m[1]
		depth := 1
		for end < len(mask) && depth > 0 {
			switch mask[end] {
			case '{':
				depth++
			case '}':
				depth--
			}
			end++
		}
		if depth != 0 {
			return fmt.Errorf("unterminated CUDA function at line %d", 1+strings.Count(string(data[:start]), "\n"))
		}
		name := string(data[m[4]:m[5]])
		kind := string(data[m[2]:m[3]])
		g.Kernels = append(g.Kernels, &Kernel{ID: kernelID(in, name+":"+strconv.Itoa(start)), Name: name, Entry: kind == "__global__", Pos: Position{File: in.File, Line: 1 + strings.Count(string(data[:start]), "\n")}, Source: &SourceFact{Language: "cuda", Text: string(data[start:end]), Includes: includes}})
	}
	readCUDALaunches(g, in, data, mask)
	if len(g.Kernels) == 0 && len(g.Launches) == 0 {
		return fmt.Errorf("no recognized CUDA functions")
	}
	return nil
}

// maskCUDA blanks comments and quoted literals without moving source offsets.
// It prevents a commented-out declaration or string from becoming a kernel.
func maskCUDA(data []byte) []byte {
	out := append([]byte(nil), data...)
	blank := func(start, end int) {
		for i := start; i < end; i++ {
			if out[i] != '\n' {
				out[i] = ' '
			}
		}
	}
	for i := 0; i < len(data); {
		start := i
		if i+1 < len(data) && data[i] == '/' && data[i+1] == '/' {
			i += 2
			for i < len(data) && data[i] != '\n' {
				i++
			}
			blank(start, i)
		} else if i+1 < len(data) && data[i] == '/' && data[i+1] == '*' {
			i += 2
			for i+1 < len(data) && !(data[i] == '*' && data[i+1] == '/') {
				i++
			}
			i = min(i+2, len(data))
			blank(start, i)
		} else if data[i] == '"' || data[i] == '\'' {
			quote := data[i]
			i++
			for i < len(data) {
				if data[i] == '\\' {
					i = min(i+2, len(data))
					continue
				}
				if data[i] == quote {
					i++
					break
				}
				i++
			}
			blank(start, i)
		} else {
			i++
		}
	}
	return out
}
