package cudalsp

import (
	"fmt"
	"regexp"
	"strings"
)

// CUDALintFinding describes one static determinism or safety finding in CUDA C/C++ source.
type CUDALintFinding struct {
	Line     int    `json:"line"`
	Check    string `json:"check"`
	Severity string `json:"severity"`
	Message  string `json:"message"`
}

var (
	reAllocAsync  = regexp.MustCompile(`\b(?:cudaMallocAsync|cudaMallocFromPoolAsync)\s*\(\s*(?:\([^)]*\)\s*)?&?\s*([A-Za-z_]\w*)`)
	reZeroMem     = regexp.MustCompile(`\b(?:cudaMemsetAsync|cudaMemset|cuMemsetD\d+Async|cuMemsetD\d+|cudaMemcpyAsync|cudaMemcpy)\s*\(\s*(?:\([^)]*\)\s*)?([A-Za-z_]\w*)`)
	reFastMathExp = regexp.MustCompile(`\b(__expf|__exp2f|__logf|__powf)\s*\(`)
	reExpSub      = regexp.MustCompile(`\b(?:expf|exp2f)\s*\([^;)]*-[^;)]*\)`)
	reNaNGuard    = regexp.MustCompile(`\b(?:isnan|__isnanf|isfinite|__isfinitef)\s*\(`)
	reNegInf      = regexp.MustCompile(`(?:-INFINITY|-CUDART_INF_F|\bNAN\b|0\.0f?\s*/\s*0\.0f?)`)
	reFloatAtomic = regexp.MustCompile(`\batomicAdd\s*\([^,]+,\s*([^)]+)\)`)
	reMmapShared  = regexp.MustCompile(`\bmmap\s*\([^;]*\bMAP_SHARED\b`)
	reDivIf       = regexp.MustCompile(`\bif\s*\([^)]*\bthreadIdx\b[^)]*\)`)
	reAsmStart    = regexp.MustCompile(`\b(?:__asm__|asm)\s*(?:(?:__volatile__|volatile)\s*)?\(`)
	reMemPTX      = regexp.MustCompile(`\b(?:cp\.async|ld\.global|st\.shared|st\.global|atom\.|red\.|mbarrier\.|bar\.|fence\.|membar\.)`)
)

// LintCUDA runs pure-Go static determinism and safety checks on CUDA C/C++ source.
// Supported checks: ptxclobber, allocdet, nanexp, floatatomic, divbarrier.
func LintCUDA(src []byte) []CUDALintFinding {
	code := stripCommentsPreserveLines(src)
	var out []CUDALintFinding
	out = append(out, lintPTXClobber(code)...)
	out = append(out, lintAllocAndNaN(code)...)
	return out
}

func stripCommentsPreserveLines(src []byte) string {
	out := make([]byte, len(src))
	for i := 0; i < len(src); {
		if i+1 < len(src) && src[i] == '/' && src[i+1] == '/' {
			for ; i < len(src) && src[i] != '\n'; i++ {
				out[i] = ' '
			}
		} else if i+1 < len(src) && src[i] == '/' && src[i+1] == '*' {
			out[i], out[i+1] = ' ', ' '
			for i += 2; i+1 < len(src) && !(src[i] == '*' && src[i+1] == '/'); i++ {
				if src[i] == '\n' {
					out[i] = '\n'
				} else {
					out[i] = ' '
				}
			}
			if i+1 < len(src) {
				out[i], out[i+1] = ' ', ' '
				i += 2
			}
		} else if src[i] == '"' || src[i] == '\'' {
			q := src[i]
			out[i] = q
			for i++; i < len(src); i++ {
				out[i] = src[i]
				if src[i] == '\\' && i+1 < len(src) {
					i++
					out[i] = src[i]
				} else if src[i] == q {
					i++
					break
				}
			}
		} else {
			out[i] = src[i]
			i++
		}
	}
	return string(out)
}

func lintPTXClobber(code string) []CUDALintFinding {
	var out []CUDALintFinding
	for _, m := range reAsmStart.FindAllStringIndex(code, -1) {
		depth, end, start := 0, -1, m[1]
		var parts []string
		for i := m[1] - 1; i < len(code) && end < 0; i++ {
			if code[i] == '"' || code[i] == '\'' {
				for q := code[i]; i+1 < len(code); {
					i++
					if code[i] == '\\' {
						i++
					} else if code[i] == q {
						break
					}
				}
				continue
			}
			if code[i] == '(' {
				depth++
			} else if code[i] == ')' {
				if depth--; depth == 0 {
					parts, end = append(parts, code[start:i]), i
				}
			} else if code[i] == ':' && depth == 1 {
				parts, start = append(parts, code[start:i]), i+1
			}
		}
		if end >= 0 && len(parts) > 0 && reMemPTX.MatchString(parts[0]) && (len(parts) < 4 || !strings.Contains(parts[3], `"memory"`)) {
			out = append(out, CUDALintFinding{
				Line: 1 + strings.Count(code[:m[0]], "\n"), Check: "ptxclobber", Severity: "error",
				Message: `inline PTX memory/async operation missing "memory" clobber`,
			})
		}
	}
	return out
}

func lintAllocAndNaN(code string) []CUDALintFinding {
	var out []CUDALintFinding
	unzeroed := make(map[string]int)
	hasGuard, hasNegInf := reNaNGuard.MatchString(code), reNegInf.MatchString(code)
	hasFloat := strings.Contains(code, "float*") || strings.Contains(code, "float *") ||
		strings.Contains(code, "double*") || strings.Contains(code, "double *") ||
		strings.Contains(code, "half*") || strings.Contains(code, "half *") || strings.Contains(code, "__nv_bfloat16")
	lines := strings.Split(code, "\n")
	divDepth, braceDepth := 0, 0
	for idx, line := range lines {
		ln := idx + 1
		if reMmapShared.MatchString(line) {
			out = append(out, CUDALintFinding{Line: ln, Check: "allocdet", Severity: "error", Message: "mmap(MAP_SHARED) exposes shared host memory that can introduce nondeterminism"})
		}
		if m := reAllocAsync.FindStringSubmatch(line); len(m) == 2 {
			unzeroed[m[1]] = ln
		}
		if m := reZeroMem.FindStringSubmatch(line); len(m) == 2 {
			delete(unzeroed, m[1])
		}
		if strings.Contains(line, "<<<") || strings.Contains(line, "cuLaunchKernel") {
			for v, al := range unzeroed {
				if strings.Contains(line, v) {
					out = append(out, CUDALintFinding{Line: al, Check: "allocdet", Severity: "error", Message: fmt.Sprintf("cudaMallocAsync buffer %q used at kernel launch (line %d) without prior cudaMemsetAsync", v, ln)})
					delete(unzeroed, v)
				}
			}
		}
		if m := reFastMathExp.FindStringSubmatch(line); len(m) == 2 && !hasGuard {
			out = append(out, CUDALintFinding{Line: ln, Check: "nanexp", Severity: "error", Message: fmt.Sprintf("fast-math intrinsic %s without isnan/isfinite guard may propagate NaN", m[1])})
		} else if hasNegInf && !hasGuard && reExpSub.MatchString(line) {
			out = append(out, CUDALintFinding{Line: ln, Check: "nanexp", Severity: "error", Message: "expf/exp2f subtraction with -INFINITY/NAN and no isnan/isfinite guard may propagate NaN"})
		}
		if m := reFloatAtomic.FindStringSubmatch(line); len(m) == 2 {
			arg := strings.TrimSpace(m[1])
			if (strings.ContainsAny(arg, ".fF") && !strings.HasPrefix(arg, "0x")) || (hasFloat && arg != "1" && arg != "1u" && arg != "1U") {
				out = append(out, CUDALintFinding{Line: ln, Check: "floatatomic", Severity: "error", Message: "floating-point atomicAdd has non-associative reduction order across threads"})
			}
		}
		if divDepth == 0 && reDivIf.MatchString(line) {
			if strings.Contains(line, "{") {
				divDepth = braceDepth + 1
			} else if idx+1 < len(lines) && strings.Contains(lines[idx+1], "__syncthreads") {
				out = append(out, CUDALintFinding{Line: ln + 1, Check: "divbarrier", Severity: "error", Message: "__syncthreads() under threadIdx-dependent branch may deadlock or diverge"})
			}
		}
		braceDepth += strings.Count(line, "{") - strings.Count(line, "}")
		if divDepth > 0 && strings.Contains(line, "__syncthreads") {
			out = append(out, CUDALintFinding{Line: ln, Check: "divbarrier", Severity: "error", Message: "__syncthreads() inside threadIdx-dependent branch may deadlock or diverge"})
		}
		if divDepth > 0 && braceDepth < divDepth {
			divDepth = 0
		}
	}
	for v, al := range unzeroed {
		out = append(out, CUDALintFinding{Line: al, Check: "allocdet", Severity: "error", Message: fmt.Sprintf("cudaMallocAsync buffer %q is never zeroed with cudaMemsetAsync", v)})
	}
	return out
}
