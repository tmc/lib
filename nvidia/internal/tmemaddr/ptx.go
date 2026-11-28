package tmemaddr

import (
	"regexp"
	"strconv"
	"strings"
)

// CheckPTX checks every tcgen05.ld and tcgen05.st in the PTX source src. It
// returns the number of them and those whose address register may depend
// on the lane id (%laneid or %tid). Register names are not scoped by
// function, so a register that depends on the lane id in one function is
// taken to in all of them.
func CheckPTX(src string) (n int, bad []Site) {
	ins := ptxInstructions(src)
	taint := map[string]bool{}
	for changed := true; changed; {
		changed = false
		for _, in := range ins {
			if strings.HasPrefix(in.op, "tcgen05.ld") || strings.HasPrefix(in.op, "tcgen05.st") || len(in.args) == 0 {
				continue
			}
			dst := in.args[0]
			if strings.HasPrefix(dst, "[") || !ptxDependent(in, taint) {
				continue
			}
			for _, r := range ptxRegs.FindAllString(dst, -1) {
				if !taint[r] {
					taint[r] = true
					changed = true
				}
			}
		}
	}
	for _, in := range ins {
		if !strings.HasPrefix(in.op, "tcgen05.ld.") && !strings.HasPrefix(in.op, "tcgen05.st.") {
			continue
		}
		n++
		for _, a := range in.args {
			if !strings.HasPrefix(a, "[") {
				continue
			}
			for _, r := range ptxRegs.FindAllString(a, -1) {
				if taint[r] || isLaneSpecial(r) {
					bad = append(bad, Site{Line: in.line, Op: in.op, Addr: strings.Trim(a, "[]")})
					break
				}
			}
		}
	}
	return n, bad
}

type ptxInstruction struct {
	line int
	op   string
	args []string
}

var (
	ptxRegs    = regexp.MustCompile(`%[\w.$]+`)
	ptxComment = regexp.MustCompile(`(?s)//[^\n]*|/\*.*?\*/`)
	ptxLabel   = regexp.MustCompile(`^[\w$]+:\s*`)
)

// ptxInstructions splits src into instructions, dropping comments,
// directives, labels and guard predicates.
func ptxInstructions(src string) []ptxInstruction {
	src = ptxComment.ReplaceAllStringFunc(src, func(c string) string {
		return strings.Repeat("\n", strings.Count(c, "\n"))
	})
	var ins []ptxInstruction
	line := 1
	for _, chunk := range strings.Split(src, ";") {
		// Drop the directives, braces and labels before the instruction.
		lines := strings.Split(chunk, "\n")
		k := 0
		for ; k < len(lines); k++ {
			t := strings.TrimSpace(lines[k])
			for {
				u := strings.TrimSpace(ptxLabel.ReplaceAllString(strings.TrimLeft(t, "{}"), ""))
				if u == t {
					break
				}
				t = u
			}
			if t != "" && !strings.HasPrefix(t, ".") && !strings.HasPrefix(t, ")") && !strings.HasPrefix(t, "(") {
				lines[k] = t
				break
			}
		}
		start := line + k
		line += len(lines) - 1
		if k == len(lines) {
			continue
		}
		s := strings.TrimSpace(strings.Join(lines[k:], " "))
		if strings.HasPrefix(s, "@") {
			if i := strings.IndexAny(s, " \t"); i >= 0 {
				s = strings.TrimSpace(s[i:])
			}
		}
		op, rest, _ := strings.Cut(strings.ReplaceAll(s, "\t", " "), " ")
		in := ptxInstruction{line: start, op: op}
		depth, from := 0, 0
		for i, c := range rest {
			switch c {
			case '{', '[':
				depth++
			case '}', ']':
				depth--
			case ',':
				if depth == 0 {
					in.args = append(in.args, strings.TrimSpace(rest[from:i]))
					from = i + 1
				}
			}
		}
		if a := strings.TrimSpace(rest[from:]); a != "" {
			in.args = append(in.args, a)
		}
		ins = append(ins, in)
	}
	return ins
}

func isLaneSpecial(r string) bool {
	return r == "%laneid" || strings.HasPrefix(r, "%tid")
}

// ptxDependent reports whether the destination of in may depend on the
// lane id, given the registers known to.
func ptxDependent(in ptxInstruction, taint map[string]bool) bool {
	srcs := in.args[1:]
	dep := false
	for _, a := range srcs {
		for _, r := range ptxRegs.FindAllString(a, -1) {
			if taint[r] || isLaneSpecial(r) {
				dep = true
			}
		}
	}
	if !dep {
		return false
	}
	lit := func(i int) (uint64, bool) {
		if i >= len(srcs) {
			return 0, false
		}
		v, err := strconv.ParseInt(srcs[i], 0, 64)
		if err != nil {
			u, err := strconv.ParseUint(srcs[i], 0, 64)
			return u & 0xffffffff, err == nil
		}
		return uint64(v) & 0xffffffff, true
	}
	switch base, _, _ := strings.Cut(in.op, "."); base {
	case "shr":
		if v, ok := lit(1); ok && v >= 5 {
			return false
		}
	case "and":
		if v, ok := lit(1); ok && v&31 == 0 {
			return false
		}
		if v, ok := lit(0); ok && v&31 == 0 {
			return false
		}
	case "div":
		if v, ok := lit(1); ok && v > 0 && v%32 == 0 {
			return false
		}
	case "bfe":
		if v, ok := lit(1); ok && v >= 5 {
			return false
		}
	case "shfl":
		if strings.Contains(in.op, ".idx") {
			if _, ok := lit(1); ok {
				return false
			}
		}
	}
	return true
}
