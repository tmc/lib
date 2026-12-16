package cudacallgraph

import (
	"fmt"
	"maps"
	"regexp"
	"strconv"
	"strings"
)

type cudaFuncSpan struct {
	name      string
	start     int
	bodyStart int
	end       int
	kernel    *Kernel
}

var (
	cudaAnyFunc   = regexp.MustCompile(`\b([A-Za-z_][A-Za-z_0-9:]*)\s*\([^{};]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{`)
	cudaDefineRE  = regexp.MustCompile(`(?m)^\s*#\s*define\s+([A-Za-z_][A-Za-z_0-9]*)[ \t]+([^\n]+)`)
	cudaConstDecl = regexp.MustCompile(`\b(?:constexpr|const)\s+(?:unsigned\s+long\s+long|unsigned\s+long|unsigned\s+int|unsigned\s+short|unsigned\s+char|long\s+long|unsigned|size_t|uint64_t|uint32_t|uint16_t|uint8_t|int64_t|int32_t|int16_t|int8_t|int|long|short)\s+([A-Za-z_][A-Za-z_0-9]*)\s*=\s*([^;,]+)\s*;`)
	cudaIntDecl   = regexp.MustCompile(`\b(?:unsigned\s+long\s+long|unsigned\s+long|unsigned\s+int|long\s+long|unsigned|size_t|uint64_t|uint32_t|int64_t|int32_t|int)\s+([A-Za-z_][A-Za-z_0-9]*)\s*=\s*([^;,]+)\s*;`)
	cudaEnumRE    = regexp.MustCompile(`\benum(?:\s+[A-Za-z_][A-Za-z_0-9]*)?\s*\{([^{}]*)\}`)
	cudaDim3Ctor  = regexp.MustCompile(`\b(?:const\s+|constexpr\s+)?dim3\s+([A-Za-z_][A-Za-z_0-9]*)\s*(\([^;{}]*\)|\{[^;{}]*\})\s*;`)
	cudaDim3Eq    = regexp.MustCompile(`\b(?:const\s+|constexpr\s+)?dim3\s+([A-Za-z_][A-Za-z_0-9]*)\s*=\s*([^;]+);`)
	cudaCallIdent = regexp.MustCompile(`\b(cudaLaunchKernel|cudaLaunchCooperativeKernel|cuLaunchKernel|cudaFuncSetAttribute|cuFuncSetAttribute|cuModuleGetFunction)\s*\(`)
)

var cudaSkipFuncNames = map[string]bool{
	"if": true, "for": true, "while": true, "switch": true, "catch": true,
	"else": true, "do": true, "return": true, "sizeof": true, "alignof": true,
}

func readCUDALaunches(g *Graph, in Input, data, mask []byte) {
	spans := scanCUDAFuncSpans(g, data, mask)
	addCUDADeviceCallEdges(g, in, mask, spans)

	globalConsts := parseCUDAGlobalConsts(mask)
	globalDim3 := parseCUDADim3Scope(mask, globalConsts)
	cuFuncSymbols := parseCUModuleGetFunctions(data, mask)
	attrHintsFn, attrHintsTU := parseCUDAFuncAttrHints(mask, spans, globalConsts, cuFuncSymbols)

	type rawLaunch struct {
		offset    int
		caller    string
		kind      string
		target    string
		grid      [3]ConstInt
		block     [3]ConstInt
		smem      ConstInt
		smemOmit  bool
		stream    string
		fnSpanIdx int
	}
	var found []rawLaunch

	spanAt := func(offset int) (int, string, map[string]ConstInt, map[string][3]ConstInt) {
		for i, sp := range spans {
			if offset >= sp.bodyStart && offset < sp.end {
				body := mask[sp.bodyStart:sp.end]
				consts := maps.Clone(globalConsts)
				if consts == nil {
					consts = make(map[string]ConstInt)
				}
				parseCUDALocalConsts(body, offset-sp.bodyStart, consts)
				dims := maps.Clone(globalDim3)
				if dims == nil {
					dims = make(map[string][3]ConstInt)
				}
				parseCUDALocalDim3(body, offset-sp.bodyStart, consts, dims)
				return i, sp.name, consts, dims
			}
		}
		return -1, "", globalConsts, globalDim3
	}

	// 1. Triple-chevron launches: name<<<grid, block[, dynSmem[, stream]]>>>(...)
	for i := 0; i+3 <= len(mask); i++ {
		if mask[i] != '<' || mask[i+1] != '<' || mask[i+2] != '<' {
			continue
		}
		closeIdx := findChevronClose(mask, i+3)
		if closeIdx < 0 {
			continue
		}
		target := extractChevronTarget(data, mask, i)
		if target == "" {
			i = closeIdx + 2
			continue
		}
		cfgRaw := string(mask[i+3 : closeIdx])
		cfgOrig := string(data[i+3 : closeIdx])
		args := splitTopLevelCommas(cfgRaw)
		origArgs := splitTopLevelCommas(cfgOrig)
		if len(args) < 2 || len(args) > 4 {
			i = closeIdx + 2
			continue
		}
		spanIdx, caller, consts, dims := spanAt(i)
		rl := rawLaunch{
			offset:    i,
			caller:    caller,
			kind:      "cuda-chevron",
			target:    target,
			grid:      evalCUDADim3(args[0], consts, dims),
			block:     evalCUDADim3(args[1], consts, dims),
			fnSpanIdx: spanIdx,
		}
		if len(args) >= 3 {
			rl.smem = evalCUDAConst(args[2], consts)
		} else {
			rl.smem = ConstInt{Value: 0, Known: true}
			rl.smemOmit = true
		}
		if len(origArgs) >= 4 {
			rl.stream = strings.TrimSpace(origArgs[3])
		}
		found = append(found, rl)
		i = closeIdx + 2
	}

	// 2. Runtime and Driver API launches: cudaLaunchKernel, cuLaunchKernel.
	for _, m := range cudaCallIdent.FindAllSubmatchIndex(mask, -1) {
		api := string(mask[m[2]:m[3]])
		if api != "cudaLaunchKernel" && api != "cudaLaunchCooperativeKernel" && api != "cuLaunchKernel" {
			continue
		}
		openParen := m[1] - 1
		closeParen := findMatchingParen(mask, openParen)
		if closeParen < 0 {
			continue
		}
		args := splitTopLevelCommas(string(mask[openParen+1 : closeParen]))
		origArgs := splitTopLevelCommas(string(data[openParen+1 : closeParen]))
		spanIdx, caller, consts, dims := spanAt(m[0])

		switch api {
		case "cudaLaunchKernel", "cudaLaunchCooperativeKernel":
			if len(args) < 4 {
				continue
			}
			target := cleanCUDAFuncRef(origArgs[0])
			if sym, ok := cuFuncSymbols[funcKey(caller, target)]; ok {
				target = sym
			}
			rl := rawLaunch{
				offset:    m[0],
				caller:    caller,
				kind:      api,
				target:    target,
				grid:      evalCUDADim3(args[1], consts, dims),
				block:     evalCUDADim3(args[2], consts, dims),
				fnSpanIdx: spanIdx,
			}
			if len(args) >= 5 {
				rl.smem = evalCUDAConst(args[4], consts)
			} else {
				rl.smem = ConstInt{Value: 0, Known: true}
				rl.smemOmit = true
			}
			if len(origArgs) >= 6 {
				rl.stream = strings.TrimSpace(origArgs[5])
			}
			found = append(found, rl)

		case "cuLaunchKernel":
			if len(args) < 9 {
				continue
			}
			target := cleanCUDAFuncRef(origArgs[0])
			if sym, ok := cuFuncSymbols[funcKey(caller, target)]; ok {
				target = sym
			} else if sym, ok := cuFuncSymbols[funcKey("", target)]; ok {
				target = sym
			}
			rl := rawLaunch{
				offset: m[0],
				caller: caller,
				kind:   "cuLaunchKernel",
				target: target,
				grid: [3]ConstInt{
					evalCUDAConst(args[1], consts),
					evalCUDAConst(args[2], consts),
					evalCUDAConst(args[3], consts),
				},
				block: [3]ConstInt{
					evalCUDAConst(args[4], consts),
					evalCUDAConst(args[5], consts),
					evalCUDAConst(args[6], consts),
				},
				smem:      evalCUDAConst(args[7], consts),
				stream:    strings.TrimSpace(origArgs[8]),
				fnSpanIdx: spanIdx,
			}
			found = append(found, rl)
		}
	}

	// Sort launches in source offset order.
	for i := 1; i < len(found); i++ {
		for j := i; j > 0 && found[j].offset < found[j-1].offset; j-- {
			found[j], found[j-1] = found[j-1], found[j]
		}
	}

	for _, rl := range found {
		line := 1 + strings.Count(string(data[:rl.offset]), "\n")
		pos := Position{File: in.File, Line: line}
		baseSym := stripCUDATemplateAndScope(rl.target)
		smem := rl.smem
		if !smem.Known && !rl.smemOmit {
			if hint, ok := attrHintsFn[funcKey(rl.caller, rl.target)]; ok {
				smem = hint
			} else if hint, ok := attrHintsFn[funcKey(rl.caller, baseSym)]; ok {
				smem = hint
			} else if hint, ok := attrHintsTU[rl.target]; ok {
				smem = hint
			} else if hint, ok := attrHintsTU[baseSym]; ok {
				smem = hint
			}
		}

		l := &LaunchSite{
			ID:          fmt.Sprintf("cuda:%s:%d", in.SHA256, rl.offset),
			Pos:         pos,
			Language:    "cuda",
			Caller:      rl.caller,
			Kind:        rl.kind,
			KernelName:  rl.target,
			Grid:        rl.grid,
			Block:       rl.block,
			DynamicSmem: smem,
			Stream:      rl.stream,
		}
		if k, count := uniqueEntry(g, rl.target); count == 1 {
			l.KernelID = k.ID
			g.Edges = append(g.Edges, Edge{From: l.ID, To: k.ID, Kind: "launch", Pos: pos, Evidence: "same-translation-unit CUDA launch"})
		} else if k, count := uniqueEntry(g, baseSym); count == 1 {
			l.KernelID = k.ID
			g.Edges = append(g.Edges, Edge{From: l.ID, To: k.ID, Kind: "launch", Pos: pos, Evidence: "same-translation-unit CUDA launch"})
		}
		if !l.Block[0].Known || !l.Block[1].Known || !l.Block[2].Known {
			g.Unknowns = append(g.Unknowns, Unknown{Pos: pos, Subject: l.ID, Reason: "CUDA launch block dimension is not a constant expression"})
		}
		if !l.DynamicSmem.Known {
			g.Unknowns = append(g.Unknowns, Unknown{Pos: pos, Subject: l.ID, Reason: "CUDA launch dynamic shared memory is not a constant expression"})
		}
		g.Launches = append(g.Launches, l)
	}
}

func scanCUDAFuncSpans(g *Graph, data, mask []byte) []cudaFuncSpan {
	kernelByLine := make(map[int]*Kernel, len(g.Kernels))
	for _, k := range g.Kernels {
		kernelByLine[k.Pos.Line] = k
	}
	var spans []cudaFuncSpan
	for _, m := range cudaAnyFunc.FindAllSubmatchIndex(mask, -1) {
		name := string(data[m[2]:m[3]])
		base := name
		if idx := strings.LastIndex(base, "::"); idx >= 0 {
			base = base[idx+2:]
		}
		if cudaSkipFuncNames[base] {
			continue
		}
		bodyStart := m[1] - 1
		end := findMatchingBrace(mask, bodyStart)
		if end < 0 {
			continue
		}
		line := 1 + strings.Count(string(data[:m[0]]), "\n")
		var matched *Kernel
		for _, k := range g.Kernels {
			if k.Name == base && absInt(k.Pos.Line-line) <= 2 {
				matched = k
				break
			}
		}
		spans = append(spans, cudaFuncSpan{
			name:      name,
			start:     m[0],
			bodyStart: bodyStart,
			end:       end + 1,
			kernel:    matched,
		})
	}
	return spans
}

func absInt(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func addCUDADeviceCallEdges(g *Graph, in Input, mask []byte, spans []cudaFuncSpan) {
	deviceFns := make(map[string][]*Kernel)
	for _, k := range g.Kernels {
		if !k.Entry {
			deviceFns[k.Name] = append(deviceFns[k.Name], k)
		}
	}
	if len(deviceFns) == 0 {
		return
	}
	callRE := regexp.MustCompile(`\b([A-Za-z_][A-Za-z_0-9]*)\s*\(`)
	for _, sp := range spans {
		if sp.kernel == nil {
			continue
		}
		body := mask[sp.bodyStart:sp.end]
		seen := make(map[string]bool)
		for _, m := range callRE.FindAllSubmatchIndex(body, -1) {
			calleeName := string(body[m[2]:m[3]])
			targets := deviceFns[calleeName]
			if len(targets) != 1 || targets[0].ID == sp.kernel.ID || seen[targets[0].ID] {
				continue
			}
			seen[targets[0].ID] = true
			line := 1 + strings.Count(string(mask[:sp.bodyStart+m[0]]), "\n")
			g.Edges = append(g.Edges, Edge{
				From:     sp.kernel.ID,
				To:       targets[0].ID,
				Kind:     "device-call",
				Pos:      Position{File: in.File, Line: line},
				Evidence: "direct CUDA device call",
			})
		}
	}
}

func funcKey(caller, name string) string {
	return caller + "\x00" + name
}

func parseCUModuleGetFunctions(data, mask []byte) map[string]string {
	out := make(map[string]string)
	for _, m := range cudaCallIdent.FindAllSubmatchIndex(mask, -1) {
		if string(mask[m[2]:m[3]]) != "cuModuleGetFunction" {
			continue
		}
		openParen := m[1] - 1
		closeParen := findMatchingParen(mask, openParen)
		if closeParen < 0 {
			continue
		}
		origArgs := splitTopLevelCommas(string(data[openParen+1 : closeParen]))
		if len(origArgs) != 3 {
			continue
		}
		dst := cleanCUDAFuncRef(origArgs[0])
		sym := strings.TrimSpace(origArgs[2])
		if len(sym) >= 2 && sym[0] == '"' && sym[len(sym)-1] == '"' {
			unq, err := strconv.Unquote(sym)
			if err == nil && dst != "" && unq != "" {
				out[funcKey("", dst)] = unq
			}
		}
	}
	return out
}

func parseCUDAFuncAttrHints(mask []byte, spans []cudaFuncSpan, globalConsts map[string]ConstInt, cuSyms map[string]string) (byFn, byTU map[string]ConstInt) {
	byFn = make(map[string]ConstInt)
	byTU = make(map[string]ConstInt)
	tuCounts := make(map[string]int)

	for _, m := range cudaCallIdent.FindAllSubmatchIndex(mask, -1) {
		api := string(mask[m[2]:m[3]])
		if api != "cudaFuncSetAttribute" && api != "cuFuncSetAttribute" {
			continue
		}
		openParen := m[1] - 1
		closeParen := findMatchingParen(mask, openParen)
		if closeParen < 0 {
			continue
		}
		args := splitTopLevelCommas(string(mask[openParen+1 : closeParen]))
		if len(args) != 3 {
			continue
		}
		attr := strings.TrimSpace(args[1])
		if !strings.Contains(attr, "MaxDynamicSharedMemorySize") && !strings.Contains(attr, "MAX_DYNAMIC_SHARED_SIZE_BYTES") {
			continue
		}
		caller := ""
		consts := maps.Clone(globalConsts)
		if consts == nil {
			consts = make(map[string]ConstInt)
		}
		for _, sp := range spans {
			if m[0] >= sp.bodyStart && m[0] < sp.end {
				caller = sp.name
				parseCUDALocalConsts(mask[sp.bodyStart:sp.end], m[0]-sp.bodyStart, consts)
				break
			}
		}
		val := evalCUDAConst(args[2], consts)
		if !val.Known {
			continue
		}
		target := cleanCUDAFuncRef(args[0])
		if sym, ok := cuSyms[funcKey("", target)]; ok {
			target = sym
		}
		if target == "" {
			continue
		}
		byFn[funcKey(caller, target)] = val
		tuCounts[target]++
		if tuCounts[target] == 1 {
			byTU[target] = val
		} else if prev := byTU[target]; prev != val {
			delete(byTU, target)
		}
	}
	return byFn, byTU
}

func parseCUDAGlobalConsts(mask []byte) map[string]ConstInt {
	env := make(map[string]ConstInt)
	for _, m := range cudaDefineRE.FindAllSubmatch(mask, -1) {
		name := string(m[1])
		expr := strings.TrimSpace(string(m[2]))
		if strings.HasSuffix(expr, "\\") {
			continue
		}
		if c := evalCUDAConst(expr, env); c.Known {
			env[name] = c
		}
	}
	for _, m := range cudaEnumRE.FindAllSubmatch(mask, -1) {
		var next int64
		nextKnown := true
		for _, item := range strings.Split(string(m[1]), ",") {
			item = strings.TrimSpace(item)
			if item == "" {
				continue
			}
			if k, v, ok := strings.Cut(item, "="); ok {
				name := strings.TrimSpace(k)
				c := evalCUDAConst(v, env)
				if c.Known {
					env[name] = c
					next = c.Value + 1
					nextKnown = true
				} else {
					nextKnown = false
				}
			} else if nextKnown {
				env[item] = ConstInt{Value: next, Known: true}
				next++
			}
		}
	}
	for _, m := range cudaConstDecl.FindAllSubmatch(mask, -1) {
		name := string(m[1])
		if c := evalCUDAConst(string(m[2]), env); c.Known {
			env[name] = c
		}
	}
	return env
}

func parseCUDALocalConsts(body []byte, limit int, env map[string]ConstInt) {
	if limit > len(body) {
		limit = len(body)
	}
	prefix := body[:limit]
	for _, m := range cudaConstDecl.FindAllSubmatch(prefix, -1) {
		name := string(m[1])
		if isCUDAVarMutated(body, name) {
			delete(env, name)
			continue
		}
		if c := evalCUDAConst(string(m[2]), env); c.Known {
			env[name] = c
		}
	}
	for _, m := range cudaIntDecl.FindAllSubmatch(prefix, -1) {
		name := string(m[1])
		if isCUDAVarMutated(body, name) {
			delete(env, name)
			continue
		}
		if c := evalCUDAConst(string(m[2]), env); c.Known {
			env[name] = c
		}
	}
}

func isCUDAVarMutated(body []byte, name string) bool {
	// Count assignments/declarations and reject ++, --, compound ops, or &name.
	assignRE := regexp.MustCompile(`\b` + regexp.QuoteMeta(name) + `\s*(?:[+\-*/%&|^]|<<|>>)?=[^=]`)
	if len(assignRE.FindAllIndex(body, 2)) > 1 {
		return true
	}
	mutRE := regexp.MustCompile(`(?:\+\+|--|&)\s*\b` + regexp.QuoteMeta(name) + `\b|\b` + regexp.QuoteMeta(name) + `\b\s*(?:\+\+|--|\.[xyz]\s*=)`)
	return mutRE.Match(body)
}

func parseCUDADim3Scope(mask []byte, env map[string]ConstInt) map[string][3]ConstInt {
	dims := make(map[string][3]ConstInt)
	for _, m := range cudaDim3Ctor.FindAllSubmatch(mask, -1) {
		name := string(m[1])
		dims[name] = parseCUDADim3Tuple(string(m[2]), env)
	}
	for _, m := range cudaDim3Eq.FindAllSubmatch(mask, -1) {
		name := string(m[1])
		dims[name] = evalCUDADim3(string(m[2]), env, dims)
	}
	return dims
}

func parseCUDALocalDim3(body []byte, limit int, env map[string]ConstInt, dims map[string][3]ConstInt) {
	if limit > len(body) {
		limit = len(body)
	}
	prefix := body[:limit]
	for _, m := range cudaDim3Ctor.FindAllSubmatch(prefix, -1) {
		name := string(m[1])
		if isCUDAVarMutated(body, name) {
			delete(dims, name)
			continue
		}
		dims[name] = parseCUDADim3Tuple(string(m[2]), env)
	}
	for _, m := range cudaDim3Eq.FindAllSubmatch(prefix, -1) {
		name := string(m[1])
		if isCUDAVarMutated(body, name) {
			delete(dims, name)
			continue
		}
		dims[name] = evalCUDADim3(string(m[2]), env, dims)
	}
}

func evalCUDADim3(expr string, env map[string]ConstInt, dims map[string][3]ConstInt) [3]ConstInt {
	s := strings.TrimSpace(expr)
	if s == "" {
		return [3]ConstInt{}
	}
	if d, ok := dims[s]; ok {
		return d
	}
	if after, ok := strings.CutPrefix(s, "dim3"); ok {
		rest := strings.TrimSpace(after)
		if len(rest) >= 2 && ((rest[0] == '(' && rest[len(rest)-1] == ')') || (rest[0] == '{' && rest[len(rest)-1] == '}')) {
			return parseCUDADim3Tuple(rest, env)
		}
	}
	if len(s) >= 2 && s[0] == '{' && s[len(s)-1] == '}' {
		return parseCUDADim3Tuple(s, env)
	}
	if c := evalCUDAConst(s, env); c.Known && c.Value > 0 {
		return [3]ConstInt{c, {Value: 1, Known: true}, {Value: 1, Known: true}}
	}
	return [3]ConstInt{}
}

func parseCUDADim3Tuple(tuple string, env map[string]ConstInt) [3]ConstInt {
	s := strings.TrimSpace(tuple)
	if len(s) < 2 {
		return [3]ConstInt{}
	}
	inner := strings.TrimSpace(s[1 : len(s)-1])
	if inner == "" {
		return [3]ConstInt{{1, true}, {1, true}, {1, true}}
	}
	parts := splitTopLevelCommas(inner)
	if len(parts) > 3 {
		return [3]ConstInt{}
	}
	out := [3]ConstInt{{1, true}, {1, true}, {1, true}}
	for i, part := range parts {
		c := evalCUDAConst(part, env)
		if !c.Known || c.Value <= 0 {
			out[i] = ConstInt{}
		} else {
			out[i] = c
		}
	}
	return out
}

func findChevronClose(mask []byte, start int) int {
	paren, brace := 0, 0
	for i := start; i+3 <= len(mask); i++ {
		switch mask[i] {
		case '(':
			paren++
		case ')':
			if paren > 0 {
				paren--
			}
		case '{':
			brace++
		case '}':
			if brace > 0 {
				brace--
			}
		case ';':
			if paren == 0 && brace == 0 {
				return -1
			}
		case '>':
			if paren == 0 && brace == 0 && mask[i+1] == '>' && mask[i+2] == '>' {
				return i
			}
		}
	}
	return -1
}

func extractChevronTarget(data, mask []byte, chevronPos int) string {
	j := chevronPos - 1
	for j >= 0 && isASCIISpace(mask[j]) {
		j--
	}
	if j < 0 {
		return ""
	}
	end := j + 1
	if mask[j] == '>' {
		depth := 1
		j--
		for j >= 0 && depth > 0 {
			switch mask[j] {
			case '>':
				depth++
			case '<':
				depth--
			}
			j--
		}
		if depth != 0 {
			return ""
		}
		for j >= 0 && isASCIISpace(mask[j]) {
			j--
		}
	}
	for j >= 0 && (isCUDAIdentByte(mask[j]) || mask[j] == ':') {
		j--
	}
	raw := strings.TrimSpace(string(data[j+1 : end]))
	if raw == "" {
		return ""
	}
	return normalizeCUDASymbolSpaces(raw)
}

func normalizeCUDASymbolSpaces(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func cleanCUDAFuncRef(raw string) string {
	s := strings.TrimSpace(raw)
	for {
		changed := false
		if len(s) >= 2 && s[0] == '(' && findMatchingParen([]byte(s), 0) == len(s)-1 {
			s = strings.TrimSpace(s[1 : len(s)-1])
			changed = true
		}
		if strings.HasPrefix(s, "(") {
			if closeIdx := findMatchingParen([]byte(s), 0); closeIdx > 0 {
				s = strings.TrimSpace(s[closeIdx+1:])
				changed = true
			}
		}
		for _, cast := range []string{"reinterpret_cast", "static_cast", "const_cast", "bit_cast"} {
			if after, ok := strings.CutPrefix(s, cast); ok {
				rest := strings.TrimSpace(after)
				if strings.HasPrefix(rest, "<") {
					if endAngle := findMatchingAngle(rest, 0); endAngle > 0 {
						tail := strings.TrimSpace(rest[endAngle+1:])
						if len(tail) >= 2 && tail[0] == '(' && findMatchingParen([]byte(tail), 0) == len(tail)-1 {
							s = strings.TrimSpace(tail[1 : len(tail)-1])
							changed = true
						}
					}
				}
			}
		}
		if after, ok := strings.CutPrefix(s, "&"); ok {
			s = strings.TrimSpace(after)
			changed = true
		}
		if !changed {
			break
		}
	}
	return normalizeCUDASymbolSpaces(s)
}

func stripCUDATemplateAndScope(sym string) string {
	s := sym
	if idx := strings.IndexByte(s, '<'); idx >= 0 {
		s = s[:idx]
	}
	if idx := strings.LastIndex(s, "::"); idx >= 0 {
		s = s[idx+2:]
	}
	return strings.TrimSpace(s)
}

func findMatchingParen(b []byte, openIdx int) int {
	if openIdx < 0 || openIdx >= len(b) || b[openIdx] != '(' {
		return -1
	}
	depth := 1
	for i := openIdx + 1; i < len(b); i++ {
		switch b[i] {
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func findMatchingBrace(b []byte, openIdx int) int {
	if openIdx < 0 || openIdx >= len(b) || b[openIdx] != '{' {
		return -1
	}
	depth := 1
	for i := openIdx + 1; i < len(b); i++ {
		switch b[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func findMatchingAngle(s string, openIdx int) int {
	if openIdx < 0 || openIdx >= len(s) || s[openIdx] != '<' {
		return -1
	}
	depth := 1
	for i := openIdx + 1; i < len(s); i++ {
		switch s[i] {
		case '<':
			depth++
		case '>':
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func splitTopLevelCommas(s string) []string {
	var out []string
	paren, brace, bracket := 0, 0, 0
	start := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '(':
			paren++
		case ')':
			if paren > 0 {
				paren--
			}
		case '{':
			brace++
		case '}':
			if brace > 0 {
				brace--
			}
		case '[':
			bracket++
		case ']':
			if bracket > 0 {
				bracket--
			}
		case ',':
			if paren == 0 && brace == 0 && bracket == 0 {
				out = append(out, strings.TrimSpace(s[start:i]))
				start = i + 1
			}
		}
	}
	tail := strings.TrimSpace(s[start:])
	if tail != "" || len(out) > 0 {
		out = append(out, tail)
	}
	return out
}

func isASCIISpace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r'
}

func isCUDAIdentByte(b byte) bool {
	return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9') || b == '_'
}

// evalCUDAConst evaluates a non-negative C/CUDA integer constant expression.
// Any unknown identifier, call, or runtime operator yields Known: false.
func evalCUDAConst(expr string, env map[string]ConstInt) ConstInt {
	p := cudaExprParser{src: strings.TrimSpace(expr), env: env}
	if p.src == "" {
		return ConstInt{}
	}
	val, ok := p.parseBitOr()
	p.skipSpace()
	if !ok || p.pos != len(p.src) || val < 0 {
		return ConstInt{}
	}
	return ConstInt{Value: val, Known: true}
}

var cudaTypeSizes = map[string]int64{
	"char": 1, "signed char": 1, "unsigned char": 1, "int8_t": 1, "uint8_t": 1, "bool": 1,
	"__nv_fp8_e4m3": 1, "__nv_fp8_e5m2": 1,
	"short": 2, "unsigned short": 2, "int16_t": 2, "uint16_t": 2,
	"half": 2, "__half": 2, "nv_bfloat16": 2, "__nv_bfloat16": 2,
	"int": 4, "unsigned": 4, "unsigned int": 4, "int32_t": 4, "uint32_t": 4, "float": 4,
	"half2": 4, "__half2": 4, "nv_bfloat162": 4, "__nv_bfloat162": 4,
	"char4": 4, "uchar4": 4, "short2": 4, "ushort2": 4,
	"long": 8, "unsigned long": 8, "long long": 8, "unsigned long long": 8,
	"int64_t": 8, "uint64_t": 8, "size_t": 8, "ptrdiff_t": 8, "uintptr_t": 8, "intptr_t": 8,
	"double": 8, "float2": 8, "int2": 8, "uint2": 8, "short4": 8, "ushort4": 8,
	"float3": 12, "int3": 12, "uint3": 12,
	"float4": 16, "int4": 16, "uint4": 16, "double2": 16, "longlong2": 16, "ulonglong2": 16,
}

func isCUDACastType(s string) bool {
	s = normalizeCUDAType(s)
	if strings.HasSuffix(s, "*") {
		return true
	}
	_, ok := cudaTypeSizes[s]
	return ok
}

func normalizeCUDAType(s string) string {
	fields := strings.Fields(strings.TrimSpace(s))
	var kept []string
	for _, f := range fields {
		if f == "const" || f == "volatile" || f == "struct" {
			continue
		}
		kept = append(kept, f)
	}
	return strings.Join(kept, " ")
}

func lookupCUDASizeof(arg string) (int64, bool) {
	norm := normalizeCUDAType(arg)
	if strings.HasSuffix(norm, "*") {
		return 8, true
	}
	sz, ok := cudaTypeSizes[norm]
	return sz, ok
}

type cudaExprParser struct {
	src string
	pos int
	env map[string]ConstInt
}

func (p *cudaExprParser) skipSpace() {
	for p.pos < len(p.src) && isASCIISpace(p.src[p.pos]) {
		p.pos++
	}
}

func (p *cudaExprParser) parseBitOr() (int64, bool) {
	v, ok := p.parseBitXor()
	if !ok {
		return 0, false
	}
	for {
		p.skipSpace()
		if p.pos < len(p.src) && p.src[p.pos] == '|' && (p.pos+1 == len(p.src) || p.src[p.pos+1] != '|') {
			p.pos++
			r, ok := p.parseBitXor()
			if !ok {
				return 0, false
			}
			v |= r
			continue
		}
		return v, true
	}
}

func (p *cudaExprParser) parseBitXor() (int64, bool) {
	v, ok := p.parseBitAnd()
	if !ok {
		return 0, false
	}
	for {
		p.skipSpace()
		if p.pos < len(p.src) && p.src[p.pos] == '^' {
			p.pos++
			r, ok := p.parseBitAnd()
			if !ok {
				return 0, false
			}
			v ^= r
			continue
		}
		return v, true
	}
}

func (p *cudaExprParser) parseBitAnd() (int64, bool) {
	v, ok := p.parseShift()
	if !ok {
		return 0, false
	}
	for {
		p.skipSpace()
		if p.pos < len(p.src) && p.src[p.pos] == '&' && (p.pos+1 == len(p.src) || p.src[p.pos+1] != '&') {
			p.pos++
			r, ok := p.parseShift()
			if !ok {
				return 0, false
			}
			v &= r
			continue
		}
		return v, true
	}
}

func (p *cudaExprParser) parseShift() (int64, bool) {
	v, ok := p.parseAdd()
	if !ok {
		return 0, false
	}
	for {
		p.skipSpace()
		if p.pos+1 < len(p.src) && p.src[p.pos] == '<' && p.src[p.pos+1] == '<' {
			p.pos += 2
			r, ok := p.parseAdd()
			if !ok || r < 0 || r >= 63 {
				return 0, false
			}
			v <<= uint(r)
			continue
		}
		if p.pos+1 < len(p.src) && p.src[p.pos] == '>' && p.src[p.pos+1] == '>' {
			p.pos += 2
			r, ok := p.parseAdd()
			if !ok || r < 0 || r >= 63 {
				return 0, false
			}
			v >>= uint(r)
			continue
		}
		return v, true
	}
}

func (p *cudaExprParser) parseAdd() (int64, bool) {
	v, ok := p.parseMul()
	if !ok {
		return 0, false
	}
	for {
		p.skipSpace()
		if p.pos < len(p.src) && (p.src[p.pos] == '+' || p.src[p.pos] == '-') {
			op := p.src[p.pos]
			p.pos++
			r, ok := p.parseMul()
			if !ok {
				return 0, false
			}
			if op == '+' {
				v += r
			} else {
				v -= r
			}
			continue
		}
		return v, true
	}
}

func (p *cudaExprParser) parseMul() (int64, bool) {
	v, ok := p.parseUnary()
	if !ok {
		return 0, false
	}
	for {
		p.skipSpace()
		if p.pos < len(p.src) && (p.src[p.pos] == '*' || p.src[p.pos] == '/' || p.src[p.pos] == '%') {
			op := p.src[p.pos]
			p.pos++
			r, ok := p.parseUnary()
			if !ok {
				return 0, false
			}
			switch op {
			case '*':
				v *= r
			case '/':
				if r == 0 {
					return 0, false
				}
				v /= r
			case '%':
				if r == 0 {
					return 0, false
				}
				v %= r
			}
			continue
		}
		return v, true
	}
}

func (p *cudaExprParser) parseUnary() (int64, bool) {
	p.skipSpace()
	if p.pos >= len(p.src) {
		return 0, false
	}
	switch p.src[p.pos] {
	case '+':
		p.pos++
		return p.parseUnary()
	case '-':
		p.pos++
		v, ok := p.parseUnary()
		return -v, ok
	case '~':
		p.pos++
		v, ok := p.parseUnary()
		return ^v, ok
	case '(':
		closeIdx := findMatchingParen([]byte(p.src), p.pos)
		if closeIdx < 0 {
			return 0, false
		}
		inner := strings.TrimSpace(p.src[p.pos+1 : closeIdx])
		if isCUDACastType(inner) {
			p.pos = closeIdx + 1
			return p.parseUnary()
		}
		p.pos++
		v, ok := p.parseBitOr()
		p.skipSpace()
		if !ok || p.pos >= len(p.src) || p.src[p.pos] != ')' {
			return 0, false
		}
		p.pos++
		return v, true
	}
	return p.parsePrimary()
}

func (p *cudaExprParser) parsePrimary() (int64, bool) {
	p.skipSpace()
	if p.pos >= len(p.src) {
		return 0, false
	}
	// Numeric literal.
	if p.src[p.pos] >= '0' && p.src[p.pos] <= '9' {
		start := p.pos
		for p.pos < len(p.src) && (isCUDAIdentByte(p.src[p.pos]) || p.src[p.pos] == '\'') {
			p.pos++
		}
		tok := strings.ReplaceAll(p.src[start:p.pos], "'", "")
		tok = strings.TrimRight(tok, "uUlL")
		if tok == "" {
			return 0, false
		}
		u, err := strconv.ParseUint(tok, 0, 63)
		if err != nil {
			return 0, false
		}
		return int64(u), true
	}
	// Identifier, sizeof, or static_cast.
	if isCUDAIdentByte(p.src[p.pos]) {
		start := p.pos
		for p.pos < len(p.src) && (isCUDAIdentByte(p.src[p.pos]) || p.src[p.pos] == ':') {
			p.pos++
		}
		ident := p.src[start:p.pos]
		if ident == "sizeof" {
			p.skipSpace()
			if p.pos >= len(p.src) || p.src[p.pos] != '(' {
				return 0, false
			}
			closeIdx := findMatchingParen([]byte(p.src), p.pos)
			if closeIdx < 0 {
				return 0, false
			}
			arg := p.src[p.pos+1 : closeIdx]
			p.pos = closeIdx + 1
			return lookupCUDASizeof(arg)
		}
		if ident == "static_cast" {
			p.skipSpace()
			if p.pos >= len(p.src) || p.src[p.pos] != '<' {
				return 0, false
			}
			endAngle := findMatchingAngle(p.src, p.pos)
			if endAngle < 0 || !isCUDACastType(p.src[p.pos+1:endAngle]) {
				return 0, false
			}
			p.pos = endAngle + 1
			p.skipSpace()
			if p.pos >= len(p.src) || p.src[p.pos] != '(' {
				return 0, false
			}
			p.pos++
			v, ok := p.parseBitOr()
			p.skipSpace()
			if !ok || p.pos >= len(p.src) || p.src[p.pos] != ')' {
				return 0, false
			}
			p.pos++
			return v, true
		}
		p.skipSpace()
		// Reject function calls, member accesses, or subscripts after an identifier.
		if p.pos < len(p.src) && (p.src[p.pos] == '(' || p.src[p.pos] == '[' || p.src[p.pos] == '.') {
			return 0, false
		}
		if p.env != nil {
			if c, ok := p.env[ident]; ok && c.Known {
				return c.Value, true
			}
		}
	}
	return 0, false
}
