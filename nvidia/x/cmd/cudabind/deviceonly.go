package main

import (
	_ "embed"
	"strings"
)

//go:embed deviceonly.go
var deviceOnlySelfSource string

// emitDeviceOnlyRuntime emits the line-preserving CUDA host-declaration filter
// into g with all top-level identifiers prefixed by typePrefix.
func (g *gen) emitDeviceOnlyRuntime(typePrefix string) {
	const marker = "// ---- cudabind device-only runtime ----\n"
	idx := strings.Index(deviceOnlySelfSource, marker)
	if idx < 0 {
		panic("deviceonly.go: missing runtime marker")
	}
	code := deviceOnlySelfSource[idx+len(marker):]
	code = strings.ReplaceAll(code, "deviceOnlyCUDA", typePrefix+"DeviceOnly")
	code = strings.ReplaceAll(code, "doFilter_", typePrefix+"DO_")
	g.p("")
	g.WriteString(code)
}

// ---- cudabind device-only runtime ----

// deviceOnlyCUDA returns a copy of src with host-only system #includes,
// unannotated host functions (including <<<...>>> launcher wrappers), host-only
// record bodies, and non-device mutable global variables replaced by spaces.
// Every newline in src is preserved at its original line offset.
func deviceOnlyCUDA(src string) string {
	out := []byte(src)
	clean := doFilter_clean(src)
	ppKeep := make([]bool, len(src))
	blank := func(lo, hi int) {
		for k := lo; k < hi && k < len(out); k++ {
			if !ppKeep[k] && out[k] != '\n' && out[k] != '\r' {
				out[k] = ' '
			}
		}
	}

	type ppFrame struct {
		braceDepth     int
		containerCount int
	}
	type insertion struct {
		pos  int
		text string
	}
	var insertions []insertion
	scheduleConstexprExecAnnot := func(baseOffset int, seg string) {
		pos := doFilter_topLevelWordPos(seg, "constexpr")
		if pos < 0 {
			return
		}
		prefix := "__host__ __device__ "
		if doFilter_hasWord(seg[:pos], "__host__") {
			prefix = "__device__ "
		}
		insertions = append(insertions, insertion{pos: baseOffset + pos, text: prefix})
	}
	var ppStack []ppFrame
	var containers []int
	stmtEndMacros := make(map[string]bool)
	braceDepth := 0

	atLineStart := func(pos int) bool {
		for k := pos - 1; k >= 0; k-- {
			if clean[k] == '\n' {
				return true
			}
			if clean[k] != ' ' && clean[k] != '\t' && clean[k] != '\r' {
				return false
			}
		}
		return true
	}

	handlePP := func(hashPos int) int {
		lineStart := hashPos
		for lineStart > 0 && clean[lineStart-1] != '\n' {
			lineStart--
		}
		end := hashPos + 1
		for end < len(clean) {
			if clean[end] == '\n' {
				// Check for trailing backslash continuation before optional \r.
				bs := end - 1
				if bs >= hashPos && clean[bs] == '\r' {
					bs--
				}
				for bs >= hashPos && (clean[bs] == ' ' || clean[bs] == '\t') {
					bs--
				}
				if bs >= hashPos && src[bs] == '\\' {
					end++
					continue
				}
				end++
				break
			}
			end++
		}
		body := strings.TrimSpace(string(clean[hashPos+1 : end]))
		word := doFilter_firstIdent(body)
		elidePP := false
		keepConditional := false
		switch word {
		case "if", "ifdef", "ifndef":
			ppStack = append(ppStack, ppFrame{braceDepth: braceDepth, containerCount: len(containers)})
			keepConditional = true
		case "elif", "else":
			if len(ppStack) > 0 {
				top := ppStack[len(ppStack)-1]
				braceDepth = top.braceDepth
				if top.containerCount <= len(containers) {
					containers = containers[:top.containerCount]
				}
			}
			keepConditional = true
		case "endif":
			if len(ppStack) > 0 {
				ppStack = ppStack[:len(ppStack)-1]
			}
			keepConditional = true
		case "define":
			if strings.Contains(body, "<<<") {
				elidePP = true
				break
			}
			rest := strings.TrimSpace(body[len("define"):])
			mName := doFilter_firstIdent(rest)
			if mName != "" {
				afterName := rest[len(mName):]
				if strings.HasPrefix(afterName, "(") {
					if closeP := strings.IndexByte(afterName, ')'); closeP >= 0 {
						repl := strings.TrimSpace(afterName[closeP+1:])
						if strings.HasSuffix(repl, ";") {
							stmtEndMacros[mName] = true
						}
					}
				}
			}
		case "include":
			rawLine := string(src[hashPos+1 : end])
			if lt := strings.IndexByte(rawLine, '<'); lt >= 0 {
				if gt := strings.IndexByte(rawLine[lt+1:], '>'); gt >= 0 {
					hdr := strings.TrimSpace(rawLine[lt+1 : lt+1+gt])
					if doFilter_isHostSystemHeader(hdr) {
						elidePP = true
					}
				}
			}
		}
		if elidePP {
			blank(lineStart, end)
		} else if keepConditional || braceDepth == len(containers) {
			for k := lineStart; k < end && k < len(ppKeep); k++ {
				ppKeep[k] = true
			}
		}
		return end
	}

	n := len(clean)
	i := 0
	for i < n {
		c := clean[i]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			i++
			continue
		}
		if c == '#' && atLineStart(i) {
			i = handlePP(i)
			continue
		}
		if c == ';' && braceDepth == len(containers) {
			i++
			continue
		}
		if c == '}' && braceDepth == len(containers) {
			if len(containers) > 0 {
				containers = containers[:len(containers)-1]
				braceDepth--
			}
			i++
			continue
		}

		// Scan one top-level item starting at declStart.
		declStart := i
		topDepth := len(containers)
		parenDepth, bracketDepth, angleDepth := 0, 0, 0
		firstBrace, closeBrace := -1, -1
		firstEqBeforeBrace := -1
		lastMacroCallName := ""
		enteredContainer := false

		for i < n {
			ch := clean[i]
			if ch == '#' && atLineStart(i) {
				i = handlePP(i)
				continue
			}
			if firstBrace < 0 && braceDepth == topDepth && parenDepth == 0 && bracketDepth == 0 && doFilter_isIdentStart(ch) {
				endID := i + 1
				for endID < n && doFilter_isIdentCont(clean[endID]) {
					endID++
				}
				id := string(clean[i:endID])
				j := endID
				for j < n && (clean[j] == ' ' || clean[j] == '\t') {
					j++
				}
				if j < n && clean[j] == '(' && stmtEndMacros[id] {
					lastMacroCallName = id
				} else {
					lastMacroCallName = ""
				}
				i = endID - 1
			}
			switch ch {
			case '(':
				if braceDepth == topDepth {
					parenDepth++
				}
			case ')':
				if braceDepth == topDepth && parenDepth > 0 {
					parenDepth--
					if parenDepth == 0 && firstBrace < 0 && lastMacroCallName != "" {
						i++
						goto classify
					}
				}
			case '[':
				if braceDepth == topDepth && parenDepth == 0 {
					bracketDepth++
				}
			case ']':
				if braceDepth == topDepth && parenDepth == 0 && bracketDepth > 0 {
					bracketDepth--
				}
			case '<':
				if firstBrace < 0 && firstEqBeforeBrace < 0 && braceDepth == topDepth && parenDepth == 0 && bracketDepth == 0 {
					angleDepth++
				}
			case '>':
				if firstBrace < 0 && firstEqBeforeBrace < 0 && braceDepth == topDepth && parenDepth == 0 && bracketDepth == 0 && angleDepth > 0 {
					angleDepth--
				}
			case '=':
				if firstBrace < 0 && braceDepth == topDepth && parenDepth == 0 && bracketDepth == 0 && angleDepth == 0 && firstEqBeforeBrace < 0 {
					// Ignore ==, !=, <=, >=.
					prev := byte(0)
					if i > declStart {
						prev = clean[i-1]
					}
					next := byte(0)
					if i+1 < n {
						next = clean[i+1]
					}
					if next != '=' && prev != '=' && prev != '!' && prev != '<' && prev != '>' {
						firstEqBeforeBrace = i
					}
				}
			case '{':
				if firstBrace < 0 && braceDepth == topDepth && parenDepth == 0 && bracketDepth == 0 {
					head := strings.TrimSpace(string(clean[declStart:i]))
					if firstEqBeforeBrace < 0 && doFilter_isContainerHead(head) {
						braceDepth++
						containers = append(containers, braceDepth)
						i++
						enteredContainer = true
						break
					}
					firstBrace = i
				}
				braceDepth++
			case '}':
				if braceDepth > topDepth {
					braceDepth--
					if braceDepth == topDepth && firstBrace >= 0 && closeBrace < 0 {
						closeBrace = i
						head := strings.TrimSpace(string(clean[declStart:firstBrace]))
						if firstEqBeforeBrace < 0 && !doFilter_isRecordOrEnumHead(head) {
							// Function definition ends at '}'.
							i++
							goto classify
						}
					}
				} else {
					// Unmatched '}' closing an enclosing container.
					goto classify
				}
			case ';':
				if braceDepth == topDepth && parenDepth == 0 && bracketDepth == 0 {
					if firstBrace < 0 || closeBrace >= 0 {
						i++
						goto classify
					}
				}
			}
			if enteredContainer {
				break
			}
			i++
		}
		if enteredContainer {
			continue
		}

	classify:
		declEnd := i
		if declEnd <= declStart {
			continue
		}
		headEnd := declEnd
		if firstBrace >= 0 {
			headEnd = firstBrace
		}
		head := strings.TrimSpace(string(clean[declStart:headEnd]))
		full := string(clean[declStart:declEnd])
		trimmedFull := strings.TrimSpace(full)
		if trimmedFull == "" {
			continue
		}
		if firstBrace < 0 && trimmedFull[len(trimmedFull)-1] != ';' {
			// Statement-generating macro invocation (e.g. GGML_TABLE_BEGIN/END) where ';' is inside macro body.
			continue
		}

		// 1. static_assert / using / simple typedef.
		fw := doFilter_firstIdent(head)
		if fw == "static_assert" {
			if doFilter_mentionsHostToken(full) {
				blank(declStart, declEnd)
			}
			continue
		}
		if fw == "using" {
			if doFilter_mentionsHostToken(full) {
				blank(declStart, declEnd)
			}
			continue
		}
		if fw == "typedef" && firstBrace < 0 {
			if doFilter_mentionsHostToken(full) {
				blank(declStart, declEnd)
			}
			continue
		}

		// 2. Enum definition or forward declaration: always keep.
		if firstEqBeforeBrace < 0 && doFilter_isEnumHead(head) {
			continue
		}

		// 3. Struct / class / union definition or forward declaration.
		if firstEqBeforeBrace < 0 && doFilter_isRecordHead(head) {
			if firstBrace >= 0 && closeBrace > firstBrace {
				body := string(clean[firstBrace+1 : closeBrace])
				if doFilter_isHostOnlyRecord(head, body) {
					if fwdEnd := doFilter_forwardDeclCut(clean, declStart, firstBrace, closeBrace, declEnd); fwdEnd > 0 {
						blank(fwdEnd, declEnd-1)
					} else {
						blank(declStart, declEnd)
					}
				} else {
					for _, relPos := range doFilter_unannotatedConstexprMemberOffsets(body) {
						insertions = append(insertions, insertion{pos: firstBrace + 1 + relPos, text: "__host__ __device__ "})
					}
				}
			}
			continue
		}

		// 4. Function declaration or definition.
		if firstEqBeforeBrace < 0 && doFilter_hasFuncParen(head) {
			if doFilter_hasExplicitDeviceFuncQual(head) {
				continue
			}
			if doFilter_hasWord(head, "constexpr") {
				scheduleConstexprExecAnnot(declStart, string(clean[declStart:headEnd]))
				continue
			}
			blank(declStart, declEnd)
			continue
		}

		// 5. File-scope / namespace-scope variable declaration.
		varHead := head
		if firstEqBeforeBrace >= declStart && firstEqBeforeBrace < headEnd {
			varHead = strings.TrimSpace(string(clean[declStart:firstEqBeforeBrace]))
		}
		if doFilter_hasDeviceVarQual(varHead) {
			continue
		}
		if firstEqBeforeBrace >= declStart &&
			!strings.Contains(varHead, "*") &&
			doFilter_hasWord(varHead, "const") &&
			!doFilter_mentionsHostToken(full) {
			init := string(clean[firstEqBeforeBrace+1 : declEnd])
			if !doFilter_hasHostCallInConstInit(init) {
				continue
			}
		}
		blank(declStart, declEnd)
	}

	if len(insertions) == 0 {
		return string(out)
	}
	var b strings.Builder
	b.Grow(len(out) + len(insertions)*20)
	prev := 0
	for _, ins := range insertions {
		if ins.pos < prev || ins.pos > len(out) {
			continue
		}
		b.Write(out[prev:ins.pos])
		b.WriteString(ins.text)
		prev = ins.pos
	}
	b.Write(out[prev:])
	return b.String()
}

func doFilter_isIdentStart(b byte) bool {
	return 'a' <= b && b <= 'z' || 'A' <= b && b <= 'Z' || b == '_'
}

func doFilter_isIdentCont(b byte) bool {
	return doFilter_isIdentStart(b) || '0' <= b && b <= '9'
}

func doFilter_clean(src string) []byte {
	n := len(src)
	out := make([]byte, n)
	copy(out, src)
	i := 0
	for i < n {
		// Line comment.
		if i+1 < n && src[i] == '/' && src[i+1] == '/' {
			out[i], out[i+1] = ' ', ' '
			i += 2
			for i < n && src[i] != '\n' {
				if out[i] != '\r' {
					out[i] = ' '
				}
				i++
			}
			continue
		}
		// Block comment.
		if i+1 < n && src[i] == '/' && src[i+1] == '*' {
			out[i], out[i+1] = ' ', ' '
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				if out[i] != '\n' && out[i] != '\r' {
					out[i] = ' '
				}
				i++
			}
			if i+1 < n {
				out[i], out[i+1] = ' ', ' '
				i += 2
			}
			continue
		}
		// C++11 raw string literal R"delim(...)delim".
		if src[i] == 'R' && i+1 < n && src[i+1] == '"' && (i == 0 || !doFilter_isIdentCont(src[i-1]) || doFilter_isRawStringPrefix(src, i)) {
			openParen := strings.IndexByte(src[i+2:], '(')
			if openParen >= 0 && openParen <= 16 {
				delim := src[i+2 : i+2+openParen]
				if !strings.ContainsAny(delim, " \t\r\n)\\") {
					endSeq := ")" + delim + "\""
					closeIdx := strings.Index(src[i+2+openParen+1:], endSeq)
					if closeIdx >= 0 {
						endPos := i + 2 + openParen + 1 + closeIdx + len(endSeq)
						for k := i; k < endPos; k++ {
							if out[k] != '\n' && out[k] != '\r' {
								out[k] = ' '
							}
						}
						i = endPos
						continue
					}
				}
			}
		}
		// Normal string literal (preserve "C" and "C++" for extern linkage specs).
		if src[i] == '"' {
			start := i
			i++
			for i < n && src[i] != '"' {
				if src[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				i++
			}
			if i < n {
				i++
			}
			lit := src[start:i]
			if lit != `"C"` && lit != `"C++"` {
				out[start] = '"'
				for k := start + 1; k < i-1; k++ {
					if out[k] != '\n' && out[k] != '\r' {
						out[k] = ' '
					}
				}
				if i-1 > start {
					out[i-1] = '"'
				}
			}
			continue
		}
		// Character literal vs C++14 digit separator (e.g. 1'000'000 or 0xffff'ffff).
		if src[i] == '\'' {
			if doFilter_isDigitSeparator(src, i) {
				i++
				continue
			}
			out[i] = ' '
			i++
			for i < n && src[i] != '\'' && src[i] != '\n' {
				if src[i] == '\\' && i+1 < n {
					if out[i] != '\r' {
						out[i] = ' '
					}
					if out[i+1] != '\n' && out[i+1] != '\r' {
						out[i+1] = ' '
					}
					i += 2
					continue
				}
				if out[i] != '\r' {
					out[i] = ' '
				}
				i++
			}
			if i < n && src[i] == '\'' {
				out[i] = ' '
				i++
			}
			continue
		}
		i++
	}
	return out
}

func doFilter_isRawStringPrefix(src string, rPos int) bool {
	// Optional encoding prefix before R"...": L, u, U, u8.
	start := rPos
	for start > 0 && doFilter_isIdentCont(src[start-1]) {
		start--
	}
	p := src[start:rPos]
	return p == "" || p == "L" || p == "u" || p == "U" || p == "u8"
}

func doFilter_isDigitSeparator(src string, qPos int) bool {
	if qPos == 0 || !doFilter_isIdentCont(src[qPos-1]) {
		return false
	}
	start := qPos
	for start > 0 && doFilter_isIdentCont(src[start-1]) {
		start--
	}
	tok := src[start:qPos]
	if tok == "L" || tok == "u" || tok == "U" || tok == "u8" {
		return false
	}
	return true
}

func doFilter_firstIdent(s string) string {
	i := 0
	for i < len(s) && !doFilter_isIdentStart(s[i]) {
		i++
	}
	start := i
	for i < len(s) && doFilter_isIdentCont(s[i]) {
		i++
	}
	return s[start:i]
}

func doFilter_hasWord(s, word string) bool {
	if len(word) == 0 || len(s) < len(word) {
		return false
	}
	i := 0
	for i <= len(s)-len(word) {
		idx := strings.Index(s[i:], word)
		if idx < 0 {
			return false
		}
		pos := i + idx
		beforeOK := pos == 0 || !doFilter_isIdentCont(s[pos-1])
		afterPos := pos + len(word)
		afterOK := afterPos == len(s) || !doFilter_isIdentCont(s[afterPos])
		if beforeOK && afterOK {
			return true
		}
		i = pos + 1
	}
	return false
}

func doFilter_isContainerHead(head string) bool {
	h := strings.TrimSpace(head)
	if h == `extern "C"` || h == `extern "C++"` {
		return true
	}
	if s, ok := strings.CutPrefix(h, "inline"); ok && len(s) > 0 && !doFilter_isIdentCont(s[0]) {
		h = strings.TrimSpace(s)
	}
	s, ok := strings.CutPrefix(h, "namespace")
	if !ok || (len(s) > 0 && doFilter_isIdentCont(s[0])) {
		return false
	}
	rest := strings.TrimSpace(s)
	if rest == "" {
		return true
	}
	for part := range strings.SplitSeq(rest, "::") {
		part = strings.TrimSpace(part)
		if part == "" || !doFilter_isIdentStart(part[0]) {
			return false
		}
		for i := 1; i < len(part); i++ {
			if !doFilter_isIdentCont(part[i]) {
				return false
			}
		}
	}
	return true
}

// doFilter_stripTemplateAndAttrs removes leading template<...> headers and
// [[...]] / __attribute__((...)) / alignas(...) / __align__(...) annotations.
func doFilter_stripTemplateAndAttrs(head string) string {
	s := strings.TrimSpace(head)
	for s != "" {
		if strings.HasPrefix(s, "[[") {
			depth := 0
			i := 0
			for i < len(s) {
				if s[i] == '[' {
					depth++
				} else if s[i] == ']' {
					depth--
					if depth == 0 {
						i++
						break
					}
				}
				i++
			}
			s = strings.TrimSpace(s[i:])
			continue
		}
		word := ""
		if len(s) > 0 && doFilter_isIdentStart(s[0]) {
			end := 1
			for end < len(s) && doFilter_isIdentCont(s[end]) {
				end++
			}
			word = s[:end]
		}
		if word == "template" {
			rest := strings.TrimSpace(s[len(word):])
			if strings.HasPrefix(rest, "<") {
				angle, paren := 0, 0
				i := 0
				for i < len(rest) {
					switch rest[i] {
					case '(':
						paren++
					case ')':
						if paren > 0 {
							paren--
						}
					case '<':
						if paren == 0 {
							angle++
						}
					case '>':
						if paren == 0 {
							angle--
							if angle == 0 {
								i++
								goto strippedTemplate
							}
						}
					}
					i++
				}
			strippedTemplate:
				s = strings.TrimSpace(rest[i:])
				continue
			}
		}
		if word == "__attribute__" || word == "__launch_bounds__" || word == "alignas" || word == "__align__" {
			rest := strings.TrimSpace(s[len(word):])
			if strings.HasPrefix(rest, "(") {
				paren := 0
				i := 0
				for i < len(rest) {
					if rest[i] == '(' {
						paren++
					} else if rest[i] == ')' {
						paren--
						if paren == 0 {
							i++
							break
						}
					}
					i++
				}
				s = strings.TrimSpace(rest[i:])
				continue
			}
		}
		break
	}
	return s
}

func doFilter_hasTopLevelParenOutsideAngles(s string) bool {
	angle, paren := 0, 0
	i := 0
	for i < len(s) {
		// Skip attribute paren groups such as alignas(16), __align__(16), __attribute__((...)).
		if angle == 0 && paren == 0 && doFilter_isIdentStart(s[i]) {
			end := i + 1
			for end < len(s) && doFilter_isIdentCont(s[end]) {
				end++
			}
			w := s[i:end]
			if w == "alignas" || w == "__align__" || w == "__attribute__" || w == "__launch_bounds__" || w == "decltype" {
				j := end
				for j < len(s) && (s[j] == ' ' || s[j] == '\t' || s[j] == '\r' || s[j] == '\n') {
					j++
				}
				if j < len(s) && s[j] == '(' {
					p := 0
					for j < len(s) {
						if s[j] == '(' {
							p++
						} else if s[j] == ')' {
							p--
							if p == 0 {
								j++
								break
							}
						}
						j++
					}
					i = j
					continue
				}
			}
			i = end
			continue
		}
		switch s[i] {
		case '<':
			if paren == 0 {
				angle++
			}
		case '>':
			if paren == 0 && angle > 0 {
				angle--
			}
		case '(':
			if angle == 0 {
				return true
			}
			paren++
		case ')':
			if paren > 0 {
				paren--
			}
		}
		i++
	}
	return false
}

func doFilter_isEnumHead(head string) bool {
	s := doFilter_stripTemplateAndAttrs(head)
	if after, ok := strings.CutPrefix(s, "typedef"); ok && len(after) > 0 && !doFilter_isIdentCont(after[0]) {
		s = strings.TrimSpace(after)
	}
	if after, ok := strings.CutPrefix(s, "enum"); ok && (len(after) == 0 || !doFilter_isIdentCont(after[0])) {
		return !doFilter_hasTopLevelParenOutsideAngles(after)
	}
	return false
}

func doFilter_isRecordHead(head string) bool {
	s := doFilter_stripTemplateAndAttrs(head)
	if after, ok := strings.CutPrefix(s, "typedef"); ok && len(after) > 0 && !doFilter_isIdentCont(after[0]) {
		s = strings.TrimSpace(after)
	}
	for _, kw := range []string{"struct", "class", "union"} {
		if after, ok := strings.CutPrefix(s, kw); ok && (len(after) == 0 || !doFilter_isIdentCont(after[0])) {
			return !doFilter_hasTopLevelParenOutsideAngles(after)
		}
	}
	return false
}

func doFilter_isRecordOrEnumHead(head string) bool {
	return doFilter_isEnumHead(head) || doFilter_isRecordHead(head)
}

func doFilter_hasFuncParen(head string) bool {
	s := doFilter_stripTemplateAndAttrs(head)
	return doFilter_hasTopLevelParenOutsideAngles(s)
}

func doFilter_hasExplicitDeviceFuncQual(head string) bool {
	return doFilter_hasWord(head, "__global__") ||
		doFilter_hasWord(head, "__tile_global__") ||
		doFilter_hasWord(head, "__device__")
}

func doFilter_hasDeviceFuncQual(head string) bool {
	return doFilter_hasExplicitDeviceFuncQual(head) ||
		doFilter_hasWord(head, "constexpr")
}

func doFilter_hasDeviceVarQual(head string) bool {
	return doFilter_hasWord(head, "__device__") ||
		doFilter_hasWord(head, "__constant__") ||
		doFilter_hasWord(head, "__shared__") ||
		doFilter_hasWord(head, "__managed__") ||
		doFilter_hasWord(head, "constexpr")
}

func doFilter_topLevelWordPos(s, word string) int {
	angle, paren, bracket := 0, 0, 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '(':
			paren++
		case ')':
			if paren > 0 {
				paren--
			}
		case '[':
			bracket++
		case ']':
			if bracket > 0 {
				bracket--
			}
		case '<':
			if paren == 0 && bracket == 0 {
				angle++
			}
		case '>':
			if paren == 0 && bracket == 0 && angle > 0 {
				angle--
			}
		default:
			if angle == 0 && paren == 0 && bracket == 0 && doFilter_isIdentStart(s[i]) {
				end := i + 1
				for end < len(s) && doFilter_isIdentCont(s[end]) {
					end++
				}
				if s[i:end] == word {
					return i
				}
				i = end - 1
			}
		}
	}
	return -1
}

func doFilter_unannotatedConstexprMemberOffsets(body string) []int {
	var offsets []int
	n := len(body)
	i := 0
	for i < n {
		for i < n && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n' || body[i] == ';') {
			i++
		}
		if i >= n {
			break
		}
		if body[i] == '#' {
			for i < n && body[i] != '\n' {
				i++
			}
			continue
		}
		mStart := i
		paren, bracket, brace := 0, 0, 0
		eqBeforeBrace := false
		mBrace := -1
		for i < n {
			ch := body[i]
			if ch == '#' && brace == 0 {
				for i < n && body[i] != '\n' {
					i++
				}
				continue
			}
			switch ch {
			case '(':
				if brace == 0 {
					paren++
				}
			case ')':
				if brace == 0 && paren > 0 {
					paren--
				}
			case '[':
				if brace == 0 && paren == 0 {
					bracket++
				}
			case ']':
				if brace == 0 && paren == 0 && bracket > 0 {
					bracket--
				}
			case '=':
				if mBrace < 0 && brace == 0 && paren == 0 && bracket == 0 {
					eqBeforeBrace = true
				}
			case '{':
				if brace == 0 && mBrace < 0 {
					mBrace = i
				}
				brace++
			case '}':
				if brace > 0 {
					brace--
					if brace == 0 && mBrace >= 0 {
						rawHead := body[mStart:mBrace]
						mHead := strings.TrimSpace(rawHead)
						if !eqBeforeBrace && !doFilter_isRecordOrEnumHead(mHead) && doFilter_hasFuncParen(mHead) {
							if !doFilter_hasExplicitDeviceFuncQual(mHead) && !doFilter_hasWord(mHead, "__host__") && doFilter_hasWord(mHead, "constexpr") {
								if pos := doFilter_topLevelWordPos(rawHead, "constexpr"); pos >= 0 {
									offsets = append(offsets, mStart+pos)
								}
							}
						}
						i++
						goto nextM
					}
				}
			case ';':
				if brace == 0 && paren == 0 && bracket == 0 {
					i++
					goto nextM
				}
			}
			i++
		}
	nextM:
	}
	return offsets
}

func doFilter_isHostSystemHeader(hdr string) bool {
	for _, pfx := range []string{
		"sys/", "arpa/", "netinet/", "linux/", "nvtx3/",
		"hip/", "hipblas", "hipcub/", "rocblas/", "rocwmma/", "rccl/", "sycl/", "musa",
	} {
		if strings.HasPrefix(hdr, pfx) {
			return true
		}
	}
	switch hdr {
	case "fcntl.h", "unistd.h", "pthread.h", "dlfcn.h", "dirent.h", "sched.h", "poll.h", "semaphore.h",
		"time.h", "ctime", "errno.h", "cerrno", "signal.h", "csignal", "stdarg.h", "cstdarg",
		"stdio.h", "cstdio", "stdlib.h", "cstdlib", "ctype.h", "cctype",
		"cuda_runtime.h", "cuda_runtime_api.h", "cuda.h",
		"cublas_v2.h", "cublas.h", "cublasLt.h", "cublas_api.h", "nccl.h", "nvToolsExt.h",
		"algorithm", "array", "atomic", "chrono", "condition_variable", "exception",
		"filesystem", "fstream", "functional", "future", "iomanip", "ios", "iosfwd",
		"iostream", "istream", "iterator", "list", "locale", "map", "memory", "mutex",
		"new", "numeric", "optional", "ostream", "queue", "random", "ratio", "regex",
		"set", "shared_mutex", "sstream", "stack", "stdexcept", "string", "string_view",
		"system_error", "thread", "unordered_map", "unordered_set", "variant", "vector":
		return true
	}
	return false
}

func doFilter_mentionsHostToken(s string) bool {
	for _, sub := range []string{
		"std::string", "std::vector", "std::unordered_map", "std::unordered_set",
		"std::map", "std::set", "std::list", "std::deque", "std::queue",
		"std::mutex", "std::recursive_mutex", "std::shared_mutex",
		"std::lock_guard", "std::unique_lock", "std::condition_variable",
		"std::thread", "std::atomic", "std::unique_ptr", "std::shared_ptr",
		"std::weak_ptr", "std::function", "std::array",
		"std::ifstream", "std::ofstream", "std::stringstream", "std::ostringstream",
	} {
		if strings.Contains(s, sub) {
			return true
		}
	}
	for _, tok := range []string{
		"pthread_mutex_t", "pthread_cond_t", "pthread_rwlock_t", "pthread_once_t", "pthread_t",
		"sem_t", "FILE",
		"cudaStream_t", "cudaEvent_t", "cudaGraph_t", "cudaGraphExec_t", "cudaGraphNode_t", "cudaMemPool_t",
		"cublasHandle_t", "cublasLtHandle_t", "cublasStatus_t", "ncclComm_t",
		"CUcontext", "CUmodule", "CUfunction", "CUstream", "CUevent", "CUresult", "CUmemGenericAllocationHandle",
	} {
		if doFilter_hasWord(s, tok) {
			return true
		}
	}
	return false
}

func doFilter_isHostOnlyRecord(head, body string) bool {
	if doFilter_mentionsHostToken(head) || doFilter_mentionsHostToken(body) {
		return true
	}
	if doFilter_hasWord(body, "virtual") {
		return true
	}
	// Scan top-level members of body for any non-__device__, non-constexpr member function body.
	n := len(body)
	i := 0
	for i < n {
		for i < n && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n' || body[i] == ';') {
			i++
		}
		if i >= n {
			break
		}
		if body[i] == '#' {
			for i < n && body[i] != '\n' {
				i++
			}
			continue
		}
		mStart := i
		paren, bracket, brace := 0, 0, 0
		eqBeforeBrace := false
		mBrace := -1
		for i < n {
			ch := body[i]
			if ch == '#' && brace == 0 {
				for i < n && body[i] != '\n' {
					i++
				}
				continue
			}
			switch ch {
			case '(':
				if brace == 0 {
					paren++
				}
			case ')':
				if brace == 0 && paren > 0 {
					paren--
				}
			case '[':
				if brace == 0 && paren == 0 {
					bracket++
				}
			case ']':
				if brace == 0 && paren == 0 && bracket > 0 {
					bracket--
				}
			case '=':
				if mBrace < 0 && brace == 0 && paren == 0 && bracket == 0 {
					eqBeforeBrace = true
				}
			case '{':
				if brace == 0 && mBrace < 0 {
					mBrace = i
				}
				brace++
			case '}':
				if brace > 0 {
					brace--
					if brace == 0 && mBrace >= 0 {
						mHead := strings.TrimSpace(body[mStart:mBrace])
						if !eqBeforeBrace && !doFilter_isRecordOrEnumHead(mHead) && doFilter_hasFuncParen(mHead) {
							if !doFilter_hasDeviceFuncQual(mHead) {
								return true
							}
						}
						i++
						goto nextMember
					}
				}
			case ';':
				if brace == 0 && paren == 0 && bracket == 0 {
					i++
					goto nextMember
				}
			}
			i++
		}
	nextMember:
	}
	return false
}

// doFilter_forwardDeclCut returns the byte offset from which to blank up to
// declEnd-1 so that a named non-typedef host struct/class becomes a valid
// forward declaration "struct Name;", or -1 if the whole record must be blanked.
func doFilter_forwardDeclCut(clean []byte, declStart, firstBrace, closeBrace, declEnd int) int {
	head := string(clean[declStart:firstBrace])
	if doFilter_hasWord(head, "typedef") {
		return -1
	}
	if strings.TrimSpace(string(clean[closeBrace+1:declEnd-1])) != "" {
		return -1
	}
	// Cut at single ':' base-specifier (not '::') if present outside <...>/() before '{', else at firstBrace.
	angle, paren := 0, 0
	for k := declStart; k < firstBrace; k++ {
		switch clean[k] {
		case '(':
			paren++
		case ')':
			if paren > 0 {
				paren--
			}
		case '<':
			if paren == 0 {
				angle++
			}
		case '>':
			if paren == 0 && angle > 0 {
				angle--
			}
		case ':':
			if angle == 0 && paren == 0 {
				isScope := (k+1 < firstBrace && clean[k+1] == ':') || (k > declStart && clean[k-1] == ':')
				if !isScope {
					// Ensure there is an identifier before ':'.
					if doFilter_firstIdent(strings.TrimSpace(string(clean[declStart:k]))) != "" {
						return k
					}
				}
			}
		}
	}
	// Verify the record has a name after struct/class/union (not anonymous).
	s := doFilter_stripTemplateAndAttrs(head)
	for _, kw := range []string{"struct", "class", "union"} {
		if after, ok := strings.CutPrefix(s, kw); ok && len(after) > 0 && !doFilter_isIdentCont(after[0]) {
			rest := doFilter_stripTemplateAndAttrs(after)
			if doFilter_firstIdent(rest) != "" {
				return firstBrace
			}
		}
	}
	return -1
}

func doFilter_hasHostCallInConstInit(init string) bool {
	// Detect identifier(...) calls in a file-scope const initializer other than sizeof/alignof.
	i := 0
	for i < len(init) {
		if doFilter_isIdentStart(init[i]) {
			start := i
			i++
			for i < len(init) && doFilter_isIdentCont(init[i]) {
				i++
			}
			word := init[start:i]
			j := i
			for j < len(init) && (init[j] == ' ' || init[j] == '\t' || init[j] == '\r' || init[j] == '\n') {
				j++
			}
			if j < len(init) && init[j] == '(' {
				switch word {
				case "sizeof", "alignof", "__alignof__", "static_cast", "reinterpret_cast", "const_cast",
					"int", "unsigned", "long", "float", "double", "bool",
					"int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t", "size_t", "uintptr_t":
				default:
					return true
				}
			}
			continue
		}
		i++
	}
	return false
}
