package tileir

import (
	"bufio"
	"bytes"
	"fmt"
	"io"
	"regexp"
	"strings"
)

var (
	moduleRegex      = regexp.MustCompile(`cuda_tile\.module\s+@([a-zA-Z0-9_]+)`)
	funcHeaderHeadRe = regexp.MustCompile(`^(?:cuda_tile\.)?(entry|func)\s+@([a-zA-Z0-9_]+)\s*\(`)
	funcStartRe      = regexp.MustCompile(`^(?:cuda_tile\.)?(?:entry|func)\b`)
	locDefRe         = regexp.MustCompile(`^#([a-zA-Z0-9_]+)\s*=\s*(.*)`)
	ssaAssignRe      = regexp.MustCompile(`^((?:%[a-zA-Z0-9_]+(?::\d+)?(?:\s*,\s*)?)+)\s*=\s*(.*)`)
)

// Parse parses textual Tile IR from an io.Reader into an AST Module.
func Parse(r io.Reader) (*Module, error) {
	scanner := bufio.NewScanner(r)
	buf := make([]byte, 64*1024)
	scanner.Buffer(buf, 10*1024*1024)

	var lines []string
	for scanner.Scan() {
		lines = append(lines, scanner.Text())
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("reading tileir source: %w", err)
	}

	return parseLines(lines)
}

// ParseString parses textual Tile IR from a string.
func ParseString(s string) (*Module, error) {
	return Parse(strings.NewReader(s))
}

// ParseBytes parses textual Tile IR from a byte slice.
func ParseBytes(b []byte) (*Module, error) {
	return Parse(bytes.NewReader(b))
}

func parseLines(lines []string) (*Module, error) {
	mod := &Module{
		Locations: make(map[string]Location),
	}

	rawLocDefs := make(map[string]string)

	var curFn *Function
	var curBlock *Block
	var regions regionParser
	depth := 0

	for lineIdx := 0; lineIdx < len(lines); lineIdx++ {
		rawLine := lines[lineIdx]
		lineNum := lineIdx + 1
		trimmed := strings.TrimSpace(rawLine)

		if trimmed == "" {
			continue
		}

		// Comment line
		if strings.HasPrefix(trimmed, "//") {
			comment := strings.TrimSpace(strings.TrimPrefix(trimmed, "//"))
			if strings.HasPrefix(comment, "Producer:") {
				mod.Producer = strings.TrimSpace(strings.TrimPrefix(comment, "Producer:"))
			}
			mod.Comments = append(mod.Comments, comment)
			continue
		}

		// Module definition
		if m := moduleRegex.FindStringSubmatch(trimmed); len(m) == 2 {
			mod.Name = m[1]
			continue
		}

		// Location definition lines: #loc = ...
		if strings.HasPrefix(trimmed, "#") {
			if m := locDefRe.FindStringSubmatch(trimmed); len(m) > 2 {
				sym := m[1]
				rhs := withoutComment(m[2])
				// A debug attribute such as di_subprogram may span lines.
				if strings.HasPrefix(rhs, "#cuda_tile.di_") && strings.Contains(rhs, "<") && !strings.HasSuffix(rhs, ">") {
					parts := []string{rhs}
					for !strings.HasSuffix(parts[len(parts)-1], ">") {
						lineIdx++
						if lineIdx == len(lines) {
							return nil, fmt.Errorf("line %d: unclosed debug attribute #%s", lineNum, sym)
						}
						parts = append(parts, withoutComment(lines[lineIdx]))
					}
					rhs = strings.Join(parts, " ")
				}
				rawLocDefs[sym] = rhs
			}
			continue
		}

		if curFn == nil && strings.HasPrefix(trimmed, "cuda_tile.global ") {
			g, err := parseGlobal(trimmed)
			if err != nil {
				return nil, fmt.Errorf("line %d: %w", lineNum, err)
			}
			mod.Globals = append(mod.Globals, g)
			continue
		}

		// Function entry header
		if curFn == nil {
			if kind, name, paramsRaw, retRaw, optHints, locText, tail, openBrace, ok := parseFuncHeader(trimmed); ok {
				curFn = &Function{
					Name:      name,
					Entry:     kind == "entry",
					StartLine: lineNum,
					OptHints:  optHints,
				}
				curFn.Params = parseParams(paramsRaw)
				if retRaw != "" {
					curFn.Returns = parseReturns(retRaw)
				}

				// Accept a location in the header or after the closing brace.
				if body, suffix := splitLocation(tail); suffix != "" && strings.HasSuffix(body, "}") {
					tail, locText = body, suffix
				}
				curFn.LocRef, curFn.Loc = parseLocation(locText)

				curBlock = &Block{Name: "^bb0"}
				curFn.Blocks = append(curFn.Blocks, curBlock)
				if openBrace {
					if strings.HasSuffix(tail, "}") {
						body := strings.TrimSpace(strings.TrimSuffix(tail, "}"))
						if body != "" {
							op := parseOperation(body, lineNum)
							op.Raw = body
							curFn.Operations = append(curFn.Operations, op)
							curBlock.Operations = append(curBlock.Operations, op)
						}
						curFn.EndLine = lineNum
						mod.Functions = append(mod.Functions, curFn)
						curFn, curBlock = nil, nil
					} else {
						if tail != "" && !strings.HasPrefix(tail, "//") {
							return nil, fmt.Errorf("line %d: unexpected text after Tile IR function header", lineNum)
						}
						depth++
					}
				}
				continue
			}
		}

		if funcStartRe.MatchString(trimmed) {
			return nil, fmt.Errorf("line %d: malformed Tile IR function header", lineNum)
		}

		if curFn != nil && strings.HasPrefix(trimmed, "}") {
			if body, suffix := splitLocation(trimmed); body == "}" && suffix != "" {
				if n := len(regions.stack); n > 0 {
					op := regions.stack[n-1].op
					op.LocRef, op.Loc = parseLocation(suffix)
				} else {
					curFn.LocRef, curFn.Loc = parseLocation(suffix)
				}
				trimmed = body
			}
		}

		if curFn != nil && regions.line(curFn, curBlock, trimmed, rawLine, lineNum) {
			continue
		}

		// Block labels
		if strings.HasPrefix(trimmed, "^") && strings.HasSuffix(trimmed, ":") {
			if curFn != nil {
				curBlock = &Block{Name: strings.TrimSuffix(trimmed, ":")}
				curFn.Blocks = append(curFn.Blocks, curBlock)
			}
			continue
		}

		// A brace in a source filename does not open or close a block.
		body, _ := splitLocation(trimmed)
		if strings.Contains(body, "{") {
			depth++
		}
		if strings.Contains(body, "}") {
			depth--
			if depth <= 0 && curFn != nil {
				curFn.EndLine = lineNum
				mod.Functions = append(mod.Functions, curFn)
				curFn = nil
				curBlock = nil
				depth = 0
				continue
			}
		}

		// Inside function body: parse operations
		if curFn != nil {
			op := parseOperation(trimmed, lineNum)
			op.Raw = rawLine
			curFn.Operations = append(curFn.Operations, op)
			if curBlock != nil {
				curBlock.Operations = append(curBlock.Operations, op)
			}
		}
	}

	if curFn != nil {
		return nil, fmt.Errorf("line %d: unclosed Tile IR function %q", curFn.StartLine, curFn.Name)
	}

	// Resolve location symbols across all definitions
	if err := resolveLocations(mod, rawLocDefs); err != nil {
		return nil, err
	}

	return mod, nil
}

func parseFuncHeader(trimmed string) (kind, name, paramsRaw, retRaw, optHints, locText, tail string, openBrace, ok bool) {
	loc := funcHeaderHeadRe.FindStringSubmatchIndex(trimmed)
	if loc == nil {
		return "", "", "", "", "", "", "", false, false
	}
	kind = trimmed[loc[2]:loc[3]]
	name = trimmed[loc[4]:loc[5]]
	paramStart := loc[1] // right after '('

	depthParen, depthAngle, depthBrace := 1, 0, 0
	paramEnd := -1
	for i := paramStart; i < len(trimmed); i++ {
		switch trimmed[i] {
		case '(':
			depthParen++
		case ')':
			depthParen--
			if depthParen == 0 && depthAngle == 0 && depthBrace == 0 {
				paramEnd = i
			}
		case '<':
			depthAngle++
		case '>':
			if i > 0 && trimmed[i-1] == '-' {
				continue
			}
			if depthAngle > 0 {
				depthAngle--
			}
		case '{':
			depthBrace++
		case '}':
			if depthBrace > 0 {
				depthBrace--
			}
		}
		if paramEnd >= 0 {
			break
		}
	}
	if paramEnd < 0 {
		return "", "", "", "", "", "", "", false, false
	}
	paramsRaw = trimmed[paramStart:paramEnd]
	rest := strings.TrimSpace(trimmed[paramEnd+1:])
	if idx := findTopLevelBrace(rest); idx >= 0 {
		openBrace = true
		tail = strings.TrimSpace(rest[idx+1:])
		rest = strings.TrimSpace(rest[:idx])
	}
	rest, locText = splitLocation(rest)
	if idx := strings.Index(rest, "optimization_hints"); idx >= 0 {
		after := strings.TrimSpace(rest[idx+len("optimization_hints"):])
		if eq, hasEq := strings.CutPrefix(after, "="); hasEq {
			eq = strings.TrimSpace(eq)
			if strings.HasPrefix(eq, "<") {
				angle := 0
				end := -1
				for i := 0; i < len(eq); i++ {
					switch eq[i] {
					case '<':
						angle++
					case '>':
						angle--
						if angle == 0 {
							end = i + 1
						}
					}
					if end >= 0 {
						break
					}
				}
				if end > 0 {
					optHints = eq[:end]
					rest = strings.TrimSpace(rest[:idx] + " " + eq[end:])
				}
			}
		}
	}
	if afterArrow, hasArrow := strings.CutPrefix(rest, "->"); hasArrow {
		retRaw = strings.TrimSpace(afterArrow)
		rest = ""
	}
	if rest != "" && !strings.HasPrefix(rest, "//") {
		return "", "", "", "", "", "", "", false, false
	}
	return kind, name, paramsRaw, retRaw, optHints, locText, tail, openBrace, true
}

func findTopLevelBrace(s string) int {
	depthParen, depthAngle := 0, 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '"':
			i = endQuote(s, i)
		case '(':
			depthParen++
		case ')':
			if depthParen > 0 {
				depthParen--
			}
		case '<':
			depthAngle++
		case '>':
			if i > 0 && s[i-1] == '-' {
				continue
			}
			if depthAngle > 0 {
				depthAngle--
			}
		case '{':
			if depthParen == 0 && depthAngle == 0 {
				return i
			}
		}
	}
	return -1
}

func parseParams(raw string) []*Param {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil
	}
	var params []*Param
	parts := splitTopLevel(raw, ',')
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		colon := strings.Index(p, ":")
		if colon >= 0 {
			name := strings.TrimSpace(p[:colon])
			typStr := strings.TrimSpace(p[colon+1:])
			pm := &Param{
				Name: name,
				Type: typStr,
			}
			if t, err := ParseType(typStr); err == nil {
				pm.TypeVal = t
			}
			params = append(params, pm)
		} else {
			params = append(params, &Param{Name: p})
		}
	}
	return params
}

func parseReturns(raw string) []string {
	raw = strings.TrimSpace(raw)
	raw = strings.TrimSuffix(raw, "{")
	raw = strings.TrimSpace(raw)
	raw = strings.TrimPrefix(raw, "(")
	raw = strings.TrimSuffix(raw, ")")
	var rets []string
	for _, r := range splitTopLevel(raw, ',') {
		r = strings.TrimSpace(r)
		if r != "" {
			rets = append(rets, r)
		}
	}
	return rets
}

func parseOperation(stmt string, line int) *Operation {
	op := &Operation{Line: line}

	stmt, suffix := splitLocation(stmt)
	op.LocRef, op.Loc = parseLocation(suffix)

	// Check if this is an assignment: %res = ...
	if m := ssaAssignRe.FindStringSubmatch(stmt); len(m) > 2 {
		resPart := strings.TrimSpace(m[1])
		stmt = strings.TrimSpace(m[2])
		for _, p := range strings.Split(resPart, ",") {
			p = strings.TrimSpace(p)
			if p != "" {
				op.Results = append(op.Results, p)
			}
		}
	}

	// Extract type suffix after " : "
	if idx := findTopLevelColon(stmt); idx >= 0 {
		op.Type = strings.TrimSpace(stmt[idx+1:])
		if typ, err := ParseType(op.Type); err == nil {
			op.TypeVal = typ
		}
		stmt = strings.TrimSpace(stmt[:idx])
	}

	// Opcode is the first token of the remaining statement
	fields := strings.Fields(stmt)
	if len(fields) > 0 {
		op.OpCode = fields[0]
		if len(fields) > 1 {
			rest := strings.TrimSpace(stmt[len(op.OpCode):])
			op.Operands, op.Attributes = extractOperandsAndAttributes(rest)
		}
	}

	return op
}

func extractOperandsAndAttributes(s string) (operands []string, attributes string) {
	for _, tok := range SplitOperands(s) {
		tok = strings.TrimSpace(tok)
		if tok == "" {
			continue
		}
		if strings.HasPrefix(tok, "%") {
			operands = append(operands, tok)
		} else if strings.HasPrefix(tok, "<") || strings.HasPrefix(tok, "{") {
			if attributes == "" {
				attributes = tok
			} else {
				attributes += ", " + tok
			}
		} else {
			for _, sub := range strings.Fields(tok) {
				if strings.HasPrefix(sub, "%") {
					operands = append(operands, sub)
				}
			}
		}
	}
	return operands, attributes
}

func findTopLevelColon(s string) int {
	angle, brace, paren := 0, 0, 0
	for i := len(s) - 1; i >= 0; i-- {
		switch s[i] {
		case '>':
			if i > 0 && s[i-1] == '-' {
				// Arrow '->' is not a closing angle bracket
				continue
			}
			angle++
		case '<':
			if angle > 0 {
				angle--
			}
		case '}':
			brace++
		case '{':
			if brace > 0 {
				brace--
			}
		case ')':
			paren++
		case '(':
			if paren > 0 {
				paren--
			}
		case ':':
			if angle == 0 && brace == 0 && paren == 0 {
				if i > 0 && s[i-1] == ':' {
					continue
				}
				if i < len(s)-1 && s[i+1] == ':' {
					continue
				}
				return i
			}
		}
	}
	return -1
}

func splitTopLevel(s string, delim rune) []string {
	var parts []string
	angle, brace, paren := 0, 0, 0
	start := 0
	for i, r := range s {
		switch r {
		case '<':
			angle++
		case '>':
			if angle > 0 {
				angle--
			}
		case '{':
			brace++
		case '}':
			if brace > 0 {
				brace--
			}
		case '(':
			paren++
		case ')':
			if paren > 0 {
				paren--
			}
		default:
			if r == delim && angle == 0 && brace == 0 && paren == 0 {
				parts = append(parts, s[start:i])
				start = i + 1
			}
		}
	}
	if start < len(s) {
		parts = append(parts, s[start:])
	}
	return parts
}
