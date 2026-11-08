package cudaptx

import (
	"fmt"
	"strings"
)

// RegBudgetConfig configures per-entry .maxnreg specialization and cold-callee
// isolation for whole-program megakernel PTX modules.
type RegBudgetConfig struct {
	// EntryMaxRegs maps .entry kernel names (for example "go_partitioned_vm")
	// to a .maxnreg N directive to inject before the entry body's opening "{",
	// or to replace an existing .maxnreg directive on that entry.
	EntryMaxRegs map[string]int

	// ColdNoInlineFuncs lists device .func names (for example
	// "gpu_doom_worker_always") whose definitions should be isolated as cold
	// callees with a leading `.pragma "nounroll";` directive in their body.
	ColdNoInlineFuncs []string

	// DynamicSetMaxNReg enables Hopper/Blackwell dynamic warp register
	// reallocation helpers (setmaxnreg.inc / setmaxnreg.dec).
	DynamicSetMaxNReg bool
}

// Validate checks that every entry in EntryMaxRegs has a non-empty kernel name
// and a register budget in the valid PTX ISA range [16, 255].
func (c RegBudgetConfig) Validate() error {
	for name, regs := range c.EntryMaxRegs {
		if strings.TrimSpace(name) == "" {
			return fmt.Errorf("cudaptx: regbudget: empty entry kernel name")
		}
		if regs < 16 || regs > 255 {
			return fmt.Errorf("cudaptx: regbudget: entry %q maxnreg %d out of range [16, 255]", name, regs)
		}
	}
	return nil
}

// RegBudgetReport summarizes the transformations applied by [SpecializeRegBudget].
type RegBudgetReport struct {
	ModifiedEntries   []string
	IsolatedColdFuncs []string
	EntryMaxRegs      map[string]int
}

// EmitSetMaxNRegPTX returns a Hopper/Blackwell inline PTX statement that
// dynamically increases or decreases the calling warp's register allocation.
//
// Per the PTX ISA specification for setmaxnreg, action must be "inc" or "dec",
// regs must be in [24, 256], and regs must be a multiple of 8.
func EmitSetMaxNRegPTX(action string, regs int) (string, error) {
	if action != "inc" && action != "dec" {
		return "", fmt.Errorf("cudaptx: setmaxnreg: invalid action %q (want \"inc\" or \"dec\")", action)
	}
	if regs < 24 || regs > 256 {
		return "", fmt.Errorf("cudaptx: setmaxnreg: register count %d out of range [24, 256]", regs)
	}
	if regs%8 != 0 {
		return "", fmt.Errorf("cudaptx: setmaxnreg: register count %d must be a multiple of 8", regs)
	}
	return fmt.Sprintf("setmaxnreg.%s.sync.aligned.u32 %d;", action, regs), nil
}

// SpecializeRegBudget rewrites ptx according to cfg by injecting or updating
// per-entry .maxnreg directives and isolating cold .func definitions with
// `.pragma "nounroll";`.
func SpecializeRegBudget(ptx string, cfg RegBudgetConfig) (string, RegBudgetReport, error) {
	if err := cfg.Validate(); err != nil {
		return "", RegBudgetReport{}, err
	}

	report := RegBudgetReport{
		EntryMaxRegs: make(map[string]int, len(cfg.EntryMaxRegs)),
	}

	coldSet := make(map[string]bool, len(cfg.ColdNoInlineFuncs))
	for _, fn := range cfg.ColdNoInlineFuncs {
		if fn = strings.TrimSpace(fn); fn != "" {
			coldSet[fn] = true
		}
	}

	spans := scanTopLevelDefinitions(ptx)
	if len(spans) == 0 {
		return ptx, report, nil
	}

	var out strings.Builder
	out.Grow(len(ptx) + 128)
	cursor := 0

	for _, sp := range spans {
		if sp.isEntry && !sp.hasExtern {
			if regs, ok := cfg.EntryMaxRegs[sp.name]; ok {
				out.WriteString(ptx[cursor:sp.afterSigIdx])
				tuning := ptx[sp.afterSigIdx:sp.braceOpenIdx]
				out.WriteString(replaceOrInjectMaxNReg(tuning, regs))
				out.WriteByte('{')
				cursor = sp.braceOpenIdx + 1
				report.ModifiedEntries = append(report.ModifiedEntries, sp.name)
				report.EntryMaxRegs[sp.name] = regs
				continue
			}
		}

		if !sp.isEntry && !sp.hasExtern && coldSet[sp.name] {
			out.WriteString(ptx[cursor : sp.braceOpenIdx+1])
			body := ptx[sp.braceOpenIdx+1 : sp.braceCloseIdx]
			out.WriteString(injectColdPragma(body))
			cursor = sp.braceCloseIdx
			report.IsolatedColdFuncs = append(report.IsolatedColdFuncs, sp.name)
		}
	}

	out.WriteString(ptx[cursor:])
	return out.String(), report, nil
}

type defSpan struct {
	name          string
	isEntry       bool
	hasExtern     bool
	afterSigIdx   int
	braceOpenIdx  int
	braceCloseIdx int
}

// scanTopLevelDefinitions locates top-level .entry and .func definitions that
// have a "{ ... }" body in ptx. Forward declarations ending in ";" are skipped.
func scanTopLevelDefinitions(ptx string) []defSpan {
	var spans []defSpan
	n := len(ptx)
	i := 0
	braceDepth := 0
	parenDepth := 0
	stmtHasExtern := false

	for i < n {
		if next, skipped := skipTrivia(ptx, i); skipped {
			i = next
			continue
		}
		c := ptx[i]
		if c == '"' {
			i = skipQuotedString(ptx, i)
			continue
		}
		if braceDepth == 0 && parenDepth == 0 && hasKeywordAt(ptx, i, ".nv_intermediate_source_section") {
			i = skipIntermediateSection(ptx, i)
			stmtHasExtern = false
			continue
		}

		switch c {
		case '(':
			parenDepth++
			i++
			continue
		case ')':
			if parenDepth > 0 {
				parenDepth--
			}
			i++
			continue
		case '{':
			braceDepth++
			i++
			continue
		case '}':
			if braceDepth > 0 {
				braceDepth--
			}
			if braceDepth == 0 {
				stmtHasExtern = false
			}
			i++
			continue
		case ';':
			if braceDepth == 0 && parenDepth == 0 {
				stmtHasExtern = false
			}
			i++
			continue
		}

		if braceDepth == 0 && parenDepth == 0 && c == '.' {
			tok, nextIdx := readToken(ptx, i)
			switch tok {
			case ".extern":
				stmtHasExtern = true
				i = nextIdx
				continue
			case ".visible", ".weak", ".common":
				i = nextIdx
				continue
			case ".entry", ".func":
				sp, afterBodyIdx, ok := parseDefinitionSpan(ptx, nextIdx, tok == ".entry", stmtHasExtern)
				stmtHasExtern = false
				if ok {
					spans = append(spans, sp)
					i = afterBodyIdx
					continue
				}
				i = nextIdx
				continue
			default:
				stmtHasExtern = false
				i = nextIdx
				continue
			}
		}

		i++
	}

	return spans
}

func parseDefinitionSpan(ptx string, idx int, isEntry, hasExtern bool) (defSpan, int, bool) {
	n := len(ptx)
	i := skipAllTrivia(ptx, idx)
	if i >= n {
		return defSpan{}, idx, false
	}

	// For .func, skip optional return parameter list: (.param ...)
	if !isEntry && ptx[i] == '(' {
		endParen, ok := skipBalancedParens(ptx, i)
		if !ok {
			return defSpan{}, idx, false
		}
		i = skipAllTrivia(ptx, endParen)
	}

	name, nextIdx := readIdentifier(ptx, i)
	if name == "" {
		return defSpan{}, idx, false
	}
	i = skipAllTrivia(ptx, nextIdx)
	afterSigIdx := nextIdx

	// Skip optional parameter list: (.param ...)
	if i < n && ptx[i] == '(' {
		endParen, ok := skipBalancedParens(ptx, i)
		if !ok {
			return defSpan{}, idx, false
		}
		afterSigIdx = endParen
		i = endParen
	}

	// Scan from afterSigIdx to either ';' (declaration) or '{' (definition body).
	parenDepth := 0
	braceOpenIdx := -1
	for i < n {
		if next, skipped := skipTrivia(ptx, i); skipped {
			i = next
			continue
		}
		if ptx[i] == '"' {
			i = skipQuotedString(ptx, i)
			continue
		}
		switch ptx[i] {
		case '(':
			parenDepth++
		case ')':
			if parenDepth > 0 {
				parenDepth--
			}
		case ';':
			if parenDepth == 0 {
				return defSpan{}, i + 1, false
			}
		case '{':
			if parenDepth == 0 {
				braceOpenIdx = i
			}
		}
		if braceOpenIdx >= 0 {
			break
		}
		i++
	}
	if braceOpenIdx < 0 {
		return defSpan{}, idx, false
	}

	// Scan from braceOpenIdx to matching '}'.
	depth := 1
	i = braceOpenIdx + 1
	for i < n && depth > 0 {
		if next, skipped := skipTrivia(ptx, i); skipped {
			i = next
			continue
		}
		if ptx[i] == '"' {
			i = skipQuotedString(ptx, i)
			continue
		}
		switch ptx[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return defSpan{
					name:          name,
					isEntry:       isEntry,
					hasExtern:     hasExtern,
					afterSigIdx:   afterSigIdx,
					braceOpenIdx:  braceOpenIdx,
					braceCloseIdx: i,
				}, i + 1, true
			}
		}
		i++
	}
	return defSpan{}, idx, false
}

func replaceOrInjectMaxNReg(tuning string, regs int) string {
	directive := fmt.Sprintf(".maxnreg %d", regs)
	if dirStart, numEnd, ok := findMaxNRegDirective(tuning); ok {
		prefix := tuning[:dirStart]
		suffix := tuning[numEnd:]
		needLeadingNL := !endsWithNewlineOrIndent(prefix)
		needTrailingNL := !startsWithNewlineOrSpaceToEOL(suffix)
		var b strings.Builder
		b.WriteString(prefix)
		if needLeadingNL {
			b.WriteByte('\n')
		}
		b.WriteString(directive)
		if needTrailingNL {
			b.WriteByte('\n')
		}
		b.WriteString(suffix)
		return b.String()
	}

	if lastNL := strings.LastIndexByte(tuning, '\n'); lastNL >= 0 {
		return tuning[:lastNL+1] + directive + "\n" + tuning[lastNL+1:]
	}
	if strings.TrimSpace(tuning) == "" {
		return "\n" + directive + "\n"
	}
	return tuning + "\n" + directive + "\n"
}

func findMaxNRegDirective(s string) (dirStart, numEnd int, ok bool) {
	n := len(s)
	i := 0
	for i < n {
		if next, skipped := skipTrivia(s, i); skipped {
			i = next
			continue
		}
		if s[i] == '"' {
			i = skipQuotedString(s, i)
			continue
		}
		if hasKeywordAt(s, i, ".maxnreg") {
			start := i
			j := skipAllTrivia(s, i+len(".maxnreg"))
			k := j
			for k < n && s[k] >= '0' && s[k] <= '9' {
				k++
			}
			if k > j {
				return start, k, true
			}
		}
		i++
	}
	return 0, 0, false
}

func endsWithNewlineOrIndent(s string) bool {
	for i := len(s) - 1; i >= 0; i-- {
		if s[i] == '\n' {
			return true
		}
		if s[i] != ' ' && s[i] != '\t' && s[i] != '\r' {
			return false
		}
	}
	return false
}

func startsWithNewlineOrSpaceToEOL(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] == '\n' {
			return true
		}
		if s[i] != ' ' && s[i] != '\t' && s[i] != '\r' {
			return false
		}
	}
	return false
}

func injectColdPragma(body string) string {
	if bodyContainsNounrollPragma(body) {
		return body
	}
	const pragma = "\t.pragma \"nounroll\";"
	for i := 0; i < len(body); i++ {
		if body[i] == ' ' || body[i] == '\t' || body[i] == '\r' {
			continue
		}
		if body[i] == '\n' {
			return "\n" + pragma + body
		}
		break
	}
	return "\n" + pragma + "\n" + body
}

func bodyContainsNounrollPragma(body string) bool {
	n := len(body)
	i := 0
	for i < n {
		if next, skipped := skipTrivia(body, i); skipped {
			i = next
			continue
		}
		if body[i] == '"' {
			i = skipQuotedString(body, i)
			continue
		}
		if hasKeywordAt(body, i, ".pragma") {
			j := skipAllTrivia(body, i+len(".pragma"))
			if strings.HasPrefix(body[j:], `"nounroll"`) {
				return true
			}
		}
		i++
	}
	return false
}

func skipTrivia(s string, i int) (int, bool) {
	n := len(s)
	start := i
	for i < n {
		if s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r' {
			i++
			continue
		}
		if i+1 < n && s[i] == '/' && s[i+1] == '/' {
			i += 2
			for i < n && s[i] != '\n' {
				i++
			}
			continue
		}
		if i+1 < n && s[i] == '/' && s[i+1] == '*' {
			i += 2
			for i+1 < n && !(s[i] == '*' && s[i+1] == '/') {
				i++
			}
			if i+1 < n {
				i += 2
			} else {
				i = n
			}
			continue
		}
		break
	}
	return i, i > start
}

func skipAllTrivia(s string, i int) int {
	next, _ := skipTrivia(s, i)
	return next
}

func skipQuotedString(s string, i int) int {
	n := len(s)
	if i >= n || s[i] != '"' {
		return i
	}
	i++
	for i < n {
		if s[i] == '\\' && i+1 < n {
			i += 2
			continue
		}
		if s[i] == '"' {
			return i + 1
		}
		i++
	}
	return n
}

func skipBalancedParens(s string, i int) (int, bool) {
	n := len(s)
	if i >= n || s[i] != '(' {
		return i, false
	}
	depth := 0
	for i < n {
		if next, skipped := skipTrivia(s, i); skipped {
			i = next
			continue
		}
		if s[i] == '"' {
			i = skipQuotedString(s, i)
			continue
		}
		switch s[i] {
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				return i + 1, true
			}
		}
		i++
	}
	return n, false
}

func skipIntermediateSection(s string, i int) int {
	n := len(s)
	depth := 0
	opened := false
	inSource := false
	lines := strings.SplitAfter(s[i:], "\n")
	offset := i
	for _, line := range lines {
		t := strings.TrimSpace(line)
		switch {
		case inSource:
			if t == ".source_end" {
				inSource = false
			}
		case t == ".source_begin":
			inSource = true
		default:
			if strings.Contains(t, "{") {
				opened = true
			}
			depth += strings.Count(t, "{") - strings.Count(t, "}")
			if opened && depth <= 0 {
				return offset + len(line)
			}
		}
		offset += len(line)
	}
	return n
}

func hasKeywordAt(s string, i int, kw string) bool {
	if !strings.HasPrefix(s[i:], kw) {
		return false
	}
	end := i + len(kw)
	if end >= len(s) {
		return true
	}
	c := s[end]
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '(' || c == '{' || c == ';' || c == '/'
}

func readToken(s string, i int) (string, int) {
	n := len(s)
	start := i
	for i < n {
		c := s[i]
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '(' || c == ')' || c == '{' || c == '}' || c == ';' || c == ',' || c == '"' || c == '/' {
			break
		}
		i++
	}
	return s[start:i], i
}

func readIdentifier(s string, i int) (string, int) {
	return readToken(s, i)
}
