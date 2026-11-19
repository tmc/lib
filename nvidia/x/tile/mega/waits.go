package mega

import (
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
)

// A Wait is a device loop that polls memory another thread, CTA or the
// host writes.
type Wait struct {
	Line    int    // of the loop's while or for, from 1
	Func    string // the enclosing device function, if found; a Go format verb stays in
	Bounded bool   // the loop reads a clock or a deadline, or counts its polls
}

// ErrUnboundedWait reports a polling loop that reads no clock and counts no
// polls, so that it waits forever for a peer that never arrives.
var ErrUnboundedWait = errors.New("stepwait: unbounded wait")

var (
	loopStart  = regexp.MustCompile(`\b(while|for)\s*\(`)
	foreverFor = regexp.MustCompile(`^\([^;]*;\s*;[^;]*\)$`)
	// poll matches a load that sees other agents' stores: a volatile
	// pointer, a PTX ld with acquire, relaxed or volatile semantics, or
	// an acquire-load helper.
	poll        = regexp.MustCompile(`volatile\s+[\w\s]*\*|\bld(\.\w+)*\.(acquire|relaxed|volatile)\b|ld_acquire|load_acquire`)
	volatileVar = regexp.MustCompile(`volatile\s+[\w\s]*\*\s*(?:const\s+|__restrict__\s+)*(\w+)\s*[=,)]`)
	// starred matches a later declarator that is a pointer, as *pong in
	// volatile T *ping = p, *pong = ping + 1.
	starred = regexp.MustCompile(`^\s*\*\s*(?:const\s+|__restrict__\s+|volatile\s+)*(\w+)`)
	// clock matches what a bounded wait checks besides the word it
	// waits for, other than a poll count: a clock, a deadline or budget.
	clock = regexp.MustCompile(`globaltimer|now_ns|clock64|deadline|budget|backstop`)
	// cmpOp matches a comparison operator, once shifts are blanked.
	cmpOp = regexp.MustCompile(`[<>!=]=|[<>]`)
	// asmStart matches the start of an inline asm statement, and asmOut
	// one of its outputs.
	asmStart = regexp.MustCompile(`\basm\s*(?:volatile\s*)?\(`)
	asmOut   = regexp.MustCompile(`"=\w+"\s*\(\s*(\w+)\s*\)`)
	// assign matches the variable an assignment stores to.
	assign = regexp.MustCompile(`\b(\w+)\s*=[^=]`)
	// shifts blanks the operators cmpOp would take for one.
	shifts = strings.NewReplacer("->", "  ", "<<", "  ", ">>", "  ")
	// clockRead matches a read of the global timer or an SM clock: the
	// PTX special register or the CUDA builtin.
	clockRead = regexp.MustCompile(`%(?:globaltimer|clock)|\bclock(?:64)?\s*\(`)
	// step matches a variable the loop steps by one or by an amount.
	step = regexp.MustCompile(`(?:\+\+|--)\s*(\w+)|\b(\w+)\s*(?:\+\+|--|[-+]=)`)
	// qualifier matches what declares a device function, including the
	// macros, such as EG_DEV, that expand to __device__.
	qualifier = regexp.MustCompile(`__(?:device|global)__|\b[A-Z][A-Z0-9_]*_DEV\b`)
	call      = regexp.MustCompile(`((?:%(?:\[\d+\])?)?\w+)\s*\(`)
)

// stripComments blanks C comments outside string literals, keeping
// newlines, so that a comment can neither hide a loop nor bound one.
func stripComments(s string) string {
	b := []byte(s)
	for i := 0; i < len(b); i++ {
		switch {
		case b[i] == '"':
			for i++; i < len(b) && b[i] != '"' && b[i] != '\n'; i++ {
				if b[i] == '\\' {
					i++
				}
			}
		case b[i] == '/' && i+1 < len(b) && b[i+1] == '/':
			for ; i < len(b) && b[i] != '\n'; i++ {
				b[i] = ' '
			}
		case b[i] == '/' && i+1 < len(b) && b[i+1] == '*':
			for ; i < len(b) && !(b[i] == '*' && i+1 < len(b) && b[i+1] == '/'); i++ {
				if b[i] != '\n' {
					b[i] = ' '
				}
			}
			if i+1 < len(b) {
				b[i], b[i+1] = ' ', ' '
				i++
			}
		}
	}
	return string(b)
}

// closing returns the index of the bracket closing the one at s[i], or -1.
func closing(s string, i int) int {
	open, shut := s[i], map[byte]byte{'(': ')', '{': '}'}[s[i]]
	depth := 0
	for j := i; j < len(s); j++ {
		switch s[j] {
		case open:
			depth++
		case shut:
			if depth--; depth == 0 {
				return j
			}
		}
	}
	return -1
}

// opening returns the index of the '{' matching the '}' at s[i], or -1.
func opening(s string, i int) int {
	depth := 0
	for j := i; j >= 0; j-- {
		switch s[j] {
		case '}':
			depth++
		case '{':
			if depth--; depth == 0 {
				return j
			}
		}
	}
	return -1
}

// statement returns the block or single statement starting at s[i:].
func statement(s string, i int) string {
	j := i
	for j < len(s) && strings.ContainsRune(" \t\r\n", rune(s[j])) {
		j++
	}
	if j < len(s) && s[j] == '{' {
		if k := closing(s, j); k >= 0 {
			return s[j : k+1]
		}
		return s[j:]
	}
	if k := strings.IndexByte(s[j:], ';'); k >= 0 {
		return s[j : j+k+1]
	}
	return s[j:]
}

// polls reports whether text holds a load that sees other agents'
// stores: a match of poll, or of deref, which matches a dereference of a
// variable declared volatile and may be nil.
func polls(text string, deref *regexp.Regexp) bool {
	return poll.MatchString(text) || deref != nil && deref.MatchString(text)
}

// counted reports whether a loop's text compares a variable it steps
// against something, as in spins == spin_limit or ++n < 100, so that the
// loop ends after so many polls. A counter used otherwise, such as
// (spins & 63) == 0 to read an abort word every 64th poll, bounds
// nothing, whatever its name.
func counted(text string) bool {
	seen := map[string]bool{}
	for _, m := range step.FindAllStringSubmatch(text, -1) {
		v := m[1] + m[2]
		if seen[v] {
			continue
		}
		seen[v] = true
		q := regexp.QuoteMeta(v)
		cmp := regexp.MustCompile(`\b` + q + `\s*(?:==|!=|>=|<=|>[^>=]|<[^<=])|(?:==|!=|>=|<=|[^-<>]>|[^<>]<)\s*` + q + `\b`)
		if cmp.MatchString(text) {
			return true
		}
	}
	return false
}

// withoutLoops blanks the loops nested in a loop's text after its first
// character, so that an outer loop is judged by its own polls and
// bounds; the nested ones are judged on their own.
func withoutLoops(text string) string {
	b := []byte(text)
	for _, m := range loopStart.FindAllStringIndex(text[1:], -1) {
		start := m[0] + 1
		if b[start] == ' ' {
			continue // inside a loop already blanked
		}
		shut := closing(text, m[1])
		if shut < 0 {
			continue
		}
		end := shut + 1 + len(statement(text, shut+1))
		for i := start; i < end && i < len(b); i++ {
			if b[i] != '\n' {
				b[i] = ' '
			}
		}
	}
	return string(b)
}

// volatileNames returns, quoted for a regexp, the variables src declares
// as volatile pointers: the first declarator after volatile, and each
// later declarator of the same declaration that starts with *. A later
// parameter is not one: it names its own type.
func volatileNames(src string) []string {
	var names []string
	for _, m := range volatileVar.FindAllStringSubmatchIndex(src, -1) {
		names = append(names, regexp.QuoteMeta(src[m[2]:m[3]]))
		if src[m[1]-1] == ')' {
			continue
		}
		for _, d := range declarators(src[m[1]-1:]) {
			if v := starred.FindStringSubmatch(d); v != nil {
				names = append(names, regexp.QuoteMeta(v[1]))
			}
		}
	}
	return names
}

// declarators returns the declarators that follow the first one in the
// declaration or parameter list s continues, where s starts at the '=' or
// ',' that ends the first declarator's name. It splits at commas outside
// brackets and stops at a ';' or at the bracket that closes the list.
func declarators(s string) []string {
	var out []string
	depth, start := 0, -1
	if s[0] == ',' {
		start = 1
	}
	end := len(s)
scan:
	for i := 1; i < len(s); i++ {
		switch s[i] {
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			if depth--; depth < 0 {
				end = i
				break scan
			}
		case ';':
			if depth == 0 {
				end = i
				break scan
			}
		case ',':
			if depth == 0 {
				if start >= 0 {
					out = append(out, s[start:i])
				}
				start = i + 1
			}
		}
	}
	if start >= 0 {
		out = append(out, s[start:end])
	}
	return out
}

// clocks returns clock extended with a call of each function src defines
// that reads a clock, directly or through another such function, so that
// a wait bounded by a helper such as clk64() is recognised by what the
// helper reads, not by its name.
func clocks(src string) *regexp.Regexp {
	reads, names := clockRead, []string(nil)
	for {
		n := len(names)
		for _, m := range call.FindAllStringSubmatchIndex(src, -1) {
			name := regexp.QuoteMeta(src[m[2]:m[3]])
			switch name {
			case "if", "for", "while", "switch", "return", "sizeof":
				continue
			}
			if slices.Contains(names, name) {
				continue
			}
			shut := closing(src, m[1]-1)
			if shut < 0 || !strings.HasPrefix(strings.TrimLeft(src[shut+1:], " \t\r\n"), "{") {
				continue // a call or a declaration, not a definition
			}
			if reads.MatchString(statement(src, shut+1)) {
				names = append(names, name)
			}
		}
		if len(names) == n {
			break
		}
		reads = regexp.MustCompile(clockRead.String() + `|\b(?:` + strings.Join(names, "|") + `)\s*\(`)
	}
	if names == nil {
		return clock
	}
	return regexp.MustCompile(clock.String() + `|\b(?:` + strings.Join(names, "|") + `)\s*\(`)
}

// compared reports whether text compares something clk matches, or a
// variable text assigns from one, as asm output or with =: whether such a
// match shares a statement or condition, between the nearest ';', '{' or
// '}' around it, with a comparison. A clock read that is only stored, or
// stored to a variable never compared, bounds nothing.
func compared(text string, clk *regexp.Regexp) bool {
	var vars []string
	for _, m := range asmStart.FindAllStringIndex(text, -1) {
		if shut := closing(text, m[1]-1); shut >= 0 && clk.MatchString(text[m[1]:shut]) {
			for _, o := range asmOut.FindAllStringSubmatch(text[m[1]:shut], -1) {
				vars = append(vars, o[1])
			}
		}
	}
	for _, m := range assign.FindAllStringSubmatchIndex(text, -1) {
		rhs := text[m[1]-1:]
		if i := strings.IndexByte(rhs, ';'); i >= 0 {
			rhs = rhs[:i]
		}
		if clk.MatchString(rhs) {
			vars = append(vars, text[m[2]:m[3]])
		}
	}
	if vars != nil {
		clk = regexp.MustCompile(clk.String() + `|\b(?:` + strings.Join(vars, "|") + `)\b`)
	}
	for _, m := range clk.FindAllStringIndex(text, -1) {
		start := strings.LastIndexAny(text[:m[0]], ";{}") + 1
		end := strings.IndexAny(text[m[1]:], ";{}")
		if end < 0 {
			end = len(text)
		} else {
			end += m[1]
		}
		if cmpOp.MatchString(shifts.Replace(text[start:end])) {
			return true
		}
	}
	return false
}

// Waits returns the polling loops in CUDA source src, whose first line is
// line 1, in source order.
//
// A polling loop is a while, do-while or for loop whose own text, its
// condition and body without the loops nested in it, holds a load that
// sees other agents' stores: a volatile pointer or a variable declared
// as one, a PTX ld with acquire, relaxed or volatile semantics, or an
// acquire-load helper. A for loop is one only if it has no condition or
// its condition holds such a load, so a counted for loop is not one.
//
// The loop is bounded if it compares a clock, a deadline or budget, or a
// variable it steps against a limit, as eg_wait_ge and eg_grid_barrier
// from [Header] do. A clock is the global timer or an SM clock, a call
// of a function src defines that reads one, so that a helper is known by
// what it reads, not by its name, or a variable the loop assigns from
// one. A clock or a poll count bounds a loop only where it is compared:
// a clock read that is only stored bounds nothing. Comments neither hide
// a loop nor bound one.
//
// The scan reads the text, not the compiled code: it is meant for
// generated kernels and the sources in this tree, whose waits follow
// these forms, and a wait written another way, through a helper that
// hides the load, is not found.
func Waits(src string) []Wait {
	src = stripComments(src)
	var deref *regexp.Regexp
	if names := volatileNames(src); names != nil {
		alt := strings.Join(names, "|")
		deref = regexp.MustCompile(`\*\s*(?:` + alt + `)\b|\b(?:` + alt + `)\s*(?:\[|->)`)
	}
	clk := clocks(src)
	var loops []Wait
	for _, m := range loopStart.FindAllStringSubmatchIndex(src, -1) {
		open := m[1] - 1
		shut := closing(src, open)
		if shut < 0 {
			continue
		}
		cond := src[open : shut+1]
		var text string
		switch rest := strings.TrimLeft(src[shut+1:], " \t\r\n"); {
		case src[m[2]:m[3]] == "for":
			if foreverFor.MatchString(cond) {
				// The header holds no poll, but may step a count.
				text = cond + statement(src, shut+1)
				break
			}
			// A for loop whose condition polls waits as a while
			// loop does; one whose condition only counts does not.
			clauses := strings.Split(cond[1:len(cond)-1], ";")
			if len(clauses) != 3 || !polls(clauses[1], deref) {
				continue
			}
			text = cond + statement(src, shut+1)
		case strings.HasPrefix(rest, ";"):
			// The tail of a do-while: the body is the block before it.
			end := strings.LastIndexByte(src[:m[0]], '}')
			start := opening(src, end)
			if start < 0 || !regexp.MustCompile(`\bdo\s*$`).MatchString(src[:start]) {
				continue
			}
			text = src[start:end+1] + cond
		default:
			text = cond + statement(src, shut+1)
		}
		text = withoutLoops(text)
		if !polls(text, deref) {
			continue
		}
		fn := ""
		if q := qualifier.FindAllStringIndex(src[:m[0]], -1); q != nil {
			for _, c := range call.FindAllStringSubmatch(src[q[len(q)-1][1]:m[0]], -1) {
				if !strings.HasPrefix(c[1], "__") {
					fn = c[1]
					break
				}
			}
		}
		loops = append(loops, Wait{
			Line:    1 + strings.Count(src[:m[0]], "\n"),
			Func:    fn,
			Bounded: compared(text, clk) || counted(text),
		})
	}
	return loops
}

// CheckWaits returns an error wrapping [ErrUnboundedWait] that names each
// polling loop in src, as [Waits] finds them, that is not bounded, or nil
// if there is none. Generated kernels bound their waits with eg_wait_ge
// and eg_grid_barrier from [Header].
func CheckWaits(src string) error {
	var bad []string
	for _, w := range Waits(src) {
		if w.Bounded {
			continue
		}
		where := fmt.Sprintf("line %d", w.Line)
		if w.Func != "" {
			where = fmt.Sprintf("%s at line %d", w.Func, w.Line)
		}
		bad = append(bad, where)
	}
	if bad == nil {
		return nil
	}
	return fmt.Errorf("%w: %s polls with no clock, deadline or poll count", ErrUnboundedWait, strings.Join(bad, ", "))
}
