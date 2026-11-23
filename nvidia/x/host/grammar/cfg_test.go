// SPDX-License-Identifier: Apache-2.0

package grammar_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/grammar"
)

// TestMatcherAcceptAtomicRollback is a regression test for the bug where a
// multi-byte Matcher.Accept failing on byte i > 0 left Pos() and stack mutated.
func TestMatcherAcceptAtomicRollback(t *testing.T) {
	g, err := grammar.CompileString(`{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}}}`)
	if err != nil {
		t.Fatalf("CompileString: %v", err)
	}
	v := grammar.NewVocabulary([]string{`{`, `"name"`, `:`, `"ok"`, `,`, `"age"`, `42`, `}`})

	m := g.Match()
	if err := m.AcceptString(`{"name":`); err != nil {
		t.Fatalf("AcceptString prefix: %v", err)
	}
	posBefore := m.Pos()
	bmBefore, err := m.Bitmask(v)
	if err != nil {
		t.Fatalf("Bitmask before: %v", err)
	}

	// Valid prefix `"ok",` followed by illegal byte `X` at byte index 5 (> 0).
	err = m.Accept([]byte(`"ok",X`))
	if err == nil {
		t.Fatal("expected Accept with trailing invalid byte to fail")
	}
	if m.Pos() != posBefore {
		t.Fatalf("Matcher.Accept failed mid-slice and mutated Pos: got %d, want %d", m.Pos(), posBefore)
	}
	bmAfter, err := m.Bitmask(v)
	if err != nil {
		t.Fatalf("Bitmask after failed Accept: %v", err)
	}
	if len(bmAfter.Words) != len(bmBefore.Words) || bmAfter.Words[0] != bmBefore.Words[0] {
		t.Fatalf("Matcher.Accept failed mid-slice and mutated state: mask=%#x, want %#x", bmAfter.Words, bmBefore.Words)
	}

	// Matcher must still cleanly accept the real continuation from posBefore.
	if err := m.AcceptString(`"ok","age":42}`); err != nil {
		t.Fatalf("AcceptString valid continuation after failed Accept: %v", err)
	}
	if !m.Done() {
		t.Fatal("expected Matcher to be Done after valid continuation")
	}

	// Also verify AcceptByte leaves stack untouched when it fails after an
	// internal push (e.g. entering objKey and failing on first key byte).
	m2 := g.Match()
	if err := m2.AcceptByte('{'); err != nil {
		t.Fatalf("AcceptByte('{'): %v", err)
	}
	if err := m2.AcceptByte('x'); err == nil {
		t.Fatal("expected AcceptByte('x') after '{' to fail")
	}
	if m2.Pos() != 1 {
		t.Fatalf("Pos after failed AcceptByte = %d, want 1", m2.Pos())
	}
	if err := m2.AcceptString(`"name":"a","age":1}`); err != nil {
		t.Fatalf("valid continuation after failed AcceptByte: %v", err)
	}
	if !m2.Done() {
		t.Fatal("expected m2 to be Done")
	}
}

func TestCFGMatcherAcceptAtomicRollback(t *testing.T) {
	cfg, err := grammar.CompileCFG(`root ::= "hello" " " "world"`)
	if err != nil {
		t.Fatalf("CompileCFG: %v", err)
	}
	m := cfg.Match()
	if err := m.AcceptString("hel"); err != nil {
		t.Fatalf("AcceptString prefix: %v", err)
	}
	posBefore := m.Pos()

	// Matches "lo " (3 valid bytes) then fails on 'X' (byte 3 > 0).
	if err := m.Accept([]byte("lo X")); err == nil {
		t.Fatal("expected CFGMatcher.Accept to fail on invalid byte")
	}
	if m.Pos() != posBefore {
		t.Fatalf("CFGMatcher.Accept failed mid-slice and mutated Pos: got %d, want %d", m.Pos(), posBefore)
	}

	// Must still accept the real continuation.
	if err := m.AcceptString("lo world"); err != nil {
		t.Fatalf("AcceptString continuation: %v", err)
	}
	if !m.CanFinish() || !m.Done() {
		t.Fatalf("expected CanFinish=true Done=true, got CanFinish=%v Done=%v", m.CanFinish(), m.Done())
	}
}

func TestCompileCFGBalancedParens(t *testing.T) {
	const gbnf = `
# Balanced parentheses with arbitrary nesting
root ::= paren*
paren ::= "(" paren* ")"
`
	cfg, err := grammar.CompileCFG(gbnf)
	if err != nil {
		t.Fatalf("CompileCFG: %v", err)
	}
	if cfg.StartRule() != "root" {
		t.Fatalf("StartRule() = %q, want %q", cfg.StartRule(), "root")
	}

	valid := []string{
		"",
		"()",
		"(())",
		"()()",
		"((()())(()))",
		strings.Repeat("(", 25) + strings.Repeat(")", 25),
	}
	for _, s := range valid {
		m := cfg.Match()
		if err := m.AcceptString(s); err != nil {
			t.Errorf("valid %q rejected: %v", s, err)
			continue
		}
		if !m.CanFinish() {
			t.Errorf("valid %q has CanFinish=false", s)
		}
		if err := m.Finish(); err != nil {
			t.Errorf("Finish(%q): %v", s, err)
		}
	}

	invalidPrefix := []string{")", "())", "(()))", "()x", "(a)"}
	for _, s := range invalidPrefix {
		m := cfg.Match()
		if err := m.AcceptString(s); err == nil {
			t.Errorf("invalid %q was accepted", s)
		}
	}

	incomplete := []string{"(", "((", "(()", "(()("}
	for _, s := range incomplete {
		m := cfg.Match()
		if err := m.AcceptString(s); err != nil {
			t.Errorf("incomplete prefix %q rejected early: %v", s, err)
			continue
		}
		if m.CanFinish() {
			t.Errorf("incomplete %q reported CanFinish=true", s)
		}
		if err := m.Finish(); err == nil {
			t.Errorf("incomplete %q passed Finish()", s)
		}
	}
}

func TestCompileCFGArithmetic(t *testing.T) {
	const gbnf = `
# Recursive arithmetic grammar with grouping, quantifiers, and multi-line rules
expr ::= term (ws ("+" | "-") ws term)*
term ::= factor
       | term ws ("*" | "/") ws factor
factor ::= num
         | "(" ws expr ws ")"
num ::= [0-9]+
ws ::= [ \t]*
`
	cfg, err := grammar.CompileCFG(gbnf)
	if err != nil {
		t.Fatalf("CompileCFG: %v", err)
	}
	if cfg.StartRule() != "expr" {
		t.Fatalf("StartRule() = %q, want %q", cfg.StartRule(), "expr")
	}

	valid := []string{
		"0",
		"42",
		"1+2",
		"1 + 2 * 3 - 4 / 5",
		"(1 + 2) * (3 - (4 + 5))",
		"(((123)))",
		"10 + 20 + 30 + 40",
	}
	for _, s := range valid {
		m := cfg.Match()
		if err := m.AcceptString(s); err != nil {
			t.Errorf("valid expr %q rejected: %v", s, err)
			continue
		}
		if !m.CanFinish() {
			t.Errorf("valid expr %q has CanFinish=false", s)
		}
		// After "42", more digits or " + 1" are still possible, so Done() must be false.
		if m.Done() {
			t.Errorf("expr %q should have Done=false before Finish() since continuation is possible", s)
		}
		if err := m.Finish(); err != nil {
			t.Errorf("Finish(%q): %v", s, err)
		}
		if !m.Done() {
			t.Errorf("expr %q should have Done=true after Finish()", s)
		}
	}

	invalid := []string{
		"",
		"+1",
		"1+",
		"(1+2",
		"1+2)",
		"()",
		"1 * * 2",
		"a + b",
	}
	for _, s := range invalid {
		m := cfg.Match()
		err := m.AcceptString(s)
		if err == nil {
			err = m.Finish()
		}
		if err == nil {
			t.Errorf("invalid expr %q was accepted and finished", s)
		}
	}
}

func TestCompileCFGCharClassesEscapesAndNullables(t *testing.T) {
	// Test negated char class [^"\\\x00-\x1f], escapes, and consecutive nullables.
	const gbnf = `
root ::= a? b? c? "\"" [^"\\\x00-\x1f]* "\""
a ::= "A"
b ::= "B"
c ::= "C"
`
	cfg, err := grammar.CompileCFG(gbnf)
	if err != nil {
		t.Fatalf("CompileCFG: %v", err)
	}

	for _, s := range []string{`""`, `"hello"`, `A"ok"`, `B"ok"`, `C"ok"`, `AC"日本語😀"`} {
		m := cfg.Match()
		if err := m.AcceptString(s); err != nil {
			t.Errorf("valid %q rejected: %v", s, err)
			continue
		}
		if !m.CanFinish() {
			t.Errorf("valid %q CanFinish=false", s)
		}
	}

	for _, bad := range []string{`"a\b"`, "\"a\nb\"", `BA"ok"`, `AA"ok"`, "\"\xff\""} {
		m := cfg.Match()
		if err := m.AcceptString(bad); err == nil && m.CanFinish() {
			t.Errorf("invalid %q was accepted", bad)
		}
	}
}

func TestCompileCFGRejectsInvalidGrammars(t *testing.T) {
	tests := []struct {
		name string
		gbnf string
		want string
	}{
		{"empty grammar", "", "empty gbnf"},
		{"comments only", "# just a comment\n   \n", "empty gbnf"},
		{"undefined non-terminal", `root ::= foo`, "undefined non-terminal"},
		{"empty rule at eof", `root ::=`, "empty rule"},
		{"empty rule before next rule", "root ::=\nother ::= \"x\"", "empty rule"},
		{"empty alternative trailing pipe", `root ::= "a" |`, "trailing '|'"},
		{"empty alternative leading pipe", `root ::= | "a"`, "empty alternative"},
		{"duplicate rule", "a ::= \"x\"\na ::= \"y\"", "duplicate rule"},
		{"unterminated string", `root ::= "abc`, "unterminated string"},
		{"unknown escape", `root ::= "\q"`, "unknown escape"},
		{"empty char class", `root ::= []`, "empty character class"},
		{"reversed char range", `root ::= [z-a]`, "reversed character range"},
		{"unterminated char class", `root ::= [a-z`, "unterminated character class"},
		{"empty group", `root ::= ()`, "empty group"},
		{"unclosed group", `root ::= ("a" | "b"`, "expected ')'"},
		{"stray close paren", `root ::= "a")`, "unexpected ')'"},
		{"stacked quantifiers", `root ::= "a"**`, "repeated quantifier"},
		{"direct empty cycle", `root ::= root | "x"`, "unguarded empty cycle"},
		{"mutual empty cycle", "a ::= b | \"x\"\nb ::= a", "unguarded empty cycle"},
		{"nullable-prefixed cycle", "root ::= opt root | \"x\"\nopt ::= \"\"", "unguarded empty cycle"},
		{"nullable star cycle", `root ::= ("a"?)*`, "unguarded empty cycle"},
		{"unproductive rule", `root ::= "a" root`, "cannot derive any finite string"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := grammar.CompileCFG(tt.gbnf)
			if err == nil {
				t.Fatalf("CompileCFG(%q) succeeded, want error containing %q", tt.gbnf, tt.want)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error = %q, want substring %q", err.Error(), tt.want)
			}
		})
	}
}

func TestCFGMatcherCheckpointRollbackAndClone(t *testing.T) {
	cfg, err := grammar.CompileCFG(`root ::= "(" root ")" | [a-z]+`)
	if err != nil {
		t.Fatalf("CompileCFG: %v", err)
	}
	v := grammar.NewVocabulary([]string{"(", "ab", "cd", ")", "!"})
	vfn := v.Vocab()

	m := cfg.Match()
	cp0 := m.Save()
	if err := m.AcceptToken(vfn, 0); err != nil { // "("
		t.Fatalf("AcceptToken 0: %v", err)
	}
	cp1 := m.Save()
	if err := m.AcceptToken(vfn, 1); err != nil { // "ab"
		t.Fatalf("AcceptToken 1: %v", err)
	}
	if err := m.AcceptToken(vfn, 2); err != nil { // "cd"
		t.Fatalf("AcceptToken 2: %v", err)
	}
	if err := m.AcceptToken(vfn, 3); err != nil { // ")"
		t.Fatalf("AcceptToken 3: %v", err)
	}
	if !m.CanFinish() || !m.Done() || m.Pos() != 6 {
		t.Fatalf("got CanFinish=%v Done=%v Pos=%d, want true true 6", m.CanFinish(), m.Done(), m.Pos())
	}

	// Clone must be isolated from rollback and new transitions on m.
	cloned := m.Clone()
	if err := m.Rollback(2); err != nil { // rewind ")" and "cd"
		t.Fatalf("Rollback(2): %v", err)
	}
	if m.Pos() != 3 || m.CanFinish() {
		t.Fatalf("after Rollback(2): Pos=%d CanFinish=%v, want 3 false", m.Pos(), m.CanFinish())
	}
	if cloned.Pos() != 6 || !cloned.CanFinish() {
		t.Fatalf("clone mutated after rollback on original: Pos=%d CanFinish=%v", cloned.Pos(), cloned.CanFinish())
	}

	// Branch differently from rolled-back state without corrupting cp1.
	if err := m.AcceptToken(vfn, 3); err != nil { // ")" -> "(ab)"
		t.Fatalf("AcceptToken 3 after rollback: %v", err)
	}
	if !m.CanFinish() || m.Pos() != 4 {
		t.Fatalf("after branching: Pos=%d CanFinish=%v, want 4 true", m.Pos(), m.CanFinish())
	}

	// Restore cp1 ("(") and take another branch "((ab))".
	if err := m.Restore(cp1); err != nil {
		t.Fatalf("Restore(cp1): %v", err)
	}
	if m.Pos() != 1 {
		t.Fatalf("Pos after Restore(cp1) = %d, want 1", m.Pos())
	}
	if err := m.AcceptString("(ab))"); err != nil {
		t.Fatalf("AcceptString after Restore(cp1): %v", err)
	}
	if !m.CanFinish() || m.Pos() != 6 {
		t.Fatalf("after cp1 branch: Pos=%d CanFinish=%v, want 6 true", m.Pos(), m.CanFinish())
	}

	// Restore cp0 and verify negative/overflow rollback & invalid checkpoint errors.
	if err := m.Restore(cp0); err != nil {
		t.Fatalf("Restore(cp0): %v", err)
	}
	if m.Pos() != 0 {
		t.Fatalf("Pos after Restore(cp0) = %d, want 0", m.Pos())
	}
	if err := m.Rollback(-1); err == nil {
		t.Fatal("expected error for Rollback(-1)")
	}
	if err := m.Rollback(1); err == nil {
		t.Fatal("expected error for Rollback(1) at history=0")
	}
	if err := m.Restore(grammar.Checkpoint{}); err == nil {
		t.Fatal("expected error for Restore(zero Checkpoint)")
	}

	// Cross-type checkpoint must be rejected by both Matcher and CFGMatcher.
	g, err := grammar.CompileString(`{"type":"string"}`)
	if err != nil {
		t.Fatalf("CompileString: %v", err)
	}
	jm := g.Match()
	jcp := jm.Save()
	if err := m.Restore(jcp); err == nil {
		t.Fatal("CFGMatcher.Restore accepted a Matcher checkpoint")
	}
	if err := jm.Restore(cp0); err == nil {
		t.Fatal("Matcher.Restore accepted a CFGMatcher checkpoint")
	}
}

func TestCFGDeepAndLongInputBounded(t *testing.T) {
	// Verify long left-recursive runs and deep recursion finish quickly without explosion.
	cfg, err := grammar.CompileCFG(`
root ::= "[" items? "]"
items ::= item ("," item)*
item ::= [a-z0-9]+ | root
`)
	if err != nil {
		t.Fatalf("CompileCFG: %v", err)
	}

	var sb strings.Builder
	sb.WriteString("[")
	for i := 0; i < 400; i++ {
		if i > 0 {
			sb.WriteByte(',')
		}
		sb.WriteString("item")
	}
	sb.WriteString(",")
	sb.WriteString(strings.Repeat("[", 40))
	sb.WriteString("leaf")
	sb.WriteString(strings.Repeat("]", 40))
	sb.WriteString("]")

	m := cfg.Match()
	if err := m.AcceptString(sb.String()); err != nil {
		t.Fatalf("AcceptString long/deep input failed: %v", err)
	}
	if !m.CanFinish() || !m.Done() {
		t.Fatalf("expected CanFinish=true Done=true, got %v %v", m.CanFinish(), m.Done())
	}
}
