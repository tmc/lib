// SPDX-License-Identifier: Apache-2.0

package router

import (
	"math"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Message represents a single turn in a chat prompt.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// Features captures the information-theoretic and structural signals extracted
// from a prompt. Complexity is normalized to [0, 1].
type Features struct {
	ByteEntropy     float64 `json:"byte_entropy"`
	WordEntropy     float64 `json:"word_entropy"`
	TypeTokenRatio  float64 `json:"type_token_ratio"`
	StructuralScore float64 `json:"structural_score"`
	LengthScore     float64 `json:"length_score"`
	TokenEstimate   int     `json:"token_estimate"`
	Complexity      float64 `json:"complexity"`
}

// Scorer analyzes a sequence of chat messages and returns complexity features.
type Scorer interface {
	Score(messages []Message) Features
}

// EntropyScorer is the default [Scorer] implementation. It combines Shannon
// entropy over bytes and words, lexical diversity, structural reasoning/code/math
// cues, and a diversity-gated log-length term. Its zero value is ready to use.
type EntropyScorer struct{}

// Score computes prompt complexity features for messages.
func (EntropyScorer) Score(messages []Message) Features {
	var b strings.Builder
	nonEmptyTurns := 0
	for _, m := range messages {
		trimmed := strings.TrimSpace(m.Content)
		if trimmed == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		b.WriteString(trimmed)
		nonEmptyTurns++
	}
	text := b.String()
	if text == "" {
		return Features{}
	}

	byteH := shannonByteEntropy(text)
	words := tokenizeWords(text)
	totalWords := len(words)

	wordCounts := make(map[string]int, totalWords)
	for _, w := range words {
		wordCounts[w]++
	}
	uniqueWords := len(wordCounts)

	var wordH, ttr float64
	if totalWords > 0 {
		wordH = shannonWordEntropy(wordCounts, totalWords)
		ttr = float64(uniqueWords) / float64(totalWords)
	}

	tokenEst := estimateTokens(text, totalWords)
	lengthScore := boundedLengthScore(tokenEst)
	structScore := computeStructuralScore(text, wordCounts, nonEmptyTurns)

	diversity := lexicalDiversityGate(byteH, wordH, totalWords, uniqueWords)
	normByte := clamp01((byteH - 2.0) / 3.0)
	normWord := clamp01(wordH / 6.0)

	entropyTerm := (0.14*normByte + 0.24*normWord) * diversity
	lengthTerm := 0.14 * lengthScore * diversity
	structTerm := 0.56 * structScore * (0.20 + 0.80*diversity)

	complexity := clamp01(entropyTerm + lengthTerm + structTerm)

	return Features{
		ByteEntropy:     byteH,
		WordEntropy:     wordH,
		TypeTokenRatio:  ttr,
		StructuralScore: structScore,
		LengthScore:     lengthScore,
		TokenEstimate:   tokenEst,
		Complexity:      complexity,
	}
}

func shannonByteEntropy(s string) float64 {
	n := len(s)
	if n == 0 {
		return 0
	}
	var counts [256]int
	for i := 0; i < n; i++ {
		counts[s[i]]++
	}
	invN := 1.0 / float64(n)
	var h float64
	for _, c := range counts {
		if c == 0 {
			continue
		}
		p := float64(c) * invN
		h -= p * math.Log2(p)
	}
	return h
}

func shannonWordEntropy(counts map[string]int, total int) float64 {
	if total == 0 {
		return 0
	}
	invN := 1.0 / float64(total)
	var h float64
	for _, c := range counts {
		if c == 0 {
			continue
		}
		p := float64(c) * invN
		h -= p * math.Log2(p)
	}
	return h
}

// tokenizeWords splits text on non-alphanumeric Unicode boundaries and
// lowercases each token.
func tokenizeWords(text string) []string {
	var words []string
	start := -1
	for i, r := range text {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			if start < 0 {
				start = i
			}
		} else if start >= 0 {
			words = append(words, strings.ToLower(text[start:i]))
			start = -1
		}
	}
	if start >= 0 {
		words = append(words, strings.ToLower(text[start:]))
	}
	return words
}

func estimateTokens(text string, wordCount int) int {
	if strings.TrimSpace(text) == "" {
		return 0
	}
	charEst := (utf8.RuneCountInString(text) + 3) / 4
	if wordCount > charEst {
		return wordCount
	}
	if charEst < 1 {
		return 1
	}
	return charEst
}

func estimateTextTokens(text string) int {
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return 0
	}
	return estimateTokens(trimmed, len(tokenizeWords(trimmed)))
}

func boundedLengthScore(tokens int) float64 {
	if tokens <= 8 {
		return 0
	}
	return clamp01(math.Log2(float64(tokens)/8.0) / math.Log2(64.0))
}

// lexicalDiversityGate returns a [0, 1] redundancy filter that stays near 1 for
// normal prose and code while collapsing low-entropy repetition padding to 0.
func lexicalDiversityGate(byteH, wordH float64, totalWords, uniqueWords int) float64 {
	byteDiv := clamp01((byteH - 1.5) / 1.5)
	if totalWords == 0 {
		return 0
	}
	if totalWords == 1 {
		return clamp01((byteH - 1.5) / 2.5)
	}
	log2N := math.Log2(float64(totalWords))
	efficiency := wordH / log2N
	herdan := math.Log(float64(uniqueWords)) / math.Log(float64(totalWords))
	lexDiv := clamp01((math.Min(efficiency, herdan) - 0.30) / 0.45)
	return lexDiv * byteDiv
}

type cueEntry struct {
	id   string
	term string
}

var singleWordCues = []cueEntry{
	// Formal math & proofs.
	{"prove", "prove"},
	{"prove", "proof"},
	{"prove", "proving"},
	{"contradiction", "contradiction"},
	{"induction", "induction"},
	{"theorem", "theorem"},
	{"lemma", "lemma"},
	{"corollary", "corollary"},
	{"invariant", "invariant"},
	{"bijection", "bijection"},
	{"derive", "derive"},
	{"derive", "derivation"},
	{"irrational", "irrational"},
	{"prime", "prime"},
	{"prime", "primes"},
	{"infinite", "infinite"},
	{"infinite", "infinitely"},
	{"convergence", "convergence"},
	{"convergence", "converges"},
	{"convergence", "diverges"},
	{"asymptotic", "asymptotic"},
	{"counterexample", "counterexample"},
	{"eigenvalue", "eigenvalue"},
	{"eigenvalue", "eigenvector"},
	{"differential", "differential"},
	{"integral", "integral"},
	{"bayesian", "bayesian"},
	{"posterior", "posterior"},
	{"markov", "markov"},
	{"equilibrium", "equilibrium"},
	{"isomorphism", "isomorphism"},
	{"decidable", "decidable"},
	{"decidable", "undecidable"},
	{"halting", "halting"},
	{"recurrence", "recurrence"},
	{"determinant", "determinant"},
	{"polynomial", "polynomial"},
	{"combinatorial", "combinatorial"},

	// Algorithms, systems, concurrency & debugging.
	{"algorithm", "algorithm"},
	{"algorithm", "algorithms"},
	{"deadlock", "deadlock"},
	{"deadlock", "livelock"},
	{"concurrency", "concurrency"},
	{"concurrency", "concurrent"},
	{"linearizable", "linearizable"},
	{"linearizable", "linearizability"},
	{"consensus", "consensus"},
	{"raft", "raft"},
	{"paxos", "paxos"},
	{"byzantine", "byzantine"},
	{"distributed", "distributed"},
	{"sharding", "sharding"},
	{"consistency", "consistency"},
	{"idempotent", "idempotent"},
	{"backpressure", "backpressure"},
	{"goroutine", "goroutine"},
	{"goroutine", "goroutines"},
	{"mutex", "mutex"},
	{"mutex", "mutexes"},
	{"semaphore", "semaphore"},
	{"atomic", "atomic"},
	{"dijkstra", "dijkstra"},
	{"topological", "topological"},
	{"amortized", "amortized"},
	{"compiler", "compiler"},
	{"parser", "parser"},
	{"bytecode", "bytecode"},
	{"simd", "simd"},
	{"vectorize", "vectorize"},
	{"refactor", "refactor"},
	{"debug", "debug"},
	{"debug", "debugging"},
	{"diagnose", "diagnose"},
	{"optimize", "optimize"},
	{"optimize", "optimization"},
	{"complexity", "complexity"},
	{"starvation", "starvation"},
	{"serialization", "serialization"},
	{"mvcc", "mvcc"},
	{"knapsack", "knapsack"},

	// Architecture, constraints & verification.
	{"architecture", "architecture"},
	{"architecture", "architect"},
	{"tradeoff", "tradeoff"},
	{"tradeoff", "tradeoffs"},
	{"analyze", "analyze"},
	{"analyze", "analysis"},
	{"evaluate", "evaluate"},
	{"synthesize", "synthesize"},
	{"constraint", "constraint"},
	{"constraint", "constraints"},
	{"requirement", "requirement"},
	{"requirement", "requirements"},
	{"scalability", "scalability"},
	{"throughput", "throughput"},
	{"latency", "latency"},
	{"schema", "schema"},
	{"migration", "migration"},
	{"security", "security"},
	{"vulnerability", "vulnerability"},
	{"cryptographic", "cryptographic"},
	{"verify", "verify"},
	{"formalize", "formalize"},
}

var phraseCues = []cueEntry{
	{"race_condition", "race condition"},
	{"race_condition", "data race"},
	{"step_by_step", "step by step"},
	{"step_by_step", "step-by-step"},
	{"time_complexity", "time complexity"},
	{"space_complexity", "space complexity"},
	{"big_o", "big-o"},
	{"dynamic_programming", "dynamic programming"},
	{"lock_free", "lock-free"},
	{"bellman_ford", "bellman-ford"},
	{"red_black", "red-black"},
	{"b_tree", "b-tree"},
	{"memory_leak", "memory leak"},
	{"memory_ordering", "memory ordering"},
	{"happens_before", "happens-before"},
	{"edge_case", "edge case"},
	{"edge_case", "edge cases"},
	{"tradeoff", "trade-off"},
	{"tradeoff", "trade-offs"},
	{"failure_mode", "failure mode"},
	{"fault_tolerance", "fault tolerant"},
	{"fault_tolerance", "fault-tolerant"},
	{"fault_tolerance", "fault tolerance"},
	{"network_partition", "network partition"},
	{"threat_model", "threat model"},
	{"zero_knowledge", "zero-knowledge"},
	{"design", "design a "},
	{"design", "design an "},
	{"implement", "implement a "},
	{"implement", "implement an "},
	{"compare", "compare and contrast"},
	{"shortest_path", "shortest path"},
	{"cache_coherence", "cache coherence"},
	{"garbage_collection", "garbage collection"},
	{"register_allocation", "register allocation"},
	{"nash_equilibrium", "nash equilibrium"},
	{"np_complete", "np-complete"},
	{"np_complete", "np-hard"},
	{"necessary_sufficient", "necessary and sufficient"},
	{"lock_ordering", "locks "},
}

var codeMarkers = []string{
	"func ", "def ", "class ", "struct ", "interface ",
	"return ", "import ", ":=", "=>", "->", "&&", "||",
	"!=", "==", "fmt.", "std::", "async ", "await ",
	"chan ", "go func", "select {", "()", "{}",
}

var latexMarkers = []string{
	`\frac`, `\sum`, `\int`, `\prod`, `\lim`, `\forall`, `\exists`,
	`\sqrt`, `\alpha`, `\beta`, `\gamma`, `\delta`, `\epsilon`,
	`\lambda`, `\theta`, `\infty`, `\begin{`, `\le`, `\ge`, `\neq`, `\in`,
}

var mathFuncMarkers = []string{
	"sqrt(", "log(", "exp(", "sin(", "cos(",
	"o(n", "o(log", "o(1)", "o(v", "o(e", "o(m",
	"^2", "^n", "^k", "f(x)", "g(x)", "p(x",
}

func computeStructuralScore(text string, wordCounts map[string]int, nonEmptyTurns int) float64 {
	lower := strings.ToLower(text)

	// 1. Code signals (up to 0.40).
	var codeScore float64
	if strings.Contains(text, "```") {
		codeScore += 0.30
	}
	codeHits := 0
	for _, m := range codeMarkers {
		if strings.Contains(text, m) || strings.Contains(lower, m) {
			codeHits++
		}
	}
	if strings.Contains(text, "{") && strings.Contains(text, "}") && strings.Contains(text, ";") {
		codeHits++
	}
	switch {
	case codeHits >= 4:
		codeScore += 0.30
	case codeHits >= 2:
		codeScore += 0.20
	case codeHits == 1:
		codeScore += 0.10
	}
	if codeScore > 0.40 {
		codeScore = 0.40
	}

	// 2. Formal math & logic signals (up to 0.40).
	var mathScore float64
	formalHits := 0
	for _, m := range latexMarkers {
		if strings.Contains(text, m) {
			formalHits++
		}
	}
	if hasInlineLaTeXMath(text) {
		formalHits++
	}
	for _, r := range text {
		if isMathLogicSymbol(r) {
			formalHits++
		}
	}
	switch {
	case formalHits >= 2:
		mathScore += 0.40
	case formalHits == 1:
		mathScore += 0.25
	}
	funcHits := 0
	for _, m := range mathFuncMarkers {
		if strings.Contains(lower, m) {
			funcHits++
		}
	}
	if _, ok := wordCounts["dx"]; ok {
		funcHits++
	}
	if _, ok := wordCounts["dy"]; ok {
		funcHits++
	}
	switch {
	case funcHits >= 2:
		mathScore += 0.35
	case funcHits == 1:
		mathScore += 0.20
	}
	if mathScore > 0.40 {
		mathScore = 0.40
	}

	// 3. Reasoning, proof, algorithm & architecture cues (up to 0.60).
	matched := make(map[string]struct{})
	for _, c := range singleWordCues {
		if _, ok := wordCounts[c.term]; ok {
			matched[c.id] = struct{}{}
		}
	}
	for _, c := range phraseCues {
		if strings.Contains(lower, c.term) {
			matched[c.id] = struct{}{}
		}
	}
	var cueScore float64
	switch n := len(matched); {
	case n >= 4:
		cueScore = 0.60
	case n == 3:
		cueScore = 0.52
	case n == 2:
		cueScore = 0.42
	case n == 1:
		cueScore = 0.26
	}

	// 4. Multi-step formatting & multi-turn depth (up to 0.20).
	var formatScore float64
	if strings.Contains(text, "1.") && strings.Contains(text, "2.") {
		formatScore += 0.10
	} else if countBulletLines(text) >= 3 {
		formatScore += 0.10
	}
	if strings.Count(text, "?") >= 2 {
		formatScore += 0.05
	}
	if nonEmptyTurns >= 5 {
		formatScore += 0.15
	} else if nonEmptyTurns >= 3 {
		formatScore += 0.08
	}
	if formatScore > 0.20 {
		formatScore = 0.20
	}

	return clamp01(codeScore + mathScore + cueScore + formatScore)
}

func hasInlineLaTeXMath(s string) bool {
	if strings.Contains(s, "$$") {
		return true
	}
	first := strings.IndexByte(s, '$')
	if first < 0 {
		return false
	}
	rest := s[first+1:]
	second := strings.IndexByte(rest, '$')
	if second <= 0 {
		return false
	}
	inner := rest[:second]
	return strings.ContainsAny(inner, `\^_=<>`)
}

func isMathLogicSymbol(r rune) bool {
	switch r {
	case '∀', '∃', '∑', '∫', '∏', '≤', '≥', '≠', '∈', '∉',
		'⊆', '⊂', '→', '⇒', '⇔', 'λ', '∂', '√', '∞', '≈',
		'≡', '⊕', '∧', '∨', '¬':
		return true
	}
	return false
}

func countBulletLines(s string) int {
	n := 0
	for _, line := range strings.Split(s, "\n") {
		t := strings.TrimSpace(line)
		if strings.HasPrefix(t, "- ") || strings.HasPrefix(t, "* ") {
			n++
		}
	}
	return n
}

func clamp01(v float64) float64 {
	if math.IsNaN(v) || v <= 0 {
		return 0
	}
	if v >= 1 {
		return 1
	}
	return v
}
