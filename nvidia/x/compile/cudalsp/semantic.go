package cudalsp

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// Semantic token type and modifier legends advertised in initialize.
var (
	semanticTokenTypes = []string{
		"namespace", // 0
		"type",      // 1
		"function",  // 2
		"variable",  // 3
		"keyword",   // 4
		"number",    // 5
		"string",    // 6
		"operator",  // 7
		"comment",   // 8
		"macro",     // 9
		"label",     // 10
		"register",  // 11
	}
	semanticTokenModifiers = []string{
		"declaration", // bit 0
		"definition",  // bit 1
		"readonly",    // bit 2
	}
)

const (
	tokNamespace = 0
	tokType      = 1
	tokFunction  = 2
	tokVariable  = 3
	tokKeyword   = 4
	tokNumber    = 5
	tokString    = 6
	tokOperator  = 7
	tokComment   = 8
	tokMacro     = 9
	tokLabel     = 10
	tokRegister  = 11
)

type semanticTok struct {
	line, start, length int
	typ, mod            uint32
}

// SemanticTokens computes LSP relative-encoded semantic tokens for uri.
func (s *Snapshot) SemanticTokens(uri string) *SemanticTokens {
	doc := s.Document(uri)
	if doc == nil {
		return &SemanticTokens{Data: []uint32{}}
	}
	var toks []semanticTok
	lines := strings.Split(doc.Text, "\n")

	for lineIdx, line := range lines {
		line = strings.TrimSuffix(line, "\r")
		if idx := strings.Index(line, "//"); idx >= 0 {
			toks = append(toks, semanticTok{lineIdx, idx, len(line) - idx, tokComment, 0})
			line = line[:idx]
		}
		switch doc.Language {
		case LangPTX:
			scanRegexTokens(lineIdx, line, rePTXDirective, tokKeyword, 0, &toks)
			scanRegexTokens(lineIdx, line, rePTXReg, tokRegister, 0, &toks)
		case LangTileIR:
			scanRegexTokens(lineIdx, line, reTileOp, tokFunction, 0, &toks)
			scanRegexTokens(lineIdx, line, reTileSSA, tokVariable, 0, &toks)
			scanRegexTokens(lineIdx, line, reTileType, tokType, 0, &toks)
		case LangSASS:
			scanRegexTokens(lineIdx, line, reSASSAddr, tokNumber, 0, &toks)
			scanRegexTokens(lineIdx, line, reSASSPred, tokOperator, 0, &toks)
			scanRegexTokens(lineIdx, line, reSASSReg, tokRegister, 0, &toks)
		case LangCUDA:
			scanRegexTokens(lineIdx, line, reCUDAQual, tokKeyword, 0, &toks)
			scanRegexTokens(lineIdx, line, reCUDAPreproc, tokMacro, 0, &toks)
		case LangGo:
			scanRegexTokens(lineIdx, line, reGoKeyword, tokKeyword, 0, &toks)
		}
	}

	sort.SliceStable(toks, func(i, j int) bool {
		if toks[i].line != toks[j].line {
			return toks[i].line < toks[j].line
		}
		if toks[i].start != toks[j].start {
			return toks[i].start < toks[j].start
		}
		return toks[i].length > toks[j].length
	})

	data := make([]uint32, 0, len(toks)*5)
	prevLine, prevStart, prevEnd := 0, 0, 0
	for _, t := range toks {
		if t.length <= 0 {
			continue
		}
		if t.line == prevLine && t.start < prevEnd {
			continue // drop overlapping tokens
		}
		deltaLine := t.line - prevLine
		line := lines[t.line]
		start := utf16Column(line, t.start)
		length := utf16Column(line[t.start:t.start+t.length], t.length)
		deltaStart := start
		if deltaLine == 0 {
			deltaStart -= prevStart
		}
		data = append(data, uint32(deltaLine), uint32(deltaStart), uint32(length), t.typ, t.mod)
		prevLine = t.line
		prevStart = start
		prevEnd = t.start + t.length
	}
	return &SemanticTokens{
		ResultID: fmt.Sprintf("%d", s.Rev),
		Data:     data,
	}
}

var (
	rePTXDirective = regexp.MustCompile(`\.[a-zA-Z_][a-zA-Z0-9_]*`)
	rePTXReg       = regexp.MustCompile(`%[a-zA-Z_][a-zA-Z0-9_.]*`)
	reTileOp       = regexp.MustCompile(`cuda_tile\.[a-zA-Z0-9_]+`)
	reTileSSA      = regexp.MustCompile(`%[a-zA-Z0-9_]+`)
	reTileType     = regexp.MustCompile(`!cuda_tile\.[a-zA-Z0-9_<>]+`)
	reSASSPred     = regexp.MustCompile(`@!?P[0-9T]`)
	reSASSReg      = regexp.MustCompile(`\bU?(?:R[0-9]+|RZ|URZ)\b`)
	reCUDAQual     = regexp.MustCompile(`\b(?:__global__|__device__|__host__|__shared__|__constant__|extern)\b`)
	reCUDAPreproc  = regexp.MustCompile(`#\s*[a-zA-Z_]+`)
	reGoKeyword    = regexp.MustCompile(`\b(?:package|import|func|type|struct|return|if|for|var|const)\b`)
)

func scanRegexTokens(lineIdx int, line string, re *regexp.Regexp, typ, mod uint32, out *[]semanticTok) {
	for _, m := range re.FindAllStringIndex(line, -1) {
		*out = append(*out, semanticTok{lineIdx, m[0], m[1] - m[0], typ, mod})
	}
}
