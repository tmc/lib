// Copyright 2026 The Authors. All rights reserved.

package tokenizer

import (
	"unicode"
	"unicode/utf8"
)

// nextLlama3Token returns the byte length of the next pre-tokenizer token
// starting at s[0], implementing the Llama-3 / tiktoken cl100k-extended regex:
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
func nextLlama3Token(s string) int {
	n := len(s)
	if n == 0 {
		return 0
	}

	// 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
	if s[0] == '\'' && n >= 2 {
		c1 := toLowerASCII(s[1])
		if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
			return 2
		}
		if n >= 3 {
			c2 := toLowerASCII(s[2])
			if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
				return 3
			}
		}
	}

	r0, sz0 := utf8.DecodeRuneInString(s)

	// 2. [^\r\n\p{L}\p{N}]?\p{L}+
	if unicode.IsLetter(r0) {
		i := sz0
		for i < n {
			r, sz := utf8.DecodeRuneInString(s[i:])
			if !unicode.IsLetter(r) {
				break
			}
			i += sz
		}
		return i
	}
	if r0 != '\r' && r0 != '\n' && !unicode.IsNumber(r0) && sz0 < n {
		r1, sz1 := utf8.DecodeRuneInString(s[sz0:])
		if unicode.IsLetter(r1) {
			i := sz0 + sz1
			for i < n {
				r, sz := utf8.DecodeRuneInString(s[i:])
				if !unicode.IsLetter(r) {
					break
				}
				i += sz
			}
			return i
		}
	}

	// 3. \p{N}{1,3}
	if unicode.IsNumber(r0) {
		i := sz0
		count := 1
		for count < 3 && i < n {
			r, sz := utf8.DecodeRuneInString(s[i:])
			if !unicode.IsNumber(r) {
				break
			}
			i += sz
			count++
		}
		return i
	}

	// 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
	{
		start := 0
		if s[0] == ' ' {
			start = 1
		}
		if start < n {
			r, sz := utf8.DecodeRuneInString(s[start:])
			if !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) {
				i := start + sz
				for i < n {
					rn, sn := utf8.DecodeRuneInString(s[i:])
					if unicode.IsSpace(rn) || unicode.IsLetter(rn) || unicode.IsNumber(rn) {
						break
					}
					i += sn
				}
				for i < n && (s[i] == '\r' || s[i] == '\n') {
					i++
				}
				return i
			}
		}
	}

	// 5. \s*[\r\n]+
	// 6. \s+(?!\S)
	// 7. \s+
	if unicode.IsSpace(r0) {
		i := sz0
		lastNL := 0
		if r0 == '\r' || r0 == '\n' {
			lastNL = sz0
		}
		prevWS := 0
		for i < n {
			r, sz := utf8.DecodeRuneInString(s[i:])
			if !unicode.IsSpace(r) {
				break
			}
			prevWS = i
			i += sz
			if r == '\r' || r == '\n' {
				lastNL = i
			}
		}
		// Alt 5: \s*[\r\n]+
		if lastNL > 0 {
			return lastNL
		}
		// Alt 6: \s+(?!\S)
		if i == n {
			return i
		}
		if prevWS > 0 {
			return prevWS
		}
		// Alt 7: \s+
		return i
	}

	// Fallback: advance one rune (should be unreachable because alt 4 covers all non-space/letter/number).
	return sz0
}

func toLowerASCII(b byte) byte {
	if b >= 'A' && b <= 'Z' {
		return b + ('a' - 'A')
	}
	return b
}
