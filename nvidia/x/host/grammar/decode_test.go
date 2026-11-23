// SPDX-License-Identifier: Apache-2.0

package grammar_test

import (
	"context"
	"encoding/json"
	"math"
	"math/rand"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"

	"github.com/tmc/lib/nvidia/x/host/grammar"
)

// buildRichJSONVocab builds a BPE-style vocabulary covering JSON structure,
// multi-byte pieces, split UTF-8 bytes, duplicate tokens, control tokens,
// adversarial illegal tokens (raw newline, unquoted words, stray braces), and EOS=0.
func buildRichJSONVocab() ([][]byte, int) {
	const eosID = 0
	var toks [][]byte
	toks = append(toks, nil) // 0: EOS (control token)
	toks = append(toks, nil) // 1: BOS (control token, always disallowed)

	// All printable ASCII bytes (0x20..0x7E) as 1-byte tokens.
	for c := byte(0x20); c <= 0x7E; c++ {
		toks = append(toks, []byte{c})
	}
	// Multi-byte BPE pieces + schema keys + adversarial traps.
	pieces := []string{
		`"val"`, `"left"`, `"right"`, `"name"`, `"age"`, `"score"`, `"legs"`,
		`"kind"`, `"cat"`, `"dog"`, `"bio"`, `"city"`, `"zip"`, `"tags"`,
		`"ok"`, `"admin"`, `"guest"`,
		`":`, `","`, `": `, `, `, `{}`, `[]`, `null`, `true`, `false`,
		`12`, `42`, `-3`, `0.5`, `1e2`,
		`hello`, `world`, `unquoted_ident`,
		"raw\nnewline", "bad\\qescape", "}}}", ",,,", `":"`,
		`{"val":`, `,"left":`, `,"right":`,
		// Duplicate byte sequence of `"val"` to verify multi-token trie leaf support.
		`"val"`,
	}
	for _, p := range pieces {
		toks = append(toks, []byte(p))
	}
	// Split UTF-8 bytes + invalid UTF-8 trap.
	toks = append(toks,
		[]byte{0xF0, 0x9F}, // first 2 bytes of 😀
		[]byte{0x98, 0x80}, // last 2 bytes of 😀
		[]byte{0xFF},       // invalid UTF-8
	)
	return toks, eosID
}

func vocabFunc(toks [][]byte) grammar.Vocab {
	return func(id int) []byte {
		if id < 0 || id >= len(toks) {
			return nil
		}
		return toks[id]
	}
}

func findTokenID(t *testing.T, toks [][]byte, want string) int {
	t.Helper()
	for i, b := range toks {
		if b != nil && string(b) == want {
			return i
		}
	}
	t.Fatalf("token %q not found in vocab", want)
	return -1
}

// TestTokenTrieBitmaskOracleParity compares TokenTrie.FillBitmask bit-for-bit
// against a brute-force naive oracle (Clone() + Accept() per token, plus
// CanFinish() for EOS) across dozens of parser states on multiple grammars.
func TestTokenTrieBitmaskOracleParity(t *testing.T) {
	toks, eosID := buildRichJSONVocab()
	vfn := vocabFunc(toks)
	trie, err := grammar.BuildTokenTrie(vfn, len(toks), eosID)
	if err != nil {
		t.Fatalf("BuildTokenTrie: %v", err)
	}

	const treeSchema = `{
		"$defs": {
			"Node": {
				"type": "object",
				"properties": {
					"val": {"type": "integer"},
					"left": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]},
					"right": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
				},
				"required": ["val"]
			}
		},
		"$ref": "#/$defs/Node"
	}`
	treeCFG, err := grammar.CompilePydanticSchemaString(treeSchema)
	if err != nil {
		t.Fatalf("CompilePydanticSchemaString(tree): %v", err)
	}
	arithCFG, err := grammar.CompileCFG(`
expr ::= term (("+" | "-") term)*
term ::= [0-9]+ | "(" expr ")"
`)
	if err != nil {
		t.Fatalf("CompileCFG(arith): %v", err)
	}
	exactCFG, err := grammar.CompileCFG(`root ::= "ok"`)
	if err != nil {
		t.Fatalf("CompileCFG(exact): %v", err)
	}

	cases := []struct {
		name     string
		cfg      *grammar.CFG
		prefixes []string
	}{
		{
			name: "recursive_tree",
			cfg:  treeCFG,
			prefixes: []string{
				"",
				"{",
				`{"val"`,
				`{"val":`,
				`{"val":4`,
				`{"val":42`,
				`{"val":42}`,
				`{"val":42,"left":`,
				`{"val":42,"left":{"val":1`,
				`{"val":42,"left":{"val":1}`,
				`{"val":42,"left":{"val":1}}`,
				`{"val":42,"left":null,"right":{"val":-3}}`,
				`{"val":42} `,
			},
		},
		{
			name: "recursive_arith",
			cfg:  arithCFG,
			prefixes: []string{
				"",
				"(",
				"(1",
				"(1+",
				"(1+2",
				"(1+2)",
				"(1+2)-(",
				"(1+2)-(3+4)",
			},
		},
		{
			name:     "exact_done_eos",
			cfg:      exactCFG,
			prefixes: []string{"", "o", "ok"},
		},
	}

	totalChecks := 0
	buf := make([]uint32, trie.Words())
	for _, tc := range cases {
		for _, pref := range tc.prefixes {
			m := tc.cfg.Match()
			if err := m.AcceptString(pref); err != nil {
				t.Fatalf("%s prefix %q rejected: %v", tc.name, pref, err)
			}
			allowed, err := m.FillBitmask(trie, buf)
			if err != nil {
				t.Fatalf("%s prefix %q FillBitmask: %v", tc.name, pref, err)
			}

			oracleAllowed := 0
			for id := 0; id < len(toks); id++ {
				totalChecks++
				got := (buf[id/32] & (uint32(1) << uint(id%32))) != 0
				var want bool
				if id == eosID {
					want = m.CanFinish()
				} else {
					want = m.Admits(vfn, id)
				}
				if want {
					oracleAllowed++
				}
				if got != want {
					t.Fatalf("%s prefix %q token %d (%q): trie=%v, oracle=%v (canFinish=%v, done=%v)",
						tc.name, pref, id, toks[id], got, want, m.CanFinish(), m.Done())
				}
			}
			if allowed != oracleAllowed {
				t.Fatalf("%s prefix %q allowed=%d, oracle=%d", tc.name, pref, allowed, oracleAllowed)
			}
		}
	}

	// Enforce a non-trivial comparison floor so empty loops cannot pass silently.
	if totalChecks < 3000 {
		t.Fatalf("oracle parity ran only %d token checks, want >= 3000", totalChecks)
	}

	// Verify exact_done_eos at "ok": Done() is true AND EOS is admitted (fixing all-zero dead-end).
	mDone := exactCFG.Match()
	if err := mDone.AcceptString("ok"); err != nil {
		t.Fatalf("AcceptString('ok'): %v", err)
	}
	if !mDone.Done() || !mDone.CanFinish() {
		t.Fatalf("expected Done=true CanFinish=true after 'ok', got %v %v", mDone.Done(), mDone.CanFinish())
	}
	allowed, err := mDone.FillBitmask(trie, buf)
	if err != nil {
		t.Fatalf("FillBitmask at Done(): %v", err)
	}
	if allowed != 1 || (buf[eosID/32]&(uint32(1)<<uint(eosID%32))) == 0 {
		t.Fatalf("at Done() with EOS=%d: allowed=%d, want 1 (EOS only)", eosID, allowed)
	}
}

// TestMaskCacheSoundnessAndHits verifies that MaskCache gets hits on identical
// parser states (e.g. inside strings/numbers) and NEVER falsely collides on
// states with identical local items but different ancestor continuations.
func TestMaskCacheSoundnessAndHits(t *testing.T) {
	const schema = `{
		"type": "object",
		"properties": {
			"name": {"type": "string"},
			"age": {"type": "integer"},
			"legs": {"type": "integer"}
		},
		"required": ["name", "age", "legs"]
	}`
	cfg, err := grammar.CompilePydanticSchemaString(schema)
	if err != nil {
		t.Fatalf("CompilePydanticSchemaString: %v", err)
	}
	toks, eosID := buildRichJSONVocab()
	trie, err := grammar.BuildTokenTrie(vocabFunc(toks), len(toks), eosID)
	if err != nil {
		t.Fatalf("BuildTokenTrie: %v", err)
	}
	cache := grammar.NewMaskCache(256)

	// 1. Inside a string: repeated characters MUST hit cache.
	m := cfg.Match()
	if err := m.AcceptString(`{"name":"a`); err != nil {
		t.Fatalf("AcceptString: %v", err)
	}
	bm1, hit1, err := m.BitmaskCached(trie, cache)
	if err != nil || hit1 {
		t.Fatalf("first string lookup: hit=%v err=%v, want miss nil", hit1, err)
	}
	if err := m.AcceptString(`bcde`); err != nil {
		t.Fatalf("AcceptString more chars: %v", err)
	}
	bm2, hit2, err := m.BitmaskCached(trie, cache)
	if err != nil || !hit2 {
		t.Fatalf("second string lookup: hit=%v err=%v, want hit nil", hit2, err)
	}
	if bm1.CountAllowed() != bm2.CountAllowed() {
		t.Fatalf("cached mask count %d != original %d", bm2.CountAllowed(), bm1.CountAllowed())
	}

	// 2. Different continuations after integer: "age" expects ',' (NOT '}'),
	// while "legs" expects '}' (NOT ','). Also test mid-integer after '-' where
	// cur.items are 100% identical and ONLY ancestor waiters (cid >= 1) differ,
	// with multi-byte tokens "1," vs "1}" probing past the integer boundary!
	toksWithMulti := append(append([][]byte(nil), toks...), []byte("1,"), []byte("1}"))
	trieMulti, err := grammar.BuildTokenTrie(vocabFunc(toksWithMulti), len(toksWithMulti), eosID)
	if err != nil {
		t.Fatalf("BuildTokenTrie(multi): %v", err)
	}
	oneCommaID := findTokenID(t, toksWithMulti, "1,")
	oneRBraceID := findTokenID(t, toksWithMulti, "1}")

	mAgeSign := cfg.Match()
	if err := mAgeSign.AcceptString(`{"name":"a","age":-`); err != nil {
		t.Fatalf("mAgeSign AcceptString: %v", err)
	}
	bmAgeSign, _, err := mAgeSign.BitmaskCached(trieMulti, cache)
	if err != nil {
		t.Fatalf("mAgeSign BitmaskCached: %v", err)
	}
	mLegsSign := cfg.Match()
	if err := mLegsSign.AcceptString(`{"name":"a","age":1,"legs":-`); err != nil {
		t.Fatalf("mLegsSign AcceptString: %v", err)
	}
	bmLegsSign, hitLegsSign, err := mLegsSign.BitmaskCached(trieMulti, cache)
	if err != nil {
		t.Fatalf("mLegsSign BitmaskCached: %v", err)
	}
	if hitLegsSign {
		t.Fatal("MaskCache FALSE COLLISION on mid-integer states with identical local items but different ancestor continuations")
	}
	if !bmAgeSign.IsAllowed(oneCommaID) || bmAgeSign.IsAllowed(oneRBraceID) {
		t.Fatalf("age mid-integer mask wrong: '1,'=%v '1}'=%v, want true false",
			bmAgeSign.IsAllowed(oneCommaID), bmAgeSign.IsAllowed(oneRBraceID))
	}
	if bmLegsSign.IsAllowed(oneCommaID) || !bmLegsSign.IsAllowed(oneRBraceID) {
		t.Fatalf("legs mid-integer mask wrong: '1,'=%v '1}'=%v, want false true",
			bmLegsSign.IsAllowed(oneCommaID), bmLegsSign.IsAllowed(oneRBraceID))
	}

	mAge := cfg.Match()
	if err := mAge.AcceptString(`{"name":"a","age":1`); err != nil {
		t.Fatalf("mAge AcceptString: %v", err)
	}
	bmAge, _, err := mAge.BitmaskCached(trie, cache)
	if err != nil {
		t.Fatalf("mAge BitmaskCached: %v", err)
	}

	mLegs := cfg.Match()
	if err := mLegs.AcceptString(`{"name":"a","age":1,"legs":4`); err != nil {
		t.Fatalf("mLegs AcceptString: %v", err)
	}
	bmLegs, hitLegs, err := mLegs.BitmaskCached(trie, cache)
	if err != nil {
		t.Fatalf("mLegs BitmaskCached: %v", err)
	}
	if hitLegs {
		t.Fatal("MaskCache FALSE COLLISION between age integer and legs integer")
	}

	commaID := findTokenID(t, toks, ",")
	rbraceID := findTokenID(t, toks, "}")
	if !bmAge.IsAllowed(commaID) || bmAge.IsAllowed(rbraceID) {
		t.Fatalf("age mask wrong: comma=%v rbrace=%v, want true false", bmAge.IsAllowed(commaID), bmAge.IsAllowed(rbraceID))
	}
	if bmLegs.IsAllowed(commaID) || !bmLegs.IsAllowed(rbraceID) {
		t.Fatalf("legs mask wrong: comma=%v rbrace=%v, want false true", bmLegs.IsAllowed(commaID), bmLegs.IsAllowed(rbraceID))
	}

	// Verify exact parity against uncached FillBitmask.
	uncached, err := mLegs.Bitmask(trie)
	if err != nil {
		t.Fatalf("uncached Bitmask: %v", err)
	}
	for i := range uncached.Words {
		if uncached.Words[i] != bmLegs.Words[i] {
			t.Fatalf("cached vs uncached word %d mismatch: %#x vs %#x", i, bmLegs.Words[i], uncached.Words[i])
		}
	}
	if cache.Hits() == 0 || cache.Misses() == 0 || cache.Len() == 0 {
		t.Fatalf("unexpected cache stats: hits=%d misses=%d len=%d", cache.Hits(), cache.Misses(), cache.Len())
	}

	// 3. Symmetric-depth ancestor-continuation test: "a-" and "b-" have identical
	// cur.items, identical nextBytes, AND identical reachable-column count, differing
	// ONLY in which ancestor waiter awaits `num` at cid=1!
	symCFG, err := grammar.CompileCFG(`
root ::= "a" num "," | "b" num "}"
num  ::= "-" [0-9]+
`)
	if err != nil {
		t.Fatalf("CompileCFG(sym): %v", err)
	}
	symVocab := grammar.NewVocabulary([]string{"", "a", "b", "-", "1,", "1}"})
	symTrie, err := grammar.BuildVocabularyTrie(symVocab, 0)
	if err != nil {
		t.Fatalf("BuildVocabularyTrie(sym): %v", err)
	}
	symCache := grammar.NewMaskCache(64)

	mA := symCFG.Match()
	if err := mA.AcceptString("a-"); err != nil {
		t.Fatalf("mA AcceptString: %v", err)
	}
	bmA, _, err := mA.BitmaskCached(symTrie, symCache)
	if err != nil {
		t.Fatalf("mA BitmaskCached: %v", err)
	}

	mB := symCFG.Match()
	if err := mB.AcceptString("b-"); err != nil {
		t.Fatalf("mB AcceptString: %v", err)
	}
	bmB, hitB, err := mB.BitmaskCached(symTrie, symCache)
	if err != nil {
		t.Fatalf("mB BitmaskCached: %v", err)
	}
	if hitB {
		t.Fatal("MaskCache FALSE COLLISION on symmetric-depth states differing only in ancestor waiter")
	}
	if !bmA.IsAllowed(4) || bmA.IsAllowed(5) {
		t.Fatalf("mA mask wrong: '1,'=%v '1}'=%v, want true false", bmA.IsAllowed(4), bmA.IsAllowed(5))
	}
	if bmB.IsAllowed(4) || !bmB.IsAllowed(5) {
		t.Fatalf("mB mask wrong: '1,'=%v '1}'=%v, want false true", bmB.IsAllowed(4), bmB.IsAllowed(5))
	}
}

// adversarialLogitSource assigns +100.0 to illegal/poison tokens (raw newlines,
// invalid escapes, invalid UTF-8 0xFF, BOS control token, stray braces/commas,
// and unquoted identifiers) and -10.0 (plus small seeded jitter) to legal tokens.
func adversarialLogitSource(toks [][]byte, eosID int, seed int64, favorEOSAfter int) grammar.LogitSource {
	rng := rand.New(rand.NewSource(seed))
	// alwaysPoison tokens are illegal in EVERY JSON position (both inside and
	// outside string literals): raw newline, invalid \q escape, invalid UTF-8 0xFF, BOS.
	alwaysPoison := map[int]bool{}
	// outsidePoison tokens are illegal outside JSON strings (stray braces/commas,
	// unquoted identifiers), though valid as literal characters inside a string.
	outsidePoison := map[int]bool{}
	for id, b := range toks {
		s := string(b)
		if s == "raw\nnewline" || s == "bad\\qescape" || (len(b) == 1 && b[0] == 0xFF) || id == 1 {
			alwaysPoison[id] = true
		}
		if s == "}}}" || s == ",,," || s == "unquoted_ident" || s == "hello" {
			outsidePoison[id] = true
		}
	}
	return grammar.LogitSourceFunc(func(ctx context.Context, tokens []int) ([]float32, error) {
		logits := make([]float32, len(toks))
		for i := range logits {
			switch {
			case alwaysPoison[i]:
				logits[i] = 100.0
			case outsidePoison[i] && len(tokens) < favorEOSAfter:
				logits[i] = 100.0
			default:
				logits[i] = -10.0 + float32(rng.Float64()*0.5)
			}
		}
		// Adversarial premature EOS early; strongly prefer EOS and closing
		// delimiters once past favorEOSAfter so strings & recursive objects finish.
		if len(tokens) < favorEOSAfter {
			logits[eosID] = 100.0
		} else {
			logits[eosID] = 50.0
			for i, b := range toks {
				s := string(b)
				if s == "}" || s == "]" || s == `"` || s == "null" {
					logits[i] = 20.0 + float32(rng.Float64()*0.2)
				}
			}
		}
		return logits, nil
	})
}

func TestDecodeLoopRandomAndAdversarialLogits(t *testing.T) {
	const schema = `{
		"$defs": {
			"Node": {
				"type": "object",
				"properties": {
					"val": {"type": "integer"},
					"name": {"anyOf": [{"type": "string"}, {"type": "null"}]},
					"left": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
				},
				"required": ["val"]
			}
		},
		"$ref": "#/$defs/Node"
	}`
	cfg, err := grammar.CompilePydanticSchemaString(schema)
	if err != nil {
		t.Fatalf("CompilePydanticSchemaString: %v", err)
	}
	toks, eosID := buildRichJSONVocab()
	trie, err := grammar.BuildTokenTrie(vocabFunc(toks), len(toks), eosID)
	if err != nil {
		t.Fatalf("BuildTokenTrie: %v", err)
	}
	cache := grammar.NewMaskCache(1024)

	type treeNode struct {
		Val  *json.Number `json:"val"`
		Name *string      `json:"name"`
		Left *treeNode    `json:"left"`
	}
	var validateTree func(n *treeNode) bool
	validateTree = func(n *treeNode) bool {
		if n == nil || n.Val == nil {
			return false
		}
		if strings.ContainsAny(n.Val.String(), ".eE") {
			return false
		}
		if n.Left != nil && !validateTree(n.Left) {
			return false
		}
		return true
	}

	// 1. Random logits AND adversarial logits with greedy & stochastic (temperature + top-k + top-p).
	randomLogitSource := func(seed int64) grammar.LogitSource {
		rng := rand.New(rand.NewSource(seed))
		return grammar.LogitSourceFunc(func(ctx context.Context, tokens []int) ([]float32, error) {
			logits := make([]float32, len(toks))
			for i := range logits {
				logits[i] = float32(rng.NormFloat64())
			}
			if len(tokens) >= 12 {
				logits[eosID] += 8.0
				for i, b := range toks {
					s := string(b)
					if s == "}" || s == `"` || s == "null" {
						logits[i] += 5.0
					}
				}
			}
			return logits, nil
		})
	}

	modes := []struct {
		name        string
		adversarial bool
		opts        grammar.DecodeOptions
	}{
		{"random_greedy", false, grammar.DecodeOptions{MaxTokens: 128, Temperature: 0, Cache: cache}},
		{"random_stochastic", false, grammar.DecodeOptions{MaxTokens: 128, Temperature: 0.9, TopK: 20, TopP: 0.95, Cache: cache}},
		{"adversarial_greedy", true, grammar.DecodeOptions{MaxTokens: 128, Temperature: 0, Cache: cache}},
		{"adversarial_topk_topp", true, grammar.DecodeOptions{MaxTokens: 128, Temperature: 0.8, TopK: 16, TopP: 0.9, Cache: cache}},
	}

	for _, mode := range modes {
		for seed := int64(1); seed <= 10; seed++ {
			opts := mode.opts
			opts.Seed = seed
			dc := grammar.DecodeConfig{Grammar: cfg, Trie: trie, Options: opts}
			var src grammar.LogitSource
			if mode.adversarial {
				src = adversarialLogitSource(toks, eosID, seed, 12)
			} else {
				src = randomLogitSource(seed)
			}
			res, err := dc.Decode(context.Background(), src)
			if err != nil {
				t.Fatalf("%s seed %d failed: %v (partial=%q)", mode.name, seed, err, res.Text)
			}
			if !res.StoppedEOS {
				t.Fatalf("%s seed %d did not stop on EOS", mode.name, seed)
			}
			if !utf8.ValidString(res.Text) {
				t.Fatalf("%s seed %d invalid UTF-8: %x", mode.name, seed, res.Bytes)
			}
			dec := json.NewDecoder(strings.NewReader(res.Text))
			dec.UseNumber()
			dec.DisallowUnknownFields()
			var root treeNode
			if err := dec.Decode(&root); err != nil {
				t.Fatalf("%s seed %d invalid JSON %q: %v", mode.name, seed, res.Text, err)
			}
			if !validateTree(&root) {
				t.Fatalf("%s seed %d violated schema: %q", mode.name, seed, res.Text)
			}
			if res.MaskStats.Steps != res.Steps || res.MaskStats.MinAllowed < 1 {
				t.Fatalf("%s seed %d bad mask stats: %+v", mode.name, seed, res.MaskStats)
			}
		}
	}

	// 2. Determinism check: identical seed + identical logit source -> identical tokens.
	opts := grammar.DecodeOptions{MaxTokens: 128, Temperature: 0.9, TopK: 10, TopP: 0.95, Seed: 777}
	r1, err := grammar.DecodeLoop(context.Background(), cfg, trie, adversarialLogitSource(toks, eosID, 99, 10), opts)
	if err != nil {
		t.Fatalf("determinism run 1: %v", err)
	}
	r2, err := grammar.DecodeLoop(context.Background(), cfg, trie, adversarialLogitSource(toks, eosID, 99, 10), opts)
	if err != nil {
		t.Fatalf("determinism run 2: %v", err)
	}
	if r1.Text != r2.Text {
		t.Fatalf("non-deterministic decode with same seed: %q != %q", r1.Text, r2.Text)
	}
}

// TestPlantedMutants proves the test suite bites against three concrete mutants:
//  1. Unmasked mutant: running adversarial logits without grammar masking MUST
//     emit invalid JSON (proving the adversarial logits genuinely attack JSON).
//  2. Single-flipped-bit mutant: unmasking a single forbidden token in the
//     bitmask under adversarial logits MUST be caught by AcceptToken / JSON validator.
//  3. EOS-missing mutant: omitting EOS admission on CanFinish() MUST fail
//     termination check!
func TestPlantedMutants(t *testing.T) {
	const schema = `{"type":"object","properties":{"val":{"type":"integer"}},"required":["val"]}`
	cfg, err := grammar.CompilePydanticSchemaString(schema)
	if err != nil {
		t.Fatalf("CompilePydanticSchemaString: %v", err)
	}
	toks, eosID := buildRichJSONVocab()
	vfn := vocabFunc(toks)
	trie, err := grammar.BuildTokenTrie(vfn, len(toks), eosID)
	if err != nil {
		t.Fatalf("BuildTokenTrie: %v", err)
	}

	// Mutant 1: Unmasked decoding on adversarial logits MUST produce invalid JSON.
	t.Run("unmasked_mutant_fails_json", func(t *testing.T) {
		src := adversarialLogitSource(toks, eosID, 42, 6)
		var out []byte
		var gen []int
		for step := 0; step < 8; step++ {
			logits, err := src.NextLogits(context.Background(), gen)
			if err != nil {
				t.Fatalf("NextLogits: %v", err)
			}
			// Pick argmax WITHOUT applying grammar bitmask.
			best := 0
			bestV := float32(math.Inf(-1))
			for id, v := range logits {
				if id != eosID && v > bestV {
					bestV = v
					best = id
				}
			}
			gen = append(gen, best)
			out = append(out, toks[best]...)
		}
		var parsed struct {
			Val *int `json:"val"`
		}
		if err := json.Unmarshal(out, &parsed); err == nil && parsed.Val != nil {
			t.Fatalf("unmasked mutant unexpectedly produced valid schema JSON %q — adversarial logits are too weak!", string(out))
		}
	})

	// Mutant 2: Single-flipped-bit mutant (unmask 1 forbidden poison token) MUST
	// be selected by adversarial logits and caught by AcceptToken & JSON validator.
	t.Run("single_flipped_bit_mutant_caught", func(t *testing.T) {
		m := cfg.Match()
		if err := m.AcceptString(`{"val":`); err != nil {
			t.Fatalf("AcceptString: %v", err)
		}
		buf := make([]uint32, trie.Words())
		if _, err := m.FillBitmask(trie, buf); err != nil {
			t.Fatalf("FillBitmask: %v", err)
		}

		// Pick one forbidden poison token ("}}}") and confirm it is masked to 0.
		poisonID := findTokenID(t, toks, "}}}")
		if (buf[poisonID/32] & (uint32(1) << uint(poisonID%32))) != 0 {
			t.Fatalf("poison token %d ('}}}') was unexpectedly allowed before mutation", poisonID)
		}

		// Flip that SINGLE bit from 0 -> 1.
		buf[poisonID/32] |= uint32(1) << uint(poisonID%32)

		logits, err := adversarialLogitSource(toks, eosID, 7, 10).NextLogits(context.Background(), nil)
		if err != nil {
			t.Fatalf("NextLogits: %v", err)
		}
		// Apply mutated bitmask (setting disallowed to -Inf) and run greedy argmax.
		bestID := -1
		bestVal := float32(math.Inf(-1))
		for id, v := range logits {
			if (buf[id/32] & (uint32(1) << uint(id%32))) == 0 {
				continue
			}
			if bestID < 0 || v > bestVal {
				bestVal = v
				bestID = id
			}
		}
		if bestID != poisonID {
			t.Fatalf("expected adversarial logits to select flipped poison token %d, got %d", poisonID, bestID)
		}
		// AcceptToken MUST reject the mutated pick and leave matcher unchanged.
		posBefore := m.Pos()
		if err := m.AcceptToken(vfn, bestID); err == nil {
			t.Fatal("AcceptToken failed to catch single-flipped-bit poison token")
		}
		if m.Pos() != posBefore {
			t.Fatalf("AcceptToken mutated Pos on rejection: %d != %d", m.Pos(), posBefore)
		}
		// Resulting JSON with the poison token MUST also fail json.Unmarshal.
		corrupted := `{"val":` + string(toks[bestID])
		var v any
		if err := json.Unmarshal([]byte(corrupted), &v); err == nil {
			t.Fatalf("corrupted JSON %q unexpectedly parsed", corrupted)
		}
	})

	// Mutant 3: EOS-missing mutant (omitting EOS admission on CanFinish()) MUST
	// fail termination check on a closed grammar with no trailing continuation.
	t.Run("eos_missing_mutant_fails_termination", func(t *testing.T) {
		exactCFG, err := grammar.CompileCFG(`root ::= "{\"val\":1}"`)
		if err != nil {
			t.Fatalf("CompileCFG: %v", err)
		}
		// Control (with EOS): MUST succeed and set StoppedEOS=true.
		resOK, err := grammar.DecodeLoop(context.Background(), exactCFG, trie,
			adversarialLogitSource(toks, eosID, 1, 1),
			grammar.DecodeOptions{MaxTokens: 32, Temperature: 0})
		if err != nil || !resOK.StoppedEOS || resOK.Text != `{"val":1}` {
			t.Fatalf("EOS control failed: text=%q stoppedEOS=%v err=%v", resOK.Text, resOK.StoppedEOS, err)
		}

		// Mutant (trie built with eosTokenID=-1, omitting EOS admission on CanFinish):
		// MUST fail termination with "no admissible tokens" and StoppedEOS=false!
		noEOSTrie, err := grammar.BuildTokenTrie(vfn, len(toks), -1)
		if err != nil {
			t.Fatalf("BuildTokenTrie(noEOS): %v", err)
		}
		resMut, err := grammar.DecodeLoop(context.Background(), exactCFG, noEOSTrie,
			adversarialLogitSource(toks, eosID, 1, 1),
			grammar.DecodeOptions{MaxTokens: 32, Temperature: 0})
		if err == nil {
			t.Fatalf("EOS-missing mutant unexpectedly succeeded: %+v", resMut)
		}
		if resMut.StoppedEOS {
			t.Fatal("EOS-missing mutant reported StoppedEOS=true")
		}
		if !strings.Contains(err.Error(), "no admissible tokens") {
			t.Fatalf("EOS-missing mutant error = %q, want 'no admissible tokens'", err.Error())
		}
	})
}

func TestTokenTrieAndMaskCacheConcurrent(t *testing.T) {
	const schema = `{"type":"object","properties":{"val":{"type":"integer"},"name":{"type":"string"}},"required":["val","name"]}`
	cfg, err := grammar.CompilePydanticSchemaString(schema)
	if err != nil {
		t.Fatalf("CompilePydanticSchemaString: %v", err)
	}
	toks, eosID := buildRichJSONVocab()
	trie, err := grammar.BuildTokenTrie(vocabFunc(toks), len(toks), eosID)
	if err != nil {
		t.Fatalf("BuildTokenTrie: %v", err)
	}
	cache := grammar.NewMaskCache(128)

	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(seed int64) {
			defer wg.Done()
			res, err := grammar.DecodeLoop(context.Background(), cfg, trie,
				adversarialLogitSource(toks, eosID, seed, 8),
				grammar.DecodeOptions{MaxTokens: 64, Temperature: 0.7, TopK: 12, Seed: seed, Cache: cache})
			if err != nil {
				errs <- err
				return
			}
			var v struct {
				Val  *int    `json:"val"`
				Name *string `json:"name"`
			}
			if err := json.Unmarshal(res.Bytes, &v); err != nil {
				errs <- err
				return
			}
		}(int64(g + 1))
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent DecodeLoop error: %v", err)
	}
}

func BenchmarkFillBitmaskTokenTrieVsBruteForce(b *testing.B) {
	const schema = `{
		"type": "object",
		"properties": {
			"name": {"type": "string"},
			"age": {"type": "integer"},
			"tags": {"type": "array", "items": {"type": "string"}}
		},
		"required": ["name", "age", "tags"]
	}`
	cfg, err := grammar.CompilePydanticSchemaString(schema)
	if err != nil {
		b.Fatalf("CompilePydanticSchemaString: %v", err)
	}

	// Build a realistic ~2000-token vocabulary with shared prefixes so trie
	// pruning demonstrates real-world speedup over brute-force O(V*L) scanning.
	var toks [][]byte
	toks = append(toks, nil) // EOS = 0
	for c := byte(0x20); c <= 0x7E; c++ {
		toks = append(toks, []byte{c})
	}
	prefixes := []string{"alpha", "beta", "gamma", "delta", "token", "value", "field", "item", `"name`, `"age`, `"tags`, `1234`, `0000`}
	for _, p := range prefixes {
		for i := 0; i < 150; i++ {
			toks = append(toks, []byte(p+strings.Repeat("x", i%8)+string(rune('a'+(i%26)))))
		}
	}

	vfn := vocabFunc(toks)
	trie, err := grammar.BuildTokenTrie(vfn, len(toks), 0)
	if err != nil {
		b.Fatalf("BuildTokenTrie: %v", err)
	}

	m := cfg.Match()
	if err := m.AcceptString(`{"name":"alice","age":`); err != nil {
		b.Fatalf("AcceptString: %v", err)
	}

	dst := make([]uint32, trie.Words())
	b.Run("TokenTrie", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if _, err := m.FillBitmask(trie, dst); err != nil {
				b.Fatal(err)
			}
		}
	})

	cache := grammar.NewMaskCache(64)
	if _, _, err := m.FillBitmaskCached(trie, cache, dst); err != nil {
		b.Fatal(err)
	}
	b.Run("TokenTrieCached", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if _, _, err := m.FillBitmaskCached(trie, cache, dst); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("BruteForce", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			clear(dst)
			for id := 1; id < len(toks); id++ {
				if m.Admits(vfn, id) {
					dst[id/32] |= uint32(1) << uint(id%32)
				}
			}
			if m.CanFinish() {
				dst[0] |= 1
			}
		}
	})
}
