// SPDX-License-Identifier: Apache-2.0

package grammar_test

import (
	"context"
	"encoding/json"
	"math/rand"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tmc/lib/nvidia/x/host/grammar"
)

func acceptCFG(t *testing.T, cfg *grammar.CFG, s string) error {
	t.Helper()
	m := cfg.Match()
	if err := m.AcceptString(s); err != nil {
		return err
	}
	return m.Finish()
}

func TestPydanticSchemaNestedDefsOptionalAndMetadata(t *testing.T) {
	// Realistic Pydantic v2 model_json_schema() output with $defs, $ref,
	// Optional[T] via anyOf, metadata annotations, and optional fields.
	const schema = `{
		"$schema": "https://json-schema.org/draft/2020-12/schema",
		"$id": "https://example.com/user.schema.json",
		"title": "UserProfile",
		"description": "Pydantic v2 user model",
		"$defs": {
			"Address": {
				"title": "Address",
				"type": "object",
				"properties": {
					"city": {"title": "City", "type": "string"},
					"zip": {
						"anyOf": [{"type": "string"}, {"type": "null"}],
						"default": null,
						"title": "Zip"
					}
				},
				"required": ["city"]
			}
		},
		"type": "object",
		"properties": {
			"id": {"title": "Id", "type": "integer", "examples": [1, 2]},
			"bio": {
				"anyOf": [{"type": "string"}, {"type": "null"}],
				"default": null,
				"description": "Optional biography"
			},
			"address": {
				"$ref": "#/$defs/Address",
				"description": "Primary address"
			},
			"nickname": {
				"type": ["string", "null"],
				"default": null
			}
		},
		"required": ["id", "address"]
	}`

	cfg, err := grammar.CompilePydanticSchemaString(schema)
	if err != nil {
		t.Fatalf("CompilePydanticSchemaString: %v", err)
	}

	valid := []string{
		`{"id": 1, "address": {"city": "SF"}}`,
		`{"id": 2, "bio": null, "address": {"city": "NYC", "zip": "10001"}, "nickname": "ada"}`,
		`{"id": -5, "bio": "hello\nworld\u0021", "address": {"city": "Tokyo", "zip": null}}`,
		`{"id": 0, "address": {"city": "Paris"}, "nickname": null}`,
	}
	for _, doc := range valid {
		if err := acceptCFG(t, cfg, doc); err != nil {
			t.Errorf("valid doc %s rejected: %v", doc, err)
		}
		var v any
		if err := json.Unmarshal([]byte(doc), &v); err != nil {
			t.Errorf("test doc %s is not valid JSON: %v", doc, err)
		}
	}

	invalid := []string{
		`{}`,
		`{"id": 1}`,
		`{"address": {"city": "SF"}}`,
		`{"id": 1.5, "address": {"city": "SF"}}`,
		`{"id": 1, "bio": 123, "address": {"city": "SF"}}`,
		`{"id": 1, "address": {}}`,
		`{"id": 1, "address": {"city": "SF", "extra": true}}`,
		`{"id": 1, "address": {"city": "SF"},}`,
	}
	for _, doc := range invalid {
		if err := acceptCFG(t, cfg, doc); err == nil {
			t.Errorf("invalid doc %s was accepted", doc)
		}
	}
}

func TestPydanticSchemaSelfRecursiveAndMutuallyRecursive(t *testing.T) {
	// 1. Self-recursive binary/N-ary tree via $defs/$ref.
	const treeSchema = `{
		"$defs": {
			"TreeNode": {
				"title": "TreeNode",
				"type": "object",
				"properties": {
					"val": {"type": "integer"},
					"left": {"anyOf": [{"$ref": "#/$defs/TreeNode"}, {"type": "null"}], "default": null},
					"right": {"anyOf": [{"$ref": "#/$defs/TreeNode"}, {"type": "null"}], "default": null},
					"children": {"type": "array", "items": {"$ref": "#/$defs/TreeNode"}}
				},
				"required": ["val"]
			}
		},
		"$ref": "#/$defs/TreeNode"
	}`
	treeCFG, err := grammar.CompilePydanticSchemaString(treeSchema)
	if err != nil {
		t.Fatalf("CompilePydanticSchemaString(tree): %v", err)
	}

	validTrees := []string{
		`{"val": 1}`,
		`{"val": 1, "left": {"val": 2}, "right": null}`,
		`{"val": 1, "left": {"val": 2, "left": {"val": 3, "right": {"val": 4}}}, "children": [{"val": 5}, {"val": 6, "children": [{"val": 7}]}]}`,
	}
	for _, doc := range validTrees {
		if err := acceptCFG(t, treeCFG, doc); err != nil {
			t.Errorf("valid tree %s rejected: %v", doc, err)
		}
	}
	for _, bad := range []string{`{}`, `{"val": 1, "left": {"val": "bad"}}`, `{"val": 1, "children": [123]}`} {
		if err := acceptCFG(t, treeCFG, bad); err == nil {
			t.Errorf("invalid tree %s accepted", bad)
		}
	}

	// 2. Mutually recursive AST (Expr <-> Term) using "definitions" and root "#".
	const mutualSchema = `{
		"definitions": {
			"Term": {
				"type": "object",
				"properties": {
					"op": {"enum": ["neg", "group"]},
					"inner": {"$ref": "#"}
				},
				"required": ["op", "inner"]
			}
		},
		"oneOf": [
			{"type": "integer"},
			{"$ref": "#/definitions/Term"}
		]
	}`
	mutualCFG, err := grammar.CompilePydanticSchemaString(mutualSchema)
	if err != nil {
		t.Fatalf("CompilePydanticSchemaString(mutual): %v", err)
	}
	for _, doc := range []string{`42`, `{"op": "neg", "inner": 7}`, `{"op": "group", "inner": {"op": "neg", "inner": 0}}`} {
		if err := acceptCFG(t, mutualCFG, doc); err != nil {
			t.Errorf("valid mutual AST %s rejected: %v", doc, err)
		}
	}
	for _, bad := range []string{`{"op": "add", "inner": 1}`, `{"op": "neg", "inner": "str"}`} {
		if err := acceptCFG(t, mutualCFG, bad); err == nil {
			t.Errorf("invalid mutual AST %s accepted", bad)
		}
	}
}

func TestPydanticSchemaDiscriminatedUnionConstEnumAndEscapedKeys(t *testing.T) {
	const unionSchema = `{
		"$defs": {
			"Cat": {
				"type": "object",
				"properties": {
					"kind": {"const": "cat", "type": "string"},
					"meows": {"type": "boolean"}
				},
				"required": ["kind", "meows"]
			},
			"Dog": {
				"type": "object",
				"properties": {
					"kind": {"const": "dog", "type": "string"},
					"barks": {"type": "integer"}
				},
				"required": ["kind", "barks"]
			}
		},
		"type": "object",
		"properties": {
			"pet": {
				"oneOf": [{"$ref": "#/$defs/Cat"}, {"$ref": "#/$defs/Dog"}],
				"discriminator": {
					"propertyName": "kind",
					"mapping": {"cat": "#/$defs/Cat", "dog": "#/$defs/Dog"}
				}
			},
			"mixed": {
				"enum": ["ok", "a\"b\nc", 1, -2.5, true, null]
			},
			"fixed_num": {"const": 42},
			"fixed_null": {"const": null},
			"fixed_bool": {"const": false},
			"a\"b\nc": {"type": "string"}
		},
		"required": ["pet", "mixed", "fixed_num", "fixed_null", "fixed_bool", "a\"b\nc"]
	}`

	cfg, err := grammar.CompilePydanticSchemaString(unionSchema)
	if err != nil {
		t.Fatalf("CompilePydanticSchemaString(union): %v", err)
	}

	valid := []string{
		`{"pet":{"kind":"cat","meows":true},"mixed":"ok","fixed_num":42,"fixed_null":null,"fixed_bool":false,"a\"b\nc":"val"}`,
		`{"pet":{"kind":"dog","barks":3},"mixed":"a\"b\nc","fixed_num":42,"fixed_null":null,"fixed_bool":false,"a\"b\nc":"v"}`,
		`{"pet":{"kind":"dog","barks":0},"mixed":-2.5,"fixed_num":42,"fixed_null":null,"fixed_bool":false,"a\"b\nc":"v"}`,
		`{"pet":{"kind":"cat","meows":false},"mixed":null,"fixed_num":42,"fixed_null":null,"fixed_bool":false,"a\"b\nc":"v"}`,
	}
	for _, doc := range valid {
		if err := acceptCFG(t, cfg, doc); err != nil {
			t.Errorf("valid union doc %s rejected: %v", doc, err)
		}
		var v any
		if err := json.Unmarshal([]byte(doc), &v); err != nil {
			t.Errorf("valid union doc %s failed json.Unmarshal: %v", doc, err)
		}
	}

	invalid := []string{
		`{"pet":{"kind":"cat","barks":3},"mixed":"ok","fixed_num":42,"fixed_null":null,"fixed_bool":false,"a\"b\nc":"v"}`,
		`{"pet":{"kind":"bird","meows":true},"mixed":"ok","fixed_num":42,"fixed_null":null,"fixed_bool":false,"a\"b\nc":"v"}`,
		`{"pet":{"kind":"cat","meows":true},"mixed":"nope","fixed_num":42,"fixed_null":null,"fixed_bool":false,"a\"b\nc":"v"}`,
		`{"pet":{"kind":"cat","meows":true},"mixed":"ok","fixed_num":43,"fixed_null":null,"fixed_bool":false,"a\"b\nc":"v"}`,
	}
	for _, doc := range invalid {
		if err := acceptCFG(t, cfg, doc); err == nil {
			t.Errorf("invalid union doc %s accepted", doc)
		}
	}
}

func TestPydanticSchemaEmptyObjectAdditionalPropsAndBoundedArrays(t *testing.T) {
	// 1. Empty object & all-optional object.
	emptyCFG, err := grammar.CompilePydanticSchemaString(`{"type":"object","properties":{},"additionalProperties":false}`)
	if err != nil {
		t.Fatalf("compile empty object: %v", err)
	}
	if err := acceptCFG(t, emptyCFG, `{}`); err != nil {
		t.Errorf("empty object rejected: %v", err)
	}
	if err := acceptCFG(t, emptyCFG, `{ }`); err != nil {
		t.Errorf("empty object with space rejected: %v", err)
	}
	if err := acceptCFG(t, emptyCFG, `{"a":1}`); err == nil {
		t.Error("non-empty object accepted by empty object schema")
	}

	optCFG, err := grammar.CompilePydanticSchemaString(`{
		"type":"object",
		"properties":{"a":{"type":"integer"},"b":{"type":"string"},"c":{"type":"boolean"}}
	}`)
	if err != nil {
		t.Fatalf("compile all-optional object: %v", err)
	}
	for _, doc := range []string{`{}`, `{"a":1}`, `{"b":"x"}`, `{"c":true}`, `{"a":1,"c":false}`, `{"a":1,"b":"x","c":true}`} {
		if err := acceptCFG(t, optCFG, doc); err != nil {
			t.Errorf("all-optional doc %s rejected: %v", doc, err)
		}
	}
	for _, bad := range []string{`{,"a":1}`, `{"a":1,}`, `{"b":"x","a":1}`, `{"d":1}`} {
		if err := acceptCFG(t, optCFG, bad); err == nil {
			t.Errorf("invalid all-optional doc %s accepted", bad)
		}
	}

	// 2. additionalProperties: true and sub-schema.
	addTrueCFG, err := grammar.CompilePydanticSchemaString(`{
		"type":"object",
		"properties":{"id":{"type":"integer"}},
		"required":["id"],
		"additionalProperties":true
	}`)
	if err != nil {
		t.Fatalf("compile additionalProperties=true: %v", err)
	}
	for _, doc := range []string{`{"id":1}`, `{"id":1,"any":[1,true,null,{"k":"v"}]}`} {
		if err := acceptCFG(t, addTrueCFG, doc); err != nil {
			t.Errorf("additionalProperties=true doc %s rejected: %v", doc, err)
		}
	}

	addSchemaCFG, err := grammar.CompilePydanticSchemaString(`{
		"type":"object",
		"properties":{"id":{"type":"string"}},
		"required":["id"],
		"additionalProperties":{"type":"integer"}
	}`)
	if err != nil {
		t.Fatalf("compile additionalProperties subschema: %v", err)
	}
	for _, doc := range []string{`{"id":"x"}`, `{"id":"x","k1":1,"k2":-2}`} {
		if err := acceptCFG(t, addSchemaCFG, doc); err != nil {
			t.Errorf("additionalProperties subschema doc %s rejected: %v", doc, err)
		}
	}
	if err := acceptCFG(t, addSchemaCFG, `{"id":"x","k1":"not-int"}`); err == nil {
		t.Error("additionalProperties subschema accepted wrong value type")
	}

	// 3. Bounded minItems/maxItems arrays.
	arrCFG, err := grammar.CompilePydanticSchemaString(`{
		"type":"array",
		"items":{"type":"integer"},
		"minItems":1,
		"maxItems":3
	}`)
	if err != nil {
		t.Fatalf("compile bounded array: %v", err)
	}
	for _, doc := range []string{`[1]`, `[1,2]`, `[1,2,3]`} {
		if err := acceptCFG(t, arrCFG, doc); err != nil {
			t.Errorf("bounded array %s rejected: %v", doc, err)
		}
	}
	for _, bad := range []string{`[]`, `[1,2,3,4]`} {
		if err := acceptCFG(t, arrCFG, bad); err == nil {
			t.Errorf("bounded array %s should be rejected", bad)
		}
	}
}

func TestPydanticSchemaFailClosedUnsupported(t *testing.T) {
	tests := []struct {
		name   string
		schema string
		want   string
	}{
		{"unsupported not", `{"not":{"type":"string"}}`, "not"},
		{"unsupported patternProperties", `{"type":"object","patternProperties":{"^a":{"type":"integer"}}}`, "patternProperties"},
		{"unsupported allOf", `{"allOf":[{"type":"string"}]}`, "allOf"},
		{"unsupported minLength", `{"type":"string","minLength":3}`, "minLength"},
		{"unsupported pattern", `{"type":"string","pattern":"^[a-z]+$"}`, "pattern"},
		{"unsupported minimum", `{"type":"integer","minimum":0}`, "minimum"},
		{"unknown $ref", `{"$ref":"#/$defs/DoesNotExist"}`, "unresolved $ref"},
		{"external $ref", `{"$ref":"https://example.com/foo.json"}`, "external $ref"},
		{"empty enum", `{"enum":[]}`, "empty enum"},
		{"empty anyOf", `{"anyOf":[]}`, "empty anyOf"},
		{"minItems > maxItems", `{"type":"array","items":{"type":"integer"},"minItems":3,"maxItems":1}`, "minItems"},
		{"maxItems above bound", `{"type":"array","items":{"type":"integer"},"maxItems":100}`, "exceeds limit"},
		{"cyclic empty $ref", `{"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"}`, "unguarded empty cycle"},
		{"boolean schema false", `false`, "unsatisfiable"},
		{"nested unsupported in additionalProperties", `{"type":"object","additionalProperties":{"not":{"type":"null"}}}`, "not"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := grammar.CompilePydanticSchemaString(tt.schema)
			if err == nil {
				t.Fatalf("CompilePydanticSchemaString(%s) succeeded, want error containing %q", tt.schema, tt.want)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error = %q, want substring %q", err.Error(), tt.want)
			}
		})
	}
}

// TestSplitMultiByteUTF8BPETokens verifies that BPE vocabularies where 2-, 3-,
// and 4-byte UTF-8 codepoints span multiple distinct tokens (mixed with invalid
// raw UTF-8 bytes like 0xFF, 0x80, and UTF-16 surrogate bytes) produce 100%
// valid UTF-8 JSON under constrained decoding.
func TestSplitMultiByteUTF8BPETokens(t *testing.T) {
	const schema = `{"type":"object","properties":{"msg":{"type":"string"}},"required":["msg"]}`
	cfg, err := grammar.CompilePydanticSchemaString(schema)
	if err != nil {
		t.Fatalf("CompilePydanticSchemaString: %v", err)
	}

	// Build a vocabulary containing:
	// - JSON structural tokens
	// - Split 4-byte emoji 😀 (F0 9F 98 80): [F0 9F] + [98 80] and single bytes [F0], [9F], [98], [80]
	// - Split 3-byte CJK 日 (E6 97 A5): [E6] + [97 A5]
	// - Split 2-byte é (C3 A9): [C3] + [A9]
	// - Invalid UTF-8 traps: [FF], [FE], [C0 AF] (overlong), [ED A0 80] (UTF-16 surrogate)
	rawVocab := [][]byte{
		0:  nil, // EOS
		1:  []byte(`{`),
		2:  []byte(`"msg"`),
		3:  []byte(`:`),
		4:  []byte(`"`),
		5:  []byte(`}`),
		6:  []byte(`a`),
		7:  []byte{0xF0, 0x9F},       // first 2 bytes of 😀
		8:  []byte{0x98, 0x80},       // last 2 bytes of 😀
		9:  []byte{0xE6},             // first byte of 日
		10: []byte{0x97, 0xA5},       // last 2 bytes of 日
		11: []byte{0xC3},             // first byte of é
		12: []byte{0xA9},             // second byte of é
		13: []byte{0xFF},             // invalid UTF-8
		14: []byte{0x80},             // lone continuation byte (valid only after UTF-8 lead)
		15: []byte{0xC0, 0xAF},       // overlong '/' (invalid UTF-8)
		16: []byte{0xED, 0xA0, 0x80}, // UTF-16 surrogate (invalid UTF-8)
		17: []byte{0xF0},             // 1-byte start of 4-byte emoji
		18: []byte{0x9F},             // continuation byte 2
		19: []byte{0x98},             // continuation byte 3
		20: []byte(`m`),              // key character fallback so `"` + `m`+`s`+`g`+`"` completes
		21: []byte(`s`),
		22: []byte(`g`),
	}
	vfn := func(id int) []byte {
		if id < 0 || id >= len(rawVocab) {
			return nil
		}
		return rawVocab[id]
	}

	trie, err := grammar.BuildTokenTrie(vfn, len(rawVocab), 0)
	if err != nil {
		t.Fatalf("BuildTokenTrie: %v", err)
	}

	// Deterministic check: explicitly feed split emoji + CJK + é across 7 tokens.
	m := cfg.Match()
	for _, tok := range []int{1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 4, 5} {
		if err := m.AcceptToken(vfn, tok); err != nil {
			t.Fatalf("AcceptToken(%d) failed: %v", tok, err)
		}
	}
	if !m.CanFinish() {
		t.Fatal("expected CanFinish after split multi-byte UTF-8 JSON")
	}

	// Mid-emoji state: after `{"msg":"` + [F0 9F], closing quote `"` (4), invalid [FF] (13),
	// overlong [C0 AF] (15), surrogate [ED A0 80] (16) MUST all be forbidden,
	// while [98 80] (8) MUST be admitted!
	mMid := cfg.Match()
	for _, tok := range []int{1, 2, 3, 4, 7} {
		if err := mMid.AcceptToken(vfn, tok); err != nil {
			t.Fatalf("mid-emoji AcceptToken(%d): %v", tok, err)
		}
	}
	bm, err := mMid.Bitmask(trie)
	if err != nil {
		t.Fatalf("Bitmask mid-emoji: %v", err)
	}
	if !bm.IsAllowed(8) {
		t.Fatal("expected [98 80] to be allowed mid-emoji")
	}
	for _, forbid := range []int{0, 4, 6, 13, 15, 16} {
		if bm.IsAllowed(forbid) {
			t.Fatalf("token %d should be forbidden mid-emoji", forbid)
		}
	}

	// End-to-end constrained decoding with logits strongly favoring split UTF-8
	// AND adversarial invalid UTF-8 tokens.
	sawMultiByte := false
	for seed := int64(1); seed <= 20; seed++ {
		rng := rand.New(rand.NewSource(seed))
		src := grammar.LogitSourceFunc(func(ctx context.Context, tokens []int) ([]float32, error) {
			logits := make([]float32, len(rawVocab))
			for i := range logits {
				logits[i] = float32(rng.NormFloat64())
			}
			// Strongly boost invalid UTF-8 traps to verify they never slip through.
			logits[13] = 100.0
			logits[15] = 100.0
			logits[16] = 100.0
			// Encourage split multi-byte UTF-8 tokens early, then EOS/closing later.
			if len(tokens) < 12 {
				logits[7] += 3.0
				logits[8] += 3.0
				logits[9] += 3.0
				logits[10] += 3.0
				logits[11] += 3.0
				logits[12] += 3.0
			} else {
				logits[4] += 5.0
				logits[5] += 5.0
				logits[0] += 10.0
			}
			return logits, nil
		})
		res, err := grammar.DecodeLoop(context.Background(), cfg, trie, src, grammar.DecodeOptions{
			MaxTokens:   64,
			Temperature: 0.9,
			Seed:        seed,
		})
		if err != nil {
			t.Fatalf("seed %d DecodeLoop failed: %v", seed, err)
		}
		if !res.StoppedEOS {
			t.Fatalf("seed %d did not stop on EOS", seed)
		}
		if !utf8.ValidString(res.Text) {
			t.Fatalf("seed %d produced invalid UTF-8: %x", seed, res.Bytes)
		}
		var out struct {
			Msg *string `json:"msg"`
		}
		if err := json.Unmarshal(res.Bytes, &out); err != nil {
			t.Fatalf("seed %d produced invalid JSON %q: %v", seed, res.Text, err)
		}
		if out.Msg == nil {
			t.Fatalf("seed %d missing msg field in %q", seed, res.Text)
		}
		if len(*out.Msg) != utf8.RuneCountInString(*out.Msg) {
			sawMultiByte = true
		}
	}
	if !sawMultiByte {
		t.Fatal("expected at least one generated string to contain multi-byte UTF-8 characters")
	}
}
