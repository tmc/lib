// SPDX-License-Identifier: Apache-2.0

package grammar_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/grammar"
)

func ExampleCompileCFG() {
	cfg, err := grammar.CompileCFG(`
expr ::= term (("+" | "-") term)*
term ::= [0-9]+ | "(" expr ")"
`)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	m := cfg.Match()
	if err := m.AcceptString("(1+2)-3"); err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("start=%s pos=%d canFinish=%v\n", cfg.StartRule(), m.Pos(), m.CanFinish())
	// Output:
	// start=expr pos=7 canFinish=true
}

func ExampleCompilePydanticSchema() {
	const schema = `{
		"$defs": {
			"Node": {
				"type": "object",
				"properties": {
					"val": {"type": "integer"},
					"next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}], "default": null}
				},
				"required": ["val"]
			}
		},
		"$ref": "#/$defs/Node"
	}`
	cfg, err := grammar.CompilePydanticSchemaString(schema)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	m := cfg.Match()
	if err := m.AcceptString(`{"val":1,"next":{"val":2,"next":null}}`); err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("canFinish=%v pos=%d\n", m.CanFinish(), m.Pos())
	// Output:
	// canFinish=true pos=38
}

func ExampleDecodeLoop() {
	cfg, err := grammar.CompilePydanticSchemaString(`{
		"type": "object",
		"properties": {"ok": {"type": "boolean"}},
		"required": ["ok"]
	}`)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	vocab := grammar.NewVocabulary([]string{
		0: "", // EOS
		1: `{`,
		2: `"ok"`,
		3: `:`,
		4: `true`,
		5: `}`,
		6: `INVALID`,
	})
	trie, err := grammar.BuildVocabularyTrie(vocab, 0)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	// Adversarial logits always prefer "INVALID" (token 6), but grammar masking
	// forces a valid JSON object and admits EOS only when the object completes.
	src := grammar.LogitSourceFunc(func(ctx context.Context, tokens []int) ([]float32, error) {
		return []float32{5, 1, 1, 1, 2, 1, 100}, nil
	})
	res, err := grammar.DecodeLoop(context.Background(), cfg, trie, src, grammar.DecodeOptions{
		MaxTokens:   16,
		Temperature: 0,
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("text=%s stoppedEOS=%v steps=%d\n", res.Text, res.StoppedEOS, res.Steps)
	// Output:
	// text={"ok":true} stoppedEOS=true steps=6
}
