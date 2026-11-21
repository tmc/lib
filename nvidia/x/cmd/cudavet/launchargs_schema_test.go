package main

import (
	"crypto/sha256"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph/launchgo"
)

func TestRecordedPeerReduceABI(t *testing.T) {
	file, err := parser.ParseFile(token.NewFileSet(), "../../fabric/nvl72/fabric_transport.go", nil, parser.SkipObjectResolution)
	if err != nil {
		t.Fatal(err)
	}
	var source string
	for _, decl := range file.Decls {
		decl, ok := decl.(*ast.GenDecl)
		if !ok || decl.Tok != token.CONST {
			continue
		}
		for _, spec := range decl.Specs {
			v := spec.(*ast.ValueSpec)
			if len(v.Names) != 1 || v.Names[0].Name != "peerReducePTX" || len(v.Values) != 1 {
				continue
			}
			lit, ok := v.Values[0].(*ast.BasicLit)
			if !ok {
				t.Fatal("peerReducePTX is no longer a literal")
			}
			source, err = strconv.Unquote(lit.Value)
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	if source == "" {
		t.Fatal("could not find the real peerReducePTX source")
	}
	target := launchgo.Target{Kind: "ptx", Source: source, Symbol: "add_u32", Digest: fmt.Sprintf("%x", sha256.Sum256([]byte(source)))}
	if got := recordedPTXLayout(target, peerReduceABI); !slices.Equal(got, []int{8, 8, 4}) {
		t.Fatalf("real peerReduce layout = %v, want [8 8 4]", got)
	}
	stale := target
	stale.Source += "\n"
	stale.Digest = fmt.Sprintf("%x", sha256.Sum256([]byte(stale.Source)))
	if got := recordedPTXLayout(stale, peerReduceABI); got != nil {
		t.Fatalf("accepted changed PTX: %v", got)
	}
	stale.Digest = target.Digest
	if got := recordedPTXLayout(stale, peerReduceABI); got != nil {
		t.Fatalf("accepted stale digest on changed PTX: %v", got)
	}
	stale = target
	stale.Symbol = "another_entry"
	if got := recordedPTXLayout(stale, peerReduceABI); got != nil {
		t.Fatalf("accepted unrelated entry: %v", got)
	}
}
