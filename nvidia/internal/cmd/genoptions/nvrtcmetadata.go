package main

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"maps"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudaapi"
)

// nvrtcCompanionMetadata joins the emitted constant spellings to source option
// records. The canonical exporter still verifies these against typed Go APIs.
func nvrtcCompanionMetadata(src []byte, availability *cudaapi.File) ([]byte, error) {
	file, err := parser.ParseFile(token.NewFileSet(), "flags.gen.go", src, 0)
	if err != nil {
		return nil, err
	}
	records := append([]cudaapi.Record(nil), availability.Records...)
	for _, decl := range file.Decls {
		group, ok := decl.(*ast.GenDecl)
		if !ok || group.Tok != token.CONST {
			continue
		}
		for _, spec := range group.Specs {
			valueSpec := spec.(*ast.ValueSpec)
			if len(valueSpec.Names) != 1 || len(valueSpec.Values) != 1 {
				return nil, fmt.Errorf("NVRTC constant requires one explicit source value")
			}
			name := valueSpec.Names[0].Name
			if !ast.IsExported(name) {
				continue
			}
			literal, ok := valueSpec.Values[0].(*ast.BasicLit)
			if !ok || literal.Kind != token.STRING {
				return nil, fmt.Errorf("NVRTC constant %s has no string spelling", name)
			}
			value, err := strconv.Unquote(literal.Value)
			if err != nil {
				return nil, err
			}
			var c string
			switch {
			case strings.HasPrefix(name, "Flag"):
				c = "option:" + value
			case strings.HasPrefix(name, "StdCXX"):
				c = "value:--std=" + value
			case strings.HasPrefix(name, "FastCompile"):
				c = "value:--Ofast-compile=" + value
			default:
				return nil, fmt.Errorf("NVRTC constant %s has no source mapping", name)
			}
			var fields map[string]string
			for _, record := range availability.Records {
				if record.Fields["c"] == c {
					if fields != nil {
						return nil, fmt.Errorf("NVRTC constant %s has ambiguous source mapping", name)
					}
					fields = maps.Clone(record.Fields)
				}
			}
			if fields == nil {
				return nil, fmt.Errorf("NVRTC constant %s has no source observation for %s", name, c)
			}
			records = append(records, cudaapi.Record{Declaration: "pkg " + availability.Metadata.Package + ", const " + name + " = " + strconv.Quote(value), Fields: fields})
		}
	}
	result := struct {
		Schema   int               `json:"schema"`
		Kind     string            `json:"kind"`
		Metadata cudaapi.Metadata  `json:"metadata"`
		Releases []cudaapi.Release `json:"releases"`
		Records  []cudaapi.Record  `json:"records"`
	}{1, "availability-provisional", availability.Metadata, availability.Releases, records}
	data, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}
