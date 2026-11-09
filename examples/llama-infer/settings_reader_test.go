package main

import (
	"go/parser"
	"go/token"
	"testing"
)

func TestSettingsReaderValues(t *testing.T) {
	for _, tt := range []struct {
		name, src      string
		inputs, errors int
	}{
		{"getenv field", `import "os"; var x=struct{Getenv func(string)string}{Getenv:os.Getenv}`, 0, 1},
		{"lookup alias", `import env "os"; var x=env.LookupEnv`, 0, 1},
		{"parenthesized value", `import "os"; var x=(os.Getenv)`, 0, 1},
		{"argument", `import "os"; func f(){ use(os.Getenv) }`, 0, 1},
		{"direct", `import env "os"; var x=env.Getenv("HOME")`, 1, 0},
		{"parenthesized call", `import "os"; var x=(os.Getenv)("HOME")`, 1, 0},
		{"dynamic", `import "os"; var x=os.Getenv(key)`, 0, 1},
		{"other package", `import os "other"; var x=os.Getenv`, 0, 0},
		{"shadow", `import "os"; func f(os struct{Getenv func(string)string}){ use(os.Getenv); os.Getenv("x") }`, 0, 0},
		{"dot import", `import . "os"; var x=Getenv`, 0, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fs := token.NewFileSet()
			f, err := parser.ParseFile(fs, "fixture.go", "package main;"+tt.src, 0)
			if err != nil {
				t.Fatal(err)
			}
			in, errs := settingsInputs(fs, f)
			if len(in) != tt.inputs || len(errs) != tt.errors {
				t.Fatalf("inputs %v errors %v; want %d/%d", in, errs, tt.inputs, tt.errors)
			}
		})
	}
}
