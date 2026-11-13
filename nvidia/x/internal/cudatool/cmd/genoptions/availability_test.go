package main

import (
	"bytes"
	"go/parser"
	"go/token"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudaapi"
)

func TestNVRTCSourceSpecs(t *testing.T) {
	specs := []nvrtcOptionSpec{{Name: "-std", Short: "--std", Arity: "bare", Default: "nvcc-default", Values: []string{"nvcc-only"}}}
	file := &cudaapi.File{Records: []cudaapi.Record{{Fields: map[string]string{
		"c": "option:--std", "alias": "-std", "arity": "value", "default": "c++17", "values": "c++17|c++20|c++23",
	}}}}
	got, err := nvrtcSourceSpecs(specs, file)
	if err != nil {
		t.Fatal(err)
	}
	want := []nvrtcOptionSpec{{Name: "-std", Short: "--std", Arity: "value", Default: "c++17", Values: []string{"c++17", "c++20", "c++23"}}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v, want %+v", got, want)
	}
	if specs[0].Default != "nvcc-default" {
		t.Fatal("input specification changed")
	}
	delete(file.Records[0].Fields, "alias")
	if _, err := nvrtcSourceSpecs(specs, file); err == nil {
		t.Fatal("undocumented spelling accepted")
	}
	file.Records[0].Fields["alias"] = "-std"
	delete(file.Records[0].Fields, "arity")
	if _, err := nvrtcSourceSpecs(specs, file); err == nil {
		t.Fatal("unknown arity accepted")
	}
}

func TestOptionRequirements(t *testing.T) {
	file := &cudaapi.File{
		Metadata: cudaapi.Metadata{Coverage: "complete", Floor: "12.2"},
		Records: []cudaapi.Record{
			{Fields: map[string]string{"c": "option:--std"}},
			{Fields: map[string]string{"c": "option:--std=c++23", "since": "13.3"}},
			{Fields: map[string]string{"c": "option:--no-cache", "since": "12.9"}},
		},
	}
	specs := []nvrtcOptionSpec{
		{Name: "--std", Short: "-std"},
		{Name: "--no-cache", Short: "-no-cache"},
	}
	got, err := optionRequirements(specs, file)
	if err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		name string
		want optionMinimum
	}{
		{"--std", optionMinimum{12, 2}},
		{"-std", optionMinimum{12, 2}},
		{"--std=c++23", optionMinimum{13, 3}},
		{"-std=c++23", optionMinimum{13, 3}},
		{"--no-cache", optionMinimum{12, 9}},
		{"-no-cache", optionMinimum{12, 9}},
	} {
		if got[test.name] != test.want {
			t.Errorf("%s: got %+v, want %+v", test.name, got[test.name], test.want)
		}
	}
	var out bytes.Buffer
	out.WriteString("package nvrtc\nimport \"strings\"\n")
	writeOptionRequirements(&out, specs, file)
	if _, err := parser.ParseFile(token.NewFileSet(), "generated.go", out.Bytes(), 0); err != nil {
		t.Fatalf("generated source: %v\n%s", err, &out)
	}
	first := out.String()
	out.Reset()
	out.WriteString("package nvrtc\nimport \"strings\"\n")
	writeOptionRequirements(&out, specs, file)
	if out.String() != first {
		t.Fatal("output is not deterministic")
	}
	// The maintained NVRTC std specification uses the short spelling as Name.
	specs[0].Name, specs[0].Short = specs[0].Short, specs[0].Name
	got, err = optionRequirements(specs, file)
	if err != nil || got["-std=c++23"] != (optionMinimum{13, 3}) {
		t.Fatalf("reversed spellings: got %+v, error %v", got, err)
	}

	// Removing the history observation cannot silently turn an option into
	// an at-floor feature.
	file.Records = file.Records[:2]
	if _, err := optionRequirements(specs, file); err == nil || !strings.Contains(err.Error(), "no release history") {
		t.Fatalf("missing option: %v", err)
	}
	file.Records[0].Fields["removed"] = "13.0"
	if _, err := optionRequirements(specs[:1], file); err == nil || !strings.Contains(err.Error(), "interval") {
		t.Fatalf("removed option: %v", err)
	}
	delete(file.Records[0].Fields, "removed")
	conflict := append(file.Records[:2:2], cudaapi.Record{Fields: map[string]string{"c": "value:--std=c++23", "since": "13.4"}})
	if _, err := optionRequirements(specs[:1], &cudaapi.File{Metadata: file.Metadata, Records: conflict}); err == nil {
		t.Fatal("conflicting option releases accepted")
	}
	file.Metadata.Coverage = "incomplete"
	if _, err := optionRequirements(specs[:1], file); err == nil {
		t.Fatal("incomplete option history accepted")
	}
}

func TestNVRTCListSeparator(t *testing.T) {
	spec := []nvrtcOptionSpec{{Name: "--warning-as-error"}}
	file := &cudaapi.File{Records: []cudaapi.Record{{Fields: map[string]string{
		"c": "option:--warning-as-error", "arity": "value", "separator": ",", "values": "all-warnings|conversion",
	}}}}
	got, err := nvrtcSourceSpecs(spec, file)
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Separator != "," {
		t.Fatalf("separator = %q", got[0].Separator)
	}
	file.Records[0].Fields["separator"] = ";"
	if _, err := nvrtcSourceSpecs(spec, file); err == nil {
		t.Fatal("unsupported separator accepted")
	}
}

func TestNVRTCHistoricalValuesAndRawOptions(t *testing.T) {
	file := &cudaapi.File{Records: []cudaapi.Record{
		{Fields: map[string]string{"c": "option:--gpu-architecture", "arity": "value", "alias": "-arch", "values": "compute_90"}},
		{Fields: map[string]string{"c": "value:--gpu-architecture=compute_52", "since": "12.2"}},
		{Fields: map[string]string{"c": "option:--raw-source-option", "arity": "bare"}},
	}}
	got, err := nvrtcSourceSpecs([]nvrtcOptionSpec{{Name: "--gpu-architecture", Short: "-arch"}}, file)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[1].Name != "--raw-source-option" {
		t.Fatalf("raw options = %+v", got)
	}
	if !reflect.DeepEqual(got[0].Values, []string{"compute_52", "compute_90"}) {
		t.Fatalf("historical values = %v", got[0].Values)
	}
}
