package main

import (
	"bytes"
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func TestListDeclarations(t *testing.T) {
	lib := testLibclangPath(t)
	dir := t.TempDir()
	t.Chdir(dir)
	for file, data := range map[string]string{
		"input.cu": "#include \"local.cuh\"\n__global__ void other(int &x) {}\n",
		"local.cuh": `namespace ns {
__constant__ int count;
__global__ static void copy(int *p) {}
template<int N> __global__ void scale(float *x) {}
}
`,
	} {
		if err := os.WriteFile(file, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	list := func(flags ...string) string {
		t.Helper()
		args := []string{"-libclang", lib, "-list", "-globals=none", "-kernels=ns::copy", "-instantiate=scale64=ns::scale<64>"}
		cfg, err := newConfig(append(append(args, flags...), "input.cu"))
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		if err := runTo(cfg, &buf); err != nil {
			t.Fatal(err)
		}
		return buf.String()
	}
	data := list("-json")
	if data != list("-json") {
		t.Fatal("inventory changed between runs")
	}
	var rows []listing
	if err := json.Unmarshal([]byte(data), &rows); err != nil {
		t.Fatal(err)
	}
	if len(rows) != 5 {
		t.Fatalf("got %d rows, want 5: %s", len(rows), data)
	}
	for i, want := range []struct {
		name     string
		selected bool
		template bool
	}{
		{"ns::count", false, false},
		{"ns::copy", true, false},
		{"ns::scale", false, true},
		{"other", false, false},
		{"ns::scale", true, true},
	} {
		r := rows[i]
		if r.Name != want.name || r.Selected != want.selected || r.Template != want.template {
			t.Errorf("row %d = %+v, want %+v", i, r, want)
		}
	}
	if r := rows[1]; r.File != "local.cuh" || r.Line != 3 {
		t.Errorf("copy location = %s:%d, want local.cuh:3", r.File, r.Line)
	}
	if r := rows[4]; r.Expression != "ns::scale<64>" || r.Alias != "scale64" || !strings.Contains(r.Signature, "float") {
		t.Errorf("unexpected specialization: %+v", r)
	}
	if text := list(); !strings.Contains(text, "scale64=ns::scale<64>") {
		t.Fatal(text)
	}
	if files, err := os.ReadDir(dir); err != nil || len(files) != 2 {
		t.Fatalf("list left files %v, %v", files, err)
	}
}

func TestJSONRequiresList(t *testing.T) {
	if _, err := newConfig([]string{"-json", "-type=M", "x.cu"}); err == nil {
		t.Fatal("accepted -json without -list")
	}
}
