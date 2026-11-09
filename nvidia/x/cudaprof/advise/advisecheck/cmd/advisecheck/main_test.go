package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestAgree(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	a := write("a.json", `{"items":[{"rule":"spill","severity":"Cost","category":"","location":{"kernel":"k"},"finding":"","actionable_recommendation":""}]}`)
	b := write("b.json", `{"items":[{"rule":"stall-mem","severity":"Cost","category":"","location":{"kernel":"k"},"finding":"","actionable_recommendation":""}]}`)
	var out bytes.Buffer
	if err := run([]string{"agree", a, a, b}, &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "top-1 rule 1/2") {
		t.Errorf("output:\n%s", out.String())
	}
}

func TestBlindFails(t *testing.T) {
	dir := t.TempDir()
	labels := filepath.Join(dir, "labels.json")
	os.WriteFile(labels, []byte(`{"schema":"advisecheck-labels/v1","cases":[{"case":"a","cause":"bank-conflict","knob":"smem-stride","setting":1,"expect":["stall-scoreboard"]}]}`), 0o644)
	clean := filepath.Join(dir, "clean.pprof")
	leaky := filepath.Join(dir, "leaky.pprof")
	os.WriteFile(clean, []byte("kernel k05"), 0o644)
	os.WriteFile(leaky, []byte("kernel smem_stride_k05"), 0o644)
	var out bytes.Buffer
	if err := run([]string{"blind", "-labels", labels, clean}, &out); err != nil {
		t.Fatalf("clean capture: %v", err)
	}
	if err := run([]string{"blind", "-labels", labels, clean, leaky}, &out); err == nil {
		t.Fatal("leaky capture passed")
	}
}
