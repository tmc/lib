package main

import (
	"strings"
	"testing"
)

func TestPhysicalAuditsShareImage(t *testing.T) {
	var g gen
	cfg := &config{typeName: "sample", file: "sample.cu"}
	m := &module{kernels: []*kernel{{name: "k"}}}
	g.cubinAndSASSTests(cfg, m, "compileSample")
	// The same compiler key can produce different bytes and lowered names.
	// Both subtests must use the image and symbols obtained by their parent.
	_, body, ok := strings.Cut(g.String(), "func TestSampleCubinVet(")
	if !ok {
		t.Fatal("missing physical audit")
	}
	setup, tests, _ := strings.Cut(body, "t.Run(")
	for _, call := range []string{"sampleCompileCubin(dev)", "cm.CUBIN()", "sampleResolveCubinSymbols(cm)", "sha256.Sum256(cubin)"} {
		if strings.Count(setup, call) != 1 || strings.Contains(tests, call) {
			t.Errorf("want one %s before both subtests", call)
		}
	}
	for _, want := range []string{`"Cudavet"`, `"SASSDeterminism"`, "sampleCheckCubin(cubin, major, minor, symbols)", "sampleCheckSASSDeterminism(symbols,", "cubincheck.Decode(cubin, sym)", `"cudavet-cubin", id,`, `"sass-determinism", id,`} {
		if !strings.Contains(tests, want) {
			t.Errorf("missing %s", want)
		}
	}
}
