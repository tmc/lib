package main

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func TestCheckSaxpy(t *testing.T) {
	x, y := []float32{1, 2, 3}, []float32{10, 20, 30}
	nan := float32(math.NaN())
	tests := []struct {
		name string
		out  []float32
		ok   bool
	}{
		{"exact", []float32{12, 24, 36}, true},
		{"wrong", []float32{12, 24, 6}, false},
		{"nan", []float32{12, nan, 36}, false},
		{"short", []float32{12}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, ok := checkSaxpy(2, x, y, tt.out); ok != tt.ok {
				t.Errorf("ok = %v, want %v", ok, tt.ok)
			}
		})
	}
}

func TestFormatTileIRModuleNilGuard(t *testing.T) {
	got, err := formatTileIRModule(nil)
	if err == nil {
		t.Fatalf("formatTileIRModule(nil) = %q, nil; want error", got)
	}
	if !strings.Contains(err.Error(), "nil") {
		t.Fatalf("err = %q, want mention of nil", err.Error())
	}
}

func TestPrintTileIREmptyAndInvalid(t *testing.T) {
	if _, err := printTileIR(nil); err == nil {
		t.Fatal("printTileIR(nil) succeeded, want error")
	}
	truncated := append([]byte(nil), tileir.Magic[:]...)
	if _, err := printTileIR(truncated); err == nil {
		t.Fatal("printTileIR(truncated bytecode) succeeded, want error")
	}
}
