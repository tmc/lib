package main

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudaapi"
)

func TestNVRTCCompanionMetadata(t *testing.T) {
	availability := &cudaapi.File{Metadata: cudaapi.Metadata{Package: "nvrtc"}, Records: []cudaapi.Record{
		{Declaration: "pkg nvrtc, option --no-cache", Fields: map[string]string{"c": "option:--no-cache", "since": "12.9"}},
		{Declaration: "pkg nvrtc, option --std=c++23", Fields: map[string]string{"c": "value:--std=c++23", "since": "13.3"}},
		{Declaration: "pkg nvrtc, option --Ofast-compile=min", Fields: map[string]string{"c": "value:--Ofast-compile=min", "since": "12.9"}},
	}}
	src := []byte("package nvrtc\nconst(FlagNoCache=\"--no-cache\";StdCXX23=\"c++23\";FastCompileMin=\"min\")")
	data, err := nvrtcCompanionMetadata(src, availability)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"FlagNoCache", "StdCXX23", "FastCompileMin"} {
		if !bytes.Contains(data, []byte("const "+name)) {
			t.Fatalf("constant %s missing", name)
		}
	}
	if len(availability.Records) != 3 {
		t.Fatal("input availability changed")
	}
	_, err = nvrtcCompanionMetadata([]byte("package nvrtc;const FlagMissing=\"--missing\""), availability)
	if err == nil || !strings.Contains(err.Error(), "no source observation") {
		t.Fatalf("missing source accepted: %v", err)
	}
	_, err = nvrtcCompanionMetadata([]byte("package nvrtc;const NewThing=\"--no-cache\""), availability)
	if err == nil || !strings.Contains(err.Error(), "no source mapping") {
		t.Fatalf("unclassified constant accepted: %v", err)
	}
}
