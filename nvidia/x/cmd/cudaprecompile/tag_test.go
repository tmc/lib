package main

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprecompiled"
)

// TestNoImage generates a tagged binding without a compiler, then the image
// file a CUDA host would write beside it, and checks that -check tracks the
// image file's inputs.
func TestNoImage(t *testing.T) {
	dir := newPackage(t, map[string]string{"scale.cu": scaleCU, "scale.cuh": scaleCUH})
	args := []string{"-pkg=p", "-arch=sm_89,sm_90a", "-DFACTOR=2.0f", "-tag=aot && !noaot", "-exact", "scale.cu"}
	if err := run(append([]string{"-noimage"}, args...), dir, io.Discard, io.Discard); err != nil {
		t.Fatal(err)
	}
	src, err := os.ReadFile(filepath.Join(dir, "scale_precompiled.go"))
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range []string{"Exact:   true,", `Options: []string{"-DFACTOR=2.0f"}`, `"-tag=aot && !noaot"`} {
		if !strings.Contains(string(src), w) {
			t.Errorf("binding lacks %q:\n%s", w, src)
		}
	}
	for _, w := range []string{"Sum:", "Image:", "Compiler:", "sha256:"} {
		if strings.Contains(string(src), w) {
			t.Errorf("tagged binding has %q, which belongs with the image:\n%s", w, src)
		}
	}
	goVet(t, dir)

	// Without CUDA, -check -noimage confirms the binding alone.
	if err := run(append([]string{"-check", "-noimage"}, args...), dir, io.Discard, io.Discard); err != nil {
		t.Fatalf("-check -noimage after -noimage = %v", err)
	}
	var out bytes.Buffer
	if err := run(append([]string{"-check"}, args...), dir, &out, io.Discard); err != errStale || !strings.Contains(out.String(), "scale_precompiled_image.go is out of date") {
		t.Fatalf("-check without image = %v, %q; want the image file out of date", err, out.String())
	}

	// Write what a CUDA host writes: the image and the file that sets it.
	c, err := parse(args, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	g, err := c.prepare(dir)
	if err != nil {
		t.Fatal(err)
	}
	g.Compiler = "nvrtc 0.0 nvfatbin 0.0"
	g.ImageSum = cudaprecompiled.ImageSum([]byte("image"))
	img, err := g.source(imageTemplate)
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range []string{"//go:build aot && !noaot", "precompiled.Sum = \"sha256:", "precompiled.ImageSum = " + strconv.Quote(g.ImageSum), `precompiled.Compiler = "nvrtc 0.0 nvfatbin 0.0"`} {
		if !strings.Contains(string(img), w) {
			t.Errorf("image file lacks %q:\n%s", w, img)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "scale_precompiled_image.go"), img, 0o666); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "scale_precompiled.bin"), []byte("image"), 0o666); err != nil {
		t.Fatal(err)
	}
	goVet(t, dir, "aot")
	if err := run(append([]string{"-check"}, args...), dir, io.Discard, io.Discard); err != nil {
		t.Fatalf("-check with image = %v", err)
	}

	// An image from elsewhere, or a generate run that stopped after
	// writing it, no longer matches the recorded digest.
	if err := os.WriteFile(filepath.Join(dir, "scale_precompiled.bin"), []byte("other image"), 0o666); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := run(append([]string{"-check"}, args...), dir, &out, io.Discard); err != errStale || !strings.Contains(out.String(), "scale_precompiled.bin is out of date") {
		t.Fatalf("-check with another image = %v, %q; want the image out of date", err, out.String())
	}
	if err := os.WriteFile(filepath.Join(dir, "scale_precompiled.bin"), []byte("image"), 0o666); err != nil {
		t.Fatal(err)
	}

	// Rewriting the binding, as another host may, leaves the image
	// current; editing a header makes it stale.
	if err := run(append([]string{"-noimage"}, args...), dir, io.Discard, io.Discard); err != nil {
		t.Fatal(err)
	}
	if err := run(append([]string{"-check"}, args...), dir, io.Discard, io.Discard); err != nil {
		t.Fatalf("-check after -noimage = %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "scale.cuh"), []byte("__device__ inline float twice(float v) { return v + v; }\n"), 0o666); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if err := run(append([]string{"-check"}, args...), dir, &out, io.Discard); err != errStale || !strings.Contains(out.String(), "_image.go is out of date") {
		t.Fatalf("-check after header edit = %v, %q; want the image file out of date", err, out.String())
	}

	// -check -noimage ignores the image; the full -check does not.
	if err := run(append([]string{"-check", "-noimage"}, args...), dir, io.Discard, io.Discard); err != nil {
		t.Fatalf("-check -noimage with a stale image = %v", err)
	}

	// A flag change rewrites the binding, which -check -noimage sees.
	out.Reset()
	if err := run([]string{"-check", "-noimage", "-pkg=p", "-arch=sm_89", "-DFACTOR=2.0f", "-tag=aot && !noaot", "-exact", "scale.cu"}, dir, &out, io.Discard); err != errStale || !strings.Contains(out.String(), "scale_precompiled.go is out of date") {
		t.Fatalf("-check -noimage with other flags = %v, %q; want the binding out of date", err, out.String())
	}
	out.Reset()
	if err := run([]string{"-check", "-pkg=p", "-arch=sm_89", "-DFACTOR=2.0f", "-tag=aot && !noaot", "-exact", "scale.cu"}, dir, &out, io.Discard); err != errStale || !strings.Contains(out.String(), "scale_precompiled.go is out of date") {
		t.Fatalf("-check with other flags = %v, %q; want the binding out of date", err, out.String())
	}
}

func TestTagBinding(t *testing.T) {
	dir := newPackage(t, map[string]string{"scale.cu": scaleCU, "scale.cuh": scaleCUH, "use.go": "//go:build aot\n\npackage p\n\nvar _ = precompiled\n", "p.go": "package p\n"})
	args := []string{"-noimage", "-pkg=p", "-arch=sm_89", "-tag=aot", "-tagbinding", "scale.cu"}
	if err := run(args, dir, io.Discard, io.Discard); err != nil {
		t.Fatal(err)
	}
	src, err := os.ReadFile(filepath.Join(dir, "scale_precompiled.go"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(string(src), "// Code generated by cudaprecompile. DO NOT EDIT.\n\n//go:build aot\n\n") {
		t.Fatalf("binding is not constrained to the tag:\n%s", src)
	}
	goVet(t, dir)
	goVet(t, dir, "aot")
	if err := run([]string{"-pkg=p", "-tagbinding", "a.cu"}, dir, io.Discard, io.Discard); err == nil || !strings.Contains(err.Error(), "-tagbinding needs -tag") {
		t.Errorf("-tagbinding without -tag: %v", err)
	}
}
