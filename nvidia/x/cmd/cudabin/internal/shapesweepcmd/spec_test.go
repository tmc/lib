package shapesweepcmd

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/rank"
)

// defineFixture returns the fixture with block made a source knob over a
// source that defines BLOCK once.
func defineFixture() *fixture {
	fx := newFixture()
	fx.files["fake.cu"] = []byte("#define BLOCK 128\n// fake kernel\n")
	fx.spec.Knobs[0] = knobSpec{Name: "block", Define: "BLOCK", Default: "128", Values: []string{"64", "128", "256"}}
	return fx
}

func TestReadSpec(t *testing.T) {
	tests := []struct {
		name string
		edit func(fx *fixture)
		raw  func(spec string) string // edits the written JSON, if not nil
		want string                   // substring of the error; empty means valid
	}{
		{name: "valid"},
		{name: "valid with a define", edit: func(fx *fixture) { *fx = *defineFixture() }},
		{name: "valid with a computed grid", edit: func(fx *fixture) {
			fx.spec.Launch.Grid = gridSpec{Elements: 4096, PerBlock: []string{"block", "blocks"}}
		}},
		{name: "unknown field", raw: func(s string) string {
			return strings.Replace(s, `"entry"`, `"colour": 1, "entry"`, 1)
		}, want: `unknown field "colour"`},
		{name: "unknown grid field", raw: func(s string) string {
			return strings.Replace(s, `"grid": "blocks"`, `"grid": {"elements": 64, "per_block": ["block"], "x": 1}`, 1)
		}, want: `unknown field "x"`},
		{name: "trailing data", raw: func(s string) string { return s + "{}" }, want: "data after the spec"},
		{name: "default not among values", edit: func(fx *fixture) { fx.spec.Knobs[1].Default = "12" }, want: "is not one of its values"},
		{name: "duplicate value", edit: func(fx *fixture) { fx.spec.Knobs[1].Values = []string{"24", "48", "24"} }, want: "duplicate value"},
		{name: "repeated knob", edit: func(fx *fixture) { fx.spec.Knobs[1].Name = "block" }, want: "repeated name"},
		{name: "define line absent", edit: func(fx *fixture) {
			*fx = *defineFixture()
			fx.files["fake.cu"] = []byte("// fake kernel\n")
		}, want: "found 0 times"},
		{name: "define line twice", edit: func(fx *fixture) {
			*fx = *defineFixture()
			fx.files["fake.cu"] = []byte("#define BLOCK 128\n#define BLOCK 128\n")
		}, want: "found 2 times"},
		{name: "buffer hash mismatch", edit: func(fx *fixture) {
			fx.spec.Buffers["a"] = bufferSpec{File: "a.bin", SHA256: strings.Repeat("0", 64)}
		}, want: "buffer a: a.bin has sha256"},
		{name: "reference hash mismatch", edit: func(fx *fixture) {
			fx.spec.Outputs["out"] = outputSpec{Bytes: 64, Reference: "out.ref.bin", SHA256: strings.Repeat("0", 64)}
		}, want: "output out: out.ref.bin has sha256"},
		{name: "reference length", edit: func(fx *fixture) {
			fx.spec.Outputs["out"] = outputSpec{Bytes: 128, Reference: "out.ref.bin"}
		}, want: "holds 64 bytes, want 128"},
		{name: "buffer and output share a name", edit: func(fx *fixture) {
			fx.spec.Outputs["a"] = outputSpec{Bytes: 64, Reference: "out.ref.bin"}
		}, want: "in-place kernels are not supported"},
		{name: "undeclared buffer", edit: func(fx *fixture) { fx.spec.Args[0] = argSpec{Buffer: "q"} }, want: `undeclared buffer "q"`},
		{name: "unused buffer", edit: func(fx *fixture) { fx.spec.Args = fx.spec.Args[1:] }, want: `"a" is used 0 times`},
		{name: "buffer used twice", edit: func(fx *fixture) { fx.spec.Args = append(fx.spec.Args, argSpec{Buffer: "a"}) }, want: `"a" is used 2 times`},
		{name: "two kinds in one arg", edit: func(fx *fixture) { fx.spec.Args[0].Output = "out" }, want: "want exactly one of"},
		{name: "knob arg without a type", edit: func(fx *fixture) { fx.spec.Args = append(fx.spec.Args, argSpec{Knob: "blocks"}) }, want: "a knob needs one"},
		{name: "knob arg of the wrong type", edit: func(fx *fixture) {
			fx.spec.Args = append(fx.spec.Args, argSpec{Knob: "blocks", Type: "float32"})
		}, want: "is not int32 or uint32"},
		{name: "too many threads", edit: func(fx *fixture) {
			fx.spec.Knobs[0] = knobSpec{Name: "block", Default: "128", Values: []string{"128", "2048"}}
		}, want: "exceeds 1024 threads per block"},
		{name: "non-integer launch knob", edit: func(fx *fixture) {
			fx.spec.Knobs[1] = knobSpec{Name: "blocks", Default: "48", Values: []string{"48", "many"}}
		}, want: "is not a positive integer"},
		{name: "launch names no knob", edit: func(fx *fixture) { fx.spec.Launch.Block = "threads" }, want: `undeclared knob "threads"`},
		{name: "missing source", edit: func(fx *fixture) { fx.spec.Source = "absent.cu" }, want: "source:"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fx := newFixture()
			if tt.edit != nil {
				tt.edit(fx)
			}
			path := fx.write(t)
			if tt.raw != nil {
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				edited := tt.raw(string(data))
				if edited == string(data) {
					t.Fatal("the raw edit changed nothing")
				}
				if err := os.WriteFile(path, []byte(edited), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			_, err := readSpec(path)
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("readSpec = %v, want no error", err)
			case tt.want != "" && err == nil:
				t.Errorf("readSpec = nil, want an error containing %q", tt.want)
			case tt.want != "" && !strings.Contains(err.Error(), tt.want):
				t.Errorf("readSpec = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

func TestSpecSpace(t *testing.T) {
	s := defineFixture().read(t)
	space, base, def, err := s.space()
	if err != nil {
		t.Fatal(err)
	}
	if err := space.Verify(base); err != nil {
		t.Errorf("Verify = %v", err)
	}
	if got, want := def.Key(), "block=128,blocks=48"; got != want {
		t.Errorf("default %s, want %s", got, want)
	}
	if edits := space.Knobs[1].Edits("24"); len(edits) != 0 {
		t.Errorf("launch-only knob has edits %v", edits)
	}
	src, err := space.Sources(base, rank.Config{"block": "256", "blocks": "24"})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := src["fake.cu"], "#define BLOCK 256\n// fake kernel\n"; got != want {
		t.Errorf("source for block=256 is %q, want %q", got, want)
	}
	configs, err := space.Configs(16)
	if err != nil || len(configs) != 9 {
		t.Errorf("Configs = %d configurations, %v; want 9", len(configs), err)
	}
}

func TestSpecShape(t *testing.T) {
	fx := defineFixture()
	s := fx.read(t)
	fx.spec.Launch.Grid = gridSpec{Elements: 1000, PerBlock: []string{"block", "blocks"}}
	computed := fx.read(t)
	tests := []struct {
		spec        *spec
		config      rank.Config
		block, grid uint32
	}{
		{s, rank.Config{"block": "64", "blocks": "96"}, 64, 96},
		{s, rank.Config{"block": "256", "blocks": "24"}, 256, 24},
		{computed, rank.Config{"block": "64", "blocks": "24"}, 64, 1},  // 1536 elements per block
		{computed, rank.Config{"block": "128", "blocks": "1"}, 128, 8}, // ceil(1000/128)
		{computed, rank.Config{"block": "256", "blocks": "1"}, 256, 4}, // ceil(1000/256)
	}
	for _, tt := range tests {
		block, grid, err := tt.spec.shape(tt.config)
		if err != nil || block != tt.block || grid != tt.grid {
			t.Errorf("shape(%s) = %d, %d, %v; want %d, %d", tt.config.Key(), block, grid, err, tt.block, tt.grid)
		}
	}
	if _, _, err := s.shape(rank.Config{"block": "x", "blocks": "24"}); err == nil {
		t.Error("shape with a non-integer block = nil error")
	}
}
