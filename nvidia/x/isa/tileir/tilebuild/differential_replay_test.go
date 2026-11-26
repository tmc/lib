package tilebuild_test

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/replayartifact"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

const (
	generatedPositiveTape = ""
	generatedOutputPoison = 0xdeadbeef
)

var nativeGeneratedTapes = [][]byte{
	{},
	{3, 1, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8},
}

type generatedReplay struct {
	program  *tilebuild.GeneratedProgram
	bytecode []byte
	want     map[string][]uint32
}

func replayGenerated(tape []byte, ver tileir.BytecodeVersion) (generatedReplay, error) {
	p := tilebuild.GenerateProgram(tilebuild.NewBytesTape(tape), tilebuild.FuzzConfig{})
	b, err := p.Module.EncodeBytecodeVersion(ver)
	if err != nil {
		return generatedReplay{}, err
	}
	decoded, err := tileir.DecodeBytecodeBytes(b)
	if err != nil {
		return generatedReplay{}, err
	}
	for _, fn := range decoded.Functions {
		if fn.BodyDecodeError != nil {
			return generatedReplay{}, fn.BodyDecodeError
		}
	}
	want, err := generatedOutputs(p, decoded.ToModule(), 0)
	if err != nil {
		return generatedReplay{}, err
	}
	other, err := generatedOutputs(p, decoded.ToModule(), 1)
	if err != nil {
		return generatedReplay{}, err
	}
	if err := compareGeneratedOutputs(p, want, other); err != nil {
		return generatedReplay{}, fmt.Errorf("host overwrite control: %w", err)
	}
	return generatedReplay{p, b, want}, nil
}

// generatedLaunchInputs uses the same typed deterministic inputs as EvalBuffers,
// and poisons the output storage to expose writes that the device skips.
func generatedLaunchInputs(p *tilebuild.GeneratedProgram) [][]uint32 {
	bufs := makeTestBuffers(p)
	out := make([][]uint32, len(p.Params))
	for i, param := range p.Params {
		words := make([]uint32, param.Elements)
		for j := range words {
			switch buf := bufs[param.Name].(type) {
			case []float32:
				words[j] = math.Float32bits(buf[j])
			case []int32:
				words[j] = uint32(buf[j])
			}
			if param.Output {
				words[j] = generatedOutputPoison
			}
		}
		out[i] = words
	}
	return out
}

func TestGeneratedNativeReplay(t *testing.T) {
	for _, tape := range nativeGeneratedTapes {
		a, err := replayGenerated(tape, tileir.DefaultBytecodeVersion)
		if err != nil {
			t.Fatalf("tape %x: %v", tape, err)
		}
		b, err := replayGenerated(bytes.Clone(tape), tileir.DefaultBytecodeVersion)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(a.bytecode, b.bytecode) || a.program.Grid != b.program.Grid {
			t.Fatalf("tape %x replay changed, bytecode %x vs %x", tape, sha256.Sum256(a.bytecode), sha256.Sum256(b.bytecode))
		}
		if err := compareGeneratedOutputs(a.program, a.want, b.want); err != nil {
			t.Fatal(err)
		}
		got := make(map[string][]uint32)
		initial := generatedLaunchInputs(a.program)
		for i, p := range a.program.Params {
			if p.Output {
				got[p.Name] = initial[i]
			}
		}
		if compareGeneratedOutputs(a.program, a.want, got) == nil {
			t.Fatal("accepted untouched device outputs")
		}
	}
}

// generatedControlOutput identifies a physically allocated output with a
// host-proven write: the correct result differs from the initialized guard.
func generatedControlOutput(replay generatedReplay) (int, error) {
	for i, p := range replay.program.Params {
		want := replay.want[p.Name]
		if !p.Output || len(want) != p.Elements {
			continue
		}
		for _, word := range want {
			if word != generatedOutputPoison {
				return i, nil
			}
		}
	}
	return 0, fmt.Errorf("no output write on positive control tape")
}

func TestGeneratedNativePositiveReplay(t *testing.T) {
	replay, err := replayGenerated([]byte(generatedPositiveTape), tileir.DefaultBytecodeVersion)
	if err != nil {
		t.Fatal(err)
	}
	i, err := generatedControlOutput(replay)
	if err != nil {
		t.Fatal(err)
	}
	initial := generatedLaunchInputs(replay.program)
	guard := initial[i]
	if len(initial) < 2 || len(guard) == 0 {
		t.Fatal("positive control must retain armed inputs and an allocated guard")
	}
	name := replay.program.Params[i].Name
	for j, want := range replay.want[name] {
		if guard[j] != want {
			return
		}
	}
	t.Fatal("positive control tape does not change its guarded output")
}

// checkGeneratedArmedRanges compares the instrumentation's device snapshot
// with the actual allowlist for this launch. Access counts alone are also
// reported in unarmed mode.
func checkGeneratedArmedRanges(snap sanpatch.Tracker, allowed []sanpatch.Range) error {
	var want sanpatch.Tracker
	if len(allowed) == 0 {
		return fmt.Errorf("sanpatch differential launch would be unarmed")
	}
	if err := want.SetRanges(allowed...); err != nil {
		return err
	}
	if snap.RangeCount != want.RangeCount || snap.Ranges != want.Ranges {
		return fmt.Errorf("sanpatch allowlist mismatch: device count %d, expected %d; device ranges %v, expected %v",
			snap.RangeCount, want.RangeCount, snap.Ranges, allowed)
	}
	return nil
}

func TestGeneratedNativeArmedRanges(t *testing.T) {
	a := sanpatch.Range{Lo: 16, Hi: 24}
	b := sanpatch.Range{Lo: 32, Hi: 40}
	for _, tt := range []struct {
		name              string
		observed, allowed []sanpatch.Range
		ok                bool
	}{
		{"clean", []sanpatch.Range{a, b}, []sanpatch.Range{a, b}, true},
		{"positive", []sanpatch.Range{a}, []sanpatch.Range{a}, true},
		{"unarmed", nil, []sanpatch.Range{a, b}, false},
		{"stale positive allowlist", []sanpatch.Range{a}, []sanpatch.Range{a, b}, false},
		{"wrong range", []sanpatch.Range{b}, []sanpatch.Range{a}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			snap := sanpatch.Tracker{Accesses: 3}
			if err := snap.SetRanges(tt.observed...); err != nil {
				t.Fatal(err)
			}
			if err := checkGeneratedArmedRanges(snap, tt.allowed); (err == nil) != tt.ok {
				t.Fatalf("allowlist validation = %v, want accepted %t", err, tt.ok)
			}
		})
	}
}

func TestGeneratedNativeRetainedReplay(t *testing.T) {
	tape := nativeGeneratedTapes[1]
	version := tileir.DefaultBytecodeVersion
	replay, err := replayGenerated(tape, version)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	ref, err := replayartifact.Write(dir, "case.tilebc", replay.bytecode)
	if err != nil {
		t.Fatal(err)
	}
	data, err := replayartifact.Read(dir, ref)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(data, replay.bytecode) {
		t.Fatal("retained Tile IR differs from tape replay")
	}
	module, err := tileir.DecodeBytecodeBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	got, err := generatedOutputs(replay.program, module.ToModule(), 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := compareGeneratedOutputs(replay.program, replay.want, got); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ref.File), append(data, 0), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := replayartifact.Read(dir, ref); err == nil {
		t.Fatal("tampered Tile IR accepted")
	}
}
