package tileir

import (
	"bytes"
	"errors"
	"testing"
)

// TestASTVersionsShareSubset checks the claim astVersions rests on: no
// operation in the encoder's subset, and no attribute of one, is newer than
// the oldest version written, so every version encodes its bodies alike.
func TestASTVersionsShareSubset(t *testing.T) {
	oldest := astVersions[0]
	for _, o := range astBodyOps() {
		name := o.name
		spec, ok := astOpSpec("cuda_tile." + name)
		if !ok {
			t.Errorf("%s: not in opspec", name)
			continue
		}
		if !versionAtLeast(oldest, spec.Since) {
			t.Errorf("%s: since %s, newer than %s", name, spec.Since, oldest)
		}
		for _, a := range spec.Attributes {
			if !versionAtLeast(oldest, a.Since) {
				t.Errorf("%s.%s: since %s, newer than %s", name, a.Name, a.Since, oldest)
			}
		}
	}
}

func TestEncodeBytecodeVersion(t *testing.T) {
	m := vectorLowering(t, 5).Module
	v134, err := m.EncodeBytecodeVersion(BytecodeVersion{Major: 13, Minor: 4})
	if err != nil {
		t.Fatal(err)
	}
	def, err := m.EncodeBytecode()
	if err != nil || !bytes.Equal(def, v134) {
		t.Fatalf("EncodeBytecode differs from version 13.4: %v", err)
	}
	v135, err := m.EncodeBytecodeVersion(BytecodeVersion{Major: 13, Minor: 5})
	if err != nil {
		t.Fatal(err)
	}
	// The header's minor version differs, and from 13.5 the kernel's
	// function table entry carries empty optimization hints and argument
	// attributes between its location index and body length. The bodies are
	// the same bytes.
	if v134[9] != 4 || v135[9] != 5 {
		t.Fatalf("header minor versions %d, %d", v134[9], v135[9])
	}
	bm, err := m.ToBytecode()
	if err != nil {
		t.Fatal(err)
	}
	body := bm.Functions[0].BodyBytes
	entry := func(fields ...byte) []byte {
		b := append([]byte{FuncKindKernel, 0}, fields...)
		return append(appendVarInt(b, uint64(len(body))), body...)
	}
	if !bytes.Contains(v134, entry()) {
		t.Error("13.4 function entry is not flags, location, body")
	}
	if !bytes.Contains(v135, entry(append(emptyOptHints, emptyArgAttrs...)...)) {
		t.Error("13.5 function entry is not flags, location, hints, arg_attrs, body")
	}
	decoded, err := DecodeBytecodeBytes(v135)
	if err != nil {
		t.Fatal(err)
	}
	if decoded.Version != (BytecodeVersion{Major: 13, Minor: 5}) || decoded.Functions[0].BodyDecodeError != nil {
		t.Fatalf("decoded version %s, body error %v", decoded.Version, decoded.Functions[0].BodyDecodeError)
	}
	round, err := decoded.ToModule().EncodeBytecodeVersion(decoded.Version)
	if err != nil || !bytes.Equal(round, v135) {
		t.Fatalf("13.5 round trip: %v", err)
	}
	for _, v := range []BytecodeVersion{{}, {Major: 13, Minor: 3}, {Major: 13, Minor: 6}, {Major: 13, Minor: 4, Tag: 1}} {
		if data, err := m.EncodeBytecodeVersion(v); data != nil || !errors.Is(err, ErrUnsupportedASTEncoding) {
			t.Errorf("version %s: %x, %v; want unsupported", v, data, err)
		}
	}
}

func TestChooseBytecodeVersion(t *testing.T) {
	for _, tt := range []struct {
		readable []string
		want     BytecodeVersion
		ok       bool
	}{
		{[]string{"13.1", "13.2", "13.3", "13.4"}, BytecodeVersion{Major: 13, Minor: 4}, true},
		{[]string{"13.1", "13.2", "13.3", "13.4", "13.5"}, BytecodeVersion{Major: 13, Minor: 5}, true},
		{[]string{"13.4", "13.5", "13.6"}, BytecodeVersion{Major: 13, Minor: 5}, true},
		{[]string{"13.1", "13.2", "13.3"}, BytecodeVersion{}, false},
		{nil, BytecodeVersion{}, false},
	} {
		got, err := ChooseBytecodeVersion(tt.readable)
		if (err == nil) != tt.ok || got != tt.want {
			t.Errorf("ChooseBytecodeVersion(%q) = %s, %v; want %s, ok=%v", tt.readable, got, err, tt.want, tt.ok)
		}
	}
}

// TestDecodeFormLayoutRefusals checks that a 13.5 function table entry with
// anything but the empty hints and argument attributes is refused, not
// skipped.
func TestDecodeFormLayoutRefusals(t *testing.T) {
	m := vectorLowering(t, 5).Module
	good, err := m.EncodeBytecodeVersion(BytecodeVersion{Major: 13, Minor: 5})
	if err != nil {
		t.Fatal(err)
	}
	fields := append(append([]byte{FuncKindKernel, 0}, emptyOptHints...), emptyArgAttrs...)
	at := bytes.Index(good, fields)
	if at < 0 || bytes.Count(good, fields) != 1 {
		t.Fatal("function entry fields not found once")
	}
	for _, tt := range []struct {
		name   string
		offset int
		value  byte
	}{
		{"form", 0, FuncKindKernel | 0x04},
		{"hints tag", 2, 10},
		{"hints entries", 3, 1},
		{"arg_attrs tag", 4, 10},
		{"arg_attrs elements", 5, 1},
	} {
		bad := bytes.Clone(good)
		bad[at+tt.offset] = tt.value
		bm, err := DecodeBytecodeBytes(bad)
		if err == nil && bm.Functions[0].BodyDecodeError == nil && len(bm.Functions[0].Operations) != 0 {
			t.Errorf("%s: mutated entry decoded", tt.name)
		}
	}
}
