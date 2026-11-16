package tileir

import (
	"bytes"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// TestASTVersionedSubset checks the list that the comment of astVersions
// rests on: the operations and attributes of the encoder's subset that
// are newer than the oldest version written. An operation is refused in
// an older file; an attribute is refused, or left out if it is required
// and has the value an older reader supplies. A new entry needs a
// decision here and, if it changes an encoding, a case in
// TestVersionBodies.
func TestASTVersionedSubset(t *testing.T) {
	oldest := astVersions[0]
	want := []string{
		"alloca 13.3",
		"atomic_red_view_tko 13.3",
		"atomic_red_view_tko.inbounds 13.5 omitted at its default",
		"exp.rounding_mode 13.3 omitted at its default",
		"fpowi 13.4",
		"ftoi.saturating 13.4",
		"gdc_launch_dependents_tko 13.4",
		"gdc_wait_tko 13.4",
		"insert 13.4",
		"load_view_tko.inbounds 13.4 omitted at its default",
		"make_gather_scatter_view 13.3",
		"make_strided_view 13.3",
		"mmaf.fast_acc 13.3",
		"mmaf_scaled 13.3",
		"multimem_load_reduce_view_tko 13.5",
		"multimem_reduce_view_tko 13.5",
		"multimem_store_view_tko 13.5",
		"pack 13.3",
		"store_view_tko.inbounds 13.4 omitted at its default",
		"unpack 13.3",
	}
	var got []string
	for _, o := range astBodyOps() {
		name := o.name
		spec, ok := astOpSpec("cuda_tile." + name)
		if !ok {
			t.Errorf("%s: not in opspec", name)
			continue
		}
		if !versionAtLeast(oldest, spec.Since) {
			got = append(got, fmt.Sprintf("%s %s", name, spec.Since))
		}
		for _, a := range spec.Attributes {
			// An attribute as old as its operation is refused with it.
			if versionAtLeast(oldest, a.Since) || a.Since == spec.Since {
				continue
			}
			entry := fmt.Sprintf("%s.%s %s", name, a.Name, a.Since)
			_, def := attrDefaults["cuda_tile."+name][a.Name]
			switch {
			case a.Optional:
			case def || astBoolArrays[a.Name]:
				entry += " omitted at its default"
			default:
				t.Errorf("%s: required, newer than %s, and has no default in attrDefaults", entry, oldest)
			}
			got = append(got, entry)
		}
	}
	for _, r := range astRegionOps() {
		spec := opSpecs[r.name]
		if !versionAtLeast(oldest, spec.Since) || spec.HasFlags() && !spec.flagsAt(oldest) {
			got = append(got, fmt.Sprintf("%s %s", r.name, spec.Since))
		}
	}
	slices.Sort(got)
	if !slices.Equal(got, want) {
		t.Errorf("newer than %s:\n%s\nwant:\n%s", oldest, strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	// Every default is of a required attribute newer than its operation.
	for op, defaults := range attrDefaults {
		spec := opSpecs[op]
		for name := range defaults {
			if i := attrIndex(spec, name); i < 0 || spec.Attributes[i].Optional || spec.Attributes[i].Since == spec.Since {
				t.Errorf("attrDefaults has %s.%s, which is not a required attribute newer than its operation", op, name)
			}
		}
	}
}

// versionFunc returns a module of one function, not an entry, that
// applies ops to its parameters, tiles named %a, %b and so on, and
// returns %r, the result of the last.
func versionFunc(result Type, params []Type, ops ...*Operation) *Module {
	fn := &Function{Name: "f", Returns: []string{result.String()}}
	for i, p := range params {
		fn.Params = append(fn.Params, &Param{Name: "%" + string(rune('a'+i)), TypeVal: p, Type: p.String()})
	}
	fn.Operations = append(ops, &Operation{OpCode: "cuda_tile.return", Operands: []string{"%r"}})
	return &Module{Name: "m", Functions: []*Function{fn}}
}

// TestVersionBodies pins the encodings that differ between the versions
// the encoder writes, each to bytes worked out by hand from the writer
// that NVIDIA's generator emits (cuda-tile
// tools/cuda-tile-tblgen/BytecodeGen.cpp:445-470 for the flags, :541-571
// for a required attribute, lib/Bytecode/Writer/BytecodeWriter.cpp:596-622
// for an i1 constant), and checks that each decodes to what was encoded.
func TestVersionBodies(t *testing.T) {
	v := func(minor uint8) BytecodeVersion { return BytecodeVersion{Major: 13, Minor: minor} }
	f32, i32, i1 := NewTile([]int64{4}, Float32), NewTile([]int64{4}, Int32), NewTile([]int64{4}, Int1)
	mat := NewTile([]int64{2, 2}, Float32)
	f16, i8 := NewTile([]int64{4}, Float16), NewTile([]int64{8}, Int8)
	one := func(code, attrs string, typ Type, operands ...string) *Operation {
		return &Operation{OpCode: "cuda_tile." + code, Results: []string{"%r"}, Operands: operands, Attributes: attrs, TypeVal: typ, Type: typ.String()}
	}
	const ftoi = "{signedness = signed, rounding_mode = nearest_int_to_zero"
	tests := []struct {
		name  string
		m     *Module
		since BytecodeVersion // the module is refused before this version
		// body returns the bytes of the first operation in a file of
		// version ver. The types are numbered in order of first use:
		// the element type and the parameter type, 0 and 1, come first.
		body func(ver BytecodeVersion) []byte
		// constant, if not nil, returns the constant pool entry.
		constant func(ver BytecodeVersion) []byte
	}{
		{
			// exp: opcode 0x17, result type, rounding_mode from 13.3, operand.
			name: "exp", m: versionFunc(f32, []Type{f32}, one("exp", "{rounding_mode = full}", f32, "%a")), since: v(2),
			body: func(ver BytecodeVersion) []byte {
				if versionAtLeast(ver, v(3)) {
					return []byte{0x17, 1, 5, 0}
				}
				return []byte{0x17, 1, 0}
			},
		},
		{
			// ftoi: opcode 0x2b, result type, flags from 13.4,
			// signedness, rounding_mode, operand.
			name: "ftoi", m: versionFunc(i32, []Type{f32}, one("ftoi", ftoi+"}", i32, "%a")), since: v(2),
			body: func(ver BytecodeVersion) []byte {
				if versionAtLeast(ver, v(4)) {
					return []byte{0x2b, 3, 0, 1, 6, 0}
				}
				return []byte{0x2b, 3, 1, 6, 0}
			},
		},
		{
			name: "ftoi saturating", m: versionFunc(i32, []Type{f32}, one("ftoi", ftoi+", saturating}", i32, "%a")), since: v(4),
			body: func(BytecodeVersion) []byte { return []byte{0x2b, 3, 1, 1, 6, 0} },
		},
		{
			// mmaf: opcode 0x49, result type, flags from 13.3, operands.
			name: "mmaf", m: versionFunc(mat, []Type{mat, mat, mat}, one("mmaf", "", mat, "%a", "%b", "%c")), since: v(2),
			body: func(ver BytecodeVersion) []byte {
				if versionAtLeast(ver, v(3)) {
					return []byte{0x49, 1, 0, 0, 1, 2}
				}
				return []byte{0x49, 1, 0, 1, 2}
			},
		},
		{
			name: "mmaf fast_acc", m: versionFunc(mat, []Type{mat, mat, mat}, one("mmaf", "{fast_acc}", mat, "%a", "%b", "%c")), since: v(3),
			body: func(BytecodeVersion) []byte { return []byte{0x49, 1, 1, 0, 1, 2} },
		},
		{
			// mmaf_scaled: opcode 0x72, result type, five operands.
			name: "mmaf_scaled",
			m: versionFunc(
				NewTile([]int64{16, 8}, Float32),
				[]Type{
					NewTile([]int64{16, 32}, Float8E4M3),
					NewTile([]int64{32, 8}, Float8E4M3),
					NewTile([]int64{16, 8}, Float32),
					NewTile([]int64{16, 1}, Float8E8M0),
					NewTile([]int64{1, 8}, Float8E8M0),
				},
				one("mmaf_scaled", "", NewTile([]int64{16, 8}, Float32), "%a", "%b", "%c", "%d", "%e"),
			),
			since: v(3),
			body:  func(BytecodeVersion) []byte { return []byte{0x72, 4, 0, 1, 2, 3, 4} },
		},
		{
			name: "fpowi", m: versionFunc(f32, []Type{f32, i32}, one("fpowi", "", f32, "%a", "%b")), since: v(4),
			body: func(BytecodeVersion) []byte { return []byte{0x79, 1, 0, 1} },
		},
		{
			// pack: opcode 0x6f, result type, operand. No flags and no
			// attributes, and no older file has it. The types are the
			// parameter's, f16 and tile<4xf16>, 0 and 1, then the result's,
			// i8 and tile<8xi8>, 2 and 3.
			name: "pack", m: versionFunc(i8, []Type{f16}, one("pack", "", i8, "%a")), since: v(3),
			body: func(BytecodeVersion) []byte { return []byte{0x6f, 3, 0} },
		},
		{
			name: "unpack", m: versionFunc(f16, []Type{i8}, one("unpack", "", f16, "%a")), since: v(3),
			body: func(BytecodeVersion) []byte { return []byte{0x70, 3, 0} },
		},
		{
			// An i1 constant of equal elements: one byte, 0xff, before
			// 13.4, and the packed elements from then on.
			name: "i1 true", m: versionFunc(i1, nil, one("constant", `{value = dense<"0x0f">}`, i1)), since: v(2),
			body: func(BytecodeVersion) []byte { return []byte{0x10, 1, 0} },
			constant: func(ver BytecodeVersion) []byte {
				if versionAtLeast(ver, v(4)) {
					return []byte{1, 0x0f}
				}
				return []byte{1, 0xff}
			},
		},
		{
			name: "i1 false", m: versionFunc(i1, nil, one("constant", `{value = dense<"0x00">}`, i1)), since: v(2),
			body:     func(BytecodeVersion) []byte { return []byte{0x10, 1, 0} },
			constant: func(BytecodeVersion) []byte { return []byte{1, 0} },
		},
		{
			name: "i1 mixed", m: versionFunc(i1, nil, one("constant", `{value = dense<"0x05">}`, i1)), since: v(2),
			body:     func(BytecodeVersion) []byte { return []byte{0x10, 1, 0} },
			constant: func(BytecodeVersion) []byte { return []byte{1, 5} },
		},
	}
	for _, tt := range tests {
		for _, ver := range append([]BytecodeVersion{v(1)}, astVersions...) {
			name := fmt.Sprintf("%s at %s", tt.name, ver)
			bm, err := tt.m.ToBytecodeVersion(ver)
			if !versionAtLeast(ver, tt.since) || ver == v(1) {
				if !errors.Is(err, ErrUnsupportedASTEncoding) {
					t.Errorf("%s: %v, want it refused", name, err)
				}
				continue
			}
			if err != nil {
				t.Errorf("%s: %v", name, err)
				continue
			}
			want := tt.body(ver)
			if got := bm.Functions[0].BodyBytes; !bytes.HasPrefix(got, want) {
				t.Errorf("%s: body % x, want it to begin % x", name, got, want)
			}
			if tt.constant != nil {
				if want := tt.constant(ver); len(bm.Constants) != 1 || !bytes.Equal(bm.Constants[0], want) {
					t.Errorf("%s: constants % x, want % x", name, bm.Constants, want)
				}
			}
			data, err := EncodeBytecode(bm)
			if err != nil {
				t.Errorf("%s: %v", name, err)
				continue
			}
			decoded, err := DecodeBytecodeBytes(data)
			if err != nil || decoded.Functions[0].BodyDecodeError != nil {
				t.Errorf("%s: decode: %v", name, errors.Join(err, decoded.Functions[0].BodyDecodeError))
				continue
			}
			src, op := tt.m.Functions[0].Operations[0], decoded.Functions[0].Operations[0]
			if op.OpCode != src.OpCode || op.Attributes != src.Attributes {
				t.Errorf("%s: decodes to %s %s, want %s %s", name, op.OpCode, op.Attributes, src.OpCode, src.Attributes)
			}
			if again, err := decoded.ToModule().EncodeBytecodeVersion(ver); err != nil || !bytes.Equal(again, data) {
				t.Errorf("%s: decoded module encodes differently: %v", name, err)
			}
		}
	}
}

// TestVersionProducer checks that a producer is written from 13.3, which
// has a section for it, and dropped before.
func TestVersionProducer(t *testing.T) {
	m := vectorLowering(t, 5).Module
	m.Producer = "tileir-test"
	for _, ver := range astVersions {
		data, err := m.EncodeBytecodeVersion(ver)
		if err != nil {
			t.Fatal(err)
		}
		bm, err := DecodeBytecodeBytes(data)
		if err != nil {
			t.Fatal(err)
		}
		want := ""
		if versionAtLeast(ver, BytecodeVersion{Major: 13, Minor: 3}) {
			want = m.Producer
		}
		if bm.Producer != want || bytes.Contains(data, []byte(m.Producer)) != (want != "") {
			t.Errorf("%s: producer %q, want %q", ver, bm.Producer, want)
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
	for _, v := range []BytecodeVersion{{}, {Major: 13, Minor: 1}, {Major: 13, Minor: 6}, {Major: 13, Minor: 4, Tag: 1}} {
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
		{[]string{"13.1", "13.2", "13.3"}, BytecodeVersion{Major: 13, Minor: 3}, true},
		{[]string{"13.1", "13.2"}, BytecodeVersion{Major: 13, Minor: 2}, true},
		{[]string{"13.1"}, BytecodeVersion{}, false},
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
