package cudammap

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/gguf"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
)

type synthTensorSpec struct {
	name      string
	dtype     string
	ggmlType  uint32
	shape     []int
	payload   []byte
	relOffset int64
}

func encodeFloat32Slice(vals []float32) []byte {
	buf := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return buf
}

func encodeBF16Slice(vals []uint16) []byte {
	buf := make([]byte, len(vals)*2)
	for i, v := range vals {
		binary.LittleEndian.PutUint16(buf[i*2:], v)
	}
	return buf
}

func writeSyntheticSafetensors(t *testing.T, dir, filename, headerJSON string, payload []byte) string {
	t.Helper()
	path := filepath.Join(dir, filename)
	var out bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerJSON)))
	out.Write(lenBuf[:])
	out.WriteString(headerJSON)
	out.Write(payload)
	if err := os.WriteFile(path, out.Bytes(), 0o600); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
	return path
}

func writeSyntheticGGUF(t *testing.T, dir, filename string, version uint32, alignment uint32, specs []synthTensorSpec) string {
	t.Helper()
	path := filepath.Join(dir, filename)
	var hdr bytes.Buffer

	putU32 := func(v uint32) {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], v)
		hdr.Write(b[:])
	}
	putU64 := func(v uint64) {
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], v)
		hdr.Write(b[:])
	}
	putStr := func(s string) {
		putU64(uint64(len(s)))
		hdr.WriteString(s)
	}

	hdr.WriteString("GGUF")
	putU32(version)
	putU64(uint64(len(specs)))

	// 2 metadata KVs: general.architecture (STRING) and general.alignment (UINT32).
	putU64(2)
	putStr("general.architecture")
	putU32(8) // STRING
	putStr("llama")

	putStr("general.alignment")
	putU32(4) // UINT32
	putU32(alignment)

	for _, sp := range specs {
		putStr(sp.name)
		putU32(uint32(len(sp.shape)))
		for _, dim := range sp.shape {
			putU64(uint64(dim))
		}
		putU32(sp.ggmlType)
		putU64(uint64(sp.relOffset))
	}

	align := int(alignment)
	if align <= 0 {
		align = 32
	}
	if rem := hdr.Len() % align; rem != 0 {
		hdr.Write(make([]byte, align-rem))
	}

	var dataLen int64
	for _, sp := range specs {
		end := sp.relOffset + int64(len(sp.payload))
		if end > dataLen {
			dataLen = end
		}
	}
	dataSection := make([]byte, dataLen)
	for _, sp := range specs {
		copy(dataSection[sp.relOffset:], sp.payload)
	}

	hdr.Write(dataSection)
	if err := os.WriteFile(path, hdr.Bytes(), 0o600); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
	return path
}

func TestMapReadOnlyAndInspectLayout(t *testing.T) {
	f32Payload := encodeFloat32Slice([]float32{1.25, -2.5, 3.75, 0.5, 8.0, -0.125, 42.0, 100.5})
	bf16Payload := encodeBF16Slice([]uint16{0x3f80, 0xbf80, 0x4000, 0x4040, 0x3f00, 0xc080})

	dir := t.TempDir()

	stHeader := `{` +
		`"__metadata__":{"format":"pt","arch":"sm_121a"},` +
		`"blk.0.attn_norm.weight":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]},` +
		`"blk.0.ffn_gate.weight":{"dtype":"BF16","shape":[3,2],"data_offsets":[32,44]}` +
		`}`
	var stPayload bytes.Buffer
	stPayload.Write(f32Payload)
	stPayload.Write(bf16Payload)
	stPath := writeSyntheticSafetensors(t, dir, "weights.safetensors", stHeader, stPayload.Bytes())

	ggufSpecs := []synthTensorSpec{
		{
			name:      "blk.0.attn_norm.weight",
			dtype:     "F32",
			ggmlType:  0, // F32
			shape:     []int{2, 4},
			payload:   f32Payload,
			relOffset: 0,
		},
		{
			name:      "blk.0.ffn_gate.weight",
			dtype:     "BF16",
			ggmlType:  30, // BF16
			shape:     []int{3, 2},
			payload:   bf16Payload,
			relOffset: 32,
		},
	}
	ggufV3Path := writeSyntheticGGUF(t, dir, "weights_v3.gguf", 3, 32, ggufSpecs)
	// At alignment 64 the second tensor starts at the next multiple of 64.
	align64Specs := slices.Clone(ggufSpecs)
	align64Specs[1].relOffset = 64
	ggufV3Align64Path := writeSyntheticGGUF(t, dir, "weights_v3_64.gguf", 3, 64, align64Specs)

	tests := []struct {
		name       string
		path       string
		wantFormat Format
	}{
		{
			name:       "SafetensorsF32AndBF16",
			path:       stPath,
			wantFormat: FormatSafetensors,
		},
		{
			name:       "GGUFv3F32AndBF16Align32",
			path:       ggufV3Path,
			wantFormat: FormatGGUF,
		},
		{
			name:       "GGUFv3F32AndBF16Align64",
			path:       ggufV3Align64Path,
			wantFormat: FormatGGUF,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			inspected, err := InspectLayout(tc.path)
			if err != nil {
				t.Fatalf("InspectLayout(%s): %v", tc.path, err)
			}
			if inspected.Format != tc.wantFormat {
				t.Errorf("Format = %q, want %q", inspected.Format, tc.wantFormat)
			}
			if inspected.PageSize <= 0 {
				t.Errorf("PageSize = %d, want > 0", inspected.PageSize)
			}
			if len(inspected.Tensors) != 2 {
				t.Fatalf("len(Tensors) = %d, want 2", len(inspected.Tensors))
			}
			// Both fixtures put their first tensor at data offset 0.
			if got := inspected.Tensors[0].FileOffset; got != inspected.DataSectionOffset {
				t.Errorf("first tensor at %d, DataSectionOffset = %d", got, inspected.DataSectionOffset)
			}

			mf, err := MapReadOnly(tc.path)
			if err != nil {
				t.Fatalf("MapReadOnly(%s): %v", tc.path, err)
			}
			defer mf.Close()

			if !reflect.DeepEqual(mf.Layout(), inspected) {
				t.Errorf("mf.Layout() = %+v, want %+v", mf.Layout(), inspected)
			}

			// Verify zero-copy F32 tensor read.
			gotF32, spanF32, err := mf.TensorBytes("blk.0.attn_norm.weight")
			if err != nil {
				t.Fatalf("TensorBytes(blk.0.attn_norm.weight): %v", err)
			}
			if !bytes.Equal(gotF32, f32Payload) {
				t.Errorf("F32 payload mismatch: got %x, want %x", gotF32, f32Payload)
			}
			if spanF32.DType != "F32" || !reflect.DeepEqual(spanF32.Shape, []int{2, 4}) || spanF32.ByteLen != 32 {
				t.Errorf("unexpected F32 span: %+v", spanF32)
			}
			if spanF32.PageAlignedOffset+spanF32.PageHeadPad != spanF32.FileOffset {
				t.Errorf("page alignment invariant violated: %d + %d != %d",
					spanF32.PageAlignedOffset, spanF32.PageHeadPad, spanF32.FileOffset)
			}
			if spanF32.PageAlignedOffset%int64(inspected.PageSize) != 0 {
				t.Errorf("PageAlignedOffset %d not divisible by page size %d",
					spanF32.PageAlignedOffset, inspected.PageSize)
			}

			// Verify repeated calls alias the same underlying mmap address (zero-copy).
			gotF32Again, _, err := mf.TensorBytes("blk.0.attn_norm.weight")
			if err != nil {
				t.Fatalf("second TensorBytes: %v", err)
			}
			if unsafe.SliceData(gotF32) != unsafe.SliceData(gotF32Again) {
				t.Errorf("TensorBytes did not return zero-copy alias to mapped region")
			}

			// Verify zero-copy BF16 tensor read.
			gotBF16, spanBF16, err := mf.TensorBytes("blk.0.ffn_gate.weight")
			if err != nil {
				t.Fatalf("TensorBytes(blk.0.ffn_gate.weight): %v", err)
			}
			if !bytes.Equal(gotBF16, bf16Payload) {
				t.Errorf("BF16 payload mismatch: got %x, want %x", gotBF16, bf16Payload)
			}
			if spanBF16.DType != "BF16" || !reflect.DeepEqual(spanBF16.Shape, []int{3, 2}) || spanBF16.ByteLen != 12 {
				t.Errorf("unexpected BF16 span: %+v", spanBF16)
			}

			// Verify unbound DevicePtr returns cudaerrors.ErrHardwarePending.
			if _, err := mf.DevicePtr("blk.0.attn_norm.weight"); !errors.Is(err, cudaerrors.ErrHardwarePending) {
				t.Errorf("unbound DevicePtr error = %v, want %v", err, cudaerrors.ErrHardwarePending)
			}

			// Verify BindDevice flag validation and bound DevicePtr resolution.
			if err := mf.BindDevice(0x7f0000000000, MemHostRegisterDeviceMap); !errors.Is(err, cudaerrors.ErrUnsupported) {
				t.Errorf("BindDevice without READ_ONLY error = %v, want %v", err, cudaerrors.ErrUnsupported)
			}
			baseDev := uint64(inspected.PageSize) * 0x10000
			if err := mf.BindDevice(baseDev, MemHostRegisterDeviceMap|MemHostRegisterReadOnly); err != nil {
				t.Fatalf("BindDevice: %v", err)
			}
			devPtr, err := mf.DevicePtr("blk.0.ffn_gate.weight")
			if err != nil {
				t.Fatalf("bound DevicePtr: %v", err)
			}
			wantDevPtr := baseDev + uint64(spanBF16.FileOffset)
			if devPtr != wantDevPtr {
				t.Errorf("DevicePtr = 0x%x, want 0x%x", devPtr, wantDevPtr)
			}

			// Verify Close is idempotent, releases the mapping, and prevents
			// post-close reads.
			fm := mf.fm
			if err := mf.Close(); err != nil {
				t.Fatalf("first Close: %v", err)
			}
			if err := mf.Close(); err != nil {
				t.Fatalf("second Close: %v", err)
			}
			if fm.Len() != 0 {
				t.Errorf("Close left the file mapped")
			}
			if _, _, err := mf.TensorBytes("blk.0.attn_norm.weight"); err == nil {
				t.Errorf("TensorBytes after Close succeeded, want error")
			}
			if _, err := mf.DevicePtr("blk.0.attn_norm.weight"); err == nil {
				t.Errorf("DevicePtr after Close succeeded, want error")
			}
		})
	}
}

func TestInspectLayoutRejectionCases(t *testing.T) {
	dir := t.TempDir()

	unknownPath := filepath.Join(dir, "unknown.model")
	if err := os.WriteFile(unknownPath, []byte("NOT_A_VALID_MODEL_HEADER_1234567890"), 0o600); err != nil {
		t.Fatal(err)
	}

	ggufV1Path := writeSyntheticGGUF(t, dir, "v1.gguf", 1, 32, nil)

	truncSTPath := filepath.Join(dir, "trunc.safetensors")
	var truncST bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], 256)
	truncST.Write(lenBuf[:])
	truncST.WriteString(`{"w":{"dtype":"F32"`)
	if err := os.WriteFile(truncSTPath, truncST.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}

	oobSTPath := writeSyntheticSafetensors(t, dir, "oob.safetensors",
		`{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}`,
		[]byte{1, 2, 3, 4}, // only 4 bytes instead of 16
	)

	badDTypeSTPath := writeSyntheticSafetensors(t, dir, "baddtype.safetensors",
		`{"w":{"dtype":"FP128_CUSTOM","shape":[1],"data_offsets":[0,16]}}`,
		make([]byte, 16),
	)

	// cudammap reads safetensors headers with nvidia/x/safetensors, which
	// accepts only what safetensors.torch.load_file accepts.
	overlapSTPath := writeSyntheticSafetensors(t, dir, "overlap.safetensors",
		`{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}`,
		make([]byte, 8),
	)
	gapSTPath := writeSyntheticSafetensors(t, dir, "gap.safetensors",
		`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}`,
		make([]byte, 12),
	)
	trailingSTPath := writeSyntheticSafetensors(t, dir, "trailing.safetensors",
		`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`,
		make([]byte, 8),
	)
	duplicateSTPath := writeSyntheticSafetensors(t, dir, "duplicate.safetensors",
		`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}`,
		make([]byte, 8),
	)
	lowerSTPath := writeSyntheticSafetensors(t, dir, "lower.safetensors",
		`{"a":{"dtype":"f32","shape":[1],"data_offsets":[0,4]}}`,
		make([]byte, 4),
	)

	truncGGUFPath := filepath.Join(dir, "trunc.gguf")
	if err := os.WriteFile(truncGGUFPath, []byte("GGUF\x03\x00\x00\x00\x01\x00"), 0o600); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name            string
		path            string
		wantUnsupported bool
	}{
		{
			name:            "UnknownMagicFormat",
			path:            unknownPath,
			wantUnsupported: true,
		},
		{
			name:            "UnsupportedGGUFVersion1",
			path:            ggufV1Path,
			wantUnsupported: true,
		},
		{
			name:            "UnsupportedSafetensorsDType",
			path:            badDTypeSTPath,
			wantUnsupported: true,
		},
		{
			name:            "TruncatedSafetensorsHeader",
			path:            truncSTPath,
			wantUnsupported: false,
		},
		{
			name:            "OutOfBoundsSafetensorsPayload",
			path:            oobSTPath,
			wantUnsupported: false,
		},
		{name: "OverlappingSafetensorsTensors", path: overlapSTPath},
		{name: "SafetensorsGap", path: gapSTPath},
		{name: "SafetensorsTrailingBytes", path: trailingSTPath},
		{name: "DuplicateSafetensorsTensor", path: duplicateSTPath},
		{name: "LowercaseSafetensorsDType", path: lowerSTPath, wantUnsupported: true},
		{
			name:            "TruncatedGGUFHeader",
			path:            truncGGUFPath,
			wantUnsupported: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := InspectLayout(tc.path)
			if err == nil {
				t.Fatalf("InspectLayout(%s) succeeded, want error", tc.path)
			}
			if errors.Is(err, cudaerrors.ErrUnsupported) != tc.wantUnsupported {
				t.Errorf("InspectLayout(%s) error = %v, wrapping %v is %v, want %v",
					tc.path, err, cudaerrors.ErrUnsupported, !tc.wantUnsupported, tc.wantUnsupported)
			}
			if _, mapErr := MapReadOnly(tc.path); mapErr == nil {
				t.Fatalf("MapReadOnly(%s) succeeded, want error", tc.path)
			}
		})
	}
}

func TestRegistrationFlags(t *testing.T) {
	coherent := map[driver.DeviceAttribute]int{
		driver.DevAttrUnifiedAddressing:                      1,
		driver.DevAttrCanMapHostMemory:                       1,
		driver.DevAttrHostRegisterSupported:                  1,
		driver.DevAttrIntegrated:                             0,
		driver.DevAttrPageableMemoryAccessUsesHostPageTables: 1,
		driver.DevAttrReadOnlyHostRegisterSupported:          1,
	}
	with := func(changes map[driver.DeviceAttribute]int) map[driver.DeviceAttribute]int {
		m := make(map[driver.DeviceAttribute]int, len(coherent))
		for k, v := range coherent {
			m[k] = v
		}
		for k, v := range changes {
			m[k] = v
		}
		return m
	}
	for _, tt := range []struct {
		name      string
		attrs     map[driver.DeviceAttribute]int
		want      uint32
		wantUnsup bool
	}{
		{name: "host page tables", attrs: coherent, want: MemHostRegisterDeviceMap | MemHostRegisterReadOnly},
		{name: "host page tables without read-only flag", attrs: with(map[driver.DeviceAttribute]int{driver.DevAttrReadOnlyHostRegisterSupported: 0}), want: MemHostRegisterDeviceMap},
		{name: "integrated", attrs: with(map[driver.DeviceAttribute]int{driver.DevAttrIntegrated: 1, driver.DevAttrPageableMemoryAccessUsesHostPageTables: 0}), want: MemHostRegisterDeviceMap | MemHostRegisterReadOnly},
		{name: "integrated without read-only flag", attrs: with(map[driver.DeviceAttribute]int{driver.DevAttrIntegrated: 1, driver.DevAttrPageableMemoryAccessUsesHostPageTables: 0, driver.DevAttrReadOnlyHostRegisterSupported: 0}), wantUnsup: true},
		{name: "discrete pcie", attrs: with(map[driver.DeviceAttribute]int{driver.DevAttrPageableMemoryAccessUsesHostPageTables: 0}), wantUnsup: true},
		{name: "no unified addressing", attrs: with(map[driver.DeviceAttribute]int{driver.DevAttrUnifiedAddressing: 0}), wantUnsup: true},
		{name: "cannot map host memory", attrs: with(map[driver.DeviceAttribute]int{driver.DevAttrCanMapHostMemory: 0}), wantUnsup: true},
		{name: "no host register", attrs: with(map[driver.DeviceAttribute]int{driver.DevAttrHostRegisterSupported: 0}), wantUnsup: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := registrationFlags(func(a driver.DeviceAttribute) (int, error) {
				v, ok := tt.attrs[a]
				if !ok {
					t.Fatalf("unexpected attribute query %v", a)
				}
				return v, nil
			})
			if tt.wantUnsup {
				if !errors.Is(err, cudaerrors.ErrUnsupported) {
					t.Fatalf("flags = %#x, err = %v, want ErrUnsupported", got, err)
				}
				return
			}
			if err != nil || got != tt.want {
				t.Fatalf("flags = %#x, err = %v, want %#x", got, err, tt.want)
			}
		})
	}
	queryErr := errors.New("query failed")
	if _, err := registrationFlags(func(driver.DeviceAttribute) (int, error) { return 0, queryErr }); !errors.Is(err, queryErr) {
		t.Fatalf("query error = %v, want %v", err, queryErr)
	}
}

func TestDeviceSliceRequiresRegistration(t *testing.T) {
	dir := t.TempDir()
	path := writeSyntheticSafetensors(t, dir, "w.safetensors",
		`{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}`, encodeBF16Slice([]uint16{1, 2}))
	mf, err := MapReadOnly(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := mf.DeviceSlice("w"); !errors.Is(err, cudaerrors.ErrHardwarePending) {
		t.Fatalf("unregistered DeviceSlice err = %v, want ErrHardwarePending", err)
	}
	if err := mf.Register(nil); err == nil {
		t.Fatal("Register(nil) succeeded")
	}
	if err := mf.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := mf.DeviceSlice("w"); err == nil {
		t.Fatal("DeviceSlice after Close succeeded")
	}
}

func TestMapReadOnlyReportsAsInspectLayout(t *testing.T) {
	dir := t.TempDir()
	empty := filepath.Join(dir, "empty.safetensors")
	if err := os.WriteFile(empty, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{dir, empty} {
		_, ierr := InspectLayout(path)
		_, merr := MapReadOnly(path)
		if ierr == nil || merr == nil || ierr.Error() != merr.Error() {
			t.Errorf("%s: MapReadOnly error %v, InspectLayout error %v", path, merr, ierr)
		}
	}
	if _, err := MapReadOnly(dir); !errors.Is(err, cudaerrors.ErrUnsupported) {
		t.Errorf("MapReadOnly(directory) = %v, want %v", err, cudaerrors.ErrUnsupported)
	}
}

func TestInspectLayoutOrdersZeroLengthTensorsByName(t *testing.T) {
	path := writeSyntheticSafetensors(t, t.TempDir(), "zero.safetensors",
		`{"z":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`,
		make([]byte, 4),
	)
	layout, err := InspectLayout(path)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, s := range layout.Tensors {
		names = append(names, s.Name)
	}
	if want := []string{"a", "w", "z"}; !reflect.DeepEqual(names, want) {
		t.Errorf("tensor order %v, want %v", names, want)
	}
}

// TestInspectLayoutRejectsGGUFVersions checks that a GGUF file of any
// version but 3, version 2 included, is refused with gguf.ErrVersion.
func TestInspectLayoutRejectsGGUFVersions(t *testing.T) {
	dir := t.TempDir()
	specs := []synthTensorSpec{{name: "w", ggmlType: 0, shape: []int{8}, payload: make([]byte, 32)}}
	for _, v := range []uint32{1, 2, 4} {
		path := writeSyntheticGGUF(t, dir, fmt.Sprintf("v%d.gguf", v), v, 32, specs)
		for _, f := range []func(string) error{
			func(p string) error { _, err := InspectLayout(p); return err },
			func(p string) error { _, err := MapReadOnly(p); return err },
		} {
			err := f(path)
			if !errors.Is(err, gguf.ErrVersion) || !errors.Is(err, cudaerrors.ErrUnsupported) {
				t.Errorf("version %d: error %v, want gguf.ErrVersion and cudaerrors.ErrUnsupported", v, err)
			}
		}
	}
	// The control: the same file at version 3 is accepted.
	path := writeSyntheticGGUF(t, dir, "v3.gguf", 3, 32, specs)
	layout, err := InspectLayout(path)
	if err != nil {
		t.Fatal(err)
	}
	if s := layout.Tensors[0]; s.DType != "F32" || s.ByteLen != 32 || s.FileOffset != layout.DataSectionOffset {
		t.Errorf("version 3 span %+v", s)
	}
}

// TestInspectLayoutRejectsGGUFLayout checks rejections cudammap's former GGUF
// reader did not make: overlapping, out-of-order and misaligned tensors.
func TestInspectLayoutRejectsGGUFLayout(t *testing.T) {
	f32 := func(name string, off int64) synthTensorSpec {
		return synthTensorSpec{name: name, ggmlType: 0, shape: []int{8}, payload: make([]byte, 32), relOffset: off}
	}
	tests := []struct {
		name  string
		specs []synthTensorSpec
	}{
		{"overlap", []synthTensorSpec{f32("a", 0), f32("b", 0)}},
		{"out of order", []synthTensorSpec{f32("a", 32), f32("b", 0)}},
		{"misaligned", []synthTensorSpec{f32("a", 0), f32("b", 40)}},
		{"gap", []synthTensorSpec{f32("a", 0), f32("b", 64)}},
	}
	dir := t.TempDir()
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := writeSyntheticGGUF(t, dir, strings.ReplaceAll(tt.name, " ", "_")+".gguf", 3, 32, tt.specs)
			_, err := InspectLayout(path)
			if !errors.Is(err, gguf.ErrInvalid) {
				t.Fatalf("InspectLayout error = %v, want gguf.ErrInvalid", err)
			}
		})
	}
}
