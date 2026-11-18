package elf

import (
	"bytes"
	"encoding/binary"
	"errors"
	"testing"
)

func buildTestFatbinEntry(kind FatbinKind, sm uint32, ehsize int, flags uint64, payload []byte, compressed bool) []byte {
	if ehsize < fatbinEntrySize {
		ehsize = fatbinEntrySize
	}
	h := make([]byte, ehsize)
	binary.LittleEndian.PutUint16(h[0:], uint16(kind))
	binary.LittleEndian.PutUint16(h[2:], 0x0101)
	binary.LittleEndian.PutUint32(h[4:], uint32(ehsize))
	binary.LittleEndian.PutUint64(h[8:], uint64(len(payload)))
	if compressed {
		binary.LittleEndian.PutUint32(h[16:], uint32(len(payload)))
		binary.LittleEndian.PutUint64(h[56:], uint64(len(payload)*2))
	}
	binary.LittleEndian.PutUint16(h[24:], 8)
	binary.LittleEndian.PutUint16(h[26:], 1)
	binary.LittleEndian.PutUint32(h[28:], sm)
	binary.LittleEndian.PutUint64(h[40:], flags)
	return append(h, payload...)
}

func buildTestFatbinContainer(entries ...[]byte) []byte {
	var body bytes.Buffer
	for _, e := range entries {
		body.Write(e)
	}
	var ch [fatbinHeaderSize]byte
	binary.LittleEndian.PutUint32(ch[0:], FatbinMagic)
	binary.LittleEndian.PutUint16(ch[4:], 1)
	binary.LittleEndian.PutUint16(ch[6:], fatbinHeaderSize)
	binary.LittleEndian.PutUint64(ch[8:], uint64(body.Len()))
	return append(ch[:], body.Bytes()...)
}

func TestWrapAndUnwrapCubinFatbin(t *testing.T) {
	req121 := readHexCubin(t, "testdata/cuobjdump/reqntid_sm121a.cubin.hex")

	if IsFatbin(req121) {
		t.Fatal("IsFatbin(raw cubin) = true, want false")
	}

	fb, err := WrapCubinFatbin(req121, true)
	if err != nil {
		t.Fatalf("WrapCubinFatbin: %v", err)
	}
	if !IsFatbin(fb) {
		t.Fatal("IsFatbin(wrapped) = false, want true")
	}

	entries, err := UnwrapFatbin(fb)
	if err != nil {
		t.Fatalf("UnwrapFatbin: %v", err)
	}
	if len(entries) != 1 {
		t.Fatalf("len(entries) = %d, want 1", len(entries))
	}
	e := entries[0]
	if e.Kind != FatbinKindCUBIN || e.Arch != 121 || !e.ArchSpecific || e.Compressed {
		t.Fatalf("unexpected entry metadata: %+v", e)
	}
	if !bytes.Equal(e.Data, req121) {
		t.Fatal("unwrapped cubin bytes do not match original")
	}

	cubins, err := UnwrapCubins(fb)
	if err != nil || len(cubins) != 1 {
		t.Fatalf("UnwrapCubins = %d, %v; want 1", len(cubins), err)
	}
}

func TestRewrapFatbinMultiContainer(t *testing.T) {
	req121 := readHexCubin(t, "testdata/cuobjdump/reqntid_sm121a.cubin.hex")
	req90 := readHexCubin(t, "testdata/cuobjdump/reqntid_sm90a.cubin.hex")
	ptx := []byte(".version 9.0\n.target sm_121a\n\x00")

	c1 := buildTestFatbinContainer(
		buildTestFatbinEntry(FatbinKindPTX, 121, 80, fatbinFlagArchSpecific, ptx, false),
		buildTestFatbinEntry(FatbinKindCUBIN, 121, 112, fatbinFlagArchSpecific|0x11, req121, false),
	)
	c2 := buildTestFatbinContainer(
		buildTestFatbinEntry(FatbinKindCUBIN, 90, 64, fatbinFlagArchSpecific, req90, false),
	)
	orig := append(c1, c2...)

	// Simulate patching only the sm_121a cubin with a 32-byte appended code cave.
	rewrapped, err := RewrapFatbin(orig, func(e FatbinEntry) ([]byte, error) {
		if e.Kind != FatbinKindCUBIN || e.Arch != 121 {
			return nil, nil
		}
		patched := append(bytes.Clone(e.Data), make([]byte, 32)...)
		return patched, nil
	})
	if err != nil {
		t.Fatalf("RewrapFatbin: %v", err)
	}

	entries, err := UnwrapFatbin(rewrapped)
	if err != nil {
		t.Fatalf("UnwrapFatbin(rewrapped): %v", err)
	}
	if len(entries) != 3 {
		t.Fatalf("len(entries) = %d, want 3", len(entries))
	}
	if entries[0].Kind != FatbinKindPTX || !bytes.Equal(entries[0].Data, ptx) {
		t.Error("PTX entry was not preserved verbatim")
	}
	if entries[1].ContainerIndex != 0 || len(entries[1].Data) != len(req121)+32 || len(entries[1].Header) != 112 {
		t.Errorf("patched cubin entry unexpected: container=%d dataLen=%d hdrLen=%d", entries[1].ContainerIndex, len(entries[1].Data), len(entries[1].Header))
	}
	if entries[2].ContainerIndex != 1 || entries[2].Arch != 90 || !bytes.Equal(entries[2].Data, req90) {
		t.Error("second container cubin entry was not preserved verbatim")
	}
}

func TestPatchFatbinCubins(t *testing.T) {
	req121 := readHexCubin(t, "testdata/cuobjdump/reqntid_sm121a.cubin.hex")
	fb, err := WrapCubinFatbin(req121, true)
	if err != nil {
		t.Fatal(err)
	}

	// Reject mode fails with ErrStaleCapmerc.
	_, err = PatchFatbinCubins(fb, CapmercReject, nil)
	if !errors.Is(err, ErrStaleCapmerc) {
		t.Fatalf("PatchFatbinCubins(Reject): err = %v, want ErrStaleCapmerc", err)
	}

	// Strip mode strips .nv.capmerc.*, invokes patch, and re-wraps.
	var called int
	patchedFB, err := PatchFatbinCubins(fb, CapmercStrip, func(e FatbinEntry, cubin []byte) ([]byte, error) {
		called++
		if secs, err := DetectCapmerc(bytes.NewReader(cubin)); err != nil || len(secs) != 0 {
			t.Fatalf("patch callback saw capmerc sections: %+v, %v", secs, err)
		}
		return cubin, nil
	})
	if err != nil {
		t.Fatalf("PatchFatbinCubins(Strip): %v", err)
	}
	if called != 1 {
		t.Fatalf("patch callback called %d times, want 1", called)
	}
	cubins, err := UnwrapCubins(patchedFB)
	if err != nil || len(cubins) != 1 {
		t.Fatalf("UnwrapCubins(patchedFB) = %d, %v", len(cubins), err)
	}
	if secs, err := DetectCapmerc(bytes.NewReader(cubins[0].Data)); err != nil || len(secs) != 0 {
		t.Fatalf("patched fatbin cubin still has capmerc: %+v, %v", secs, err)
	}

	// Raw cubin input (non-fatbin) works directly.
	patchedRaw, err := PatchFatbinCubins(req121, CapmercStrip, nil)
	if err != nil {
		t.Fatalf("PatchFatbinCubins(raw cubin): %v", err)
	}
	if IsFatbin(patchedRaw) {
		t.Fatal("PatchFatbinCubins(raw cubin) wrapped output as fatbin")
	}
	if secs, err := DetectCapmerc(bytes.NewReader(patchedRaw)); err != nil || len(secs) != 0 {
		t.Fatalf("raw cubin still has capmerc: %+v, %v", secs, err)
	}
}

func TestFatbinErrors(t *testing.T) {
	if _, err := UnwrapFatbin([]byte("ELF")); !errors.Is(err, ErrNotFatbin) {
		t.Errorf("UnwrapFatbin(non-fatbin): err = %v, want ErrNotFatbin", err)
	}

	compressed := buildTestFatbinContainer(
		buildTestFatbinEntry(FatbinKindCUBIN, 121, 64, fatbinFlagCompressZstd, []byte{1, 2, 3, 4}, true),
	)
	if _, err := UnwrapCubins(compressed); !errors.Is(err, ErrCompressedFatbinEntry) {
		t.Errorf("UnwrapCubins(compressed): err = %v, want ErrCompressedFatbinEntry", err)
	}
	if _, err := PatchFatbinCubins(compressed, CapmercStrip, nil); !errors.Is(err, ErrCompressedFatbinEntry) {
		t.Errorf("PatchFatbinCubins(compressed): err = %v, want ErrCompressedFatbinEntry", err)
	}

	// Truncated container header.
	var short [8]byte
	binary.LittleEndian.PutUint32(short[:], FatbinMagic)
	if _, err := UnwrapFatbin(short[:]); err == nil {
		t.Error("UnwrapFatbin(short header) = nil, want error")
	}

	// Container overruns data.
	overrun := buildTestFatbinContainer()
	binary.LittleEndian.PutUint64(overrun[8:], 999)
	if _, err := UnwrapFatbin(overrun); err == nil {
		t.Error("UnwrapFatbin(overrun) = nil, want error")
	}

	// Empty container (0 entries).
	empty := buildTestFatbinContainer()
	if _, err := UnwrapFatbin(empty); err == nil {
		t.Error("UnwrapFatbin(empty) = nil, want error")
	}

	// FatbinKind.String
	if FatbinKindPTX.String() != "PTX" || FatbinKindCUBIN.String() != "CUBIN" || FatbinKind(99).String() != "kind(99)" {
		t.Errorf("unexpected FatbinKind.String values")
	}
}
