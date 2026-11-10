package tileirlower

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
)

// requiredBlock returns the block dimensions that the kernel called name
// in cubin requires (EIATTR_REQNTID). tileiras fixes the block size of
// every kernel it assembles; a CUBIN without the attribute is an error,
// not a guess.
func requiredBlock(cubin []byte, name string) ([3]uint32, error) {
	infos, err := cudaoccupancy.ReadKernelInfoBytes(cubin)
	if err != nil {
		return [3]uint32{}, fmt.Errorf("read cubin: %w", err)
	}
	for _, k := range infos {
		if k.Name != name {
			continue
		}
		r := k.ReqNTID
		if r[0] <= 0 || r[1] <= 0 || r[2] <= 0 {
			return [3]uint32{}, fmt.Errorf("kernel %s has no EIATTR_REQNTID (got %v)", name, r)
		}
		return [3]uint32{uint32(r[0]), uint32(r[1]), uint32(r[2])}, nil
	}
	return [3]uint32{}, fmt.Errorf("cubin has no kernel %s", name)
}

// tileBlock is the block a Tile IR kernel is launched with.
func tileBlock(req [3]uint32) [3]uint32 { return req }

// checkBlock reports an error if a launch with block would not match the
// kernel's required block req; the driver refuses such a launch.
func checkBlock(req, block [3]uint32) error {
	if block != req {
		return fmt.Errorf("launch block %v, kernel requires %v (EIATTR_REQNTID)", block, req)
	}
	return nil
}

// The .nv.info.<kernel> sections of the CUBINs tileiras 13.5.37
// (--gpu-name=sm_121 --opt-level=3) wrote on the GB10 for TestWriteBytecode's
// mm_decode_2048_loop and mm_decode_2048_unrolled; cuobjdump -elf reports
// EIATTR_REQNTID 0x100 1 1 and 0x80 1 1.
const (
	loopNVInfo = "" +
		"0466040007000000043704008700000004170c00000000000200100000f42100" +
		"04170c00000000000100080000f4210004170c00000000000000000000f42100" +
		"03500000031bff00024c0200035f01010431080090050000a008000004291000" +
		"ffffffffffffffffffffffffffffffff04281000700500002006000020090000" +
		"a0090000024a000004401800a006000003010000ffffffff600f000003010000" +
		"ffffffff0439d001d0000000ff0000000038000000010600e0000000ff000000" +
		"0838000000010600f0000000ff000000103800000001060000010000ff000000" +
		"183800000001060010010000ff0000003838000000010600d0040000ff000000" +
		"083800000a01080050050000ff000000203800000801080000060000ff000000" +
		"2038000000010800a0060000ff0000002038000007010800e0060000ff000000" +
		"203800000a01080020070000ff000000003800000101080070070000ff000000" +
		"183800000a01080010090000ff000000283800000801080060090000ff000000" +
		"2838000000010800600f0000ff0000002838000007010800a00f0000ff000000" +
		"283800000a010800d00f0000ff00000010380000010108007010000008000000" +
		"383800000a01ff002013000096000000003800000a01ff008015000096000000" +
		"083800000101ff009015000096000000103800000a01ff00f025000096000000" +
		"183800000101ff00a02a0000ff0000003838000001010600d02a00000b000000" +
		"083800000a01ff00302b00000a000000203800000a01ff00902b00000f000000" +
		"183800000a01ff00f02b00000a000000283800000a01ff00402c000008000000" +
		"383800000a01ff00902c000096000000103800000a01ff000338ffff041c0800" +
		"f0110000b02a000004100c00000100000100000001000000041e040000000000" +
		"03191800040a08000f000000800318000436040000000000036b0100026d0000"

	unrolledNVInfo = "" +
		"0466040007000000043704008700000004170c00000000000200100000f42100" +
		"04170c00000000000100080000f4210004170c00000000000000000000f42100" +
		"03500000031bff00024c01000455c00001000000c004000001000000e0070000" +
		"01000000900d000001000000300f000001000000101000000100000000df0000" +
		"01000000600d010001000000800d010001000000b00d010001000000d00d0100" +
		"01000000e01d020001000000001e020001000000201e020001000000401e0200" +
		"01000000a02e030001000000002f030001000000302f030001000000502f0300" +
		"01000000e03d040001000000103e040001000000303e040001000000503e0400" +
		"01000000303f04000100000080350500035f0101024a0000041c0800c07d0700" +
		"107e070004100c0080000000010000000100000003191800040a08000f000000" +
		"800318000436040000000000036b0100026d0000"
)

// TestLaunchBlock checks, without a GPU, that the native tests launch each
// tileiras kernel with the block its CUBIN requires, and that a kernel
// without EIATTR_REQNTID is refused.
func TestLaunchBlock(t *testing.T) {
	tests := []struct {
		name, nvinfo string
		want         [3]uint32
	}{
		{"mm_decode_2048_loop", loopNVInfo, [3]uint32{256, 1, 1}},
		{"mm_decode_2048_unrolled", unrolledNVInfo, [3]uint32{128, 1, 1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sec, err := hex.DecodeString(tt.nvinfo)
			if err != nil {
				t.Fatal(err)
			}
			req, err := requiredBlock(minimalCubin(".nv.info."+tt.name, sec), tt.name)
			if err != nil {
				t.Fatal(err)
			}
			if req != tt.want {
				t.Fatalf("requiredBlock = %v, want %v", req, tt.want)
			}
			if err := checkBlock(req, tileBlock(req)); err != nil {
				t.Fatal(err)
			}
			// The launch the native tests used before: one thread.
			if checkBlock(req, [3]uint32{1, 1, 1}) == nil {
				t.Fatal("checkBlock accepts Block(1, 1, 1)")
			}
		})
	}
	t.Run("no REQNTID", func(t *testing.T) {
		// EIATTR_MAXREG_COUNT (HVAL 0x00ff) only.
		cubin := minimalCubin(".nv.info.k", []byte{0x03, 0x1b, 0xff, 0x00})
		if _, err := requiredBlock(cubin, "k"); err == nil {
			t.Fatal("requiredBlock guessed a block for a kernel without EIATTR_REQNTID")
		}
	})
}

// minimalCubin returns a 64-bit little-endian EM_CUDA ELF holding one
// section, name, with data, and a section-name string table.
func minimalCubin(name string, data []byte) []byte {
	shstr := append(append([]byte{0}, ".shstrtab\x00"...), name+"\x00"...)
	var b bytes.Buffer
	b.Write(make([]byte, 64)) // ELF header, filled below
	shstrOff := b.Len()
	b.Write(shstr)
	dataOff := b.Len()
	b.Write(data)
	for b.Len()%8 != 0 {
		b.WriteByte(0)
	}
	shoff := b.Len()
	sh := func(nameOff, typ uint32, off, size int) {
		var h [64]byte
		binary.LittleEndian.PutUint32(h[0:], nameOff)
		binary.LittleEndian.PutUint32(h[4:], typ)
		binary.LittleEndian.PutUint64(h[24:], uint64(off))
		binary.LittleEndian.PutUint64(h[32:], uint64(size))
		binary.LittleEndian.PutUint64(h[48:], 1)
		b.Write(h[:])
	}
	sh(0, 0, 0, 0)
	sh(1, 3, shstrOff, len(shstr)) // SHT_STRTAB
	sh(11, 1, dataOff, len(data))  // SHT_PROGBITS
	out := b.Bytes()
	copy(out, "\x7fELF\x02\x01\x01")
	binary.LittleEndian.PutUint16(out[16:], 1)   // ET_REL
	binary.LittleEndian.PutUint16(out[18:], 190) // EM_CUDA
	binary.LittleEndian.PutUint32(out[20:], 1)   // EV_CURRENT
	binary.LittleEndian.PutUint64(out[40:], uint64(shoff))
	binary.LittleEndian.PutUint16(out[52:], 64) // e_ehsize
	binary.LittleEndian.PutUint16(out[58:], 64) // e_shentsize
	binary.LittleEndian.PutUint16(out[60:], 3)  // e_shnum
	binary.LittleEndian.PutUint16(out[62:], 1)  // e_shstrndx
	return out
}
