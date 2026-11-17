package plan

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

type emuBuf struct {
	name  string
	ctype string
	data  []byte
}

func runEmu(t *testing.T, src, launch string, bufs ...emuBuf) map[string][]byte {
	t.Helper()
	res, err := runEmuErr(t, src, launch, bufs...)
	if err != nil {
		t.Fatalf("emulated kernel: %v\n--- source ---\n%s", err, numbered(cudalower.Prelude+src))
	}
	return res
}

func runEmuErr(t *testing.T, src, launch string, bufs ...emuBuf) (map[string][]byte, error) {
	t.Helper()
	cbufs := make([]cudahostemu.Buffer, len(bufs))
	for i, b := range bufs {
		cbufs[i] = cudahostemu.Buffer{Name: b.name, CType: b.ctype, Data: b.data}
	}
	res, err := cudahostemu.Run(t.Context(), t.TempDir(), cudahostemu.Program{
		Source:  cudalower.Prelude + src,
		Launch:  launch,
		Buffers: cbufs,
		Flags:   strings.Fields(os.Getenv("EG_EMU_FLAGS")),
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler; emulated kernel not run")
	}
	return res, err
}

func numbered(s string) string {
	var b strings.Builder
	for i, line := range strings.Split(s, "\n") {
		fmt.Fprintf(&b, "%4d %s\n", i+1, line)
	}
	return b.String()
}

func bytesI32(b []byte) []int32 {
	v := make([]int32, len(b)/4)
	for i := range v {
		v[i] = int32(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func u32Bytes(v []uint32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], x)
	}
	return b
}

func bytesU32(b []byte) []uint32 {
	v := make([]uint32, len(b)/4)
	for i := range v {
		v[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return v
}

func poison(n int) []byte { return bytes.Repeat([]byte{0xff}, n) }

func floatLiteral(v float32) string {
	s := strconv.FormatFloat(float64(v), 'g', -1, 32)
	if !strings.ContainsAny(s, ".eE") {
		s += ".0"
	}
	return s + "f"
}
