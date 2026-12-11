package hostemu

import (
	"bytes"
	"context"
	"embed"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// Header names, as written by WriteHeaders.
const (
	Header     = "cudahostemu.h" // the emulator
	SGLangMock = "sgl_mock.h"    // SGLang and tvm-ffi host mock; includes Header
	UMMA       = "umma.h"        // tcgen05 descriptor-level MMA and TMEM; include after Header
	UMMAArith  = "umma_arith.h"  // pure-integer tcgen05 UMMA scalar reference arithmetic; included by UMMA
	MBarSem    = "mbarsem.h"     // mbarrier ordering qualifiers; Run includes it after Header
)

//go:embed cudahostemu.h sgl_mock.h umma.h umma_arith.h mbarsem.h
var headers embed.FS

// Source returns the text of the named header.
func Source(name string) ([]byte, error) {
	return headers.ReadFile(name)
}

// WriteHeaders writes every header into dir, which must exist.
func WriteHeaders(dir string) error {
	for _, name := range []string{Header, SGLangMock, UMMA, UMMAArith, MBarSem} {
		b, err := headers.ReadFile(name)
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			return err
		}
	}
	return nil
}

// ErrNoCompiler is returned when no C++20 compiler is found.
var ErrNoCompiler = errors.New("cudahostemu: no C++ compiler (set CXX or install clang++)")

// ErrCompile reports that compiling the host-emulated C++ program failed.
var ErrCompile = errors.New("compile")

// ErrDeviceFault reports that executing the host-emulated C++ program failed.
var ErrDeviceFault = errors.New("run")

// Compiler returns the C++ compiler to use: $CXX if set, else the first of
// clang++, g++ and c++ on PATH.
func Compiler() (string, error) {
	if cxx := os.Getenv("CXX"); cxx != "" {
		return exec.LookPath(cxx)
	}
	for _, name := range []string{"clang++", "g++", "c++"} {
		if p, err := exec.LookPath(name); err == nil {
			return p, nil
		}
	}
	return "", ErrNoCompiler
}

// CompilerFamily reports which compiler cxx is, from its --version
// banner: "clang" or "gcc", or "" for neither. Flags outside the common
// set, such as clang's -mllvm or -include-pch, depend on it.
func CompilerFamily(cxx string) (string, error) {
	out, err := exec.Command(cxx, "--version").Output()
	if err != nil {
		return "", fmt.Errorf("compiler family of %s: %w", cxx, err)
	}
	switch s := string(out); {
	case strings.Contains(s, "clang"):
		return "clang", nil
	case strings.Contains(s, "Free Software Foundation"):
		return "gcc", nil
	}
	return "", nil
}

// A Buffer is one kernel buffer. Run binds it in main as a pointer named
// Name of type CType*, initialized with Data, and returns its final
// contents, len(Data) bytes.
type Buffer struct {
	Name  string
	CType string // element type, such as "float" or "uint16_t"
	Data  []byte
}

// Poison returns n bytes of 0xff, NaN in every float format the header
// handles. Passing outputs in poisoned shows an element a kernel never
// writes.
func Poison(n int) []byte { return bytes.Repeat([]byte{0xff}, n) }

// StatusCheck is the C++ that main runs after the launch of a [Program]
// with CheckStatus set. A program of another runner that builds its own
// main may include it too.
const StatusCheck = "    if (cudaError_t cudahostemu_e = cudaPeekAtLastError(); cudahostemu_e != cudaSuccess) {\n" +
	"        std::fprintf(stderr, \"cudahostemu: launch left status %d\\n\", (int)cudahostemu_e);\n" +
	"        return 1;\n    }\n"

// A Program is kernel source and the statement that launches it.
//
// Source may declare dynamic shared memory as CUDA does, with
// "extern __shared__ T name[];": Run passes it through
// [RewriteExternShared]. The region's size in bytes is the third argument
// of eg_emu_launch in Launch, as it is the third launch parameter of
// kernel<<<grid, block, bytes>>>.
type Program struct {
	Source  string   // kernels and launchers, compiled after the headers
	Launch  string   // C++ statements run in main once buffers are bound
	Buffers []Buffer // in the order they are bound
	Flags   []string // extra compiler flags, such as -DEG_EMU_ZERO_SMEM
	Mock    bool     // also include sgl_mock.h

	// Schedule chooses block order, concurrency and the clock; its flags
	// precede Flags.
	Schedule Schedule

	// CheckStatus makes main exit with status 1, before it writes any
	// buffer, if the emulated runtime recorded an error that Launch
	// did not take: the status cudaPeekAtLastError returns after
	// Launch is not cudaSuccess. Peeking leaves the error for a caller
	// that reads it afterwards. A launcher that returns void drops such
	// an error.
	CheckStatus bool
}

// Run compiles and runs p in dir, a scratch directory, and returns every
// buffer's final contents by name. Flags in $CUDAHOSTEMU_FLAGS, split on
// spaces, follow p.Flags, so that a caller can rebuild every program
// differently (-DEG_EMU_ZERO_SMEM, say) without editing it.
func Run(ctx context.Context, dir string, p Program) (map[string][]byte, error) {
	if err := p.Schedule.check(); err != nil {
		return nil, err
	}
	cxx, err := Compiler()
	if err != nil {
		return nil, err
	}
	if err := WriteHeaders(dir); err != nil {
		return nil, err
	}
	var main strings.Builder
	main.WriteString("#include \"" + Header + "\"\n")
	main.WriteString("#include \"" + MBarSem + "\"\n")
	if p.Mock {
		main.WriteString("#include \"" + SGLangMock + "\"\n")
	}
	main.WriteString("#line 1 \"source\"\n")
	main.WriteString(RewriteExternShared(p.Source))
	main.WriteString("\n#line 1 \"main\"\nint main() {\n")
	for _, b := range p.Buffers {
		in := filepath.Join(dir, b.Name+".bin")
		if err := os.WriteFile(in, b.Data, 0o644); err != nil {
			return nil, err
		}
		fmt.Fprintf(&main, "    auto cudahostemu_b_%s = eg_emu_read(%q);\n    auto* %s = reinterpret_cast<%s*>(cudahostemu_b_%s.data());\n",
			b.Name, in, b.Name, b.CType, b.Name)
	}
	fmt.Fprintf(&main, "    %s;\n", p.Launch)
	if p.CheckStatus {
		main.WriteString(StatusCheck)
	}
	for _, b := range p.Buffers {
		fmt.Fprintf(&main, "    eg_emu_write(%q, %s, %d);\n", filepath.Join(dir, b.Name+".out"), b.Name, len(b.Data))
	}
	main.WriteString("    return 0;\n}\n")
	cc := filepath.Join(dir, "main.cc")
	if err := os.WriteFile(cc, []byte(main.String()), 0o644); err != nil {
		return nil, err
	}
	bin := filepath.Join(dir, "main")
	args := append([]string{"-std=c++20", "-O1", "-w", "-pthread", "-I", dir, "-o", bin}, p.Schedule.Flags()...)
	args = append(args, p.Flags...)
	args = append(args, strings.Fields(os.Getenv("CUDAHOSTEMU_FLAGS"))...)
	args = append(args, cc)
	// The compiler's output goes to a file, not a pipe, so that the
	// compile ends when the driver does. With a pipe, Wait also waits
	// for the output to reach end of file, which the driver's children
	// (cc1plus, as, ld) delay while they hold it open, and a WaitDelay
	// that bounds that wait fails a compile that exited 0 with
	// [exec.ErrWaitDelay] when end of file comes later than the delay.
	log, err := os.Create(filepath.Join(dir, "compile.log"))
	if err != nil {
		return nil, err
	}
	compile := exec.CommandContext(ctx, cxx, args...)
	compile.Stdout, compile.Stderr = log, log
	err = compile.Run()
	log.Close()
	if err != nil {
		out, _ := os.ReadFile(log.Name())
		return nil, fmt.Errorf("%w: %w\n%s", ErrCompile, err, out)
	}
	var out bytes.Buffer
	cmd := exec.CommandContext(ctx, bin)
	cmd.Stdout, cmd.Stderr = &out, &out
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("%w (schedule %v): %w\n%s", ErrDeviceFault, p.Schedule, err, out.Bytes())
	}
	res := make(map[string][]byte, len(p.Buffers))
	for _, b := range p.Buffers {
		data, err := os.ReadFile(filepath.Join(dir, b.Name+".out"))
		if err != nil {
			return nil, err
		}
		res[b.Name] = data
	}
	return res, nil
}
