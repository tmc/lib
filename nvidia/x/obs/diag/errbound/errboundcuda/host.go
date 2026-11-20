package errboundcuda

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

// Host compiles l once with cudahostemu in dir, a scratch directory, and
// returns a kernel that runs it on the host CPU for graph g. Each call
// passes the output buffers in as the caller left them, so a kernel that
// does not write its output returns that.
func (l *Launch) Host(ctx context.Context, dir string, g *errbound.Graph) (errbound.Kernel, error) {
	ins, outs := g.Inputs(), g.Outputs()
	if err := l.check(len(ins), len(outs)); err != nil {
		return nil, err
	}
	cxx, err := hostemu.Compiler()
	if err != nil {
		return nil, err
	}
	if err := hostemu.WriteHeaders(dir); err != nil {
		return nil, err
	}
	var main strings.Builder
	fmt.Fprintf(&main, "#include <string>\n#include %q\n#line 1 \"source\"\n%s\n#line 1 \"main\"\n", hostemu.Header, hostemu.RewriteExternShared(l.Source))
	main.WriteString("int main(int argc, char** argv) {\n    std::string d = argv[1];\n")
	var args []string
	for k, a := range l.Args {
		switch a.kind {
		case argInput, argInputBF16, argOutput, argOutputBF16:
			name, ctype := fmt.Sprintf("in%d", a.index), "float"
			switch a.kind {
			case argInputBF16:
				name, ctype = fmt.Sprintf("in%d_bf16", a.index), "unsigned short"
			case argOutput:
				name = fmt.Sprintf("out%d", a.index)
			case argOutputBF16:
				name, ctype = fmt.Sprintf("out%d", a.index), "unsigned short"
			}
			fmt.Fprintf(&main, "    auto b%d = eg_emu_read((d + \"/%s.bin\").c_str());\n    auto* a%d = reinterpret_cast<%s*>(b%d.data());\n", k, name, k, ctype, k)
			args = append(args, fmt.Sprintf("a%d", k))
		case argInt:
			args = append(args, fmt.Sprint(a.i))
		case argFloat:
			args = append(args, floatLiteral(a.f))
		case argNull:
			args = append(args, "nullptr")
		}
	}
	gr, bl := dim(l.Grid), dim(l.Block)
	fmt.Fprintf(&main, "    eg_emu_launch(dim3(%d, %d, %d), dim3(%d, %d, %d), %d, %s, %s);\n",
		gr[0], gr[1], gr[2], bl[0], bl[1], bl[2], l.Shared, l.Entry, strings.Join(args, ", "))
	for k, a := range l.Args {
		switch a.kind {
		case argOutput:
			fmt.Fprintf(&main, "    eg_emu_write((d + \"/out%d.out\").c_str(), a%d, %d);\n", a.index, k, 4*size(outs[a.index].Shape()))
		case argOutputBF16:
			fmt.Fprintf(&main, "    eg_emu_write((d + \"/out%d.out\").c_str(), a%d, %d);\n", a.index, k, 2*size(outs[a.index].Shape()))
		}
	}
	main.WriteString("    return 0;\n}\n")
	cc := filepath.Join(dir, "main.cc")
	if err := os.WriteFile(cc, []byte(main.String()), 0o644); err != nil {
		return nil, err
	}
	bin := filepath.Join(dir, "kernel")
	cargs := append([]string{"-std=c++20", "-O1", "-w", "-pthread", "-I", dir, "-o", bin}, hostemu.Schedule{}.Flags()...)
	cmd := exec.CommandContext(ctx, cxx, append(cargs, cc)...)
	cmd.WaitDelay = time.Second
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("compile %s: %v\n%s", l.Entry, err, out)
	}
	var calls atomic.Int64
	return func(ctx context.Context, in, out [][]float64) error {
		call := filepath.Join(dir, fmt.Sprint(calls.Add(1)))
		if err := os.MkdirAll(call, 0o755); err != nil {
			return err
		}
		defer os.RemoveAll(call)
		write := func(name string, b []byte) error { return os.WriteFile(filepath.Join(call, name), b, 0o644) }
		for _, a := range l.Args {
			var err error
			switch a.kind {
			case argInput:
				err = write(fmt.Sprintf("in%d.bin", a.index), encodeF32(in[a.index]))
			case argInputBF16:
				var b []byte
				if b, err = encodeBF16(in[a.index]); err == nil {
					err = write(fmt.Sprintf("in%d_bf16.bin", a.index), b)
				}
			case argOutput:
				err = write(fmt.Sprintf("out%d.bin", a.index), encodeF32(out[a.index]))
			case argOutputBF16:
				err = write(fmt.Sprintf("out%d.bin", a.index), encodeBF16Fill(out[a.index]))
			}
			if err != nil {
				return err
			}
		}
		if b, err := exec.CommandContext(ctx, bin, call).CombinedOutput(); err != nil {
			return fmt.Errorf("run %s: %v\n%s", l.Entry, err, b)
		}
		for _, a := range l.Args {
			if a.kind != argOutput && a.kind != argOutputBF16 {
				continue
			}
			b, err := os.ReadFile(filepath.Join(call, fmt.Sprintf("out%d.out", a.index)))
			if err != nil {
				return err
			}
			decode := decodeF32
			if a.kind == argOutputBF16 {
				decode = decodeBF16
			}
			if err := decode(out[a.index], b); err != nil {
				return err
			}
		}
		return nil
	}, nil
}

func size(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}
