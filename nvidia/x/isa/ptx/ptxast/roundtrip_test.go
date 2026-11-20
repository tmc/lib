package ptxast

import (
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// The corpus is every .ptx file in the nvidia module's testdata, plus the
// files under $PTXAST_CORPUS if set. testdata/gencorpus.sh writes the PTX
// that ds4-min, llama-infer and the rest of the kernel inventory compile
// to into such a directory.
func corpus(t *testing.T) []string {
	t.Helper()
	var files []string
	walk := func(root string) {
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() && (d.Name() == ".claude" || d.Name() == "fuzz") {
				return filepath.SkipDir
			}
			if !d.IsDir() && strings.HasSuffix(path, ".ptx") {
				files = append(files, path)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	walk(filepath.Join("..", "..", "..", ".."))
	if dir := os.Getenv("PTXAST_CORPUS"); dir != "" {
		walk(dir)
	}
	if len(files) == 0 {
		t.Fatal("empty corpus")
	}
	return files
}

func TestRoundTripCorpus(t *testing.T) {
	var nfiles, ninstr, nraw int
	for _, path := range corpus(t) {
		src, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := ptx.ParseBytes(src); err != nil {
			// Not a fixture the existing parser accepts either (a planted
			// negative, for example); nothing to compare against.
			t.Logf("%s: skipped: ptx.Parse: %v", path, err)
			continue
		}
		nfiles++
		t.Run(path, func(t *testing.T) {
			ni, nr := checkRoundTrip(t, string(src))
			ninstr += ni
			nraw += nr
		})
	}
	t.Logf("%d files, %d instructions, %d raw operands", nfiles, ninstr, nraw)
}

// checkRoundTrip parses src, prints it, and checks that
//   - parsing the output gives the same tree, and printing that gives the
//     same text;
//   - the output has the same tokens as src, so no statement was dropped;
//   - package ptx's parser reads the same kernels from both.
func checkRoundTrip(t *testing.T, src string) (ninstr, nraw int) {
	t.Helper()
	a, err := ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	out := a.String()
	b, err := ParseString(out)
	if err != nil {
		t.Fatalf("reparse: %v\n%s", err, out)
	}
	if out2 := b.String(); out2 != out {
		t.Fatalf("print is not a fixpoint:\n%s\n----\n%s", out, out2)
	}
	clearLines(a)
	clearLines(b)
	if !reflect.DeepEqual(a, b) {
		t.Fatal("reparsed tree differs")
	}
	compareTokens(t, src, out)
	compareLegacy(t, src, out)
	for _, f := range a.Funcs() {
		for _, in := range Instrs(f.Body) {
			ninstr++
			for _, x := range in.Args {
				if _, ok := x.(*RawOperand); ok {
					nraw++
					t.Logf("raw operand %q in %s", FormatOperand(x), in)
				}
			}
		}
	}
	return ninstr, nraw
}

func compareTokens(t *testing.T, src, out string) {
	t.Helper()
	x, err := lex(src)
	if err != nil {
		t.Fatal(err)
	}
	y, err := lex(out)
	if err != nil {
		t.Fatal(err)
	}
	xs, ys := normTokens(x), normTokens(y)
	for i := 0; i < len(xs) && i < len(ys); i++ {
		if xs[i] != ys[i] {
			lo := max(0, i-8)
			t.Fatalf("token %d: source %q, printed %q\nsource: %q\nprinted: %q", i, xs[i], ys[i], xs[lo:min(i+4, len(xs))], ys[lo:min(i+4, len(ys))])
		}
	}
	if len(xs) != len(ys) {
		t.Fatalf("source has %d tokens, printed %d", len(xs), len(ys))
	}
}

// normTokens returns the token texts, with integer literals in canonical
// form, "+-N" offsets spelled as "-N" and "+0" offsets dropped.
func normTokens(toks []token) []string {
	var s []string
	for i := 0; i < len(toks); i++ {
		tk := toks[i]
		if tk.kind == tEOF {
			break
		}
		text := tk.text
		if tk.kind == tNum {
			if n, ok := (&Imm{Text: text}).Int(); ok && !strings.ContainsAny(text, "Uu") {
				text = "#" + strconv.FormatInt(n, 10)
			}
		}
		if text == "+" && i+1 < len(toks) && toks[i+1].text == "-" {
			continue
		}
		if text == "+" && i+2 < len(toks) && toks[i+1].text == "0" && toks[i+2].text == "]" {
			i++ // [x+0] prints as [x]
			continue
		}
		s = append(s, text)
	}
	return s
}

// compareLegacy checks that package ptx's parser sees the same module in
// the source and in the printed text: the same kernels, opcodes,
// operands, labels, tuning and source locations.
func compareLegacy(t *testing.T, src, out string) {
	t.Helper()
	x, err := ptx.ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	y, err := ptx.ParseString(out)
	if err != nil {
		t.Fatalf("ptx.Parse of printed text: %v", err)
	}
	if x.Version != y.Version || x.Target != y.Target || x.AddressSize != y.AddressSize || !reflect.DeepEqual(x.Files, y.Files) {
		t.Fatalf("module header: source %s %s %d, printed %s %s %d", x.Version, x.Target, x.AddressSize, y.Version, y.Target, y.AddressSize)
	}
	if len(x.Kernels) != len(y.Kernels) {
		t.Fatalf("ptx.Parse: source has %d functions, printed %d", len(x.Kernels), len(y.Kernels))
	}
	for i, kx := range x.Kernels {
		ky := y.Kernels[i]
		if kx.Name != ky.Name || kx.Entry != ky.Entry || kx.Linkage != ky.Linkage || kx.Body != ky.Body || kx.Tuning != ky.Tuning {
			t.Fatalf("function %d: source %s, printed %s", i, kx.Name, ky.Name)
		}
		if !reflect.DeepEqual(kx.Params, ky.Params) || !reflect.DeepEqual(kx.Returns, ky.Returns) {
			t.Fatalf("%s: params: source %+v, printed %+v", kx.Name, kx.Params, ky.Params)
		}
		if len(kx.Instructions) != len(ky.Instructions) {
			t.Fatalf("%s: source has %d instructions, printed %d", kx.Name, len(kx.Instructions), len(ky.Instructions))
		}
		for j, ix := range kx.Instructions {
			iy := ky.Instructions[j]
			if ix.Predicate != iy.Predicate || ix.Opcode != iy.Opcode || squash(ix.Operands) != squash(iy.Operands) {
				t.Fatalf("%s: instruction %d: source %q, printed %q", kx.Name, j, ix.Raw, iy.Raw)
			}
			if !sameLoc(ix.Loc, iy.Loc) || !sameLoc(ix.IntermediateLoc, iy.IntermediateLoc) || len(ix.InlinedAt) != len(iy.InlinedAt) {
				t.Fatalf("%s: instruction %d %q: source location %v, printed %v", kx.Name, j, ix.Raw, ix.Loc, iy.Loc)
			}
		}
		if len(kx.Labels) != len(ky.Labels) {
			t.Fatalf("%s: source has %d labels, printed %d", kx.Name, len(kx.Labels), len(ky.Labels))
		}
		for j, lx := range kx.Labels {
			if ly := ky.Labels[j]; lx.Name != ly.Name || lx.Instruction != ly.Instruction {
				t.Fatalf("%s: label %d: source %+v, printed %+v", kx.Name, j, lx, ly)
			}
		}
	}
}

func sameLoc(a, b ptx.Location) bool {
	return a.File == b.File && a.FileIndex == b.FileIndex && a.Line == b.Line && a.Column == b.Column &&
		a.Intermediate == b.Intermediate && a.FunctionName == b.FunctionName
}

// squash removes white space and zero offsets and turns "+-" into "-".
func squash(s string) string {
	s = strings.Join(strings.Fields(s), "")
	s = strings.ReplaceAll(s, "+0]", "]")
	return strings.ReplaceAll(s, "+-", "-")
}

// clearLines zeroes every Line field in the tree.
func clearLines(x any) {
	var walk func(v reflect.Value)
	walk = func(v reflect.Value) {
		switch v.Kind() {
		case reflect.Pointer, reflect.Interface:
			if !v.IsNil() {
				walk(v.Elem())
			}
		case reflect.Slice:
			for i := range v.Len() {
				walk(v.Index(i))
			}
		case reflect.Struct:
			for i := range v.NumField() {
				f := v.Field(i)
				if v.Type().Field(i).Name == "Line" && f.Kind() == reflect.Int {
					f.SetInt(0)
					continue
				}
				walk(f)
			}
		}
	}
	walk(reflect.ValueOf(x))
}

// TestCorpusQualifiers checks that package ptx's tables know every
// mnemonic and qualifier the corpus uses, which ptxbuild relies on to
// reject unknown ones.
func TestCorpusQualifiers(t *testing.T) {
	n := 0
	for _, path := range corpus(t) {
		src, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		m, err := Parse(src)
		if err != nil {
			continue
		}
		for _, f := range m.Funcs() {
			for _, in := range Instrs(f.Body) {
				n++
				if !ptx.IsInstructionKeyword(in.Mnemonic) {
					t.Errorf("%s: unknown instruction %s", path, in)
					continue
				}
				for _, q := range in.Mods {
					if !ptx.IsInstructionQualifier(in.Mnemonic, q) {
						t.Errorf("%s: %s: unknown qualifier .%s", path, in, q)
					}
				}
			}
		}
	}
	t.Logf("%d instructions", n)
}
