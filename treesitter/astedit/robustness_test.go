package astedit

import "testing"

func FuzzApplyAndSignatureLock(f *testing.F) {
	f.Add(uint8(0), []byte("int f() { return 1; }"), "1", "2", 1)
	f.Add(uint8(1), []byte("__global__ void k() {}"), "void", "int", 1)
	f.Add(uint8(2), []byte("package p\nfunc f() {}"), "f", "g", 1)
	f.Fuzz(func(t *testing.T, kind uint8, src []byte, old, replacement string, count int) {
		if len(src)+len(old)+len(replacement) > 64<<10 {
			t.Skip()
		}
		ed := New(nil)
		lang := []string{"c", "cuda", "go"}[kind%3]
		out, _ := ed.Apply(lang, src, []Edit{{Op: ReplaceText, ExpectedOld: old, NewText: replacement, ExpectMatches: count}}, ApplyOptions{})
		_ = ed.CheckCUDASignatureLock(src, out.NewSource, []string{"k"})
	})
}

func BenchmarkEditor(b *testing.B) {
	ed := New(nil)
	src := []byte("package p\nfunc f() int { return 1 }\n")
	if _, err := ed.Outline("go", src); err != nil {
		b.Skip(err)
	}
	b.Run("Outline", func(b *testing.B) {
		for b.Loop() {
			ed.Outline("go", src)
		}
	})
	b.Run("Apply", func(b *testing.B) {
		edit := []Edit{{Op: ReplaceText, ExpectedOld: "1", NewText: "2"}}
		for b.Loop() {
			ed.Apply("go", src, edit, ApplyOptions{})
		}
	})
}
