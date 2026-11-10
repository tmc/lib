package cudakvdev_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudakvdev"
)

func Example() {
	c := cudakvdev.Config{Pages: 8, PageTokens: 16, MaxSeqs: 4, MaxSeqPages: 4, JournalLen: 64}
	r, err := cudakvdev.NewRegion(c)
	if err != nil {
		panic(err)
	}
	prompt := make([]uint32, 40)
	for i := range prompt {
		prompt[i] = uint32(i)
	}
	r.Admit(0)
	for _, tok := range prompt[:20] { // two pages; the first is full
		r.Append(0, tok)
	}
	r.Admit(1)
	n, _ := r.Lookup(1, prompt) // finds the full page
	r.Finish(0)
	r.EndStep()

	s, err := cudakvdev.Decode(c, r.Words())
	if err != nil {
		panic(err)
	}
	fmt.Println("pages found:", n)
	fmt.Println("free pages:", s.FreeCount)
	fmt.Println("check:", s.Check())
	// Output:
	// pages found: 1
	// free pages: 7
	// check: <nil>
}

func ExampleReplay() {
	c := cudakvdev.Config{Pages: 4, PageTokens: 16, MaxSeqs: 2, MaxSeqPages: 2, JournalLen: 64}
	r, _ := cudakvdev.NewRegion(c)
	r.Admit(0)
	r.Append(0, 1)
	r.Finish(0)
	r.EndStep()

	s, _ := cudakvdev.Decode(c, r.Words())
	for _, e := range s.Journal {
		fmt.Println(e.Step, e.Kind, e.Seq, e.Page)
	}
	m, err := cudakvdev.Replay(c, s.Journal)
	fmt.Println("replayed free pages:", m.Free(), err)
	// Output:
	// 0 alloc 0 0
	// 0 free 0 0
	// 0 retire 0 0
	// 0 step 0 1
	// replayed free pages: 4 <nil>
}
