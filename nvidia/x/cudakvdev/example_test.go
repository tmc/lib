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
	r.Admit(0)
	for range 20 { // 20 tokens: two pages
		r.Append(0)
	}
	r.Admit(1)
	n, _ := r.Share(1, 0, 2) // only the first page is full
	r.Finish(0)
	r.EndStep()

	s, err := cudakvdev.Decode(c, r.Words())
	if err != nil {
		panic(err)
	}
	fmt.Println("shared pages:", n)
	fmt.Println("free pages:", s.FreeCount)
	fmt.Println("check:", s.Check())
	// Output:
	// shared pages: 1
	// free pages: 7
	// check: <nil>
}

func ExampleReplay() {
	c := cudakvdev.Config{Pages: 4, PageTokens: 16, MaxSeqs: 2, MaxSeqPages: 2, JournalLen: 64}
	r, _ := cudakvdev.NewRegion(c)
	r.Admit(0)
	r.Append(0)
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
