package cudakvdev

import (
	_ "embed"
	"fmt"
)

//go:embed kvdev.cuh
var source string

// Source returns the CUDA C++ device functions that operate on the
// metadata. They take a kvd_cfg, which [Config.CSource] initializes, and
// the metadata words, and follow [Region]'s algorithm step for step.
//
// Under cudahostemu, define KVD_YIELD to a seed to yield the host thread at
// random before atomic accesses, so emulated runs explore more interleavings. The emulator's
// fences are sequentially consistent, so such runs find logic races but not
// missing fences.
func Source() string { return source }

// CSource returns a C++ initializer for a kvd_cfg describing c.
func (c Config) CSource() string {
	return fmt.Sprintf("kvd_cfg{%d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d}",
		c.Pages, c.PageTokens, c.MaxSeqs, c.MaxSeqPages, c.JournalLen,
		c.bitmapOff(), c.bitmapLen(), c.clockOff(), c.pagesOff(), c.keysOff(), c.keyWords(), c.hashOff(), c.HashSlots(),
		c.limboOff(), c.seqsOff(), c.tablesOff(), c.journalOff())
}
