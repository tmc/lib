// SPDX-License-Identifier: Apache-2.0

//go:build prefixhash_narrow && !prefixmutant_hashonly

package kv

import (
	"fmt"
	"os"
)

// A prefixhash_narrow build cuts block hashes to 8 bits with every match
// check in place: the honest control for prefixmutant_hashonly. Colliding
// hashes turn some hits into misses, so this package's tests that pin hit
// counts or eviction order fail under the tag; a match is still exact.
func init() {
	hashTokenBlockMask = 0xff
	fmt.Fprintln(os.Stderr, "kv: built with -tags prefixhash_narrow: 8-bit prefix block hashes, every check in place")
}
