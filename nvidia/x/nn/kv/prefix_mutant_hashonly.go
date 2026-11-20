// SPDX-License-Identifier: Apache-2.0

//go:build prefixmutant_hashonly

package kv

import (
	"fmt"
	"os"
)

var prefixHashOnlyMutant = true

func init() {
	hashTokenBlockMask = 0xff
	fmt.Fprintln(os.Stderr, "kv: built with -tags prefixmutant_hashonly: prefix blocks match by an 8-bit hash alone; outputs are wrong by design")
}
