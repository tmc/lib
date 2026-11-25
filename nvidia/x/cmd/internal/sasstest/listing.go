// Package sasstest formats synthetic opcode sequences for host parser tests.
package sasstest

import (
	"fmt"
	"strings"
)

// Listing returns a minimal listing with one instruction per opcode.
func Listing(entry string, opcodes ...string) string {
	var b strings.Builder
	fmt.Fprintf(&b, ".text.%s:\n", entry)
	for i, opcode := range opcodes {
		fmt.Fprintf(&b, "/*%04x*/ %s;\n", i*16, opcode)
	}
	return b.String()
}
