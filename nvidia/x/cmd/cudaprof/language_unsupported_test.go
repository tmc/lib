//go:build !((linux || darwin) && (amd64 || arm64))

package main

import "testing"

func TestLanguageStackScript(t *testing.T) {
	t.Skip("bounded script requires Linux/Darwin amd64/arm64 waitable process ownership")
}
