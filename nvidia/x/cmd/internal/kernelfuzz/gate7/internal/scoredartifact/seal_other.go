//go:build !linux

package scoredartifact

import (
	"errors"
	"os"
)

var errUnsupported = errors.New("sealed Gate 7 runtime artifacts require Linux")

func canSeal() error                        { return errUnsupported }
func seal(string, []byte) (*os.File, error) { return nil, errUnsupported }
func verifySeals(*os.File) error            { return errUnsupported }
func reopen(*os.File) (*os.File, error)     { return nil, errUnsupported }
