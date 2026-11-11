//go:build !linux

package main

import "errors"

func execStreamTarget(path string, args, env []string) error {
	return errors.New("stream injection requires Linux")
}
