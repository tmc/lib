//go:build !linux

package main

func setAffinity([]int) error { return errAffinityUnsupported }
