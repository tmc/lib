//go:build !linux

package main

func missingCUDADriver(error) bool { return false }
