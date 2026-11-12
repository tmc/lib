//go:build !linux

package main

// resident reports that page cache residency is not measured here.
func resident(path string) residency { return residency{} }
