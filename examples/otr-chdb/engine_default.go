//go:build !chdb

package main

func openEngine(_, database string) (Engine, error) {
	return NewMemoryEngine(database), nil
}
