//go:build linux && native && !tpu

package main

import "testing"

func TestNativeArgmaxKVOwnerReplay(t *testing.T) {
	var owners nativeArgmaxOwners
	a, b := &SequenceKVCache{}, &SequenceKVCache{}
	idA, idB := owners.observe(a), owners.observe(b)
	if idA == 0 || idB == 0 || idA == idB || owners.observe(a) != idA {
		t.Fatalf("invalid owner ordinals %d and %d", idA, idB)
	}
	steps := []nativeArgmaxStep{{CacheOwner: idA}, {CacheOwner: idA}, {CacheOwner: idA},
		{CacheOwner: idB}, {CacheOwner: idB}, {CacheOwner: idB}}
	if !validNativeArgmaxOwners(steps) {
		t.Fatal("valid ownership sequence refused")
	}
	steps[4].CacheOwner = idA
	if validNativeArgmaxOwners(steps) {
		t.Fatal("substituted owner accepted")
	}
}
