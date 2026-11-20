package main

import (
	"fmt"
	"sync/atomic"
	"time"
)

var (
	requestEpoch = time.Now().UnixNano()
	requestSeq   atomic.Uint64
)

// newRequestID returns an ID with the given prefix that no other call in
// this process returns: the process's start time and a counter. Two
// requests arriving in the same clock tick get different IDs, which IDs
// from time.Now().UnixNano() alone did not.
func newRequestID(prefix string) string {
	return fmt.Sprintf("%s-%d-%d", prefix, requestEpoch, requestSeq.Add(1))
}
