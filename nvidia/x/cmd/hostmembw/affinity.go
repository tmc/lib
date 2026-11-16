package main

import "errors"

// errAffinityUnsupported reports that this system cannot set a thread's
// CPU affinity.
var errAffinityUnsupported = errors.New("thread affinity unsupported on this system")
