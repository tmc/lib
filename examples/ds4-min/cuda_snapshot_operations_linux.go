//go:build linux

package main

import "github.com/tmc/lib/nvidia/x/cuda"

type cudaSnapshotOperations struct {
	synchronize func(*cudaRuntime) error
	arena       func(*cudaRuntime) (*cuda.Arena, error)
	clone       func(*cuda.Arena, cudaSessionState) (cudaSessionState, error)
	arenaError  func(*cuda.Arena) error
	free        func(*cuda.Arena) error
}

func defaultCUDASnapshotOperations() cudaSnapshotOperations {
	return cudaSnapshotOperations{
		synchronize: func(r *cudaRuntime) error { return syncStream(r.stream()) },
		arena:       func(r *cudaRuntime) (*cuda.Arena, error) { return cuda.NewArena(r.device), nil },
		clone:       cloneCUDAState,
		arenaError:  func(a *cuda.Arena) error { return a.Err() },
		free:        func(a *cuda.Arena) error { return a.Close() },
	}
}
