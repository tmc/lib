package graph

import (
	"io"
	"testing"
)

var (
	_ io.Closer = (*Graph)(nil)
	_ io.Closer = (*Exec)(nil)
	_ io.Closer = (*Node)(nil)
	_ io.Closer = (*BucketManager)(nil)
	_ io.Closer = (*Partitions)(nil)
	_ io.Closer = (*SMProbe)(nil)
)

func TestCloseNilAndRepeatIdempotent(t *testing.T) {
	var nilGraph *Graph
	for range 2 {
		if err := nilGraph.Close(); err != nil {
			t.Fatalf("nilGraph.Close() = %v", err)
		}
	}
	zeroGraph := &Graph{}
	for range 2 {
		if err := zeroGraph.Close(); err != nil {
			t.Fatalf("zeroGraph.Close() = %v", err)
		}
	}

	var nilExec *Exec
	for range 2 {
		if err := nilExec.Close(); err != nil {
			t.Fatalf("nilExec.Close() = %v", err)
		}
	}
	zeroExec := &Exec{}
	for range 2 {
		if err := zeroExec.Close(); err != nil {
			t.Fatalf("zeroExec.Close() = %v", err)
		}
	}

	var nilNode *Node
	for range 2 {
		if err := nilNode.Close(); err != nil {
			t.Fatalf("nilNode.Close() = %v", err)
		}
	}
	zeroNode := &Node{}
	for range 2 {
		if err := zeroNode.Close(); err != nil {
			t.Fatalf("zeroNode.Close() = %v", err)
		}
	}

	var nilPartitions *Partitions
	for range 2 {
		if err := nilPartitions.Close(); err != nil {
			t.Fatalf("nilPartitions.Close() = %v", err)
		}
	}
	zeroPartitions := &Partitions{}
	for range 2 {
		if err := zeroPartitions.Close(); err != nil {
			t.Fatalf("zeroPartitions.Close() = %v", err)
		}
	}

	// Verify active handle repeat-close calls underlying destructor once.
	graphCloses := 0
	g := &Graph{raw: 1}
	for range 3 {
		if err := g.destroy(func(fn func() error) error { return fn() }, func() error {
			graphCloses++
			return nil
		}); err != nil {
			t.Fatalf("g.destroy = %v", err)
		}
	}
	if graphCloses != 1 {
		t.Fatalf("graphCloses = %d, want 1", graphCloses)
	}

	execCloses := 0
	e := &Exec{raw: 1}
	for range 3 {
		if err := e.destroy(func(fn func() error) error { return fn() }, func() error {
			execCloses++
			return nil
		}); err != nil {
			t.Fatalf("e.destroy = %v", err)
		}
	}
	if execCloses != 1 {
		t.Fatalf("execCloses = %d, want 1", execCloses)
	}
}
