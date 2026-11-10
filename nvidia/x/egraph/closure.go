package egraph

import (
	"fmt"
	"reflect"
	"slices"
	"strconv"
	"strings"
)

// CheckClosed reports whether g is in the state a rebuild must leave it in:
// no pending unions, no two classes holding congruent nodes, and a hash-cons
// that finds every node's class from the node with canonical children.
//
// It is an oracle for Rebuild and shares none of its code: it reads the
// union-find's raw parent links and resolves them itself, and it groups
// every stored node by Op and resolved children rather than trusting class
// parent lists. Two
// nodes are congruent when they have the same Op, equal Data
// (reflect.DeepEqual), and children in the same class pairwise; Subsumed is
// ignored. For two congruent nodes in different classes the error names the
// classes and the node. The hash-cons check addresses g's buckets with
// [ENode.Key] and accepts any candidate in the node's class.
func CheckClosed(g *EGraph) error {
	if g == nil {
		return fmt.Errorf("egraph: nil graph")
	}
	if len(g.worklist) != 0 {
		return fmt.Errorf("egraph: rebuild pending: %d worklist entries", len(g.worklist))
	}
	store := g.storage()
	n := store.Len()

	// root[i] is the end of i's chain of raw parent links.
	link := make([]Id, n)
	for i := range n {
		p, ok := store.Parent(Id(i))
		if !ok || int(p) >= n {
			return fmt.Errorf("egraph: class %d links to %d, outside the %d allocated", i, p, n)
		}
		link[i] = p
	}
	root := make([]Id, n)
	for i := range n {
		x := Id(i)
		for steps := 0; link[x] != x; steps++ {
			if steps == n {
				return fmt.Errorf("egraph: class %d is on a cycle of parent links", i)
			}
			x = link[x]
		}
		root[i] = x
	}

	type owned struct {
		class Id
		node  ENode
	}
	var nodes []owned
	var bad error
	store.RangeClasses(func(id Id, c *EClass) bool {
		switch {
		case int(id) >= n || root[id] != id:
			bad = fmt.Errorf("egraph: class record %d is not a union-find root", id)
		case c == nil || c.ID != id:
			bad = fmt.Errorf("egraph: class record %d holds class %v", id, c)
		}
		if bad != nil {
			return false
		}
		for _, node := range c.Nodes {
			for _, child := range node.Children {
				if int(child) >= n {
					bad = fmt.Errorf("egraph: class %d holds %s with child %d, outside the %d allocated", id, node.Op, child, n)
					return false
				}
			}
			nodes = append(nodes, owned{id, node})
		}
		return true
	})
	if bad != nil {
		return bad
	}
	slices.SortStableFunc(nodes, func(a, b owned) int { return int(a.class) - int(b.class) })

	// g is closed when no two nodes whose children resolve to the same
	// classes, with the same Op and equal Data, sit in different classes.
	buckets := make(map[string][]owned)
	for _, o := range nodes {
		var b strings.Builder
		b.WriteString(strconv.Quote(o.node.Op))
		for _, c := range o.node.Children {
			b.WriteByte(' ')
			b.WriteString(strconv.FormatUint(uint64(root[c]), 10))
		}
		sig := b.String()
		found := false
		for _, rep := range buckets[sig] {
			if !reflect.DeepEqual(rep.node.Data, o.node.Data) {
				continue
			}
			if rep.class != o.class {
				return fmt.Errorf("egraph: classes %d and %d are congruent: both hold %s", rep.class, o.class, describe(o.node, root))
			}
			found = true
			break
		}
		if !found {
			buckets[sig] = append(buckets[sig], o)
		}
	}

	for _, o := range nodes {
		canon := ENode{Op: o.node.Op, Data: o.node.Data, Children: make([]Id, len(o.node.Children))}
		for i, c := range o.node.Children {
			canon.Children[i] = root[c]
		}
		hit := false
		store.VisitMemoCandidates(canon.Key(), func(id Id) bool {
			hit = int(id) < n && root[id] == o.class
			return !hit
		})
		if !hit {
			return fmt.Errorf("egraph: hash-cons does not find class %d from %s", o.class, describe(canon, root))
		}
	}
	return nil
}

// describe formats node with its children resolved through root.
func describe(node ENode, root []Id) string {
	var b strings.Builder
	b.WriteString(node.Op)
	if node.Data != nil {
		fmt.Fprintf(&b, "{%v}", node.Data)
	}
	b.WriteByte('(')
	for i, c := range node.Children {
		if i > 0 {
			b.WriteByte(',')
		}
		fmt.Fprint(&b, root[c])
	}
	b.WriteByte(')')
	return b.String()
}
