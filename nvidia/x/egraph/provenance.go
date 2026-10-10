package egraph

// nodeOrigin returns the first insertion's origin. Reusing an existing node
// never rewrites its history merely because another rule found it.
func (g *EGraph) nodeOrigin(node ENode) string {
	if origin, ok := g.origins[node.Key()]; ok {
		return origin
	}
	if origin, ok := g.origins[g.Canonicalize(node).Key()]; ok {
		return origin
	}
	return "input"
}

func (g *EGraph) preserveOrigin(before, after ENode) {
	if g.origins == nil {
		g.origins = make(map[string]string)
	}
	key := after.Key()
	if _, ok := g.origins[key]; !ok {
		g.origins[key] = g.nodeOrigin(before)
	}
}

func (p *Pattern) instantiateFrom(g *EGraph, subst Subst, origin string) Id {
	if p.IsVar {
		if id, ok := subst[p.Op]; ok {
			return g.Find(id)
		}
		return g.addFrom(NewLeaf(p.Op), origin)
	}
	children := make([]Id, len(p.Children))
	for i, child := range p.Children {
		children[i] = child.instantiateFrom(g, subst, origin)
	}
	return g.addFrom(NewNode(p.Op, children...), origin)
}
