package policysearch

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/examples/internal/pdsim"
)

// NodeTheta is one point of the node-level policy space: either a static
// split of the node's GPUs into prefill, decode and mixed roles, or dynamic
// role switching with a RoleSwitchPolicy. Router names the pdsim router
// used while every GPU is mixed; it is required when that can happen and
// rejected otherwise.
//
// Its encoding, used as the Candidate name, is
//
//	roles=<P>P/<D>D/<M>M [router=<name>]
//	dynamic split>=<n> merge<=<n> router=<name>
//
// where the router names are round-robin, least-loaded and pinned(<gpu>).
type NodeTheta struct {
	Prefill, Decode, Mixed int
	Dynamic                bool
	Split, Merge           int
	Router                 string
}

func (t NodeTheta) String() string {
	if t.Dynamic {
		return fmt.Sprintf("dynamic split>=%d merge<=%d router=%s", t.Split, t.Merge, t.Router)
	}
	s := fmt.Sprintf("roles=%dP/%dD/%dM", t.Prefill, t.Decode, t.Mixed)
	if t.Router != "" {
		s += " router=" + t.Router
	}
	return s
}

// ParseNodeTheta parses the encoding written by NodeTheta.String.
func ParseNodeTheta(s string) (NodeTheta, error) {
	var t NodeTheta
	f := strings.Fields(s)
	if len(f) == 0 {
		return t, errors.New("parse node theta: empty")
	}
	bad := func(field string) (NodeTheta, error) {
		return NodeTheta{}, fmt.Errorf("parse node theta %q: bad field %q", s, field)
	}
	switch {
	case f[0] == "dynamic":
		t.Dynamic = true
	case strings.HasPrefix(f[0], "roles="):
		n, err := fmt.Sscanf(strings.TrimPrefix(f[0], "roles="), "%dP/%dD/%dM", &t.Prefill, &t.Decode, &t.Mixed)
		if err != nil || n != 3 || f[0] != "roles="+fmt.Sprintf("%dP/%dD/%dM", t.Prefill, t.Decode, t.Mixed) {
			return bad(f[0])
		}
	default:
		return bad(f[0])
	}
	seen := map[string]bool{}
	for _, field := range f[1:] {
		var key, val string
		var ok bool
		for _, op := range []string{">=", "<=", "="} {
			if key, val, ok = strings.Cut(field, op); ok {
				key += op
				break
			}
		}
		if !ok || seen[key] {
			return bad(field)
		}
		seen[key] = true
		switch key {
		case "router=":
			t.Router = val
		case "split>=", "merge<=":
			if !t.Dynamic {
				return bad(field)
			}
			n, err := strconv.Atoi(val)
			if err != nil {
				return bad(field)
			}
			if key == "split>=" {
				t.Split = n
			} else {
				t.Merge = n
			}
		default:
			return bad(field)
		}
	}
	if t.Dynamic && !(seen["split>="] && seen["merge<="]) {
		return NodeTheta{}, fmt.Errorf("parse node theta %q: dynamic needs split and merge", s)
	}
	return t, nil
}

// Candidate returns t as a Candidate for a node of numGPUs GPUs.
func (t NodeTheta) Candidate(numGPUs int) (Candidate, error) {
	c := Candidate{Name: t.String()}
	if numGPUs < 2 {
		return c, fmt.Errorf("node theta %s: need at least 2 gpus, have %d", t, numGPUs)
	}
	allMixed := t.Dynamic || t.Mixed == numGPUs
	switch {
	case allMixed && t.Router == "":
		return c, fmt.Errorf("node theta %s: mixed gpus need a router", t)
	case !allMixed && t.Router != "":
		return c, fmt.Errorf("node theta %s: router applies only when every gpu is mixed", t)
	}
	if t.Router != "" {
		r, err := parseRouter(t.Router, numGPUs)
		if err != nil {
			return c, fmt.Errorf("node theta %s: %w", t, err)
		}
		c.Router = r
	}
	if t.Dynamic {
		if t.Merge < 0 || t.Split <= t.Merge {
			return c, fmt.Errorf("node theta %s: need split > merge >= 0", t)
		}
		c.Policy = RoleSwitchPolicy{Split: t.Split, Merge: t.Merge}
		return c, nil
	}
	switch {
	case t.Prefill < 0 || t.Decode < 0 || t.Mixed < 0 || t.Prefill+t.Decode+t.Mixed != numGPUs:
		return c, fmt.Errorf("node theta %s: roles must sum to %d gpus", t, numGPUs)
	case t.Decode+t.Mixed == 0:
		return c, fmt.Errorf("node theta %s: no gpu decodes", t)
	case t.Decode > 0 && t.Prefill == 0:
		return c, fmt.Errorf("node theta %s: decode gpus need a prefill gpu", t)
	}
	c.Policy = pdsim.NewStaticRoleSplitPolicy(t.Prefill, t.Decode, t.Mixed)
	return c, nil
}

func parseRouter(name string, numGPUs int) (pdsim.Router, error) {
	switch name {
	case "round-robin":
		return pdsim.RoundRobinRouter{}, nil
	case "least-loaded":
		return pdsim.LeastLoadedRouter{}, nil
	}
	var g int
	if n, err := fmt.Sscanf(name, "pinned(%d)", &g); err == nil && n == 1 && name == fmt.Sprintf("pinned(%d)", g) {
		if g < 0 || g >= numGPUs {
			return nil, fmt.Errorf("router %s: gpu out of range", name)
		}
		return pdsim.PinnedRouter{GPU: g}, nil
	}
	return nil, fmt.Errorf("unknown router %q", name)
}

// NodeRouters are the routers NodeCandidates searches. PinnedRouter is a
// control and is not among them.
var NodeRouters = []string{"round-robin", "least-loaded"}

// NodeCandidates enumerates the node-level space on numGPUs GPUs: every
// valid static role split (all-mixed splits once per router in NodeRouters)
// and dynamic role switching over a grid of split and merge queue depths,
// routed least-loaded as llama-infer's serve.pd_roles does.
func NodeCandidates(numGPUs int) ([]Candidate, error) {
	var thetas []NodeTheta
	for p := 0; p <= numGPUs; p++ {
		for d := 0; p+d <= numGPUs; d++ {
			t := NodeTheta{Prefill: p, Decode: d, Mixed: numGPUs - p - d}
			if t.Decode+t.Mixed == 0 || t.Decode > 0 && t.Prefill == 0 {
				continue
			}
			if t.Mixed < numGPUs {
				thetas = append(thetas, t)
				continue
			}
			for _, r := range NodeRouters {
				t.Router = r
				thetas = append(thetas, t)
			}
		}
	}
	for _, split := range []int{2, 4, 8, 16} {
		for _, merge := range []int{0, 1} {
			thetas = append(thetas, NodeTheta{Dynamic: true, Split: split, Merge: merge, Router: "least-loaded"})
		}
	}
	cands := make([]Candidate, 0, len(thetas))
	for _, t := range thetas {
		c, err := t.Candidate(numGPUs)
		if err != nil {
			return nil, fmt.Errorf("node candidates: %w", err)
		}
		cands = append(cands, c)
	}
	return cands, nil
}

// RoleSwitchPolicy is a node-level pdsim.Policy. It splits the GPUs into
// prefill and decode halves when the prompt queue reaches Split and merges
// them back into mixed GPUs when the queue falls to Merge. The simulator
// enforces the minimum interval between role changes.
type RoleSwitchPolicy struct {
	Split, Merge int
}

func (p RoleSwitchPolicy) Name() string {
	return fmt.Sprintf("role-switch(split>=%d,merge<=%d)", p.Split, p.Merge)
}

func (p RoleSwitchPolicy) Decide(st pdsim.ClusterState) pdsim.Allocation {
	n := st.NumGPUs
	mixed := pdsim.Allocation{MixedGPUs: n}
	cur := st.CurrentAllocation
	if n < 2 || cur.PrefillGPUs+cur.DecodeGPUs+cur.MixedGPUs != n {
		cur = mixed
	}
	split := cur.PrefillGPUs > 0
	switch {
	case !split && st.QueuedPrompts >= p.Split:
		if n < 2 {
			return mixed
		}
		return pdsim.Allocation{PrefillGPUs: n / 2, DecodeGPUs: n - n/2}
	case split && st.QueuedPrompts <= p.Merge:
		return mixed
	}
	return cur
}

// Lane55Arms returns llama-infer's three serve.pd_roles arms on two GPUs
// as pdsim candidates:
//
//	mixed2   roles=0P/0D/2M router=least-loaded
//	split    roles=1P/1D/0M
//	dynamic  pdsim's ReactivePolicy, any prefill GPU read as split
//
// The dynamic arm is approximate: llama-infer drains a role change (GPU 0
// finishes its own requests first), while pdsim stalls the node to move
// live KV caches when decode capacity shrinks.
func Lane55Arms() []Candidate {
	return []Candidate{
		{Name: "lane55 mixed2", Policy: pdsim.NewStaticRoleSplitPolicy(0, 0, 2), Router: pdsim.LeastLoadedRouter{}},
		{Name: "lane55 split", Policy: pdsim.NewStaticRoleSplitPolicy(1, 1, 0)},
		{Name: "lane55 dynamic", Policy: lane55Dynamic{pdsim.NewReactivePolicy()}, Router: pdsim.LeastLoadedRouter{}},
	}
}

// lane55Dynamic is serve.pd_roles=dynamic: GPU 0 prefills for GPU 1
// whenever the policy asks for any prefill GPU, and is mixed otherwise.
type lane55Dynamic struct{ p pdsim.Policy }

func (d lane55Dynamic) Name() string { return "lane55-dynamic(" + d.p.Name() + ")" }

func (d lane55Dynamic) Decide(st pdsim.ClusterState) pdsim.Allocation {
	if d.p.Decide(st).PrefillGPUs > 0 {
		return pdsim.Allocation{PrefillGPUs: 1, DecodeGPUs: 1}
	}
	return pdsim.Allocation{MixedGPUs: 2}
}
