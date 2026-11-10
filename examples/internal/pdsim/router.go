package pdsim

import "fmt"

// GPULoad is one GPU's load as a Router sees it when a request arrives.
type GPULoad struct {
	// Queued is the number of requests routed to the GPU and still prefilling.
	Queued int
	// QueuedTokens is their remaining prompt tokens.
	QueuedTokens int
	// Active is the number of requests decoding on the GPU.
	Active int
}

// A Router assigns each arriving request to a GPU while every GPU is mixed.
// Route returns an index into loads; an index out of range is treated as 0.
type Router interface {
	Name() string
	Route(req RequestSpec, loads []GPULoad) int
}

// RoundRobinRouter sends request ID i to GPU i mod n.
type RoundRobinRouter struct{}

func (RoundRobinRouter) Name() string { return "round-robin" }

func (RoundRobinRouter) Route(req RequestSpec, loads []GPULoad) int {
	if len(loads) == 0 {
		return 0
	}
	return req.ID % len(loads)
}

// LeastLoadedRouter sends each request to the GPU with the fewest outstanding
// requests (queued plus active), breaking ties by the lowest index. It is the
// rule of llama-infer's serve.pd_roles=mixed2 router.
type LeastLoadedRouter struct{}

func (LeastLoadedRouter) Name() string { return "least-loaded" }

func (LeastLoadedRouter) Route(req RequestSpec, loads []GPULoad) int {
	best := 0
	for i, l := range loads {
		if l.Queued+l.Active < loads[best].Queued+loads[best].Active {
			best = i
		}
	}
	return best
}

// PinnedRouter sends every request to one GPU. It is a deliberately bad
// router, a control that a search must rank below the others.
type PinnedRouter struct{ GPU int }

func (r PinnedRouter) Name() string { return fmt.Sprintf("pinned(%d)", r.GPU) }

func (r PinnedRouter) Route(req RequestSpec, loads []GPULoad) int { return r.GPU }
