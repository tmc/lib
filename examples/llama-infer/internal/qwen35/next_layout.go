package qwen35

type nextProjectionRows struct {
	name string
	rows []int
}

// nextLinearRows converts head-grouped QKVZ and BA into the engine's
// separate QKV, Z, A and B projections. Q, K and V are contiguous
// within their respective ranges in the destination.
func nextLinearRows(c *Config) [4]nextProjectionRows {
	k, v := c.LinearKeyHeadDim, c.LinearValueHeadDim*c.LinearValueHeadsPerKeyHead()
	ratio := c.LinearValueHeadsPerKeyHead()
	out := [4]nextProjectionRows{{name: "in_proj_qkvz"}, {name: "in_proj_qkvz"}, {name: "in_proj_ba"}, {name: "in_proj_ba"}}
	appendRows := func(dst []int, start, n int) []int {
		for i := range n {
			dst = append(dst, start+i)
		}
		return dst
	}
	for part, width := range []int{k, k, v} {
		for head := range c.LinearNumKeyHeads {
			out[0].rows = appendRows(out[0].rows, head*(2*k+2*v)+part*k, width)
		}
	}
	for head := range c.LinearNumKeyHeads {
		out[1].rows = appendRows(out[1].rows, head*(2*k+2*v)+2*k+v, v)
		out[2].rows = appendRows(out[2].rows, head*2*ratio+ratio, ratio)
		out[3].rows = appendRows(out[3].rows, head*2*ratio, ratio)
	}
	return out
}
