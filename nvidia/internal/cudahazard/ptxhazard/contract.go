package ptxhazard

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// An Interval is a closed range of integers [Lo, Hi].
type Interval struct {
	Lo, Hi int64
}

// A Product bounds the product of contract symbols: Terms[0] * Terms[1]
// * ... <= Max. It states a host check such as
// "if a*b > math.MaxInt32 { return err }".
type Product struct {
	Terms []string
	Max   int64
}

// A Contract bounds the inputs of a kernel entry: its integer parameters
// and its launch dimensions.
//
// Contract symbols name the inputs. A parameter is "p<i>" for the i-th
// formal parameter, or "p<i>@<off>" for the 32-bit or 64-bit field at
// byte offset off of a by-value struct parameter. Launch dimensions are
// "nctaid.x", "nctaid.y", "nctaid.z", "ntid.x", "ntid.y" and "ntid.z".
type Contract struct {
	// Params bounds parameters by symbol.
	Params map[string]Interval
	// Default bounds every 32-bit integer parameter not in Params.
	// Nil leaves those parameters unknown, and a site that depends on
	// one is Unranged.
	Default *Interval
	// Products bounds products of symbols.
	Products []Product
	// Grid bounds %nctaid and Block bounds %ntid, per dimension. A
	// .reqntid or .maxntid directive narrows Block.
	Grid, Block [3]Interval
}

// DefaultContract returns the contract that holds for any launch: every
// 32-bit integer parameter lies in [0, 2^31-1], as Triton's
// specialize_impl passes an int as i32 only if it fits and as a C++ int
// size is non-negative; the grid and block lie within the CUDA limits.
// It states no product bounds, so a product of two parameters is
// unbounded by it.
func DefaultContract() *Contract {
	return &Contract{
		Default: &Interval{0, math.MaxInt32},
		Grid:    [3]Interval{{1, math.MaxInt32}, {1, 65535}, {1, 65535}},
		Block:   [3]Interval{{1, 1024}, {1, 1024}, {1, 64}},
	}
}

// Bounds returns the interval of a contract symbol, and false if the
// contract leaves it unknown. width is the parameter's width in bits.
func (c *Contract) Bounds(sym string, width int) (Interval, bool) {
	if iv, ok := c.Params[sym]; ok {
		return iv, true
	}
	if d, ok := strings.CutPrefix(sym, "nctaid."); ok {
		return c.Grid[dim(d)], true
	}
	if d, ok := strings.CutPrefix(sym, "ntid."); ok {
		return c.Block[dim(d)], true
	}
	switch width {
	case 8:
		return Interval{0, math.MaxUint8}, true
	case 16:
		return Interval{0, math.MaxUint16}, true
	case 32:
		if c.Default != nil {
			return *c.Default, true
		}
	case 64:
		// 64-bit sizes are outside this pass's concern, except that a
		// narrowing cvt of one can wrap. Without a contract they are
		// non-negative and otherwise unbounded.
		if c.Default != nil {
			return Interval{0, vrCap}, true
		}
	}
	return Interval{}, false
}

func dim(d string) int {
	switch d {
	case "y":
		return 1
	case "z":
		return 2
	}
	return 0
}

// ForFunc returns c with Block narrowed by f's .reqntid or .maxntid.
func (c *Contract) ForFunc(f *ptxast.Func) *Contract {
	out := *c
	for _, a := range f.Attrs {
		if a.Name != ".reqntid" && a.Name != ".maxntid" {
			continue
		}
		for i, s := range strings.Split(a.Args, ",") {
			n, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64)
			if err != nil || i > 2 {
				break
			}
			lo := out.Block[i].Lo
			if a.Name == ".reqntid" {
				lo = n
			}
			out.Block[i] = Interval{lo, min(n, out.Block[i].Hi)}
		}
		if a.Args != "" && !strings.Contains(a.Args, ",") {
			// A one-dimensional block: y and z are 1.
			out.Block[1], out.Block[2] = Interval{1, 1}, Interval{1, 1}
		}
	}
	return &out
}

func (iv Interval) String() string {
	return fmt.Sprintf("[%d, %d]", iv.Lo, iv.Hi)
}
