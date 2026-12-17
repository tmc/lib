package main

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"

	"github.com/tmc/lib/nvidia/x/nn/parity"
)

// DS4's i32 dumps have no scores or weights. Keep their diagnostics
// separate from the full router verdict and its qualification receipt.
type routerIDReport struct {
	Scope            string      `json:"scope"`
	Passed           bool        `json:"passed"`
	Position         int         `json:"position"`
	Layers           int         `json:"layers"`
	RowsPerLayer     int         `json:"rows_per_layer"`
	TopK             int         `json:"top_k"`
	NumExperts       int         `json:"num_experts"`
	OrderOnly        int         `json:"order_only"`
	SetMismatch      int         `json:"set_mismatch"`
	FirstOrderOnly   *idMismatch `json:"first_order_only,omitempty"`
	FirstSetMismatch *idMismatch `json:"first_set_mismatch,omitempty"`
}

type idMismatch struct {
	Layer    int   `json:"layer"`
	Position int   `json:"position"`
	RefIDs   []int `json:"ref_ids"`
	CandIDs  []int `json:"cand_ids"`
}

func compareRouterIDs(ref, cand string, o parity.RouterOpts) (*routerIDReport, error) {
	if o.Position < 0 || o.TopK <= 0 || o.TopK > o.NumExperts || o.ExpectedLayers < 0 {
		return nil, fmt.Errorf("invalid router ID position, top-k, expert or layer count")
	}
	a, err := routerIDFiles(ref, o.Position)
	if err != nil {
		return nil, err
	}
	b, err := routerIDFiles(cand, o.Position)
	if err != nil {
		return nil, err
	}
	if len(a) == 0 || len(a) != len(b) || o.ExpectedLayers > 0 && len(a) != o.ExpectedLayers {
		return nil, fmt.Errorf("incomplete router ID coverage at position %d (ref=%d cand=%d expected=%d)", o.Position, len(a), len(b), o.ExpectedLayers)
	}
	r := &routerIDReport{Scope: "ids_only", Position: o.Position, Layers: len(a), TopK: o.TopK, NumExperts: o.NumExperts}
	for layer := range r.Layers {
		if a[layer] == "" || b[layer] == "" {
			return nil, fmt.Errorf("missing router IDs at layer %d position %d", layer, o.Position)
		}
		x, err := readRouterIDs(a[layer], o)
		if err != nil {
			return nil, err
		}
		y, err := readRouterIDs(b[layer], o)
		if err != nil {
			return nil, err
		}
		if layer == 0 {
			r.RowsPerLayer = len(x) / o.TopK
		}
		if len(x) != len(y) || len(x)/o.TopK != r.RowsPerLayer {
			return nil, fmt.Errorf("inconsistent router ID counts at layer %d (ref=%d cand=%d)", layer, len(x), len(y))
		}
		for row := range r.RowsPerLayer {
			lo, hi := row*o.TopK, (row+1)*o.TopK
			u, v := x[lo:hi], y[lo:hi]
			if slices.Equal(u, v) {
				continue
			}
			diff := &idMismatch{layer, o.Position + row, slices.Clone(u), slices.Clone(v)}
			slices.Sort(u)
			slices.Sort(v)
			if slices.Equal(u, v) {
				r.OrderOnly++
				if r.FirstOrderOnly == nil {
					r.FirstOrderOnly = diff
				}
			} else {
				r.SetMismatch++
				if r.FirstSetMismatch == nil {
					r.FirstSetMismatch = diff
				}
			}
		}
	}
	r.Passed = r.OrderOnly == 0 && r.SetMismatch == 0
	return r, nil
}

func routerIDFiles(dir string, pos int) (map[int]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	c := regexp.MustCompile(fmt.Sprintf(`^c_ffn_moe_topk-([0-9]+)_pos%d\.i32$`, pos))
	g := regexp.MustCompile(fmt.Sprintf(`^go-L([0-9]+)-router_ids-pos%d\.i32$`, pos))
	files := make(map[int]string)
	for _, e := range entries {
		m := c.FindStringSubmatch(e.Name())
		if m == nil {
			m = g.FindStringSubmatch(e.Name())
		}
		if m == nil {
			continue
		}
		layer, err := strconv.Atoi(m[1])
		if err != nil || files[layer] != "" {
			return nil, fmt.Errorf("invalid or duplicate router ID file %q", e.Name())
		}
		files[layer] = filepath.Join(dir, e.Name())
	}
	return files, nil
}

func readRouterIDs(path string, o parity.RouterOpts) ([]int, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(data) == 0 || len(data)%4 != 0 || len(data)/4%o.TopK != 0 {
		return nil, fmt.Errorf("%s: invalid router ID byte count %d for top-k %d", path, len(data), o.TopK)
	}
	ids := make([]int, len(data)/4)
	for i := range ids {
		id := int(int32(binary.LittleEndian.Uint32(data[4*i:])))
		if id < 0 || id >= o.NumExperts || slices.Contains(ids[i-i%o.TopK:i], id) {
			return nil, fmt.Errorf("%s: invalid or duplicate expert ID %d at index %d", path, id, i)
		}
		ids[i] = id
	}
	return ids, nil
}
