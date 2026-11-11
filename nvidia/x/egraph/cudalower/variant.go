package cudalower

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// Launch is a variant's tunable launch configuration. Zero fields do not
// apply to the variant's kernel.
type Launch struct {
	Block           int    `json:"block"`                      // threads per block
	Warps           int    `json:"warps"`                      // warps per block
	Stages          int    `json:"stages,omitempty"`           // cp.async ring depth
	TableAhead      int    `json:"table_ahead,omitempty"`      // page-table register prefetch depth (PagedAttention)
	SplitK          int    `json:"split_k,omitempty"`          // K splits (SkinnyGEMM)
	SplitKV         int    `json:"split_kv,omitempty"`         // keys per split (PagedAttention)
	KVDepth         int    `json:"kv_depth,omitempty"`         // 16-key tiles per warp per step (PagedAttention)
	KVHeads         int    `json:"kv_heads,omitempty"`         // KV heads per block (PagedAttention)
	DeviceSplits    bool   `json:"device_splits,omitempty"`    // split_kv is the least keys per split; the launcher sizes splits from the device
	Swizzle         bool   `json:"swizzle,omitempty"`          // 128B XOR-swizzled shared-memory K/V staging (PagedAttention)
	ClusterCombine  bool   `json:"cluster_combine,omitempty"`  // 8-CTA cluster DSMEM split-KV combine (PagedAttention)
	BM              int    `json:"bm,omitempty"`               // output tile rows (TileGEMM)
	BN              int    `json:"bn,omitempty"`               // output tile columns (TileGEMM)
	GroupM          int    `json:"group_m,omitempty"`          // CTA M-band size for L2 tile reuse (TileGEMM)
	StreamK         int    `json:"stream_k,omitempty"`         // persistent Stream-K grid size (TileGEMM)
	Swizzle128B     bool   `json:"swizzle_128b,omitempty"`     // 128B XOR-swizzled shared memory (TileGEMM WGMMA)
	WarpSpecialized bool   `json:"warp_specialized,omitempty"` // producer/consumer warpgroups on an mbarrier ring (TileGEMM)
	RowsPerBlock    int    `json:"rows_per_block,omitempty"`   // W rows per block (SkinnyGEMM)
	Unroll          int    `json:"unroll,omitempty"`           // loads in flight (SkinnyGEMM)
	Prefetch        int    `json:"prefetch,omitempty"`         // prefetched K steps per warp (SkinnyGEMM)
	MaxM            int    `json:"max_m,omitempty"`            // largest m the entry launches (SkinnyGEMM); 0 means any
	MMA             string `json:"mma,omitempty"`              // tensor-core instruction: mma.sync or wgmma
	SharedBytes     int    `json:"shared_bytes,omitempty"`     // dynamic shared memory
	Registers       int    `json:"registers,omitempty"`        // registers per thread from ptxas -v
	ptxasShared     int    // static shared memory bytes from ptxas -v
}

// A Variant is one emitted kernel configuration with the metadata an
// offline tuner needs: Key names the problem (op and shape, the same for
// every variant of it), Config names the tunables, and Source is a
// self-contained translation unit whose host entry is
//
//	void <Entry>(<Params>, cudaStream_t stream)
//
// and, for ctypes, extern "C" <Entry>_c with the same parameters.
type Variant struct {
	Name   string   `json:"name"`
	Op     string   `json:"op"`
	Key    string   `json:"key"`
	Config string   `json:"config"`
	Launch Launch   `json:"launch"`
	Entry  string   `json:"entry"`
	Params []string `json:"params"`
	SHA256 string   `json:"sha256"` // of Source
	Source string   `json:"-"`
}

func newVariant(name, op, key string, l Launch, params []string, src string) Variant {
	v := Variant{Name: name, Op: op, Key: key, Launch: l, Entry: name + "_launch", Params: params}
	v.Config = l.config()
	names := paramNames(params)
	src += fmt.Sprintf("extern \"C\" void %s_c(%s, cudaStream_t stream) {\n    %s(%s, stream);\n}\n",
		v.Entry, strings.Join(params, ", "), v.Entry, strings.Join(names, ", "))
	v.Source = src
	sum := sha256.Sum256([]byte(src))
	v.SHA256 = hex.EncodeToString(sum[:])
	return v
}

func (l Launch) config() string {
	var parts []string
	add := func(k string, v int) {
		if v != 0 {
			parts = append(parts, fmt.Sprintf("%s=%d", k, v))
		}
	}
	add("block", l.Block)
	add("warps", l.Warps)
	add("stages", l.Stages)
	add("table_ahead", l.TableAhead)
	add("split_k", l.SplitK)
	add("split_kv", l.SplitKV)
	add("kv_depth", l.KVDepth)
	add("kv_heads", l.KVHeads)
	add("bm", l.BM)
	add("bn", l.BN)
	add("group_m", l.GroupM)
	add("stream_k", l.StreamK)
	add("rows_per_block", l.RowsPerBlock)
	add("unroll", l.Unroll)
	add("prefetch", l.Prefetch)
	if l.MMA != "" {
		parts = append(parts, "mma="+l.MMA)
	}
	if l.Swizzle128B {
		parts = append(parts, "swizzle_128b")
	}
	if l.DeviceSplits {
		parts = append(parts, "device_splits")
	}
	if l.Swizzle {
		parts = append(parts, "swizzle")
	}
	if l.ClusterCombine {
		parts = append(parts, "cluster_combine")
	}
	return strings.Join(parts, ",")
}

func paramNames(params []string) []string {
	names := make([]string, len(params))
	for i, p := range params {
		f := strings.Fields(p)
		names[i] = f[len(f)-1]
	}
	return names
}

func epilogueKey(e Lambda, extras []Operand) string {
	s := "epi=" + e.String()
	for _, o := range extras {
		s += fmt.Sprintf(",%s:%v:%v", o.Name, o.DType, o.Broadcast)
	}
	return s
}

// Variant returns g's variant; Params start with int m.
func (g SkinnyGEMM) Variant() (Variant, error) {
	g, err := g.norm()
	if err != nil {
		return Variant{}, err
	}
	src, err := g.Source()
	if err != nil {
		return Variant{}, err
	}
	key := fmt.Sprintf("gemm/N=%d/K=%d/w=%v/out=%v/%s", g.N, g.K, g.Weight, g.Out, epilogueKey(g.Epilogue, g.Extras))
	l := Launch{Block: 32 * g.Warps, Warps: g.Warps, SplitK: g.SplitK, RowsPerBlock: g.RowsPerBlock, Unroll: g.Unroll, Prefetch: g.Prefetch, MaxM: g.MaxM}
	return newVariant(g.Name, "skinny_gemm", key, l, append([]string{"int m"}, g.params()...), src), nil
}

// Variant returns g's variant; Params start with int m (and, when
// Grouped, int max_rows, int experts).
func (g TileGEMM) Variant() (Variant, error) {
	g, err := g.norm()
	if err != nil {
		return Variant{}, err
	}
	src, err := g.Source()
	if err != nil {
		return Variant{}, err
	}
	key := fmt.Sprintf("gemm/N=%d/K=%d/w=%v/out=%v/%s", g.N, g.K, g.Weight, g.Out, epilogueKey(g.Epilogue, g.Extras))
	if g.Grouped || g.Gather {
		key += fmt.Sprintf("/grouped=%t/gather=%t", g.Grouped, g.Gather)
	}
	if g.GLU {
		key += "/glu"
	}
	if g.SumSq {
		key += "/sumsq"
	}
	groupM := g.GroupM
	if groupM <= 1 {
		groupM = 0
	}
	l := Launch{Block: 256, Warps: 8, Stages: g.Stages, BM: g.BM, BN: g.BN, GroupM: groupM, StreamK: g.StreamK, Swizzle128B: g.Swizzle128B, SharedBytes: g.SharedBytes(), MMA: "mma.sync"}
	if g.WGMMA {
		l.MMA = "wgmma"
	}
	if g.WarpSpecialized {
		l.Block, l.Warps, l.WarpSpecialized = 384, 12, true
	}
	head := []string{"int m"}
	if g.Grouped {
		head = append(head, "int max_rows", "int experts")
	}
	return newVariant(g.Name, "tile_gemm", key, l, append(head, g.params()[1:]...), src), nil
}

// Variant returns a's variant; Params start with int batch, int max_keys.
func (a PagedAttention) Variant() (Variant, error) {
	a, _, err := a.norm()
	if err != nil {
		return Variant{}, err
	}
	src, err := a.Source()
	if err != nil {
		return Variant{}, err
	}
	key := fmt.Sprintf("paged_attention/Hq=%d/Hkv=%d/qlen=%d/window=%d/page=%d/q=%v/out=%v/qscale=%s/smscale=%s",
		a.Hq, a.Hkv, a.QLen, a.Window, a.Page, a.Q, a.Out, floatLiteral(a.QScale), floatLiteral(a.SMScale))
	if a.QKFP8 {
		key += "/qkfp8"
	}
	if a.Gate {
		key += fmt.Sprintf("/gate=%d:%d:%s", a.GateStride, a.GateOffset, floatLiteral(a.GateEps))
	}
	tableAhead := a.TableAhead
	if tableAhead <= 1 {
		tableAhead = 0
	}
	l := Launch{
		Block:          128,
		Warps:          4,
		Stages:         a.Stages,
		TableAhead:     tableAhead,
		SplitKV:        a.Chunk,
		KVDepth:        a.Depth,
		KVHeads:        a.KVHeadsPerBlock,
		DeviceSplits:   a.DeviceSplits,
		Swizzle:        a.Swizzle,
		ClusterCombine: a.ClusterCombine,
	}
	if a.WGMMA {
		l.MMA = "wgmma"
	}
	return newVariant(a.Name, "paged_attention", key, l, append([]string{"int batch", "int max_keys"}, a.launchParams()...), src), nil
}

// SweepSkinnyGEMM returns the valid variants of base over rows per block
// {1, 2, 4}, warps {4, 8, 16}, split-K {1, 2, 4, 8} and unroll {2, 4},
// named base.Name + "_r<R>w<W>s<S>u<U>", plus, when base.Prefetch > 0,
// prefetched variants over prefetch {2, 4, 8} (with SplitK 1 and Unroll 1),
// named base.Name + "_r<R>w<W>p<P>".
func SweepSkinnyGEMM(base SkinnyGEMM) ([]Variant, error) {
	var vs []Variant
	for _, r := range []int{1, 2, 4} {
		for _, w := range []int{4, 8, 16} {
			for _, s := range []int{1, 2, 4, 8} {
				for _, u := range []int{2, 4} {
					g := base
					g.Name = fmt.Sprintf("%s_r%dw%ds%du%d", base.Name, r, w, s, u)
					g.RowsPerBlock, g.Warps, g.SplitK, g.Unroll, g.Prefetch = r, w, s, u, 0
					v, err := g.Variant()
					if err != nil {
						continue
					}
					vs = append(vs, v)
				}
			}
			if base.Prefetch > 0 {
				for _, p := range []int{2, 4, 8} {
					g := base
					g.Name = fmt.Sprintf("%s_r%dw%dp%d", base.Name, r, w, p)
					g.RowsPerBlock, g.Warps, g.SplitK, g.Unroll, g.Prefetch = r, w, 1, 1, p
					v, err := g.Variant()
					if err != nil {
						continue
					}
					vs = append(vs, v)
				}
			}
		}
	}
	if len(vs) == 0 {
		return nil, fmt.Errorf("sweep %s: no valid variant", base.Name)
	}
	return vs, nil
}

// SweepTileGEMM returns the valid variants of base over BM, BN in {64, 128}
// and 2 to 4 stages, named base.Name + "_m<BM>n<BN>s<S>", and, for BF16
// weights, WGMMA variants over BN in {64, 128, 256} and 2 to 4 stages,
// named base.Name + "_wg_n<BN>s<S>".
func SweepTileGEMM(base TileGEMM) ([]Variant, error) {
	var vs []Variant
	for _, bn := range []int{64, 128, 256} {
		for s := 2; s <= 4; s++ {
			g := base
			g.Name = fmt.Sprintf("%s_wg_n%ds%d", base.Name, bn, s)
			g.BM, g.BN, g.Stages, g.WGMMA = 128, bn, s, true
			if v, err := g.Variant(); err == nil {
				vs = append(vs, v)
			}
		}
	}
	for _, bm := range []int{64, 128} {
		for _, bn := range []int{64, 128} {
			for s := 2; s <= 4; s++ {
				g := base
				g.Name = fmt.Sprintf("%s_m%dn%ds%d", base.Name, bm, bn, s)
				g.BM, g.BN, g.Stages, g.WGMMA, g.Swizzle128B, g.Repacked = bm, bn, s, false, false, false
				v, err := g.Variant()
				if err != nil {
					continue
				}
				vs = append(vs, v)
			}
		}
	}
	if len(vs) == 0 {
		return nil, fmt.Errorf("sweep %s: no valid variant", base.Name)
	}
	return vs, nil
}

// SweepPagedAttention returns base's valid variants over keys per split
// {64, 128, 192, 256, 320, 384, 512, 1024} and, unless base sets Depth,
// depth {1, 2}, named base.Name + "_kv<C>" (depth 1) or "_kv<C>d2", plus,
// when base.WGMMA is set, WGMMA variants named base.Name + "_wg_kv<C>" (or
// "_wg_kv<C>d2"). Depth 2 is left out where its shared memory does not fit.
func SweepPagedAttention(base PagedAttention) ([]Variant, error) {
	depths := []int{1, 2}
	if base.Depth != 0 {
		depths = []int{base.Depth}
	}
	wgmmas := []bool{false}
	if base.WGMMA {
		wgmmas = []bool{true, false}
	}
	var vs []Variant
	for _, wg := range wgmmas {
		for _, d := range depths {
			for _, c := range []int{64, 128, 192, 256, 320, 384, 512, 1024} {
				a := base
				a.WGMMA = wg
				if wg {
					a.Name = fmt.Sprintf("%s_wg_kv%d", base.Name, c)
				} else {
					a.Name = fmt.Sprintf("%s_kv%d", base.Name, c)
				}
				if d > 1 {
					a.Name += fmt.Sprintf("d%d", d)
				}
				a.Chunk, a.Depth = c, d
				v, err := a.Variant()
				if err != nil && d > 1 && a.SharedBytes() > 48<<10 {
					continue
				}
				if err != nil {
					return nil, err
				}
				vs = append(vs, v)
			}
		}
	}
	return vs, nil
}

// A Route sends calls whose first argument (m, or batch for attention) is
// at most Max to Variant. Max 0 means no bound.
type Route struct {
	Max     int
	Variant Variant
}

// Dispatcher returns one translation unit holding every routed variant and
//
//	void <name>(<params>, cudaStream_t stream)
//
// (also extern "C" <name>_c) which calls the first route whose Max bounds
// the first argument. Every variant's parameters must be a subsequence of
// the longest one's, which the dispatcher takes; for example a split-K
// SkinnyGEMM's trailing workspace is passed only to it.
//
// The last route must be unbounded, so every m reaches a kernel, and a
// variant with a Launch.MaxM bound may only take a route whose Max is
// within it.
func Dispatcher(name string, routes []Route) (string, error) {
	if !cIdent(name) || len(routes) == 0 {
		return "", fmt.Errorf("dispatcher %q: bad name or no routes", name)
	}
	if last := routes[len(routes)-1]; last.Max != 0 {
		return "", fmt.Errorf("dispatcher %s: last route %s is bounded at %d; m > %d would launch nothing", name, last.Variant.Name, last.Max, last.Max)
	}
	for _, r := range routes {
		if err := r.check(); err != nil {
			return "", fmt.Errorf("dispatcher %s: %w", name, err)
		}
	}
	var params []string
	for _, r := range routes {
		if len(r.Variant.Params) > len(params) {
			params = r.Variant.Params
		}
	}
	names := paramNames(params)
	var b strings.Builder
	seen := make(map[string]bool)
	for _, r := range routes {
		if !seen[r.Variant.Name] {
			seen[r.Variant.Name] = true
			fmt.Fprintf(&b, "// variant %s %s %s sha256=%s\n", r.Variant.Name, r.Variant.Key, r.Variant.Config, r.Variant.SHA256)
			b.WriteString(r.Variant.Source)
		}
	}
	fmt.Fprintf(&b, "\ninline void %s(%s, cudaStream_t stream) {\n", name, strings.Join(params, ", "))
	for i, r := range routes {
		args, err := subsequence(r.Variant.Params, params, names)
		if err != nil {
			return "", fmt.Errorf("dispatcher %s: variant %s: %w", name, r.Variant.Name, err)
		}
		call := fmt.Sprintf("%s(%s, stream); return;", r.Variant.Entry, strings.Join(args, ", "))
		if r.Max > 0 {
			fmt.Fprintf(&b, "    if (%s <= %d) { %s }\n", names[0], r.Max, call)
		} else {
			fmt.Fprintf(&b, "    %s\n", call)
			if i != len(routes)-1 {
				return "", fmt.Errorf("dispatcher %s: unbounded route %s is not last", name, r.Variant.Name)
			}
		}
	}
	b.WriteString("}\n")
	fmt.Fprintf(&b, "extern \"C\" void %s_c(%s, cudaStream_t stream) {\n    %s(%s, stream);\n}\n",
		name, strings.Join(params, ", "), name, strings.Join(names, ", "))
	return b.String(), nil
}

// check reports whether r's variant launches every m that r routes to it.
func (r Route) check() error {
	maxM := r.Variant.Launch.MaxM
	switch {
	case maxM <= 0:
		return nil
	case r.Max == 0:
		return fmt.Errorf("variant %s launches m <= %d, not an unbounded route", r.Variant.Name, maxM)
	case r.Max > maxM:
		return fmt.Errorf("variant %s launches m <= %d, not m <= %d", r.Variant.Name, maxM, r.Max)
	}
	return nil
}

func subsequence(sub, full, names []string) ([]string, error) {
	var args []string
	j := 0
	for _, p := range sub {
		for j < len(full) && full[j] != p {
			j++
		}
		if j == len(full) {
			return nil, fmt.Errorf("parameter %q not in dispatcher parameters", p)
		}
		args = append(args, names[j])
		j++
	}
	return args, nil
}

// WriteVariants writes each variant to dir/<name>.cu and the metadata of
// all of them to dir/manifest.json.
func WriteVariants(dir string, vs []Variant) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("write variants: %w", err)
	}
	names := make(map[string]bool)
	for _, v := range vs {
		if names[v.Name] {
			return fmt.Errorf("write variants: duplicate name %s", v.Name)
		}
		names[v.Name] = true
		if err := os.WriteFile(filepath.Join(dir, v.Name+".cu"), []byte(v.Source), 0o644); err != nil {
			return fmt.Errorf("write variants: %w", err)
		}
	}
	sorted := slices.Clone(vs)
	slices.SortFunc(sorted, func(a, b Variant) int { return strings.Compare(a.Name, b.Name) })
	data, err := json.MarshalIndent(sorted, "", "  ")
	if err != nil {
		return fmt.Errorf("write variants: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), append(data, '\n'), 0o644); err != nil {
		return fmt.Errorf("write variants: %w", err)
	}
	return nil
}
