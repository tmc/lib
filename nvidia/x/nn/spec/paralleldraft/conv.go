// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import "fmt"

// Conv2 applies the two-tap causal depthwise convolution of DFlash-2 and
// DNeo to x, rows of width values, in independent blocks of block rows:
//
//	out[t][c] = x[t][c]·k(t,0,c) + x[t-1][c]·k(t,1,c)
//
// where x[t-1] is zero at the first row of each block, so no block sees
// another. The coefficient of tap j is base[j·width+c], plus, when dyn is
// not nil, the input-dependent correction dyn[(t·2+j)·groups + c/group]
// with groups = width/group.
//
// A static convolution (DFlash-2) passes dyn nil. DNeo passes the
// per-row projection of the convolution's own input; see
// [SplitConvProjection].
func Conv2(x []float32, width, block int, base, dyn []float32, group int) ([]float32, error) {
	if width < 1 || block < 1 || len(x)%(width*block) != 0 || len(base) != 2*width {
		return nil, fmt.Errorf("conv2: %w", errShape)
	}
	rows := len(x) / width
	groups := 0
	if dyn != nil {
		if group < 1 || width%group != 0 {
			return nil, fmt.Errorf("conv2: width %d not a multiple of group %d", width, group)
		}
		groups = width / group
		if len(dyn) != rows*2*groups {
			return nil, fmt.Errorf("conv2: %w", errShape)
		}
	}
	out := make([]float32, len(x))
	for t := range rows {
		for c := range width {
			k0, k1 := base[c], base[width+c]
			if dyn != nil {
				k0 += dyn[(t*2+0)*groups+c/group]
				k1 += dyn[(t*2+1)*groups+c/group]
			}
			// Explicit conversions round each product, so no fused
			// multiply-add: kernels match this bit for bit.
			v := float32(x[t*width+c] * k0)
			if t%block != 0 {
				v += float32(x[(t-1)*width+c] * k1)
			}
			out[t*width+c] = v
		}
	}
	return out, nil
}

// SplitConvProjection splits DNeo's convolution projection, rows of
// 4·groups values laid out [stage][tap][group], into the two corrections
// Conv2 takes: stage 0 wraps the sublayer's input, stage 1 its output.
// Both are computed from the same normalized input.
func SplitConvProjection(p []float32, groups int) (prepare, finish []float32, err error) {
	if groups < 1 || len(p)%(4*groups) != 0 {
		return nil, nil, fmt.Errorf("split conv projection: %w", errShape)
	}
	rows := len(p) / (4 * groups)
	prepare = make([]float32, 0, rows*2*groups)
	finish = make([]float32, 0, rows*2*groups)
	for r := range rows {
		row := p[r*4*groups:]
		prepare = append(prepare, row[:2*groups]...)
		finish = append(finish, row[2*groups:4*groups]...)
	}
	return prepare, finish, nil
}
