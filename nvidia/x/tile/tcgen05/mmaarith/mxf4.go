package mmaarith

// MXF4Dot models one kind::mxf4 scale_vec::2X instruction with 64 E2M1
// elements packed low nibble first and two UE8M0 scale factors per operand.
// The arithmetic follows the sf-tensor tcgen05 model described in the
// package documentation.
func MXF4Dot(a, b *[32]byte, scaleA, scaleB [2]byte, c uint32) uint32 {
	const minExp = -1024
	var sums [4]int64
	var groupExp, groupRaw, scaleExp [4]int
	maxProduct, maxScale := minExp, minExp
	for group := range sums {
		sa, sb := scaleA[group/2], scaleB[group/2]
		if sa == 255 || sb == 255 {
			return CanonicalNaN
		}
		scaleExp[group] = int(sa) + int(sb) - 254
		// E2M1 values are multiples of 1/2. Within one K=16 group
		// the scale is constant and products sum exactly in quarters.
		groupExp[group] = scaleExp[group] - 2
		groupRaw[group] = minExp
		for k := range 16 {
			i := 16*group + k
			shift := uint(i%2) * 4
			am, ar := decodeE2M1(a[i/2] >> shift)
			bm, br := decodeE2M1(b[i/2] >> shift)
			if am != 0 && bm != 0 {
				sums[group] += am * bm
				groupRaw[group] = max(groupRaw[group], ar+br+scaleExp[group])
			}
		}
		if groupRaw[group] != minExp {
			maxProduct = max(maxProduct, groupRaw[group])
			maxScale = max(maxScale, scaleExp[group])
		}
	}

	cval := decodeF32(c)
	switch cval.class {
	case fpNaN:
		return CanonicalNaN
	case fpPosInf, fpNegInf:
		return c
	}
	if maxProduct == minExp {
		if cval.mant == 0 {
			return 0
		}
		return c
	}
	// The largest product contributes at most four units at its raw
	// exponent, so even the 39-bit window and all 64 terms fit in int64.
	quantum := max(maxProduct-39, maxScale-35)
	cDominates := cval.mant != 0 && cval.rawExp >= maxProduct
	if cDominates {
		quantum = cval.rawExp - 35
	}
	cUnits := truncIntToQuantum(cval.mant, cval.valExp, quantum)
	sum := cUnits
	var units [4]int64
	for i := range sums {
		groupQuantum := quantum
		if cval.mant != 0 && cval.rawExp >= groupRaw[i] {
			groupQuantum = max(groupQuantum, cval.rawExp-35)
		}
		units[i] = truncIntToQuantum(sums[i], groupExp[i], groupQuantum) << uint(groupQuantum-quantum)
		sum += units[i]
	}
	out := roundIntToF32RZ(sum, quantum)
	if magnitude := out &^ f32SignMask; !cDominates && magnitude > 0 && magnitude < 1<<23 {
		sum = cUnits
		for i, u := range units {
			if scaleExp[i] == maxScale || truncIntToQuantum(u, quantum, -174) != 0 {
				sum += u
			}
		}
		out = roundIntToF32RZ(sum, quantum)
	}
	return out
}

// decodeE2M1 returns a signed value in half units and its raw exponent.
func decodeE2M1(bits byte) (int64, int) {
	exp := int(bits>>1) & 3
	raw := max(0, exp-1)
	mant := int64(bits & 1)
	if exp != 0 {
		mant = (2 + mant) << uint(raw)
	}
	if bits&8 != 0 {
		mant = -mant
	}
	return mant, raw
}
