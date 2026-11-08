// SPDX-License-Identifier: Apache-2.0

package cudamoe_test

import (
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/cudamoe"
)

func ExampleBuildCompactWorklist() {
	// 4 tokens, topK=2 across 8 experts; expert 2 is hot (3 tokens) with tileTokens=2.
	routes := []int32{
		2, 5,
		0, 2,
		2, 5,
		5, 0,
	}
	wl, err := cudamoe.BuildCompactWorklist(routes, 4, 2, 8, 2)
	if err != nil {
		panic(err)
	}
	fmt.Printf("active=%v maxLoad=%d tiles=%d\n", wl.ActiveExperts, wl.MaxExpertLoad, len(wl.TileAssignments))
	for _, tile := range wl.TileAssignments {
		fmt.Printf("expert=%d start=%d count=%d\n", tile.ExpertID, tile.StartOffset, tile.TokenCount)
	}
	// Output:
	// active=[0 2 5] maxLoad=3 tiles=5
	// expert=0 start=0 count=2
	// expert=2 start=2 count=2
	// expert=2 start=4 count=1
	// expert=5 start=5 count=2
	// expert=5 start=7 count=1
}

func ExampleEncodeBF16() {
	bits := cudamoe.EncodeBF16(1.5)
	fmt.Printf("0x%04x %.1f\n", bits, cudamoe.DecodeBF16(bits))
	// Output:
	// 0x3fc0 1.5
}

func ExampleDecodeBF16() {
	val := cudamoe.DecodeBF16(0x4000)
	fmt.Printf("%.1f\n", val)
	// Output:
	// 2.0
}

func ExampleSharedInputMultiProjBF16() {
	x := []uint16{
		cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(2), cudamoe.EncodeBF16(3),
	}
	w0 := []uint16{
		cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(0), cudamoe.EncodeBF16(1),
		cudamoe.EncodeBF16(0), cudamoe.EncodeBF16(2), cudamoe.EncodeBF16(0),
	}
	w1 := []uint16{
		cudamoe.EncodeBF16(2), cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(0),
	}
	outs, err := cudamoe.SharedInputMultiProjBF16(x, [][]uint16{w0, w1}, []int{2, 1}, 1, 3)
	if err != nil {
		panic(err)
	}
	fmt.Printf("proj0=%v proj1=%v\n", outs[0], outs[1])
	// Output:
	// proj0=[4 4] proj1=[4]
}

func ExampleSmallMMatMulBF16() {
	x := []uint16{
		cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(2),
		cudamoe.EncodeBF16(3), cudamoe.EncodeBF16(4),
	}
	w := []uint16{
		cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(1),
		cudamoe.EncodeBF16(2), cudamoe.EncodeBF16(0),
	}
	out, err := cudamoe.SmallMMatMulBF16(x, w, 2, 2, 2)
	if err != nil {
		panic(err)
	}
	fmt.Printf("%v\n", out)
	// Output:
	// [3 2 7 6]
}

func ExampleProjArgmaxEpilogueBF16() {
	x := []uint16{
		cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(2),
	}
	// Vocabulary of 3 tokens; tokens 1 and 2 tie at logit 4.0, lowest ID (1) wins.
	wVocab := []uint16{
		cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(1),
		cudamoe.EncodeBF16(2), cudamoe.EncodeBF16(1),
		cudamoe.EncodeBF16(0), cudamoe.EncodeBF16(2),
	}
	ids, vals, err := cudamoe.ProjArgmaxEpilogueBF16(x, wVocab, 1, 3, 2)
	if err != nil {
		panic(err)
	}
	fmt.Printf("id=%d logit=%.1f\n", ids[0], vals[0])
	// Output:
	// id=1 logit=4.0
}

func ExampleProjTopKEpilogueBF16() {
	x := []uint16{
		cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(2),
	}
	wVocab := []uint16{
		cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(1),
		cudamoe.EncodeBF16(2), cudamoe.EncodeBF16(1),
		cudamoe.EncodeBF16(0), cudamoe.EncodeBF16(2),
	}
	res, err := cudamoe.ProjTopKEpilogueBF16(x, wVocab, 1, 3, 2, 2)
	if err != nil {
		panic(err)
	}
	fmt.Printf("ids=%v vals=%v\n", res[0].TokenIDs, res[0].Values)
	// Output:
	// ids=[1 2] vals=[4 4]
}

func ExampleSelectRepeatedMeasuredDispatch() {
	baseline := []time.Duration{120 * time.Microsecond, 118 * time.Microsecond, 122 * time.Microsecond}
	candidate := []time.Duration{95 * time.Microsecond, 96 * time.Microsecond, 94 * time.Microsecond}
	wantIDs := []int32{42, 7, 19}
	gotIDs := []int32{42, 7, 19}

	dec := cudamoe.SelectRepeatedMeasuredDispatch(baseline, candidate, wantIDs, gotIDs, 1e-4, 1e-3)
	fmt.Printf("use=%v wins=%d/%d match=%v\n", dec.UseCandidate, dec.CandidateWins, dec.Trials, dec.BoundaryIDsMatch)
	// Output:
	// use=true wins=3/3 match=true
}
