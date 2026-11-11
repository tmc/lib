package cudalower_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

func cfg6() cudalower.MMACfg6 {
	return cudalower.MMACfg6{Name: "probe_cfg6_g1", Schedule: cudalower.MMACfg6HandSchedule()}
}

func TestUnsupportedSchedulesAndABI(t *testing.T) {
	for _, kind := range []string{"G2", "P2", "KS2", "NTN2", "stages4", "units2", "sortedABI", "zero"} {
		t.Run(kind, func(t *testing.T) {
			g := cfg6()
			switch kind {
			case "G2":
				g.Schedule.GEMM = 2
			case "P2":
				g.Schedule.ProducerWarps = 2
			case "KS2":
				g.Schedule.KPartitions = 2
			case "NTN2":
				g.Schedule.NTN = 2
			case "stages4":
				g.Schedule.Stages = 4
			case "units2":
				g.Schedule.Units = 2
			case "sortedABI":
				g.Schedule.ABI = "expert-sorted"
			case "zero":
				g.Schedule = cudalower.MMACfg6Schedule{}
			}
			if s, err := g.Source(); err == nil || s != "" {
				t.Fatal("unsupported descriptor emitted")
			}
			if _, err := g.Geometry(128, 132, 1); err == nil {
				t.Fatal("unsupported geometry accepted")
			}
		})
	}
}

func TestGeometryAndInputLimits(t *testing.T) {
	g := cfg6()
	for _, m := range []int{128, 256} {
		v, err := g.Geometry(m, 132, 1)
		if err != nil {
			t.Fatal(err)
		}
		if v.Block != [3]int{160, 1, 1} || v.Grid != [3]int{132, 1, 1} || v.DynamicSharedBytes != 69632+16*m || v.ABI != cudalower.MMACfg6RawABI {
			t.Fatalf("wrong source geometry %+v", v)
		}
	}
	for _, x := range [][3]int{{64, 132, 1}, {8193, 132, 1}, {128, 0, 1}, {128, 132, 0}, {128, 2147483647, 2}} {
		if _, err := g.Geometry(x[0], x[1], x[2]); err == nil {
			t.Fatal("invalid declared facts accepted")
		}
	}
}

func TestIdentityCoversFastAndNamespace(t *testing.T) {
	a := cfg6()
	id, err := a.SourceIdentity()
	if err != nil {
		t.Fatal(err)
	}
	fast := a
	fast.FastScales = true
	namespace := a
	namespace.Name = "other_cfg6"
	for _, test := range []struct {
		name string
		g    cudalower.MMACfg6
	}{{"fast", fast}, {"namespace", namespace}} {
		got, err := test.g.SourceIdentity()
		if err != nil {
			t.Fatalf("%s: source identity: %v", test.name, err)
		}
		source, err := test.g.Source()
		if err != nil {
			t.Fatalf("%s: source: %v", test.name, err)
		}
		sum := sha256.Sum256([]byte(source))
		if got != hex.EncodeToString(sum[:]) {
			t.Fatalf("%s: identity does not match actual source", test.name)
		}
		if id == got {
			t.Fatalf("%s: variant not source-bound", test.name)
		}
	}
}

// Exact _SRC16 bit locations from hand0ff942's literal Python table. This
// reference neither calls the production repacker nor its PackDequant2Words.
var src16 = [2][2][2][8]int{
	{{{4, 5, 6, 13, 20, 21, 22, 29}, {26, 27, 28, 3, 10, 11, 12, 19}}, {{0, 1, 2, 9, 16, 17, 18, 25}, {34, 35, 36, 43, 50, 51, 52, 59}}},
	{{{60, 61, 62, 37, 44, 45, 46, 53}, {30, 31, 48, 55, 14, 15, 32, 39}}, {{56, 57, 58, 33, 40, 41, 42, 49}, {38, 7, 8, 47, 54, 23, 24, 63}}},
}

func directPack(packed, scales []byte, n, k int) []byte {
	out := make([]byte, (n/32)*(k/256)*4608)
	code := func(row, col int) byte { return (packed[row*(k/2)+col/2] >> uint(4*(col%2))) & 15 }
	for unit := 0; unit < n/32; unit++ {
		for stage := 0; stage < k/256; stage++ {
			base := (unit*(k/256) + stage) * 4608
			for side := 0; side < 2; side++ {
				for lane := 0; lane < 32; lane++ {
					g, tt := lane/4, lane%4
					for cc := 0; cc < 4; cc++ {
						for h := 0; h < 2; h++ {
							row := side*n/2 + 16*unit + g + 8*h
							out[base+side*256+lane*8+cc*2+h] = scales[row*(k/16)+stage*16+cc*4+tt]
						}
						for pair := 0; pair < 2; pair++ {
							var bits uint64
							for j := 0; j < 2; j++ {
								for h := 0; h < 2; h++ {
									for dp := 0; dp < 2; dp++ {
										row := side*n/2 + 16*unit + g + 8*h
										for half := 0; half < 2; half++ {
											col := stage*256 + cc*64 + tt*16 + pair*8 + j*4 + 2*dp + half
											v := code(row, col)
											for b := 0; b < 4; b++ {
												bits |= uint64((v>>uint(b))&1) << uint(src16[j][h][dp][half*4+b])
											}
										}
									}
								}
							}
							dest := base + 512 + cc*1024 + side*512 + lane*16 + pair*8
							binary.LittleEndian.PutUint64(out[dest:], bits)
						}
					}
				}
			}
		}
	}
	return out
}

func TestExistingTwoWordProgramMatchesExactHandBitTable(t *testing.T) {
	for j := 0; j < 2; j++ {
		for h := 0; h < 2; h++ {
			for dp := 0; dp < 2; dp++ {
				for half := 0; half < 2; half++ {
					for bit := 0; bit < 4; bit++ {
						var codes [2]uint32
						r := h + 2*dp
						codes[j] = uint32(1) << uint(4*(2*r+half)+bit)
						q := cudalower.PackDequant2Words(codes[0], codes[1])
						actual := uint64(q[0]) | uint64(q[1])<<32
						want := uint64(1) << uint(src16[j][h][dp][4*half+bit])
						if actual != want {
							t.Fatalf("hand bit mapping differs j%d/h%d/dp%d/%d/%d: %x want%x", j, h, dp, half, bit, actual, want)
						}
					}
				}
			}
		}
	}
}

func TestRepackMatchesIndependentLiteralTable(t *testing.T) {
	for _, shape := range [][2]int{{32, 256}, {64, 512}, {128, 256}} {
		t.Run(fmt.Sprintf("%dx%d", shape[0], shape[1]), func(t *testing.T) {
			n, k := shape[0], shape[1]
			rng := rand.New(rand.NewPCG(14, 33))
			packed := make([]byte, n*k/2)
			scales := make([]byte, n*k/16)
			for i := range packed {
				packed[i] = byte(rng.Uint32())
			}
			for i := range scales {
				scales[i] = byte(rng.Uint32())
			}
			got, err := cudalower.RepackNVFP4MMACfg6(packed, scales, n, k)
			if err != nil {
				t.Fatal(err)
			}
			want := directPack(packed, scales, n, k)
			if got.Layout != cudalower.MMACfg6PackingTag || !bytes.Equal(got.Data, want) {
				t.Fatal("actual stream not hand_SRC16")
			}
			if err = got.Validate(false); err != nil {
				t.Fatal(err)
			}
			old, err := cudalower.RepackNVFP4Dequant9(packed, scales, n, k, true)
			if err != nil {
				t.Fatal(err)
			}
			if bytes.Equal(old, got.Data) {
				t.Fatal("wrong dequant9 layout indistinguishable")
			}
		})
	}
}

func TestPackingWrongTagsExtentsAndFastScales(t *testing.T) {
	p := make([]byte, 32*256/2)
	s := bytes.Repeat([]byte{0x38}, 32*256/16)
	w, err := cudalower.RepackNVFP4MMACfg6(p, s, 32, 256)
	if err != nil {
		t.Fatal(err)
	}
	if err = w.Validate(true); err != nil {
		t.Fatal(err)
	}
	bad := w
	bad.Layout = "WGMMA-two-word"
	if bad.Validate(false) == nil {
		t.Fatal("wrong layout tag accepted")
	}
	bad = w
	bad.Data = w.Data[:len(w.Data)-1]
	if bad.Validate(false) == nil {
		t.Fatal("truncation accepted")
	}
	for _, scale := range []byte{0, 0x80, 0x7f, 0xff} {
		bad = w
		bad.Data = append([]byte(nil), w.Data...)
		bad.Data[0] = scale
		if bad.Validate(true) == nil {
			t.Fatal("bad fast scale accepted")
		}
		if bad.Validate(false) != nil {
			t.Fatal("general lossless layout rejected")
		}
	}
	for _, shape := range [][2]int{{0, 256}, {31, 256}, {32, 128}, {int(^uint(0) >> 1), 256}} {
		if _, err = cudalower.RepackNVFP4MMACfg6(p, s, shape[0], shape[1]); err == nil {
			t.Fatal("invalid shape accepted")
		}
	}
}

func TestDequantAndFastScaleCPUModel(t *testing.T) {
	for code := 0; code < 16; code++ {
		word := uint32(code) * 0x11111111
		decoded := cudalower.Dequant2Words(cudalower.PackDequant2Words(word, word))
		for sf := 0; sf < 256; sf++ {
			if !cudalower.IsPositiveNormalE4M3(byte(sf)) {
				continue
			}
			scale := cudalower.ScaleE4M3ToBF16Fast(byte(sf))
			if scale != cudalower.ScaleE4M3ToBF16(byte(sf)) {
				t.Fatal("fast/general positive scale differs")
			}
			want := cudadtype.BF16bits(cudalower.FromE2M1(uint8(code)) * cudadtype.E4M3frombits(uint8(sf)) / 256)
			for _, reg := range decoded {
				actual := cudalower.MulBF16x2(reg, uint32(scale)|uint32(scale)<<16)
				if uint16(actual) != want || uint16(actual>>16) != want {
					t.Fatalf("CPU bf16 dequant scale mismatch code%d sf%x got%x want%x", code, sf, actual, want)
				}
			}
		}
	}
}

func producer() cudalower.MMACfg6RawProducer {
	return cudalower.MMACfg6RawProducer{ABI: cudalower.MMACfg6RawABI, OriginContractSHA256: "0ff942dc4e3b1e234d34e9b4c9e21bdcf17767784c38aadc57839d28a2d616e9", Packing: cudalower.MMACfg6PackingTag, GlobalScaleMultiplier: 256, Tokens: 128, LocalStart: 0,
		Hidden: cudalower.Tensor{Name: "x", DType: cudalower.BF16, Shape: []int{128, 4096}}, RawTopKIDs: cudalower.Tensor{Name: "raw_ids", DType: cudalower.I32, Shape: []int{128, 8}}, Packed: cudalower.Tensor{Name: "w13_src16", DType: cudalower.U8, Shape: []int{32, 256, 16, 4608}}, GlobalScales: cudalower.Tensor{Name: "gs_times256", DType: cudalower.F32, Shape: []int{32}}, Inter: cudalower.Tensor{Name: "inter_pairs", DType: cudalower.BF16, Shape: []int{128 * 8, 4096}}}
}

func TestRawProducerPlanPositiveNotCoreExtraction(t *testing.T) {
	g := cfg6()
	p, err := g.Plan(producer())
	if err != nil {
		t.Fatal(err)
	}
	if p.ABI != cudalower.MMACfg6RawABI || p.Measurement != "UNMEASURED" || p.CoreIRStatus != "HOLD_NO_RAW_ROUTE_PRODUCER_REGISTERED" || len(p.SourceSHA256) != 64 {
		t.Fatalf("plan promoted or incomplete %+v", p)
	}
}

func TestForeignProducerAndTensorABIRejected(t *testing.T) {
	for _, kind := range []string{"sorted", "source", "packing", "scale", "local", "ids_shape", "ids_type", "alias", "weight_shape", "inter_sorted"} {
		t.Run(kind, func(t *testing.T) {
			p := producer()
			switch kind {
			case "sorted":
				p.ABI = "grouped-sorted-rows"
			case "source":
				p.OriginContractSHA256 = "foreign"
			case "packing":
				p.Packing = "WGMMA-2Word"
			case "scale":
				p.GlobalScaleMultiplier = 1
			case "local":
				p.LocalStart = 32
			case "ids_shape":
				p.RawTopKIDs.Shape = []int{202}
			case "ids_type":
				p.RawTopKIDs.DType = cudalower.I64
			case "alias":
				p.Inter.Name = p.Hidden.Name
			case "weight_shape":
				p.Packed.Shape = []int{32, 8192, 2048}
			case "inter_sorted":
				p.Inter.Shape = []int{202, 4096}
			}
			if _, err := cfg6().Plan(p); err == nil {
				t.Fatal("foreign raw producer accepted")
			}
		})
	}
}

func renameTensor(p *cudalower.MMACfg6RawProducer, role, name string) {
	switch role {
	case "hidden":
		p.Hidden.Name = name
	case "ids":
		p.RawTopKIDs.Name = name
	case "weights":
		p.Packed.Name = name
	case "scales":
		p.GlobalScales.Name = name
	case "inter":
		p.Inter.Name = name
	}
}

func TestReservedScalarNamespaceRejectedForEveryTensor(t *testing.T) {
	for _, role := range []string{"hidden", "ids", "weights", "scales", "inter"} {
		for _, name := range []string{"original_M", "local_start", "actual_sms", "fresh_fit_per", "configured_bytes", "stream"} {
			t.Run(role+"/"+name, func(t *testing.T) {
				p := producer()
				renameTensor(&p, role, name)
				if _, err := cfg6().Plan(p); err == nil {
					t.Fatal("reserved scalar namespace accepted")
				}
			})
		}
	}
}

func TestNearbyNamesRemainValidAndArgumentsUnique(t *testing.T) {
	for _, role := range []string{"hidden", "ids", "weights", "scales", "inter"} {
		for _, name := range []string{"original_M_tensor", "local_start_input", "actual_sms_buffer", "fresh_fit_per_data", "configured_bytes_tensor", "stream_input"} {
			t.Run(role+"/"+name, func(t *testing.T) {
				p := producer()
				renameTensor(&p, role, name)
				plan, err := cfg6().Plan(p)
				if err != nil {
					t.Fatal(err)
				}
				seen := make(map[string]bool)
				for _, arg := range plan.Arguments {
					if seen[arg] {
						t.Fatalf("duplicate argument %s", arg)
					}
					seen[arg] = true
				}
				if plan.Measurement != "UNMEASURED" {
					t.Fatal("source metadata promoted")
				}
			})
		}
	}
}

func TestMMACfg6SourceIdentityMatchesBytes(t *testing.T) {
	g := cfg6()
	source, err := g.Source()
	if err != nil {
		t.Fatal(err)
	}
	id, err := g.SourceIdentity()
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte(source))
	if id != hex.EncodeToString(sum[:]) {
		t.Fatal("source identity does not match actual emitted bytes")
	}
}

func TestMMACfg6SupportedBounds(t *testing.T) {
	for _, m := range []int{65, 8192} {
		got, err := cfg6().SharedBytes(m)
		if err != nil || got != 69632+16*m {
			t.Fatalf("tokens %d: got %d, %v", m, got, err)
		}
	}
}

func TestMMACfg6RejectsSortedTileAndInvalidName(t *testing.T) {
	if cfg6().RejectTileBinding(cudalower.TileGEMM{Grouped: true, Gather: true}) == nil {
		t.Fatal("ordinary sorted-row Tile ABI accepted")
	}
	g := cfg6()
	g.Name = "invalid-name"
	if _, err := g.Source(); err == nil {
		t.Fatal("invalid C identifier accepted")
	}
}
