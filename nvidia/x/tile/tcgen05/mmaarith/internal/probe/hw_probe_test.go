package probe

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

const sm103PreregisteredFile = "../../testdata/sm103a_preregistered.json"

var (
	updateSM103Preregistered = flag.Bool("update-sm103-preregistered", false, "regenerate testdata/sm103a_preregistered.json before a GB300 run")
	sm103HWFlag              = flag.Bool("sm103-hw", false, "require sm_100a/sm_103a CUDA hardware instead of skipping when absent")
	sm103ReceiptOut          = flag.String("sm103-receipt", "", "optional path to write GB300 hardware provenance and mismatch receipt JSON")
	sm103FuzzTiles           = flag.Int("sm103-fuzz-tiles", 4, "number of 128x256 (32,768-dot) tiles per (kind, distribution) in TestSM103HardwareFuzz")
	sm103FuzzSeed            = flag.Uint64("sm103-fuzz-seed", 0x103a2026, "deterministic PRNG seed for Stage 6B hardware differential fuzzing")
)

// TestSM103PreregisteredPredictions ALWAYS runs on CPU (zero GPU required).
// Following the preregistered-hypothesis pattern of quant/accumulate_confirm_test.go,
// it verifies that the committed testdata/sm103a_preregistered.json matches
// mmaarith.{BF16Dot,F16Dot,MXF8Dot} byte-for-byte, includes all 22 frozen B200
// hardware words, covers negation edge cases (a_neg/b_neg on NaN, +0, -0),
// UE8M0 boundary scales (0x00, 0x01, 0xfe, 0xff), N=256 two-chunk B scale
// placement, and Lane 5 hardware descriptors (IDESC_QK=0x04100490, IDESC_PV=0x04110490).
// When a host C++ compiler is available, it also cross-checks the Lane 5
// descriptor probes and N=256 two-chunk MXF8 tile through hostemu (umma.h)
// byte-for-byte.
func TestSM103PreregisteredPredictions(t *testing.T) {
	b200Raw, err := os.ReadFile(filepath.Join("..", "..", "testdata", "b200_hardware_vectors.json"))
	if err != nil {
		t.Fatalf("read testdata/b200_hardware_vectors.json: %v", err)
	}

	got, err := BuildSM103Preregistered(b200Raw)
	if err != nil {
		t.Fatalf("BuildSM103Preregistered: %v", err)
	}
	gotJSON, err := MarshalPreregisteredJSON(got)
	if err != nil {
		t.Fatalf("MarshalPreregisteredJSON: %v", err)
	}

	if *updateSM103Preregistered {
		if err := os.WriteFile(sm103PreregisteredFile, gotJSON, 0o644); err != nil {
			t.Fatalf("write %s: %v", sm103PreregisteredFile, err)
		}
	}

	wantJSON, err := os.ReadFile(sm103PreregisteredFile)
	if err != nil {
		t.Fatalf("read %s: %v (run with -update-sm103-preregistered before committing)", sm103PreregisteredFile, err)
	}
	if string(wantJSON) != string(gotJSON) {
		t.Fatalf("%s is stale; predictions are preregistered and must be committed before any GB300 hardware run", sm103PreregisteredFile)
	}

	// Verify all 22 frozen B200 hardware vectors are present and match their frozen words.
	if got.B200VectorCnt != 22 {
		t.Fatalf("b200_frozen_vector_count = %d, want 22", got.B200VectorCnt)
	}
	b200Count := 0
	var negBF16, negF16, negMXF8, ue8m0Boundary, chunk1Count int
	for _, p := range got.BF16 {
		if p.Category == "b200_frozen" {
			b200Count++
			if p.Expected != p.B200Expected {
				t.Errorf("%s: preregistered expected %s != frozen B200 %s", p.Name, p.Expected, p.B200Expected)
			}
		}
		if p.Category == "negation_edge" {
			negBF16++
		}
	}
	for _, p := range got.F16 {
		if p.Category == "b200_frozen" {
			b200Count++
			if p.Expected != p.B200Expected {
				t.Errorf("%s: preregistered expected %s != frozen B200 %s", p.Name, p.Expected, p.B200Expected)
			}
		}
		if p.Category == "negation_edge" {
			negF16++
		}
	}
	for _, p := range got.MXF8 {
		if p.Category == "b200_frozen" {
			b200Count++
			if p.Expected != p.B200Expected {
				t.Errorf("%s: preregistered expected %s != frozen B200 %s", p.Name, p.Expected, p.B200Expected)
			}
		}
		if p.Category == "negation_edge" {
			negMXF8++
		}
		if p.Category == "ue8m0_boundary" {
			ue8m0Boundary++
		}
		if p.TargetNCol >= 128 {
			chunk1Count++
		}
	}
	if b200Count != 22 {
		t.Fatalf("verified %d frozen B200 vectors in preregistered file, want 22", b200Count)
	}
	if negBF16 < 10 || negF16 < 6 || negMXF8 < 6 {
		t.Fatalf("insufficient negation edge cases: bf16=%d f16=%d mxf8=%d", negBF16, negF16, negMXF8)
	}
	if ue8m0Boundary < 10 || chunk1Count < 8 {
		t.Fatalf("insufficient UE8M0 boundary/chunk1 cases: ue8m0=%d chunk1=%d", ue8m0Boundary, chunk1Count)
	}
	if len(got.N256TwoChunk) != 4 {
		t.Fatalf("expected 4 N=256 two-chunk probes (sf_id 0..3), got %d", len(got.N256TwoChunk))
	}

	// Verify Lane 5 frozen FA4 descriptors are explicitly preregistered.
	var sawQK, sawPV bool
	for _, p := range got.Lane5Desc {
		if p.IDesc == fmtU32(IDescFA4QK) && p.M == 64 && !p.BMNMajor {
			sawQK = true
		}
		if p.IDesc == fmtU32(IDescFA4PV) && p.M == 64 && p.BMNMajor && p.SwizzleB {
			sawPV = true
		}
	}
	if !sawQK || !sawPV {
		t.Fatalf("Lane 5 descriptor probes missing frozen FA4 descriptors: sawQK=%v sawPV=%v", sawQK, sawPV)
	}

	// Cross-check Lane 5 descriptor probes and N=256 two-chunk MXF8 tile against hostemu (umma.h) on CPU.
	if _, err := hostemu.Compiler(); err == nil {
		for _, p := range got.Lane5Desc {
			aVals, bVals, expectedLanes := GenerateLane5DescTile(p)
			emuLanes, err := runHostEmuLane5Desc(t.TempDir(), p, aVals, bVals)
			if err != nil {
				t.Fatalf("hostemu Lane 5 probe %s: %v", p.Name, err)
			}
			if len(emuLanes) != len(expectedLanes) {
				t.Fatalf("hostemu Lane 5 probe %s len=%d, want %d", p.Name, len(emuLanes), len(expectedLanes))
			}
			for i := range expectedLanes {
				if emuLanes[i] != expectedLanes[i] {
					t.Fatalf("hostemu Lane 5 probe %s lane=%d col=%d: hostemu=0x%08x, preregistered=0x%08x",
						p.Name, i/p.N, i%p.N, emuLanes[i], expectedLanes[i])
				}
			}
			if gotHash := HashUint32LE(emuLanes); gotHash != p.ExpectedAllLanesSHA256 {
				t.Fatalf("hostemu Lane 5 probe %s sha256=%s, want %s", p.Name, gotHash, p.ExpectedAllLanesSHA256)
			}
		}

		// Verify N=256 two-chunk B scale-factor placement (sf_id=0 and sf_id=3) in hostemu.
		for _, p := range []SM103N256TwoChunkProbe{got.N256TwoChunk[0], got.N256TwoChunk[3]} {
			tile := GenerateN256TwoChunkTile(p.Seed, p.ScaleID)
			emuWords, err := runHostEmuMXF8N256(t.TempDir(), &tile)
			if err != nil {
				t.Fatalf("hostemu N=256 two-chunk %s: %v", p.Name, err)
			}
			if gotHash := HashUint32LE(emuWords); gotHash != p.ExpectedSHA256 {
				t.Fatalf("hostemu N=256 two-chunk %s sha256=%s, want %s", p.Name, gotHash, p.ExpectedSHA256)
			}
		}
		t.Logf("CPU hostemu cross-check verified %d Lane 5 descriptor tiles and N=256 two-chunk MXF8 tiles byte-for-byte", len(got.Lane5Desc))
	} else {
		t.Logf("hostemu C++ compiler unavailable on this host (%v); verified mmaarith preregistered predictions only", err)
	}

	t.Logf("verified preregistered %s: %d BF16, %d F16, %d MXF8 (all %d frozen B200 words), %d N=256 two-chunk, %d Lane 5 desc probes",
		sm103PreregisteredFile, len(got.BF16), len(got.F16), len(got.MXF8), b200Count, len(got.N256TwoChunk), len(got.Lane5Desc))
}

// TestSM103FuzzGeneratorsAndKernels ALWAYS runs on CPU and validates:
//   - SM103ProbeKernelsCUDA contains all required Blackwell tcgen05 PTX ops.
//   - All 5 Stage 6B targeted distributions deterministically generate valid
//     32,768-dot tiles and exercise boundary values (25-bit, -133, UE8M0 0x00/0xfe/0xff, NaN/Inf/-0).
//   - BitMismatch and HardwareRunReceipt JSON logging round-trips cleanly.
func TestSM103FuzzGeneratorsAndKernels(t *testing.T) {
	requiredTokens := []string{
		"probe_f16_mma",
		"probe_mxf8_mma",
		"probe_lane5_desc_f16",
		"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32",
		"tcgen05.dealloc.cta_group::1.sync.aligned.b32",
		"tcgen05.st.sync.aligned.32x32b.x16.b32",
		"tcgen05.ld.sync.aligned.32x32b.x16.b32",
		"tcgen05.cp.cta_group::1.32x128b.warpx4",
		"tcgen05.mma.cta_group::1.kind::f16",
		"tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X",
		"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64",
		"0x7fc00000u",
	}
	for _, tok := range requiredTokens {
		if !strings.Contains(SM103ProbeKernelsCUDA, tok) {
			t.Errorf("SM103ProbeKernelsCUDA missing required token %q", tok)
		}
	}

	// Verify descriptor encoders match frozen FA4 literals.
	if got := F16InstDesc(64, 64, true, false, false, false, false); got != IDescFA4QK {
		t.Fatalf("F16InstDesc(QK) = 0x%08x, want 0x%08x", got, IDescFA4QK)
	}
	if got := F16InstDesc(64, 64, true, false, false, false, true); got != IDescFA4PV {
		t.Fatalf("F16InstDesc(PV) = 0x%08x, want 0x%08x", got, IDescFA4PV)
	}

	// Verify all 5 targeted distributions generate deterministic 32,768-dot tiles
	// and mismatch logger records exact raw inputs on injected single-bit mutation.
	for i, dist := range AllFuzzDists() {
		seed := uint64(0x5eed0000 + i)
		bf16Tile := GenerateF16FuzzTile(seed, dist, true)
		bf16Ref := EvalF16FuzzTile(&bf16Tile)
		if len(bf16Ref) != SM103ProbeDotsPerTile {
			t.Fatalf("BF16 %s len=%d, want %d", dist, len(bf16Ref), SM103ProbeDotsPerTile)
		}
		// Inject 1 bit flip and confirm exact mismatch logging.
		mut := append([]uint32(nil), bf16Ref...)
		mut[17*SM103ProbeTileN+193] ^= 1
		total, mm, recs := CompareF16Tile("6b_fuzz", string(dist), 0, &bf16Tile, mut, 8)
		if total != SM103ProbeDotsPerTile || mm != 1 || len(recs) != 1 {
			t.Fatalf("CompareF16Tile(%s): total=%d mm=%d recs=%d", dist, total, mm, len(recs))
		}
		if recs[0].Row != 17 || recs[0].Col != 193 || len(recs[0].A) != 16 || len(recs[0].B) != 16 {
			t.Fatalf("CompareF16Tile(%s) bad record: %+v", dist, recs[0])
		}

		mxf8Tile := GenerateMXF8FuzzTile(seed, dist)
		mxf8Ref := EvalMXF8FuzzTile(&mxf8Tile)
		if len(mxf8Ref) != SM103ProbeDotsPerTile {
			t.Fatalf("MXF8 %s len=%d, want %d", dist, len(mxf8Ref), SM103ProbeDotsPerTile)
		}
		if dist == DistUE8M0Boundary {
			var saw00, sawFE, sawFF bool
			for _, sc := range mxf8Tile.ScaleB {
				if sc == 0x00 {
					saw00 = true
				}
				if sc == 0xfe {
					sawFE = true
				}
				if sc == 0xff {
					sawFF = true
				}
			}
			if !saw00 || !sawFE || !sawFF {
				t.Fatalf("DistUE8M0Boundary missing boundary scales: 00=%v fe=%v ff=%v", saw00, sawFE, sawFF)
			}
		}
		mutMX := append([]uint32(nil), mxf8Ref...)
		mutMX[127*SM103ProbeTileN+255] ^= 0x80000000
		totalMX, mmMX, recsMX := CompareMXF8Tile("6b_fuzz", string(dist), 0, &mxf8Tile, mutMX, 8)
		if totalMX != SM103ProbeDotsPerTile || mmMX != 1 || len(recsMX) != 1 {
			t.Fatalf("CompareMXF8Tile(%s): total=%d mm=%d recs=%d", dist, totalMX, mmMX, len(recsMX))
		}
		if recsMX[0].Row != 127 || recsMX[0].Col != 255 || recsMX[0].ScaleA == "" || recsMX[0].ScaleB == "" {
			t.Fatalf("CompareMXF8Tile(%s) bad record: %+v", dist, recsMX[0])
		}
	}

	// Verify receipt JSON serialization includes all required provenance fields.
	receipt := HardwareRunReceipt{
		SchemaVersion: 1,
		Mode:          "cpu_schema_check",
		Provenance: HardwareProvenance{
			TimestampUTC:      "2026-11-25T00:00:00Z",
			GPUUUID:           "GPU-00000000-0000-0000-0000-000000000000",
			DriverVersion:     "575.00.00",
			CUDAVersion:       "12.9",
			ComputeCapability: "10.3",
			SMArch:            "sm_103a",
			SMClockMHz:        2100,
		},
		Mismatches: []BitMismatch{},
		Passed:     true,
	}
	raw, err := json.Marshal(&receipt)
	if err != nil {
		t.Fatalf("marshal receipt: %v", err)
	}
	for _, key := range []string{"gpu_uuid", "driver_version", "cuda_version", "sm_arch", "sm_clock_mhz"} {
		if !strings.Contains(string(raw), `"`+key+`"`) {
			t.Errorf("receipt JSON missing required provenance key %q", key)
		}
	}
}

// TestSM103HardwareProbe runs Stage 6A on a real Blackwell sm_100a / sm_103a GPU
// (cleanly skips on CPU or non-sm_100/sm_103 hosts unless -sm103-hw is set).
func TestSM103HardwareProbe(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	dev, prov := requireBlackwellTCGen05Device(ctx, t)
	mod := compileSM103ProbeModule(t, dev, prov.SMArch)

	preregRaw, err := os.ReadFile(sm103PreregisteredFile)
	if err != nil {
		t.Fatalf("read %s: %v", sm103PreregisteredFile, err)
	}
	var prereg SM103PreregisteredFile
	if err := json.Unmarshal(preregRaw, &prereg); err != nil {
		t.Fatalf("unmarshal %s: %v", sm103PreregisteredFile, err)
	}
	preregHash := sha256.Sum256(preregRaw)

	summary := &Stage6ASummary{
		PreregisteredSHA256: hex.EncodeToString(preregHash[:]),
	}
	var mismatches []BitMismatch

	// 1. Run preregistered BF16 scalar probes.
	mmBF16 := runHWU16Preregistered(t, dev, mod, prereg.BF16, true)
	summary.BF16Checked = len(prereg.BF16)
	summary.BF16Mismatches = len(mmBF16)
	mismatches = append(mismatches, mmBF16...)

	// 2. Run preregistered F16 scalar probes.
	mmF16 := runHWU16Preregistered(t, dev, mod, prereg.F16, false)
	summary.F16Checked = len(prereg.F16)
	summary.F16Mismatches = len(mmF16)
	mismatches = append(mismatches, mmF16...)

	// 3. Run preregistered MXF8 scalar probes (including negation edges, UE8M0 0x00/0x01/0xfe/0xff, chunk-1 N>=128).
	mmMXF8 := runHWMXF8Preregistered(t, dev, mod, prereg.MXF8)
	summary.MXF8Checked = len(prereg.MXF8)
	summary.MXF8Mismatches = len(mmMXF8)
	mismatches = append(mismatches, mmMXF8...)

	// 4. Run full N=256 two-chunk B scale-factor TMEM placement tiles (sf_id 0..3).
	for tileIdx, p := range prereg.N256TwoChunk {
		tile := GenerateN256TwoChunkTile(p.Seed, p.ScaleID)
		obs := launchMXF8Tile(t, dev, mod, &tile)
		total, mm, recs := CompareMXF8Tile("6a_n256_two_chunk", p.Name, tileIdx, &tile, obs, 32)
		summary.N256TwoChunkDots += total
		summary.N256TwoChunkMismatch += mm
		mismatches = append(mismatches, recs...)
		if mm == 0 && HashUint32LE(obs) != p.ExpectedSHA256 {
			t.Errorf("%s: SHA-256 mismatch despite 0 word diffs", p.Name)
		}
	}

	// 5. Run Lane 5 hardware descriptor probes (IDESC_QK=0x04100490, IDESC_PV=0x04110490, etc.)
	// comparing sm_103a hardware byte-for-byte against BOTH mmaarith and hostemu (umma.h).
	_, emuErr := hostemu.Compiler()
	summary.Lane5HostEmuVerified = (emuErr == nil)
	for tileIdx, p := range prereg.Lane5Desc {
		aVals, bVals, expectedLanes := GenerateLane5DescTile(p)
		hwLanes := launchLane5DescTile(t, dev, mod, p, aVals, bVals)
		var emuLanes []uint32
		if emuErr == nil {
			var err error
			emuLanes, err = runHostEmuLane5Desc(t.TempDir(), p, aVals, bVals)
			if err != nil {
				t.Fatalf("hostemu %s: %v", p.Name, err)
			}
		}
		for i := range expectedLanes {
			summary.Lane5DescCellsChecked++
			hw := hwLanes[i]
			exp := expectedLanes[i]
			emu := exp
			if len(emuLanes) == len(expectedLanes) {
				emu = emuLanes[i]
			}
			if hw != exp || hw != emu {
				summary.Lane5DescMismatch++
				if len(mismatches) < 256 {
					kind := "f16"
					if p.BF16 {
						kind = "bf16"
					}
					mismatches = append(mismatches, BitMismatch{
						Stage:          "6a_lane5_desc",
						Kind:           kind,
						Name:           p.Name,
						Tile:           tileIdx,
						Row:            i / p.N,
						Col:            i % p.N,
						IDesc:          p.IDesc,
						C:              fmtU32(TMEMSentinelNaN),
						Expected:       fmtU32(exp),
						Observed:       fmtU32(hw),
						HostEmu:        fmtU32(emu),
						Classification: "unclassified_inspect_sm103a_vs_sm100a_or_port_bug",
					})
				}
			}
		}
	}

	receipt := HardwareRunReceipt{
		SchemaVersion: 1,
		Mode:          "stage_6a_probe",
		Provenance:    prov,
		Stage6A:       summary,
		Mismatches:    mismatches,
		Passed:        len(mismatches) == 0,
	}
	writeReceiptIfRequested(t, *sm103ReceiptOut, &receipt)

	t.Logf("Stage 6A on %s (%s, driver=%s, cuda=%s, clk=%dMHz): BF16=%d/%d F16=%d/%d MXF8=%d/%d N256=%d dots Lane5=%d cells mismatches=%d",
		prov.SMArch, prov.GPUUUID, prov.DriverVersion, prov.CUDAVersion, prov.SMClockMHz,
		summary.BF16Checked-summary.BF16Mismatches, summary.BF16Checked,
		summary.F16Checked-summary.F16Mismatches, summary.F16Checked,
		summary.MXF8Checked-summary.MXF8Mismatches, summary.MXF8Checked,
		summary.N256TwoChunkDots, summary.Lane5DescCellsChecked, len(mismatches))

	if len(mismatches) > 0 {
		b, _ := json.MarshalIndent(mismatches[:min(len(mismatches), 8)], "", "  ")
		t.Fatalf("Stage 6A detected %d bit mismatch(es) on %s (showing up to 8):\n%s", len(mismatches), prov.SMArch, b)
	}
}

// TestSM103HardwareFuzz runs Stage 6B high-volume differential hardware fuzzing
// on a real Blackwell sm_100a / sm_103a GPU, batching 128 x 256 = 32,768
// independent dot products per tcgen05.mma instruction across all 3 kinds and
// all 5 targeted distributions (cleanly skips on CPU hosts).
func TestSM103HardwareFuzz(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()

	dev, prov := requireBlackwellTCGen05Device(ctx, t)
	mod := compileSM103ProbeModule(t, dev, prov.SMArch)

	tilesPerDist := *sm103FuzzTiles
	if tilesPerDist < 1 {
		tilesPerDist = 1
	}
	baseSeed := *sm103FuzzSeed

	summary := &Stage6BSummary{
		Seed:         baseSeed,
		TilesPerDist: tilesPerDist,
	}
	var mismatches []BitMismatch
	const maxLoggedMismatches = 256

	for distIdx, dist := range AllFuzzDists() {
		// 1. BF16
		bf16Stats := Stage6BDistStats{Kind: "bf16", Distribution: string(dist), Tiles: tilesPerDist}
		for ti := 0; ti < tilesPerDist; ti++ {
			seed := baseSeed ^ uint64(0xbf160000+distIdx*1024+ti)
			tile := GenerateF16FuzzTile(seed, dist, true)
			obs := launchF16Tile(t, dev, mod, &tile)
			tot, mm, recs := CompareF16Tile("6b_fuzz", string(dist), ti, &tile, obs, maxLoggedMismatches-len(mismatches))
			bf16Stats.DotsChecked += int64(tot)
			bf16Stats.Mismatches += int64(mm)
			mismatches = append(mismatches, recs...)
		}
		summary.PerDistribution = append(summary.PerDistribution, bf16Stats)
		summary.TotalDots += bf16Stats.DotsChecked
		summary.TotalMismatches += bf16Stats.Mismatches

		// 2. F16
		f16Stats := Stage6BDistStats{Kind: "f16", Distribution: string(dist), Tiles: tilesPerDist}
		for ti := 0; ti < tilesPerDist; ti++ {
			seed := baseSeed ^ uint64(0x0f160000+distIdx*1024+ti)
			tile := GenerateF16FuzzTile(seed, dist, false)
			obs := launchF16Tile(t, dev, mod, &tile)
			tot, mm, recs := CompareF16Tile("6b_fuzz", string(dist), ti, &tile, obs, maxLoggedMismatches-len(mismatches))
			f16Stats.DotsChecked += int64(tot)
			f16Stats.Mismatches += int64(mm)
			mismatches = append(mismatches, recs...)
		}
		summary.PerDistribution = append(summary.PerDistribution, f16Stats)
		summary.TotalDots += f16Stats.DotsChecked
		summary.TotalMismatches += f16Stats.Mismatches

		// 3. MXF8 E4M3 / UE8M0 (N=256 two-chunk)
		mxf8Stats := Stage6BDistStats{Kind: "mxf8", Distribution: string(dist), Tiles: tilesPerDist}
		for ti := 0; ti < tilesPerDist; ti++ {
			seed := baseSeed ^ uint64(0xe4a30000+distIdx*1024+ti)
			tile := GenerateMXF8FuzzTile(seed, dist)
			obs := launchMXF8Tile(t, dev, mod, &tile)
			tot, mm, recs := CompareMXF8Tile("6b_fuzz", string(dist), ti, &tile, obs, maxLoggedMismatches-len(mismatches))
			mxf8Stats.DotsChecked += int64(tot)
			mxf8Stats.Mismatches += int64(mm)
			mismatches = append(mismatches, recs...)
		}
		summary.PerDistribution = append(summary.PerDistribution, mxf8Stats)
		summary.TotalDots += mxf8Stats.DotsChecked
		summary.TotalMismatches += mxf8Stats.Mismatches
	}

	receipt := HardwareRunReceipt{
		SchemaVersion: 1,
		Mode:          "stage_6b_fuzz",
		Provenance:    prov,
		Stage6B:       summary,
		Mismatches:    mismatches,
		Passed:        summary.TotalMismatches == 0,
	}
	writeReceiptIfRequested(t, *sm103ReceiptOut, &receipt)

	t.Logf("Stage 6B differential fuzzer on %s (%s): %d dot products checked, %d mismatches",
		prov.SMArch, prov.GPUUUID, summary.TotalDots, summary.TotalMismatches)

	if summary.TotalMismatches > 0 {
		b, _ := json.MarshalIndent(mismatches[:min(len(mismatches), 8)], "", "  ")
		t.Fatalf("Stage 6B detected %d bit mismatch(es) across %d dots on %s (showing up to 8):\n%s",
			summary.TotalMismatches, summary.TotalDots, prov.SMArch, b)
	}
}

// -----------------------------------------------------------------------------
// CUDA / NVRTC / Provenance / HostEmu Helpers
// -----------------------------------------------------------------------------

func requireBlackwellTCGen05Device(ctx context.Context, t *testing.T) (*cuda.Device, HardwareProvenance) {
	t.Helper()
	if os.Getenv("CUDA_SM103_HW") == "0" && !*sm103HWFlag {
		t.Skip("SKIPPED, NOT VERIFIED: CUDA_SM103_HW=0")
	}
	if err := driver.Load(""); err != nil {
		if *sm103HWFlag {
			t.Fatalf("-sm103-hw requested but CUDA driver unavailable: %v", err)
		}
		t.Skipf("SKIPPED, NOT VERIFIED: CUDA driver unavailable on this CPU host: %v", err)
	}
	if os.Getenv("GPU_LOCK_DISABLED") == "" && os.Getenv("CUDATEST_NO_LOCK") == "" {
		lease, err := lock.Acquire(ctx, lock.WithLabel(t.Name()))
		if err != nil {
			t.Fatalf("acquire GPU lock: %v", err)
		}
		t.Cleanup(func() { _ = lease.Release() })
	}
	if err := cuda.Init(); err != nil {
		t.Fatalf("cuda.Init: %v", err)
	}
	count, err := cuda.DeviceCount()
	if err != nil {
		t.Fatalf("cuda.DeviceCount: %v", err)
	}
	if count == 0 {
		if *sm103HWFlag {
			t.Fatal("-sm103-hw requested but CUDA driver reports 0 devices")
		}
		t.Skip("SKIPPED, NOT VERIFIED: CUDA driver reports 0 devices")
	}
	for ord := 0; ord < count; ord++ {
		dev, err := cuda.NewDevice(ord)
		if err != nil {
			t.Fatalf("cuda.NewDevice(%d): %v", ord, err)
		}
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			_ = dev.Close()
			t.Fatalf("ComputeCapability(%d): %v", ord, err)
		}
		if major == 10 && (minor == 0 || minor == 3) {
			t.Cleanup(func() { _ = dev.Close() })
			return dev, collectHardwareProvenance(dev, major, minor)
		}
		_ = dev.Close()
	}
	msg := "SKIPPED, NOT VERIFIED: no sm_100a (B200) or sm_103a (GB300) CUDA device found"
	if *sm103HWFlag {
		t.Fatal(msg)
	}
	t.Skip(msg)
	return nil, HardwareProvenance{}
}

func collectHardwareProvenance(dev *cuda.Device, major, minor int) HardwareProvenance {
	host, _ := os.Hostname()
	name, _ := dev.Name()
	smCount, _ := dev.MultiprocessorCount()
	clkKHz, _ := dev.Attribute(driver.DevAttrClockRate)
	drvInt, _ := driver.DriverGetVersion()

	uuidStr := "unknown"
	if u, err := dev.Raw().Uuid(); err == nil {
		b := u.Bytes
		uuidStr = fmt.Sprintf("GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
			b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
			b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15])
	}

	cudaVer := fmt.Sprintf("%d.%d", drvInt/1000, (drvInt%1000)/10)
	toolchain := "nvrtc"
	if nvMaj, nvMin, err := nvrtc.Version(); err == nil {
		toolchain = fmt.Sprintf("nvrtc-%d.%d", nvMaj, nvMin)
		cudaVer = fmt.Sprintf("%d.%d (driver %d.%d)", nvMaj, nvMin, drvInt/1000, (drvInt%1000)/10)
	}
	drvStr := fmt.Sprintf("%d.%d", drvInt/1000, (drvInt%1000)/10)
	curClkMHz := clkKHz / 1000
	maxClkMHz := clkKHz / 1000

	// Enrich driver version and live SM clock via nvidia-smi when present.
	if out, err := exec.Command("nvidia-smi",
		"--query-gpu=driver_version,clocks.current.sm,clocks.max.sm",
		"--format=csv,noheader,nounits",
		"-i", strconv.Itoa(dev.Ordinal())).Output(); err == nil {
		parts := strings.Split(strings.TrimSpace(string(out)), ",")
		if len(parts) >= 3 {
			if s := strings.TrimSpace(parts[0]); s != "" {
				drvStr = s
			}
			if v, err := strconv.Atoi(strings.TrimSpace(parts[1])); err == nil && v > 0 {
				curClkMHz = v
			}
			if v, err := strconv.Atoi(strings.TrimSpace(parts[2])); err == nil && v > 0 {
				maxClkMHz = v
			}
		}
	}

	return HardwareProvenance{
		TimestampUTC:        time.Now().UTC().Format(time.RFC3339),
		Hostname:            host,
		DeviceOrdinal:       dev.Ordinal(),
		DeviceName:          name,
		GPUUUID:             uuidStr,
		DriverVersion:       drvStr,
		DriverVersionInt:    drvInt,
		CUDAVersion:         cudaVer,
		ComputeCapability:   fmt.Sprintf("%d.%d", major, minor),
		SMArch:              fmt.Sprintf("sm_%d%da", major, minor),
		SMClockMHz:          curClkMHz,
		MaxSMClockMHz:       maxClkMHz,
		MultiprocessorCount: smCount,
		Toolchain:           toolchain,
	}
}

func compileSM103ProbeModule(t *testing.T, dev *cuda.Device, arch string) *cuda.Module {
	t.Helper()
	prog, err := nvrtc.CreateProgram(SM103ProbeKernelsCUDA, "sm103_mmaarith_probe.cu")
	if err != nil {
		t.Fatalf("nvrtc.CreateProgram: %v", err)
	}
	defer func() { _ = prog.Destroy() }()
	if err := prog.Compile("--gpu-architecture=" + arch); err != nil {
		logText, _ := prog.Log()
		t.Fatalf("nvrtc.Compile(%s): %v\n%s", arch, err, logText)
	}
	cubin, err := prog.CUBIN()
	if err != nil {
		t.Fatalf("nvrtc.CUBIN(%s): %v", arch, err)
	}
	var rawMod driver.Module
	if err := dev.WithContext(func() error {
		var loadErr error
		rawMod, loadErr = driver.ModuleLoadData(cubin)
		return loadErr
	}); err != nil {
		t.Fatalf("driver.ModuleLoadData(%s): %v", arch, err)
	}
	mod, err := cuda.OwnModule(dev, rawMod)
	if err != nil {
		_ = dev.WithContext(rawMod.Close)
		t.Fatalf("cuda.OwnModule(%s): %v", arch, err)
	}
	t.Cleanup(func() { _ = mod.Close() })
	return mod
}

func launchF16Tile(t *testing.T, dev *cuda.Device, mod *cuda.Module, tile *F16FuzzTile) []uint32 {
	t.Helper()
	fn, err := mod.Function("probe_f16_mma")
	if err != nil {
		t.Fatalf("Function(probe_f16_mma): %v", err)
	}
	out := make([]uint32, SM103ProbeDotsPerTile)
	err = dev.WithContext(func() error {
		ga, err := cuda.Alloc[uint16](dev, len(tile.A))
		if err != nil {
			return err
		}
		defer ga.Close()
		if err := ga.CopyFromHost(tile.A); err != nil {
			return err
		}
		gb, err := cuda.Alloc[uint16](dev, len(tile.B))
		if err != nil {
			return err
		}
		defer gb.Close()
		if err := gb.CopyFromHost(tile.B); err != nil {
			return err
		}
		gc, err := cuda.Alloc[uint32](dev, len(tile.C))
		if err != nil {
			return err
		}
		defer gc.Close()
		if err := gc.CopyFromHost(tile.C); err != nil {
			return err
		}
		gd, err := cuda.Alloc[uint32](dev, len(out))
		if err != nil {
			return err
		}
		defer gd.Close()
		var enableD uint32
		if tile.EnableD {
			enableD = 1
		}
		if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(128, 1, 1).SharedMem(16384).Launch(ga, gb, gc, tile.IDesc, enableD, gd); err != nil {
			return fmt.Errorf("launch probe_f16_mma: %w", err)
		}
		return gd.CopyToHost(out)
	})
	if err != nil {
		t.Fatalf("launchF16Tile: %v", err)
	}
	return out
}

func launchMXF8Tile(t *testing.T, dev *cuda.Device, mod *cuda.Module, tile *MXF8FuzzTile) []uint32 {
	t.Helper()
	fn, err := mod.Function("probe_mxf8_mma")
	if err != nil {
		t.Fatalf("Function(probe_mxf8_mma): %v", err)
	}
	out := make([]uint32, SM103ProbeDotsPerTile)
	err = dev.WithContext(func() error {
		ga, err := cuda.Alloc[uint8](dev, len(tile.A))
		if err != nil {
			return err
		}
		defer ga.Close()
		if err := ga.CopyFromHost(tile.A); err != nil {
			return err
		}
		gb, err := cuda.Alloc[uint8](dev, len(tile.B))
		if err != nil {
			return err
		}
		defer gb.Close()
		if err := gb.CopyFromHost(tile.B); err != nil {
			return err
		}
		gsa, err := cuda.Alloc[uint8](dev, len(tile.SFA))
		if err != nil {
			return err
		}
		defer gsa.Close()
		if err := gsa.CopyFromHost(tile.SFA); err != nil {
			return err
		}
		gsb, err := cuda.Alloc[uint8](dev, len(tile.SFB))
		if err != nil {
			return err
		}
		defer gsb.Close()
		if err := gsb.CopyFromHost(tile.SFB); err != nil {
			return err
		}
		gc, err := cuda.Alloc[uint32](dev, len(tile.C))
		if err != nil {
			return err
		}
		defer gc.Close()
		if err := gc.CopyFromHost(tile.C); err != nil {
			return err
		}
		gd, err := cuda.Alloc[uint32](dev, len(out))
		if err != nil {
			return err
		}
		defer gd.Close()
		var enableD uint32
		if tile.EnableD {
			enableD = 1
		}
		if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(128, 1, 1).SharedMem(16384).Launch(ga, gb, gsa, gsb, gc, tile.IDesc, enableD, gd); err != nil {
			return fmt.Errorf("launch probe_mxf8_mma: %w", err)
		}
		return gd.CopyToHost(out)
	})
	if err != nil {
		t.Fatalf("launchMXF8Tile: %v", err)
	}
	return out
}

func launchLane5DescTile(t *testing.T, dev *cuda.Device, mod *cuda.Module, p SM103Lane5DescProbe, aVals, bVals []uint16) []uint32 {
	t.Helper()
	fn, err := mod.Function("probe_lane5_desc_f16")
	if err != nil {
		t.Fatalf("Function(probe_lane5_desc_f16): %v", err)
	}
	idesc, err := ParseHexU32(p.IDesc)
	if err != nil {
		t.Fatalf("parse idesc %q: %v", p.IDesc, err)
	}
	out := make([]uint32, 128*p.N)
	b2i := func(v bool) int32 {
		if v {
			return 1
		}
		return 0
	}
	err = dev.WithContext(func() error {
		ga, err := cuda.Alloc[uint16](dev, len(aVals))
		if err != nil {
			return err
		}
		defer ga.Close()
		if err := ga.CopyFromHost(aVals); err != nil {
			return err
		}
		gb, err := cuda.Alloc[uint16](dev, len(bVals))
		if err != nil {
			return err
		}
		defer gb.Close()
		if err := gb.CopyFromHost(bVals); err != nil {
			return err
		}
		gd, err := cuda.Alloc[uint32](dev, len(out))
		if err != nil {
			return err
		}
		defer gd.Close()
		if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(128, 1, 1).SharedMem(40960).Launch(
			ga, gb, idesc, int32(p.M), int32(p.N), int32(p.KSteps),
			b2i(p.SwizzleA), b2i(p.SwizzleB), b2i(p.BMNMajor), gd); err != nil {
			return fmt.Errorf("launch probe_lane5_desc_f16: %w", err)
		}
		return gd.CopyToHost(out)
	})
	if err != nil {
		t.Fatalf("launchLane5DescTile(%s): %v", p.Name, err)
	}
	return out
}

func runHWU16Preregistered(t *testing.T, dev *cuda.Device, mod *cuda.Module, probes []SM103U16Probe, bf16 bool) []BitMismatch {
	t.Helper()
	type negKey struct{ aNeg, bNeg bool }
	groups := map[negKey][]SM103U16Probe{}
	var order []negKey
	for _, p := range probes {
		k := negKey{p.ANeg, p.BNeg}
		if _, ok := groups[k]; !ok {
			order = append(order, k)
		}
		groups[k] = append(groups[k], p)
	}
	kind := "f16"
	if bf16 {
		kind = "bf16"
	}
	var mismatches []BitMismatch
	for gIdx, k := range order {
		ps := groups[k]
		for start := 0; start < len(ps); start += SM103ProbeTileM {
			chunk := ps[start:min(start+SM103ProbeTileM, len(ps))]
			tile := F16FuzzTile{
				BF16:    bf16,
				ANeg:    k.aNeg,
				BNeg:    k.bNeg,
				EnableD: true,
				IDesc:   F16InstDesc(SM103ProbeTileM, SM103ProbeTileN, bf16, k.aNeg, k.bNeg, false, false),
				A:       make([]uint16, SM103ProbeTileM*16),
				B:       make([]uint16, SM103ProbeTileN*16),
				C:       make([]uint32, SM103ProbeDotsPerTile),
			}
			for slot, p := range chunk {
				for j := range 16 {
					av, _ := ParseHexU16(p.A[j])
					bv, _ := ParseHexU16(p.B[j])
					tile.A[slot*16+j] = av
					tile.B[slot*16+j] = bv
				}
				cv, _ := ParseHexU32(p.C)
				tile.C[slot*SM103ProbeTileN+slot] = cv
			}
			obs := launchF16Tile(t, dev, mod, &tile)
			for slot, p := range chunk {
				want, _ := ParseHexU32(p.Expected)
				got := obs[slot*SM103ProbeTileN+slot]
				if got != want {
					mismatches = append(mismatches, BitMismatch{
						Stage:          "6a_preregistered",
						Kind:           kind,
						Name:           p.Name,
						Tile:           gIdx,
						Row:            slot,
						Col:            slot,
						IDesc:          fmtU32(tile.IDesc),
						A:              p.A,
						B:              p.B,
						C:              p.C,
						ANeg:           p.ANeg,
						BNeg:           p.BNeg,
						EnableD:        true,
						Expected:       p.Expected,
						Observed:       fmtU32(got),
						Classification: "unclassified_inspect_sm103a_vs_sm100a_or_port_bug",
					})
				}
			}
		}
	}
	return mismatches
}

func runHWMXF8Preregistered(t *testing.T, dev *cuda.Device, mod *cuda.Module, probes []SM103MXF8Probe) []BitMismatch {
	t.Helper()
	type groupKey struct {
		aNeg, bNeg   bool
		sfAID, sfBID uint8
	}
	groups := map[groupKey][]SM103MXF8Probe{}
	var order []groupKey
	for _, p := range probes {
		k := groupKey{p.ANeg, p.BNeg, p.ScaleAID, p.ScaleBID}
		if _, ok := groups[k]; !ok {
			order = append(order, k)
		}
		groups[k] = append(groups[k], p)
	}
	var mismatches []BitMismatch
	for gIdx, k := range order {
		ps := groups[k]
		for start := 0; start < len(ps); start += SM103ProbeTileM {
			chunk := ps[start:min(start+SM103ProbeTileM, len(ps))]
			tile := MXF8FuzzTile{
				ANeg:    k.aNeg,
				BNeg:    k.bNeg,
				EnableD: true,
				ScaleAD: k.sfAID,
				ScaleBD: k.sfBID,
				IDesc:   MXF8InstDesc(SM103ProbeTileN, k.aNeg, k.bNeg, k.sfAID, k.sfBID),
				A:       make([]byte, SM103ProbeTileM*32),
				B:       make([]byte, SM103ProbeTileN*32),
				SFA:     make([]byte, 512),
				SFB:     make([]byte, 1024),
				ScaleA:  make([]byte, SM103ProbeTileM),
				ScaleB:  make([]byte, SM103ProbeTileN),
				C:       make([]uint32, SM103ProbeDotsPerTile),
			}
			// Default unused scale slots to 0x7f (1.0).
			for i := range tile.ScaleA {
				tile.ScaleA[i] = 0x7f
			}
			for i := range tile.ScaleB {
				tile.ScaleB[i] = 0x7f
			}
			usedCol := make([]bool, SM103ProbeTileN)
			colOf := make([]int, len(chunk))
			for slot, p := range chunk {
				col := slot
				if p.TargetNCol > 0 && p.TargetNCol < SM103ProbeTileN && !usedCol[p.TargetNCol] {
					col = p.TargetNCol
				} else {
					for usedCol[col] {
						col = (col + 1) % SM103ProbeTileN
					}
				}
				usedCol[col] = true
				colOf[slot] = col

				for j := range 32 {
					av, _ := ParseHexU8(p.A[j])
					bv, _ := ParseHexU8(p.B[j])
					tile.A[slot*32+j] = av
					tile.B[col*32+j] = bv
				}
				sa, _ := ParseHexU8(p.ScaleA)
				sb, _ := ParseHexU8(p.ScaleB)
				tile.ScaleA[slot] = sa
				tile.ScaleB[col] = sb
				cv, _ := ParseHexU32(p.C)
				tile.C[slot*SM103ProbeTileN+col] = cv
			}
			for r := 0; r < SM103ProbeTileM; r++ {
				var atom [4]byte
				atom[k.sfAID] = tile.ScaleA[r]
				PackMXF8ScaleAtom(tile.SFA, r, atom)
			}
			for c := 0; c < SM103ProbeTileN; c++ {
				var atom [4]byte
				atom[k.sfBID] = tile.ScaleB[c]
				PackMXF8ScaleAtom(tile.SFB, c, atom)
			}

			obs := launchMXF8Tile(t, dev, mod, &tile)
			for slot, p := range chunk {
				col := colOf[slot]
				want, err := MXF8CurrentWord(p)
				if err != nil {
					t.Fatal(err)
				}
				got := obs[slot*SM103ProbeTileN+col]
				if got != want {
					mismatches = append(mismatches, BitMismatch{
						Stage:          "6a_preregistered",
						Kind:           "mxf8",
						Name:           p.Name,
						Tile:           gIdx,
						Row:            slot,
						Col:            col,
						IDesc:          fmtU32(tile.IDesc),
						A:              p.A,
						B:              p.B,
						ScaleA:         p.ScaleA,
						ScaleB:         p.ScaleB,
						ScaleAID:       p.ScaleAID,
						ScaleBID:       p.ScaleBID,
						C:              p.C,
						ANeg:           p.ANeg,
						BNeg:           p.BNeg,
						EnableD:        true,
						Expected:       fmtU32(want),
						Observed:       fmtU32(got),
						Classification: "unclassified_inspect_sm103a_vs_sm100a_or_port_bug",
					})
				}
			}
		}
	}
	return mismatches
}

func runHostEmuLane5Desc(dir string, p SM103Lane5DescProbe, aVals, bVals []uint16) ([]uint32, error) {
	idesc, err := ParseHexU32(p.IDesc)
	if err != nil {
		return nil, err
	}
	b2i := func(v bool) int {
		if v {
			return 1
		}
		return 0
	}
	encU16 := func(vs []uint16) []byte {
		b := make([]byte, 2*len(vs))
		for i, v := range vs {
			binary.LittleEndian.PutUint16(b[2*i:], v)
		}
		return b
	}
	launch := fmt.Sprintf(
		"eg_emu_launch(dim3(1), dim3(128), 40960, hostemu_lane5_desc_f16, a, b, %#xu, %d, %d, %d, %d, %d, %d, out)",
		idesc, p.M, p.N, p.KSteps, b2i(p.SwizzleA), b2i(p.SwizzleB), b2i(p.BMNMajor),
	)
	res, err := hostemu.Run(context.Background(), dir, hostemu.Program{
		Source: HostEmuLane5DescSource,
		Launch: launch,
		Buffers: []hostemu.Buffer{
			{Name: "a", CType: "uint16_t", Data: encU16(aVals)},
			{Name: "b", CType: "uint16_t", Data: encU16(bVals)},
			{Name: "out", CType: "uint32_t", Data: hostemu.Poison(4 * 128 * p.N)},
		},
	})
	if err != nil {
		return nil, err
	}
	outBytes := res["out"]
	out := make([]uint32, 128*p.N)
	for i := range out {
		out[i] = binary.LittleEndian.Uint32(outBytes[4*i : 4*i+4])
	}
	return out, nil
}

func runHostEmuMXF8N256(dir string, tile *MXF8FuzzTile) ([]uint32, error) {
	launch := fmt.Sprintf(
		"eg_emu_launch(dim3(1), dim3(128), 16384, hostemu_mxf8_n256, a, b, sfa, sfb, %#xu, out)",
		tile.IDesc,
	)
	res, err := hostemu.Run(context.Background(), dir, hostemu.Program{
		Source: HostEmuMXF8N256Source,
		Launch: launch,
		Buffers: []hostemu.Buffer{
			{Name: "a", CType: "uint8_t", Data: tile.A},
			{Name: "b", CType: "uint8_t", Data: tile.B},
			{Name: "sfa", CType: "uint8_t", Data: tile.SFA},
			{Name: "sfb", CType: "uint8_t", Data: tile.SFB},
			{Name: "out", CType: "uint32_t", Data: hostemu.Poison(4 * SM103ProbeDotsPerTile)},
		},
	})
	if err != nil {
		return nil, err
	}
	outBytes := res["out"]
	out := make([]uint32, SM103ProbeDotsPerTile)
	for i := range out {
		out[i] = binary.LittleEndian.Uint32(outBytes[4*i : 4*i+4])
	}
	return out, nil
}

func writeReceiptIfRequested(t *testing.T, path string, r *HardwareRunReceipt) {
	t.Helper()
	if path == "" {
		return
	}
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		t.Fatalf("marshal receipt: %v", err)
	}
	if err := os.WriteFile(path, append(b, '\n'), 0o644); err != nil {
		t.Fatalf("write receipt %s: %v", path, err)
	}
	t.Logf("wrote hardware receipt to %s", path)
}
