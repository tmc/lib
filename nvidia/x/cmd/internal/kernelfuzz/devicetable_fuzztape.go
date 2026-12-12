package kernelfuzz

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/sys"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// DeviceTablePTXASOracleEnv gates the live ptxas oracle check.
const DeviceTablePTXASOracleEnv = "DEVICETABLE_PTXAS_ORACLE"

// coreDeviceTableFeatures names the PTX feature probes explicitly exercised
// alongside every feature recorded in devicetable.
var coreDeviceTableFeatures = []string{
	"clc",
	"cluster",
	"cvt_f16x2_e2m1x2",
	"mbarrier",
	"multimem",
	"setmaxnreg",
	"stmatrix",
	"tcgen05",
	"tma",
	"wgmma",
}

// DeviceTableFuzzCase holds one structured test case decoded from a fuzztape.Tape.
type DeviceTableFuzzCase struct {
	Target           string
	Feature          string
	ArbitraryTarget  string
	ArbitraryFeature string
	SM               cuda.SM
	CUDAMajor        int
	CUDAMinor        int
	Caps             cuda.DeviceCaps
}

// KnownDeviceTableFeatures returns the sorted union of features recorded in
// devicetable and the core feature set.
func KnownDeviceTableFeatures() []string {
	seen := make(map[string]bool, len(coreDeviceTableFeatures))
	for _, f := range coreDeviceTableFeatures {
		seen[f] = true
	}
	for _, f := range devicetable.FeatureNames() {
		seen[f] = true
	}
	out := make([]string, 0, len(seen))
	for f := range seen {
		out = append(out, f)
	}
	sort.Strings(out)
	return out
}

// DefaultDeviceTableSeeds returns count deterministic byte seeds for driving
// DecodeDeviceTableCase in tests and fuzzers.
func DefaultDeviceTableSeeds(count int) [][]byte {
	seeds := make([][]byte, 0, count)
	for i := range count {
		switch i {
		case 0:
			seeds = append(seeds, nil)
		case 1:
			seeds = append(seeds, make([]byte, 64))
		case 2:
			seeds = append(seeds, bytes.Repeat([]byte{0xff}, 64))
		default:
			buf := make([]byte, 96)
			state := uint64(i)*0x9e3779b97f4a7c15 ^ 0x517cc1b727220a95
			for off := 0; off < len(buf); off += 8 {
				state ^= state >> 30
				state *= 0xbf58476d1ce4e5b9
				state ^= state >> 27
				state *= 0x94d049bb133111eb
				state ^= state >> 31
				binary.LittleEndian.PutUint64(buf[off:], state)
			}
			seeds = append(seeds, buf)
		}
	}
	return seeds
}

// DecodeDeviceTableCase decodes a structured DeviceTableFuzzCase from t.
func DecodeDeviceTableCase(t *fuzztape.Tape) DeviceTableFuzzCase {
	targets := devicetable.Targets()
	features := KnownDeviceTableFeatures()

	var target string
	if len(targets) > 0 && t.IntN(8) != 0 {
		target = targets[t.IntN(len(targets))]
	} else {
		target = string(t.Bytes(24))
	}

	var feature string
	if len(features) > 0 && t.IntN(8) != 0 {
		feature = features[t.IntN(len(features))]
	} else {
		feature = string(t.Bytes(24))
	}

	sm := decodeSyntheticSM(t)
	cudaMajor := 11 + t.IntN(4) // 11..14
	cudaMinor := t.IntN(10)     // 0..9

	memModels := []cuda.MemoryModel{
		cuda.MemoryDiscrete,
		cuda.MemoryCoherentC2C,
		cuda.MemoryIntegrated,
	}
	mm := memModels[t.IntN(len(memModels))]
	pageable := t.Bool()
	hostPT := t.Bool()
	switch mm {
	case cuda.MemoryCoherentC2C:
		pageable = true
		hostPT = true
	case cuda.MemoryDiscrete:
		if pageable && hostPT {
			hostPT = false
		}
	}
	caps := cuda.DeviceCaps{
		SM:                   sm,
		MemoryModel:          mm,
		PageableMemoryAccess: pageable,
		HostPageTables:       hostPT,
		HasHMM:               mm == cuda.MemoryDiscrete && pageable && !hostPT,
		ClusterLaunch:        sm.Major > 0 && sm.Minor >= 0 && sm.AtLeast(9, 0),
	}

	return DeviceTableFuzzCase{
		Target:           target,
		Feature:          feature,
		ArbitraryTarget:  string(t.Bytes(32)),
		ArbitraryFeature: string(t.Bytes(32)),
		SM:               sm,
		CUDAMajor:        cudaMajor,
		CUDAMinor:        cudaMinor,
		Caps:             caps,
	}
}

func decodeSyntheticSM(t *fuzztape.Tape) cuda.SM {
	suffixes := []string{"", "a", "f"}
	switch t.IntN(6) {
	case 0:
		// Zero or invalid SM edge cases.
		majors := []int{-1, 0, 8}
		minors := []int{-1, 0}
		m := majors[t.IntN(len(majors))]
		n := minors[t.IntN(len(minors))]
		if m > 0 && n >= 0 {
			m = 0
		}
		return cuda.SM{Major: m, Minor: n, Suffix: suffixes[t.IntN(len(suffixes))]}
	case 1, 2:
		// Known compute capability numbers paired with arbitrary valid suffixes.
		known := [][2]int{
			{7, 0}, {7, 2}, {7, 5},
			{8, 0}, {8, 6}, {8, 7}, {8, 9},
			{9, 0},
			{10, 0}, {10, 1}, {10, 3}, {10, 7},
			{11, 0},
			{12, 0}, {12, 1},
		}
		pair := known[t.IntN(len(known))]
		return cuda.SM{Major: pair[0], Minor: pair[1], Suffix: suffixes[t.IntN(len(suffixes))]}
	default:
		// General synthetic SM across past and future majors.
		major := 5 + t.IntN(10) // 5..14
		minor := t.IntN(10)     // 0..9
		return cuda.SM{Major: major, Minor: minor, Suffix: suffixes[t.IntN(len(suffixes))]}
	}
}

// CheckDeviceTableTableInvariants verifies whole-table invariants over
// devicetable.Targets(), devicetable.ProfileNames(), and cuda.SM.
func CheckDeviceTableTableInvariants() error {
	targets := devicetable.Targets()
	if len(targets) == 0 {
		return errors.New("devicetable: Targets() returned no targets")
	}

	// Group parsed targets by (Major, Suffix) to verify within-family MinPTXVersion monotonicity.
	type familyKey struct {
		major  int
		suffix string
	}
	byFamily := make(map[familyKey][]cuda.SM)

	for _, target := range targets {
		sm, err := cuda.ParseSM(target)
		if err != nil {
			return fmt.Errorf("target %q: ParseSM: %w", target, err)
		}
		if sm.Target() != target {
			return fmt.Errorf("target %q: ParseSM round-trip mismatch %q", target, sm.Target())
		}
		if err := checkSMInvariants(sm); err != nil {
			return fmt.Errorf("target %q: %w", target, err)
		}
		key := familyKey{major: sm.Major, suffix: sm.Suffix}
		byFamily[key] = append(byFamily[key], sm)

		// Verify profiles for every target that defines one.
		if p, err := devicetable.LookupProfile(target); err == nil {
			if err := checkProfileInvariants(target, p); err != nil {
				return err
			}
		} else if !errors.Is(err, devicetable.ErrUnknownDevice) {
			return fmt.Errorf("LookupProfile(%q): unexpected error: %w", target, err)
		}
		for _, p := range devicetable.TargetProfiles(target) {
			if err := checkProfileInvariants(target+"/"+p.Product, p); err != nil {
				return err
			}
		}
	}

	for key, sms := range byFamily {
		sort.Slice(sms, func(i, j int) bool {
			return sms[i].Minor < sms[j].Minor
		})
		for i := 1; i < len(sms); i++ {
			prevMaj, prevMin := sms[i-1].MinPTXVersion()
			curMaj, curMin := sms[i].MinPTXVersion()
			if ptxVersionLess(curMaj, curMin, prevMaj, prevMin) {
				return fmt.Errorf("MinPTXVersion non-monotonic in major=%d suffix=%q: %s (%d.%d) > %s (%d.%d)",
					key.major, key.suffix, sms[i-1], prevMaj, prevMin, sms[i], curMaj, curMin)
			}
		}
	}

	// Check every named profile (both products and targets).
	for _, name := range devicetable.ProfileNames() {
		p, err := devicetable.LookupProfile(name)
		if err != nil {
			return fmt.Errorf("LookupProfile(%q): %w", name, err)
		}
		if err := checkProfileInvariants(name, p); err != nil {
			return err
		}
	}

	return nil
}

// CheckDeviceTableHostProperties verifies host-only properties on a single
// tape-decoded DeviceTableFuzzCase.
func CheckDeviceTableHostProperties(c DeviceTableFuzzCase) error {
	if err := checkAskInvariants(c.Target, c.Feature); err != nil {
		return err
	}
	if err := checkAskInvariants(c.ArbitraryTarget, c.ArbitraryFeature); err != nil {
		return err
	}
	if err := checkSMInvariants(c.SM); err != nil {
		return err
	}
	if err := checkSMFamilyInvariants(c.SM, c.CUDAMajor, c.CUDAMinor); err != nil {
		return err
	}
	if err := checkDeviceCapsInvariants(c.Caps); err != nil {
		return err
	}
	if p, err := devicetable.LookupProfile(c.Target); err == nil {
		if err := checkProfileInvariants(c.Target, p); err != nil {
			return err
		}
	}
	return nil
}

func checkAskInvariants(target, feature string) error {
	ans := devicetable.Ask(target, feature)
	if ans.Target != target || ans.Feature != feature {
		return fmt.Errorf("Ask(%q, %q) returned Target=%q Feature=%q", target, feature, ans.Target, ans.Feature)
	}
	if ans.Measured {
		if ans.Source == "" {
			return fmt.Errorf("Ask(%q, %q): Measured=true with empty Source", target, feature)
		}
		if ans.Or(devicetable.AssumeSupported) != ans.Supported || ans.Or(devicetable.AssumeAbsent) != ans.Supported {
			return fmt.Errorf("Ask(%q, %q): Or ignored Measured answer", target, feature)
		}
	} else {
		if ans.Supported {
			return fmt.Errorf("Ask(%q, %q): Measured=false with Supported=true", target, feature)
		}
		if !ans.Or(devicetable.AssumeSupported) || ans.Or(devicetable.AssumeAbsent) {
			return fmt.Errorf("Ask(%q, %q): Or ignored fallback policy", target, feature)
		}
	}
	why := ans.Why()
	if why == "" || ans.String() != why {
		return fmt.Errorf("Ask(%q, %q): inconsistent Why/String (%q vs %q)", target, feature, why, ans.String())
	}
	return nil
}

func checkSMInvariants(sm cuda.SM) error {
	if sm.Major <= 0 || sm.Minor < 0 {
		if sm.Target() != "" || sm.Base() != "" || sm.Compute() != "" || sm.Number() != 0 {
			return fmt.Errorf("invalid SM %+v produced non-empty formatting", sm)
		}
		maj, min := sm.MinPTXVersion()
		if maj != 0 || min != 0 || cuda.MinPTXVersion(sm) != "" {
			return fmt.Errorf("invalid SM %+v produced non-zero MinPTXVersion (%d.%d, %q)", sm, maj, min, cuda.MinPTXVersion(sm))
		}
		return nil
	}

	if sm.Minor <= 9 && (sm.Suffix == "" || sm.Suffix == "a" || sm.Suffix == "f") {
		parsed, err := cuda.ParseSM(sm.Target())
		if err != nil {
			return fmt.Errorf("ParseSM(%q): %w", sm.Target(), err)
		}
		if parsed != sm {
			return fmt.Errorf("ParseSM(%q) = %+v, want %+v", sm.Target(), parsed, sm)
		}
		parsedCompute, err := cuda.ParseSM(sm.Compute())
		if err != nil {
			return fmt.Errorf("ParseSM(%q): %w", sm.Compute(), err)
		}
		if parsedCompute != sm {
			return fmt.Errorf("ParseSM(%q) = %+v, want %+v", sm.Compute(), parsedCompute, sm)
		}
	}

	if got, want := sm.Number(), sm.Major*10+sm.Minor; got != want {
		return fmt.Errorf("SM %+v: Number() = %d, want %d", sm, got, want)
	}

	maj, min := sm.MinPTXVersion()
	if maj <= 0 || min < 0 {
		return fmt.Errorf("SM %+v: MinPTXVersion() = (%d, %d), want positive major", sm, maj, min)
	}
	if got, want := cuda.MinPTXVersion(sm), fmt.Sprintf("%d.%d", maj, min); got != want {
		return fmt.Errorf("SM %+v: MinPTXVersion string = %q, want %q", sm, got, want)
	}

	// Suffix monotonicity: base <= "a" <= "f" for the same (Major, Minor).
	baseSM := cuda.SM{Major: sm.Major, Minor: sm.Minor}
	archSM := cuda.SM{Major: sm.Major, Minor: sm.Minor, Suffix: "a"}
	famSM := cuda.SM{Major: sm.Major, Minor: sm.Minor, Suffix: "f"}
	bMaj, bMin := baseSM.MinPTXVersion()
	aMaj, aMin := archSM.MinPTXVersion()
	fMaj, fMin := famSM.MinPTXVersion()
	if ptxVersionLess(aMaj, aMin, bMaj, bMin) || ptxVersionLess(fMaj, fMin, aMaj, aMin) {
		return fmt.Errorf("SM %d.%d: non-monotonic suffix MinPTXVersion: base=%d.%d a=%d.%d f=%d.%d",
			sm.Major, sm.Minor, bMaj, bMin, aMaj, aMin, fMaj, fMin)
	}
	return nil
}

func checkSMFamilyInvariants(sm cuda.SM, cudaMajor, cudaMinor int) error {
	fam := sm.Family(cudaMajor, cudaMinor)
	if sm.Major <= 0 || sm.Minor < 0 {
		if fam != (cuda.SM{}) {
			return fmt.Errorf("invalid SM %+v: Family(%d,%d) = %+v, want zero", sm, cudaMajor, cudaMinor, fam)
		}
		return nil
	}
	if sm.Major < 9 {
		want := cuda.SM{Major: sm.Major, Minor: sm.Minor}
		if fam != want {
			return fmt.Errorf("SM %+v: Family(%d,%d) = %+v, want %+v", sm, cudaMajor, cudaMinor, fam, want)
		}
		return nil
	}
	if cudaMajor > 12 || (cudaMajor == 12 && cudaMinor >= 9) {
		switch sm.Major {
		case 10, 12:
			want := cuda.SM{Major: sm.Major, Minor: 0, Suffix: "f"}
			if fam != want {
				return fmt.Errorf("SM %+v: Family(%d,%d) = %+v, want %+v", sm, cudaMajor, cudaMinor, fam, want)
			}
			return nil
		}
	}
	if want := sm.ArchAccelerated(); fam != want {
		return fmt.Errorf("SM %+v: Family(%d,%d) = %+v, want %+v", sm, cudaMajor, cudaMinor, fam, want)
	}
	return nil
}

func checkProfileInvariants(label string, p devicetable.Profile) error {
	if err := p.Validate(); err != nil {
		return fmt.Errorf("profile %s: Validate: %w", label, err)
	}
	if err := checkMemoryModel(p.MemoryModel); err != nil {
		return fmt.Errorf("profile %s: %w", label, err)
	}
	if p.SharedPerBlockOptin.Known() && p.SharedPerSM.Known() && p.SharedPerBlockOptin.Value > p.SharedPerSM.Value {
		return fmt.Errorf("profile %s: SharedPerBlockOptin (%d) > SharedPerSM (%d)", label, p.SharedPerBlockOptin.Value, p.SharedPerSM.Value)
	}
	if p.SharedPerBlock.Known() && p.SharedPerBlockOptin.Known() && p.SharedPerBlock.Value > p.SharedPerBlockOptin.Value {
		return fmt.Errorf("profile %s: SharedPerBlock (%d) > SharedPerBlockOptin (%d)", label, p.SharedPerBlock.Value, p.SharedPerBlockOptin.Value)
	}
	if p.ThreadsPerSM.Known() && p.ThreadsPerSM.Value <= 0 {
		return fmt.Errorf("profile %s: ThreadsPerSM = %d, want > 0", label, p.ThreadsPerSM.Value)
	}
	if p.BlocksPerSM.Known() && p.BlocksPerSM.Value <= 0 {
		return fmt.Errorf("profile %s: BlocksPerSM = %d, want > 0", label, p.BlocksPerSM.Value)
	}
	return nil
}

func checkDeviceCapsInvariants(caps cuda.DeviceCaps) error {
	if err := checkMemoryModel(caps.MemoryModel); err != nil {
		return fmt.Errorf("DeviceCaps: %w", err)
	}
	if caps.HasHMM && caps.MemoryModel != cuda.MemoryDiscrete {
		return fmt.Errorf("DeviceCaps: HasHMM=true with MemoryModel=%s", caps.MemoryModel)
	}
	if caps.SM.Major > 0 && caps.SM.Minor >= 0 {
		if want := caps.SM.AtLeast(9, 0); caps.ClusterLaunch != want {
			return fmt.Errorf("DeviceCaps: SM %s ClusterLaunch=%v, want %v", caps.SM, caps.ClusterLaunch, want)
		}
	}
	return nil
}

func checkMemoryModel(m cuda.MemoryModel) error {
	switch m {
	case cuda.MemoryDiscrete, cuda.MemoryCoherentC2C, cuda.MemoryIntegrated:
		s := m.String()
		if s == "" || strings.HasPrefix(s, "MemoryModel(") {
			return fmt.Errorf("unexpected MemoryModel.String() %q", s)
		}
		return nil
	default:
		return fmt.Errorf("invalid MemoryModel %d", m)
	}
}

func ptxVersionLess(majA, minA, majB, minB int) bool {
	return majA < majB || (majA == majB && minA < minB)
}

var oracleRejectionPattern = regexp.MustCompile(`(?i)not supported on \.target|Feature '[^']*' not supported|requires \.target`)

// CheckDeviceTablePTXASOracle verifies that devicetable.Ask agrees with ptxas
// on the embedded devicetable/ptxprobe fixtures for the probed (target, feature)
// pairs in cases. It returns the number of unique pairs verified.
func CheckDeviceTablePTXASOracle(ctx context.Context, ptxasPath string, cases []DeviceTableFuzzCase) (int, error) {
	if ptxasPath == "" {
		var err error
		ptxasPath, err = sys.LookCUDATool("ptxas", "")
		if err != nil {
			return 0, fmt.Errorf("locate ptxas: %w", err)
		}
	}

	fixtures := devicetable.Fixtures()
	type pair struct{ target, feature string }
	seen := make(map[pair]bool, len(cases))
	checked := 0

	for _, c := range cases {
		fixture, ok := fixtures[c.Feature]
		if !ok {
			continue
		}
		ans := devicetable.Ask(c.Target, c.Feature)
		if !ans.Measured {
			continue
		}
		p := pair{target: c.Target, feature: c.Feature}
		if seen[p] {
			continue
		}
		seen[p] = true

		outcome, diag, err := probePTXASWithTimeout(ctx, ptxasPath, c.Feature, fixture, c.Target)
		if err != nil {
			return checked, fmt.Errorf("probe (%s, %s): %w", c.Target, c.Feature, err)
		}
		switch outcome {
		case devicetable.Accepted:
			if !ans.Supported {
				return checked, fmt.Errorf("oracle mismatch for (%s, %s): ptxas accepted probe, devicetable.Ask reports unsupported (%s)",
					c.Target, c.Feature, ans.Why())
			}
		case devicetable.Rejected:
			if ans.Supported {
				return checked, fmt.Errorf("oracle mismatch for (%s, %s): ptxas rejected probe (%s), devicetable.Ask reports supported (%s)",
					c.Target, c.Feature, diag, ans.Why())
			}
		default:
			return checked, fmt.Errorf("oracle inconclusive for (%s, %s): outcome=%s diag=%q", c.Target, c.Feature, outcome, diag)
		}
		checked++
	}
	return checked, nil
}

func probePTXASWithTimeout(ctx context.Context, ptxasPath, feature, source, target string) (devicetable.Outcome, string, error) {
	dir, err := os.MkdirTemp("", "devicetable-ptxas-oracle-*")
	if err != nil {
		return devicetable.Inconclusive, "", err
	}
	defer os.RemoveAll(dir)

	body := strings.ReplaceAll(source, "TARGET", target)
	if body == source {
		return devicetable.Inconclusive, "", fmt.Errorf("fixture %q contains no TARGET placeholder", feature)
	}
	srcPath := filepath.Join(dir, feature+".ptx")
	if err := os.WriteFile(srcPath, []byte(body), 0o600); err != nil {
		return devicetable.Inconclusive, "", err
	}

	probeCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()

	cmd := exec.CommandContext(probeCtx, ptxasPath, "-arch="+target, srcPath, "-o", filepath.Join(dir, "out.cubin"))
	out, err := cmd.CombinedOutput()
	if probeCtx.Err() != nil {
		return devicetable.Inconclusive, "", fmt.Errorf("ptxas -arch=%s %s.ptx: %w", target, feature, probeCtx.Err())
	}
	if err == nil {
		return devicetable.Accepted, "", nil
	}
	if cmd.ProcessState != nil {
		code := cmd.ProcessState.ExitCode()
		if code < 0 || (code > 128 && code < 192) {
			return devicetable.Crashed, fmt.Sprintf("ptxas signal exit %d", code), nil
		}
	}
	diag := strings.TrimSpace(string(out))
	if oracleRejectionPattern.Match(out) {
		return devicetable.Rejected, diag, nil
	}
	return devicetable.Inconclusive, diag, nil
}
