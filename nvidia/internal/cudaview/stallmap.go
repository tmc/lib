package cudaview

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
)

// ReadStallmap reads one stallmap/v1 document and validates its PC counts.
func ReadStallmap(r io.Reader) (*stallmap.Map, error) {
	var m stallmap.Map
	if err := readSidecar(r, &m); err != nil {
		return nil, fmt.Errorf("read stallmap: %w", err)
	}
	if m.Schema != stallmap.Schema {
		return nil, fmt.Errorf("read stallmap: unsupported schema %q", m.Schema)
	}
	if strings.TrimSpace(m.Kernel) == "" || len(m.PCs) == 0 {
		return nil, errors.New("read stallmap: missing kernel or PCs")
	}
	if m.CubinSHA256 != "" {
		digest, err := hex.DecodeString(m.CubinSHA256)
		if err != nil || len(digest) != sha256.Size {
			return nil, errors.New("read stallmap: invalid CUBIN SHA-256")
		}
		m.CubinSHA256 = hex.EncodeToString(digest)
	}
	if m.UnknownSamples > m.UnlocatedSamples || m.UnlocatedSamples > m.TotalSamples {
		return nil, errors.New("read stallmap: invalid sample coverage counts")
	}
	seen := make(map[uint64]bool, len(m.PCs))
	remaining := m.TotalSamples
	for _, pc := range m.PCs {
		if seen[pc.Offset] {
			return nil, fmt.Errorf("read stallmap: duplicate PC %#x", pc.Offset)
		}
		seen[pc.Offset] = true
		if pc.Samples > remaining {
			return nil, fmt.Errorf("read stallmap: PC %#x exceeds remaining total samples", pc.Offset)
		}
		remaining -= pc.Samples
		left := pc.Samples
		for reason, n := range pc.Stalls {
			if reason == "" || n > left {
				return nil, fmt.Errorf("read stallmap: invalid breakdown at PC %#x", pc.Offset)
			}
			left -= n
		}
		if left != 0 {
			return nil, fmt.Errorf("read stallmap: incomplete breakdown at PC %#x", pc.Offset)
		}
	}
	if remaining != 0 {
		return nil, errors.New("read stallmap: total does not match PC sample counts")
	}
	return &m, nil
}

// ReadLimiter reads one kernel's limiter verdict.
func ReadLimiter(r io.Reader) (*limiter.Verdict, error) {
	var v limiter.Verdict
	if err := readSidecar(r, &v); err != nil {
		return nil, fmt.Errorf("read limiter verdict: %w", err)
	}
	if strings.TrimSpace(v.Kernel) == "" || v.Limiter == "" || v.Confidence < 0 || v.Confidence > 1 {
		return nil, errors.New("read limiter verdict: invalid kernel, limiter or confidence")
	}
	return &v, nil
}

func readSidecar(r io.Reader, dst any) error {
	const maxBytes = 64 << 20
	input := &io.LimitedReader{R: r, N: maxBytes + 1}
	dec := json.NewDecoder(input)
	if err := dec.Decode(dst); err != nil {
		return err
	}
	var extra json.RawMessage
	err := dec.Decode(&extra)
	if input.N == 0 {
		return errors.New("JSON exceeds 64 MiB")
	}
	switch err {
	case nil:
		return errors.New("expected a single JSON document")
	case io.EOF:
		return nil
	default:
		return err
	}
}

// BindStallmap assigns PC sampling heat to the named SASS kernel and sums it
// over its correlated Go, PTX and MLIR lines. Each percentage uses total kernel
// PC samples as its denominator and excludes issued ("selected") samples.
func BindStallmap(tiers []PipelineTier, m *stallmap.Map) error {
	if m == nil {
		return nil
	}

	sassLines := make(map[uint64]*PipelineLine)
	var base uint64
	for _, tier := range tiers {
		if tier.Language != "sass" {
			continue
		}
		for i := range tier.Lines {
			l := &tier.Lines[i]
			if l.Kernel != m.Kernel || l.Opcode == "" || l.Offset == "" {
				continue
			}
			addr, err := strconv.ParseUint(strings.TrimPrefix(l.Offset, "0x"), 16, 64)
			if err != nil {
				return fmt.Errorf("bind stallmap %q: invalid SASS address %q: %w", m.Kernel, l.Offset, err)
			}
			if len(sassLines) == 0 {
				base = addr
			}
			if addr < base || sassLines[addr-base] != nil {
				return fmt.Errorf("bind stallmap %q: ambiguous SASS address %#x", m.Kernel, addr)
			}
			sassLines[addr-base] = l
		}
	}
	if len(sassLines) == 0 {
		return fmt.Errorf("bind stallmap %q: kernel has no SASS listing", m.Kernel)
	}
	for _, pc := range m.PCs {
		if pc.Opcode == "" {
			continue
		}
		l := sassLines[pc.Offset]
		if l == nil || !strings.EqualFold(l.Opcode, pc.Opcode) {
			return fmt.Errorf("bind stallmap %q: PC %#x (%s) does not match the SASS listing", m.Kernel, pc.Offset, pc.Opcode)
		}
	}

	idx := IndexSpills(tiers)
	goHeat := make(map[string]map[int]map[string]uint64)
	ptxHeat := make(map[int]map[string]uint64)
	mlirHeat := make(map[int]map[string]uint64)
	add := func(dst map[int]map[string]uint64, line int, counts map[string]uint64) {
		if dst[line] == nil {
			dst[line] = make(map[string]uint64)
		}
		for reason, count := range counts {
			if reason != "selected" {
				dst[line][reason] += count
			}
		}
	}
	for _, l := range sassLines {
		setStallHeat(l, nil, m.TotalSamples)
	}
	for _, pc := range m.PCs {
		if pc.Opcode == "" || pc.Samples == 0 {
			continue
		}
		l := sassLines[pc.Offset]
		setStallHeat(l, pc.Stalls, m.TotalSamples)
		inst := sass.Instruction{Address: base + pc.Offset, PTXLine: l.PTXLine}
		if len(l.Locations) > 0 {
			inst.SourceFile, inst.SourceLine = l.Locations[0].File, l.Locations[0].Line
		}
		if len(l.Locations) > 1 {
			inst.InlinedFile, inst.InlinedLine = l.Locations[1].File, l.Locations[1].Line
		}
		if strings.HasSuffix(inst.SourceFile, ".go") && inst.SourceLine > 0 {
			if goHeat[inst.SourceFile] == nil {
				goHeat[inst.SourceFile] = make(map[int]map[string]uint64)
			}
			add(goHeat[inst.SourceFile], inst.SourceLine, pc.Stalls)
		}
		trace := idx.Trace(m.Kernel, inst)
		for _, line := range trace.PTXLines {
			add(ptxHeat, line, pc.Stalls)
		}
		for _, origin := range trace.Origins {
			add(mlirHeat, origin.RawLine, pc.Stalls)
		}
	}
	for _, tier := range tiers {
		for i := range tier.Lines {
			l := &tier.Lines[i]
			switch tier.Language {
			case "go":
				if len(l.Locations) > 0 {
					loc := l.Locations[0]
					setStallHeat(l, goHeat[loc.File][loc.Line], m.TotalSamples)
				}
			case "ptx":
				if l.Kernel == m.Kernel {
					setStallHeat(l, ptxHeat[l.Num], m.TotalSamples)
				}
			case "mlir-raw", "mlir-clean":
				if l.Kernel == "" || l.Kernel == m.Kernel {
					setStallHeat(l, mlirHeat[l.RawLine], m.TotalSamples)
				}
			}
		}
	}
	return nil
}

func setStallHeat(l *PipelineLine, counts map[string]uint64, total uint64) {
	l.StallPct, l.StallBreakdown, l.StallTooltip = 0, nil, ""
	if total == 0 {
		return
	}
	var stalls uint64
	var details []string
	for reason, count := range counts {
		if reason == "selected" || count == 0 {
			continue
		}
		if l.StallBreakdown == nil {
			l.StallBreakdown = make(map[string]float64)
		}
		pct := 100 * float64(count) / float64(total)
		l.StallBreakdown[reason] = pct
		details = append(details, fmt.Sprintf("%s: %d (%.2f%%)", reason, count, pct))
		stalls += count
	}
	if stalls == 0 {
		return
	}
	l.StallPct = 100 * float64(stalls) / float64(total)
	slices.Sort(details)
	l.StallTooltip = fmt.Sprintf("%d stall samples (%.2f%% of %d kernel PC samples)\n%s",
		stalls, l.StallPct, total, strings.Join(details, "\n"))
}
