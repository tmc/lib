package kernelfuzz

import (
	"encoding/hex"
	"encoding/json/v2"
	"errors"
	"fmt"
	"strconv"

	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

type pairedLoadPCTrial struct {
	Capture string `json:"capture_sha256"`
	Journal string `json:"journal_sha256"`
	Session string `json:"session"`
	Long    uint64 `json:"long_scoreboard_samples"`
	Stalls  uint64 `json:"stall_samples"`
}

type pairedLoadPCComparison struct {
	Period        uint64              `json:"period"`
	HardwareBytes uint64              `json:"hardware_bytes"`
	CUPTI         uint64              `json:"cupti_version"`
	Baseline      []pairedLoadPCTrial `json:"baseline"`
	Target        []pairedLoadPCTrial `json:"target"`
}

func comparePairedLoadPC(run benchfmt.Run) (*pairedLoadPCComparison, error) {
	var pc pairedLoadPCComparison
	captures, sessions, journals := make(map[string]bool), make(map[string]bool), make(map[string]bool)
	for i, sample := range run.Samples {
		p := sample.Provenance
		fail := func(reason string) (*pairedLoadPCComparison, error) {
			return nil, fmt.Errorf("trial %d PC evidence: %s", i+1, reason)
		}
		if p["pc_evidence"] != "raw-pc-sampling/v1" || p["pc_grid"] != "1,1,1" || p["pc_block"] != "256,1,1" {
			return fail("requires a separate raw PC capture and the reviewed launch geometry")
		}
		for _, key := range []string{"capture_sha256", "diagnostic_capture_sha256", "pc_capture_sha256"} {
			v := p[key]
			if !isSHA256(v) || captures[v] {
				return fail("missing or reused raw capture")
			}
			captures[v] = true
		}
		for _, key := range []string{"timing_session", "diagnostic_session", "pc_session"} {
			v := p[key]
			if !validPCSession(v) || sessions[v] {
				return fail("missing or reused injector session")
			}
			sessions[v] = true
		}
		journal := p["pc_journal_sha256"]
		if !isSHA256(journal) || journals[journal] {
			return fail("missing or reused PC journal")
		}
		journals[journal] = true
		var counts [8]uint64
		for j, key := range []string{"pc_sampling_period", "pc_runtime_cupti", "pc_launches",
			"pc_total_samples", "pc_selected_samples", "pc_stall_samples", "pc_long_scoreboard_samples", "pc_hardware_bytes"} {
			v, err := strconv.ParseUint(p[key], 10, 53)
			if err != nil || strconv.FormatUint(v, 10) != p[key] {
				return fail("invalid " + key)
			}
			counts[j] = v
		}
		period, cupti, launches := counts[0], counts[1], counts[2]
		total, selected, stalls, long := counts[3], counts[4], counts[5], counts[6]
		if period < 5 || period > 31 || cupti == 0 || launches != 2 ||
			counts[7] == 0 || total <= selected || stalls != total-selected || long > stalls {
			return fail("invalid sampling configuration or counts")
		}
		if i == 0 {
			pc.Period, pc.CUPTI, pc.HardwareBytes = period, cupti, counts[7]
		} else if period != pc.Period || cupti != pc.CUPTI || counts[7] != pc.HardwareBytes {
			return fail("sampling period, hardware buffer, or CUPTI runtime differs across trials")
		}
		var reasons map[string]uint64
		if err := json.Unmarshal([]byte(p["pc_reason_samples"]), &reasons); err != nil ||
			reasons["selected"] != selected || reasons["long_scoreboard"] != long {
			return fail("reason counts disagree")
		}
		var sum uint64
		for name, n := range reasons {
			if name == "" || n == 0 || n > total-sum {
				return fail("invalid reason counts")
			}
			sum += n
		}
		if sum != total {
			return fail("reason totals do not reconcile")
		}
		trial := pairedLoadPCTrial{p["pc_capture_sha256"], journal, p["pc_session"], long, stalls}
		switch p["arm"] {
		case "A":
			pc.Baseline = append(pc.Baseline, trial)
		case "B":
			pc.Target = append(pc.Target, trial)
		default:
			return fail("invalid campaign arm")
		}
	}
	if !pairedLoadPCQualified(&pc) {
		return nil, errors.New("paired-load PC repeats do not consistently reduce the long-scoreboard share")
	}
	return &pc, nil
}

func validPCSession(s string) bool {
	b, err := hex.DecodeString(s)
	return err == nil && len(b) == 16 && s == hex.EncodeToString(b) &&
		s != "00000000000000000000000000000000"
}

func pairedLoadPCQualified(pc *pairedLoadPCComparison) bool {
	if pc == nil || pc.Period < 5 || pc.Period > 31 || pc.CUPTI == 0 || pc.HardwareBytes == 0 ||
		len(pc.Baseline) < 2 || len(pc.Baseline) != len(pc.Target) {
		return false
	}
	minA, maxB := 1.0, 0.0
	seen := make(map[string]bool)
	for arm, trials := range [][]pairedLoadPCTrial{pc.Baseline, pc.Target} {
		for _, t := range trials {
			if !isSHA256(t.Capture) || !isSHA256(t.Journal) || !validPCSession(t.Session) ||
				t.Stalls == 0 || t.Stalls >= 1<<53 || t.Long > t.Stalls {
				return false
			}
			for _, id := range []string{t.Capture, t.Journal, t.Session} {
				if seen[id] {
					return false
				}
				seen[id] = true
			}
			share := float64(t.Long) / float64(t.Stalls)
			if arm == 0 {
				minA = min(minA, share)
			} else {
				maxB = max(maxB, share)
			}
		}
	}
	return maxB < minA
}
