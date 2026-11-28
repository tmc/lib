package windowattest

import (
	"bytes"
	"encoding/json"
	jsonv2 "encoding/json/v2"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

type boundedReply struct {
	buf *bytes.Buffer
}

func (w *boundedReply) Write(p []byte) (int, error) {
	if len(p) > 4096-w.buf.Len() {
		return 0, errors.New("paired-load site verifier response exceeds limit")
	}
	return w.buf.Write(p)
}

type pairedLoadReview struct {
	Schema   string `json:"schema"`
	Campaign string `json:"campaign_sha256"`
	Plan     string `json:"plan_sha256"`
	GPU      string `json:"gpu_uuid"`
	Evidence string `json:"paired_load_evidence_sha256"`
}

// bindPairedLoadReview accepts the explicit result of the approved verifier.
// Successful exit alone is insufficient for a paired-load plan.
func bindPairedLoadReview(e *Evidence, raw []byte) error {
	var r pairedLoadReview
	if err := jsonv2.Unmarshal(raw, &r, jsonv2.RejectUnknownMembers(true)); err != nil ||
		r.Schema != "cudaprof-site-paired-load/v1" || r.Campaign != e.binding.CampaignSHA256 ||
		r.Plan != e.binding.PlanSHA256 || r.GPU != e.binding.GPU || !validSHA(r.Evidence) {
		return errors.New("site verifier did not authenticate paired-load PC evidence for this campaign")
	}
	e.binding.PairedLoadEvidenceSHA256 = r.Evidence
	return nil
}

var pairedLoadKeys = [...]string{
	"arm", "capture_sha256", "diagnostic_capture_sha256", "limiter_report_sha256",
	"report_set_sha256", "campaign_sha256", "optimizer_plan_sha256",
	"output_sha256", "binary_sha256", "ptx_sha256", "cubin_sha256", "device_uuid",
	"device_name", "driver_version", "cuda_version", "timing_session", "diagnostic_session",
	"pc_evidence", "pc_capture_sha256", "pc_journal_sha256", "pc_session",
	"pc_sampling_period", "pc_runtime_cupti", "pc_launches", "pc_grid", "pc_block",
	"pc_hardware_bytes", "pc_total_samples", "pc_selected_samples", "pc_stall_samples",
	"pc_long_scoreboard_samples", "pc_reason_samples",
}

// PairedLoadEvidenceSHA256 hashes the ordered, raw-derived campaign evidence
// to be reviewed independently. Only a trusted verifier response authorizes
// the digest. Site verifier and receipt tags are excluded so reviewers can
// compute the pin before the approved verifier receipt exists.
func PairedLoadEvidenceSHA256(run benchfmt.Run) (string, error) {

	if len(run.Samples) != 24 {
		return "", errors.New("paired-load review requires six complete A/B/B/A blocks")
	}
	type row struct {
		ID       string            `json:"sample_id"`
		Evidence map[string]string `json:"evidence"`
	}
	rows := make([]row, 0, len(run.Samples))
	for _, sample := range run.Samples {
		if sample.ID == "" {
			return "", errors.New("paired-load review requires trial identity")
		}
		r := row{ID: sample.ID, Evidence: make(map[string]string, len(pairedLoadKeys))}
		for _, key := range pairedLoadKeys {
			v := sample.Provenance[key]
			if v == "" {
				return "", fmt.Errorf("paired-load trial %s lacks %s", sample.ID, key)
			}
			r.Evidence[key] = v
		}
		rows = append(rows, r)
	}
	data, err := json.Marshal(rows)
	if err != nil {
		return "", err
	}
	return hash(append([]byte("cudaprof-site-paired-load-evidence/v1\n"), data...)), nil
}
