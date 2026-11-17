package servebenchcmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTrafficProfileReplayAndDrift(t *testing.T) {
	tmpDir := t.TempDir()

	// 1. Create a dataset with shared prefix groups and sensitive prompt text,
	// record its traffic profile via -record-profile, and verify no prompt text
	// is logged in the profile JSON.
	datasetPath := filepath.Join(tmpDir, "source_dataset.jsonl")
	profilePath := filepath.Join(tmpDir, "recorded_profile.json")
	replayedProfilePath := filepath.Join(tmpDir, "replayed_profile.json")

	const secretMarker = "CONFIDENTIAL_CUSTOMER_PAYLOAD_TOKEN_998877"
	var dsBuf strings.Builder
	sharedPrefix := "system context repository alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma"
	for i := range 68 {
		islWords := 140 + (i%12)*10
		oslTokens := 196 + (i%8)*16
		var wordsList []string
		if i%2 == 0 {
			wordsList = append(wordsList, strings.Fields(sharedPrefix)...)
		}
		wordsList = append(wordsList, fmt.Sprintf("%s_%d", secretMarker, i))
		for len(wordsList) < islWords {
			wordsList = append(wordsList, words[len(wordsList)%len(words)])
		}
		entry := map[string]any{
			"prompt":     strings.Join(wordsList[:islWords], " "),
			"max_tokens": oslTokens,
		}
		line, err := json.Marshal(entry)
		if err != nil {
			t.Fatalf("marshal dataset line: %v", err)
		}
		dsBuf.Write(line)
		dsBuf.WriteByte('\n')
	}
	if err := os.WriteFile(datasetPath, []byte(dsBuf.String()), 0o600); err != nil {
		t.Fatalf("write dataset: %v", err)
	}

	var stdout, stderr bytes.Buffer
	if err := run([]string{
		"run",
		"-url", "http://127.0.0.1:8000",
		"-engine", "mk",
		"-model", "meta-llama/Llama-3.2-1B-Instruct",
		"-dtype", "bfloat16",
		"-dataset", datasetPath,
		"-warmup", "4",
		"-concurrency", "8",
		"-rate", "12",
		"-dry-run",
		"-record-profile", profilePath,
	}, &stdout, &stderr); err != nil {
		t.Fatalf("servebench run -record-profile: %v (stderr=%s)", err, stderr.String())
	}

	rawProfileBytes, err := os.ReadFile(profilePath)
	if err != nil {
		t.Fatalf("read recorded profile: %v", err)
	}
	if strings.Contains(string(rawProfileBytes), secretMarker) || strings.Contains(string(rawProfileBytes), "CONFIDENTIAL") {
		t.Fatalf("recorded traffic profile leaked prompt text marker %q", secretMarker)
	}

	recorded, err := ReadTrafficProfile(profilePath)
	if err != nil {
		t.Fatalf("ReadTrafficProfile: %v", err)
	}
	if recorded.N != 64 {
		t.Errorf("recorded.N = %d, want 64", recorded.N)
	}
	if !(recorded.PrefixStructure.TargetHitRate > 0.05) {
		t.Errorf("recorded.PrefixStructure.TargetHitRate = %.4f, want > 0.05", recorded.PrefixStructure.TargetHitRate)
	}

	// 2. Replay the recorded profile via -replay-profile and record the replayed
	// distribution; verify ISL, OSL, and prefix-cache hit-rate match within sampling tolerance.
	stdout.Reset()
	stderr.Reset()
	if err := run([]string{
		"run",
		"-url", "http://127.0.0.1:8000",
		"-engine", "mk",
		"-model", "meta-llama/Llama-3.2-1B-Instruct",
		"-dtype", "bfloat16",
		"-seed", "42",
		"-dry-run",
		"-replay-profile", profilePath,
		"-record-profile", replayedProfilePath,
	}, &stdout, &stderr); err != nil {
		t.Fatalf("servebench run -replay-profile: %v (stderr=%s)", err, stderr.String())
	}

	replayed, err := ReadTrafficProfile(replayedProfilePath)
	if err != nil {
		t.Fatalf("ReadTrafficProfile(replayed): %v", err)
	}

	selfCmp, err := CompareTrafficProfiles(recorded, replayed, TrafficDriftConfig{
		MaxISLKS:        0.20,
		MaxOSLKS:        0.20,
		MaxHitRateDelta: 0.15,
	})
	if err != nil {
		t.Fatalf("CompareTrafficProfiles(recorded, replayed): %v", err)
	}
	t.Logf("replay vs recorded: ISL_KS=%.4f (p=%.3f) OSL_KS=%.4f (p=%.3f) hit_rate=%.3f vs %.3f (delta=%.4f) drifted=%v",
		selfCmp.ISLKS, selfCmp.ISLPValue, selfCmp.OSLKS, selfCmp.OSLPValue,
		selfCmp.BaselineHitRate, selfCmp.CurrentHitRate, selfCmp.HitRateDelta, selfCmp.Drifted)
	if selfCmp.Drifted {
		t.Errorf("replayed profile unexpectedly tripped drift detector: reasons=%v", selfCmp.Reasons)
	}
	if math.Abs(replayed.ISLMean-recorded.ISLMean) > 15.0 {
		t.Errorf("replayed ISLMean %.1f differs from recorded %.1f by > 15", replayed.ISLMean, recorded.ISLMean)
	}
	if math.Abs(replayed.OSLMean-recorded.OSLMean) > 15.0 {
		t.Errorf("replayed OSLMean %.1f differs from recorded %.1f by > 15", replayed.OSLMean, recorded.OSLMean)
	}

	// 3. Switch from sharegpt-chat-64 to code-edit-summarize-64 and verify that
	// the KS drift detector trips and triggers a re-optimization decision that
	// selects a different optimal (PrefillChunkSize, SpecDecodeK, KVPageSize) config.
	chatProf, err := PresetTrafficProfile("sharegpt-chat-64")
	if err != nil {
		t.Fatalf("PresetTrafficProfile(sharegpt-chat-64): %v", err)
	}
	codeProf, err := PresetTrafficProfile("code-edit-summarize-64")
	if err != nil {
		t.Fatalf("PresetTrafficProfile(code-edit-summarize-64): %v", err)
	}

	driftRep, err := CompareTrafficProfiles(chatProf, codeProf, TrafficDriftConfig{})
	if err != nil {
		t.Fatalf("CompareTrafficProfiles(sharegpt-chat-64, code-edit-summarize-64): %v", err)
	}
	t.Logf("traffic switch sharegpt-chat-64 -> code-edit-summarize-64: ISL_KS=%.4f OSL_KS=%.4f hit_delta=%.4f drifted=%v reoptimize=%v",
		driftRep.ISLKS, driftRep.OSLKS, driftRep.HitRateDelta, driftRep.Drifted, driftRep.ReoptimizeRecommended)
	t.Logf("policy switch: baseline={chunk=%d spec_k=%d kv_page=%d goodput=%.2f} -> recommended={chunk=%d spec_k=%d kv_page=%d goodput=%.2f} (%s)",
		driftRep.BaselinePolicy.PrefillChunkSize, driftRep.BaselinePolicy.SpecDecodeK, driftRep.BaselinePolicy.KVPageSize, driftRep.BaselinePolicy.EstimatedGoodput,
		driftRep.RecommendedPolicy.PrefillChunkSize, driftRep.RecommendedPolicy.SpecDecodeK, driftRep.RecommendedPolicy.KVPageSize, driftRep.RecommendedPolicy.EstimatedGoodput,
		driftRep.RecommendedPolicy.Rationale)

	if !driftRep.Drifted {
		t.Fatalf("expected Drifted=true when switching from sharegpt-chat-64 to code-edit-summarize-64")
	}
	if !driftRep.ReoptimizeRecommended {
		t.Fatalf("expected ReoptimizeRecommended=true on profile switch")
	}
	if !(driftRep.ISLKS > 0.80 && driftRep.OSLKS > 0.80 && driftRep.HitRateDelta > 0.40) {
		t.Errorf("expected strong KS and hit-rate drift (>0.80, >0.80, >0.40), got ISL_KS=%.3f OSL_KS=%.3f HitDelta=%.3f",
			driftRep.ISLKS, driftRep.OSLKS, driftRep.HitRateDelta)
	}
	if driftRep.BaselinePolicy.PrefillChunkSize == driftRep.RecommendedPolicy.PrefillChunkSize ||
		driftRep.BaselinePolicy.SpecDecodeK == driftRep.RecommendedPolicy.SpecDecodeK {
		t.Errorf("expected distinct optimal chunk and spec-decode k across profiles, got %+v vs %+v",
			driftRep.BaselinePolicy, driftRep.RecommendedPolicy)
	}

	// Verify the recommended policy outperforms the old chat policy on code-edit-summarize-64.
	oldScoreOnNew := ScorePolicyOnProfile(driftRep.BaselinePolicy, codeProf)
	newScoreOnNew := ScorePolicyOnProfile(driftRep.RecommendedPolicy, codeProf)
	if !(newScoreOnNew > oldScoreOnNew*1.25) {
		t.Errorf("new policy goodput %.2f on code-edit-summarize-64 not > 1.25x old policy %.2f",
			newScoreOnNew, oldScoreOnNew)
	}
}
