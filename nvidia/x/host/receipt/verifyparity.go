package receipt

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// A ParityStore supplies the files a parity verify reads besides the
// receipt. A [Runner] that implements it lets [Verify] check a parity
// section's digests and recompute it from the bundle (status
// [ClaimRecomputed]); one that also implements [ParityRunner] lets Verify
// re-run it (status [ClaimRefuted]). Without a ParityStore the parity claim
// is [ClaimUnverified].
type ParityStore interface {
	// ParityBundle returns the bundle of blobs.
	ParityBundle() *Bundle
	// EnvironmentFile returns the bytes of the file with the given digest
	// that the verifier's environment supplies (source "environment"),
	// or a [*MissingBlobError].
	EnvironmentFile(digest string) ([]byte, error)
	// DriverSHA256 returns the digest of the verifier's own driver, or ""
	// when it has none.
	DriverSHA256() string
}

// RecordParity grades r's parity section from the outputs stored in b and
// writes every recorded result: each case's metrics, verdict, flags and
// per-oracle and per-control verdicts, detection.e_min, the counts, and the
// section's verdict and reason. It does not choose refutes. A producer runs
// it after writing the evidence and before [ParityGateDigest]; [Verify]
// recomputes the same results and requires them to agree exactly.
func RecordParity(r *Receipt, b *Bundle) error {
	ev := r.evidence()
	if ev == nil {
		return errors.New("record parity: no parity section")
	}
	gp, err := gradeParity(ev, &bundleSource{ev: ev, b: b})
	if err != nil {
		return fmt.Errorf("record parity: %w", err)
	}
	ev.parity.record(gp)
	return nil
}

// A parityVerify carries the parity part of one [Verify] call.
type parityVerify struct {
	r       *Receipt
	ev      *parityEvidence
	store   ParityStore
	b       *Bundle
	missing []string // digests of files a full recompute needs but lacks

	recomputed bool         // every recorded result was recomputed from the bundle
	ran        bool         // the subjects and oracles were re-run
	device     ParityDevice // the device of the re-run
}

func newParityVerify(r *Receipt, runner Runner) *parityVerify {
	ev := r.evidence()
	if ev == nil {
		return nil
	}
	pv := &parityVerify{r: r, ev: ev}
	if s, ok := runner.(ParityStore); ok {
		pv.store, pv.b = s, s.ParityBundle()
	}
	return pv
}

func (pv *parityVerify) miss(d string) {
	if !slices.Contains(pv.missing, d) {
		pv.missing = append(pv.missing, d)
	}
}

// file returns the bytes of the file with digest d from source, recording
// it as missing when absent. Source "" means the bundle, then the
// environment: an unported subject is an author's file and may be in
// either (SLICE1 §10 step 1). A present file that fails its digest is an
// error.
func (pv *parityVerify) file(d, source string) ([]byte, bool, error) {
	sources := []string{source}
	if source == "" {
		sources = []string{SourceBundle, SourceEnvironment}
	}
	for _, src := range sources {
		data, err := pv.open(d, src)
		if missing := (*MissingBlobError)(nil); errors.As(err, &missing) {
			continue
		}
		if err != nil {
			return nil, false, err
		}
		return data, true, nil
	}
	pv.miss(d)
	return nil, false, nil
}

func (pv *parityVerify) open(d, source string) ([]byte, error) {
	if source != SourceEnvironment {
		return pv.b.Open(d)
	}
	data, err := pv.store.EnvironmentFile(d)
	if err == nil && DigestBytes(data) != d {
		err = fmt.Errorf("environment file %s: content digest is %s", d, DigestBytes(data))
	}
	return data, err
}

// subjects returns the candidate and controls with their ids.
func (pv *parityVerify) subjects() []Control {
	out := []Control{{ID: SubjectCandidate, Subject: pv.ev.candidate}}
	return append(out, pv.ev.controls...)
}

// checkFiles is verify step 1 for a parity section (SLICE1 §10): the
// program, original, oracle-program and driver digests. A ported subject is
// checked by re-applying its port to the original (step 3b's port half).
func (pv *parityVerify) checkFiles(rep *VerifyReport) error {
	if pv.store == nil {
		return nil
	}
	driver := pv.store.DriverSHA256()
	for _, s := range pv.subjects() {
		a := s.Subject
		if a.Kind == "" {
			continue
		}
		if driver == "" {
			pv.miss(a.DriverSHA256)
		} else {
			rep.add("subjects."+s.ID+".driver", driver == a.DriverSHA256, a.DriverSHA256, driver, "verifier's embedded driver")
		}
		if a.Original == nil {
			if _, ok, err := pv.file(a.SHA256, ""); err != nil {
				return fmt.Errorf("subjects.%s: %w", s.ID, err)
			} else if ok {
				rep.add("subjects."+s.ID+".sha256", true, a.SHA256, a.SHA256, "")
			}
			continue
		}
		orig, ok, err := pv.file(a.Original.SHA256, a.Original.Source)
		if err != nil {
			return fmt.Errorf("subjects.%s.original: %w", s.ID, err)
		}
		if ok {
			for _, f := range CheckPort(s.ID, a.SHA256, a.RunFields, orig) {
				rep.add(f.Field, f.Agree, f.Recorded, f.Observed, f.Detail)
			}
		}
	}
	for _, o := range pv.ev.oracles {
		if _, ok, err := pv.file(o.Program.SHA256, o.Program.Source); err != nil {
			return fmt.Errorf("oracles.%s.program: %w", o.ID, err)
		} else if ok {
			rep.add("oracles."+o.ID+".program", true, o.Program.SHA256, o.Program.SHA256, o.Program.Source)
		}
	}
	return nil
}

// checkInputs is verify step 3b for the inputs: it re-derives every case
// whose blobs, and those of its derived_from chain, are in the bundle.
func (pv *parityVerify) checkInputs(rep *VerifyReport) error {
	if pv.store == nil {
		return nil
	}
	var cases []string
	for _, c := range pv.ev.inputs.Cases {
		ok := true
		for _, d := range pv.ev.inputs.InputBlobs(c.ID) {
			if !pv.b.Has(d) {
				pv.miss(d)
				ok = false
			}
		}
		if ok {
			cases = append(cases, c.ID)
		}
	}
	res, err := CheckInputs(pv.ev.inputs, pv.b, cases)
	if err != nil {
		return err
	}
	for _, f := range res {
		rep.add(f.Field, f.Agree, f.Recorded, f.Observed, f.Detail)
	}
	return nil
}

// recomputeBlobs returns the digests a full recompute reads: every oracle
// output, and every recorded candidate and control output.
func (ev *parityEvidence) recomputeBlobs() []string {
	var out []string
	add := func(recs []TensorRecord) {
		for _, r := range recs {
			out = append(out, r.SHA256)
		}
	}
	for _, o := range ev.oracles {
		for _, id := range sortedKeys(o.Outputs) {
			add(o.Outputs[id])
		}
	}
	p := ev.parity
	for _, id := range sortedKeys(p.CandidateOutputs) {
		add(p.CandidateOutputs[id])
	}
	for _, c := range p.Cases {
		for _, cr := range c.Calls {
			for _, n := range sortedKeys(cr.Outputs) {
				out = append(out, cr.Outputs[n])
			}
		}
	}
	for _, ctl := range sortedKeys(p.ControlOutputs) {
		for _, id := range sortedKeys(p.ControlOutputs[ctl]) {
			add(p.ControlOutputs[ctl][id])
		}
	}
	return out
}

// recompute grades the stored outputs and compares every recorded result
// (the recomputed row of SLICE1 §7). A bundle that lacks any output leaves
// the claim unverified and names the missing blobs; it never passes
// silently.
func (pv *parityVerify) recompute(rep *VerifyReport) error {
	if pv.store == nil {
		return nil
	}
	complete := true
	for _, d := range pv.ev.recomputeBlobs() {
		if !pv.b.Has(d) {
			pv.miss(d)
			complete = false
		}
	}
	if !complete {
		return nil
	}
	gp, err := gradeParity(pv.ev, &bundleSource{ev: pv.ev, b: pv.b})
	if err != nil {
		return fmt.Errorf("recompute parity: %w", err)
	}
	for _, f := range compareRecorded(pv.ev.parity, gp) {
		rep.add(f.Field, f.Agree, f.Recorded, f.Observed, f.Detail)
	}
	pv.recomputed = len(pv.missing) == 0
	return nil
}

// rerun re-runs the subjects and oracles through runner and checks every
// condition of the refuted status. It reports false when the runner does
// not re-run in this mode.
func (pv *parityVerify) rerun(ctx context.Context, rep *VerifyReport, runner Runner) (bool, error) {
	pr, ok := runner.(ParityRunner)
	if !ok || pv.store == nil {
		return false, nil
	}
	// Re-running needs the inputs of every refuted case and its chain.
	var need []string
	for _, id := range pv.ev.parity.Refutes {
		for _, d := range pv.ev.inputs.InputBlobs(id) {
			if !pv.b.Has(d) && !slices.Contains(need, d) {
				need = append(need, d)
			}
		}
	}
	if len(need) > 0 {
		return false, fmt.Errorf("re-run parity: missing input blobs %s", strings.Join(need, ", "))
	}
	run, err := pr.RunParity(ctx, pv.r, pv.b)
	if errors.Is(err, ErrSkipCheck) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("re-run parity: %w", err)
	}
	if run == nil {
		return false, errors.New("re-run parity: nil run")
	}
	res, err := checkRerun(pv.ev, pv.b, run)
	if err != nil {
		return false, err
	}
	for _, f := range res {
		rep.add(f.Field, f.Agree, f.Recorded, f.Observed, f.Detail)
	}
	pv.ran, pv.device = true, run.Device
	rep.EnvObserved = run.EnvObserved
	for _, c := range pv.ev.parity.Cases {
		if !slices.Contains(pv.ev.parity.Refutes, c.ID) {
			rep.NotRerun = append(rep.NotRerun, c.ID)
		}
	}
	return true, nil
}

// status returns the parity claim status of an agreeing verify. Only a
// re-run of a FAIL section with refuted cases refutes; a re-run of any
// other section, or a recompute alone, establishes at most recomputed.
func (pv *parityVerify) status() ClaimStatus {
	p := pv.ev.parity
	switch {
	case pv.ran && p.Verdict == ParityFail && len(p.Refutes) > 0:
		return ClaimRefuted
	case pv.recomputed:
		return ClaimRecomputed
	default:
		return ClaimUnverified
	}
}

// note returns the AGREE note for a parity receipt with status st.
func (pv *parityVerify) note(st ClaimStatus) string {
	switch st {
	case ClaimRefuted:
		n := len(pv.ev.parity.Refutes)
		if n == 1 {
			return fmt.Sprintf("refuted on %s: 1 case", pv.device.Name)
		}
		return fmt.Sprintf("refuted on %s: %d cases", pv.device.Name, n)
	case ClaimRecomputed:
		return "parity recomputed from stored outputs (not re-run)"
	}
	if pv.store == nil {
		return "parity unverified (no bundle)"
	}
	return fmt.Sprintf("parity unverified (%d blobs missing)", len(pv.missing))
}

// assessment derives the claim assessment (SLICE1 §7.1), always qualified
// by the device the parity section was measured on.
func (pv *parityVerify) assessment(st ClaimStatus) string {
	if pv.r.Claim == nil {
		return ""
	}
	var a string
	switch {
	case st != ClaimRefuted && st != ClaimRecomputed:
		return "not assessed (parity " + string(st) + ")"
	case pv.ev.parity.Verdict == ParityFail:
		a = "contract_failed_here"
	case pv.ev.parity.Verdict == ParityPass:
		a = "contract_held_here"
	default:
		a = "undecided_here (" + pv.ev.parity.Reason + ")"
	}
	return a + " (on " + pv.ev.parity.Device.Name + ")"
}

// detection returns one line per detection case: its e_min, or "no
// detection power" when the gate cannot see any planted error up to max_e.
func (pv *parityVerify) detection() []string {
	d := pv.ev.parity.Detection
	if d == nil {
		return nil
	}
	var out []string
	for _, id := range sortedKeys(d.EMin) {
		if e := d.EMin[id]; e == nil {
			out = append(out, id+": no detection power")
		} else {
			out = append(out, fmt.Sprintf("%s: e_min=%g", id, *e))
		}
	}
	return out
}
