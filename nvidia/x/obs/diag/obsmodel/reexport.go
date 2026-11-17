package obsmodel

import (
	re_obsevidence "github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

type Class = re_obsevidence.Class

const Unread = re_obsevidence.Unread
const EvidenceMeasured = re_obsevidence.EvidenceMeasured
const Derived = re_obsevidence.Derived
const Inferred = re_obsevidence.Inferred
const Modeled = re_obsevidence.Modeled

type EvidenceIdentity = re_obsevidence.EvidenceIdentity
type EvidenceSource = re_obsevidence.EvidenceSource
type Loss = re_obsevidence.Loss
type EvidenceRecord = re_obsevidence.EvidenceRecord
type EvidenceValue = re_obsevidence.EvidenceValue

func NewEvidence(p0 re_obsevidence.EvidenceRecord) (re_obsevidence.EvidenceValue, error) {
	return re_obsevidence.NewEvidence(p0)
}
func DecodeEvidence(p0 []byte) (re_obsevidence.EvidenceValue, error) {
	return re_obsevidence.DecodeEvidence(p0)
}

type EvidenceVerdict = re_obsevidence.EvidenceVerdict

const Complete = re_obsevidence.Complete
const Incomplete = re_obsevidence.Incomplete
const Fail = re_obsevidence.Fail
const Unqualified = re_obsevidence.Unqualified

type EvidenceOutcome = re_obsevidence.EvidenceOutcome

const Passed = re_obsevidence.Passed
const Failed = re_obsevidence.Failed
const Errored = re_obsevidence.Errored

type EvidenceRun = re_obsevidence.EvidenceRun
type Planned = re_obsevidence.Planned
type ArmCount = re_obsevidence.ArmCount
type EvidenceJudgment = re_obsevidence.EvidenceJudgment

func Judge(p0 []re_obsevidence.Planned, p1 []re_obsevidence.EvidenceRun, p2 []string) re_obsevidence.EvidenceJudgment {
	return re_obsevidence.Judge(p0, p1, p2)
}

const MinRuns = re_obsevidence.MinRuns
const StatusMeasured = re_obsevidence.StatusMeasured
const StatusUnmeasured = re_obsevidence.StatusUnmeasured

type Statistic = re_obsevidence.Statistic

func Median(p0 []float64) re_obsevidence.Statistic { return re_obsevidence.Median(p0) }
