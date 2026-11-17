// Package timing provides paired ABBA timing, trial receipts, statistical
// estimators, co-run and goodput harnesses, load and judge profiles, and host
// quietness checks.
//
// It unifies paired block design and sign/bootstrap inference ([Run], [Judge],
// [Bootstrap], [Score]), hardware and wall-clock trial receipts ([Arm],
// [Receipt], [Interleave]), sample quantiles ([Quantile]), training run logs
// ([Writer], [ReportTrainStat]), GPU campaign execution ([Campaign]), SLO
// goodput ladders ([Ladder]), foreground/background co-run evaluation
// ([RunCorun]), step load profiles ([LoadProfile]), judge profiles
// ([OKCProfile]), and host state inspection ([Probe], [RequireQuiet]).
package timing
