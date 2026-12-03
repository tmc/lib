// Package rank provides kernel ranking, roofline cost forms, beam/MCTS schedule
// search, hardware-in-the-loop autotuning, PGO qualification, and precision Pareto search.
//
// A [Decision] records candidates that were run on one device under one
// toolchain and timed at one boundary, losers included. [Read] decodes a
// corpus of them and rejects records without a retained capture, a stated
// boundary, a toolchain or a split. [Extract] derives structural features
// of a candidate from its launch geometry and compiled resources, and
// [Calibrate] fits a [Model] on the candidates marked [Fit]. [Score] and
// [LeaveOneOut] count how a [Ranker] orders pairs against the measurement.
//
// Two candidates are in a measured order only when their medians differ
// by more than the decision's noise floor ([Decision.Floors]): the scaled
// median absolute deviation of each arm, the gap between a control and
// the candidate it repeats, and any floor the source stated. The range of
// the samples is reported beside it and decides nothing, since one slow
// sample sets it and it widens as samples are added. A candidate whose
// samples fall in two groups is reported as bimodal and given no order.
//
// [ScoreError] compares a [Predictor]'s time for each candidate with the
// measured median: how far off the model is on a device, not only whether
// it orders pairs correctly. A candidate the predictor declines is counted
// and never given a ratio. [Predictor.Ranker] turns the same predictor
// into a [Ranker], so one function is scored both ways. Package stockform
// holds the arithmetic of the tree's stock cost models in that form.
//
// A model answers a pair with a [Call]. It says [Unknown] when a rate or
// capacity it needs has no record, [Illegal] when a candidate cannot run,
// and [Benchmark] when the predicted ratio is inside the error band fitted
// for that kind of pair. A [Tally] keeps those apart from wrong calls.
//
// # Device facts
//
// A device record may carry facts the model divides by or compares with:
// L2 and memory capacity, the device time one launch boundary costs for
// each way a launch can follow the work before it ([FactLaunchNs]), and
// the two bounds of the instruction-cache knee
// ([FactCodeCleanBlockBytes]). A fact marked measured names what produced
// its rows, as a probe package and commit, and gives their digest; the
// rows themselves are not in the repository. testdata/gb10-device.json
// holds the launch, code and DRAM bandwidth facts of one NVIDIA GB10.
// They are records of that device and say nothing about another.
//
// # Confined launches and launches at once
//
// A launch confined to some SMs ([Launch.SMs]), as a green context
// confines it, moves its DRAM bytes at the bandwidth the device recorded
// for one launch alone on that many SMs: [FactDRAMReadAlone] for a launch
// that writes nothing, [FactDRAMAlone] for a copy, which writes as much
// as it reads. One that writes W bytes and reads R > W is a copy of W and
// a read-only stream of R-W. In a candidate with such a launch or one
// that writes nothing, a copy's rate is the stream's times
// [FactDRAMCopyOfStream], from the same run, so that the candidate's
// rates come from one run; a candidate of copies only keeps
// [FactDRAMAlone]. That the two directions add in time is measured on the
// GB10 for 3.125%, 9.375% and 25% written, on 8 to 48 SMs (bwprobe's
// write-mix record): the median of predicted over measured time is 0.980
// to 1.008, within its band of 2.8%. It falls with the write share and
// the SM count, to 0.980 at 25% on 48 SMs, so the rule prices a little
// fast there. Each process's ratio spreads wider (its A/A is 0.918 to
// 1.072), so the verdict rests on medians. On 8 SMs a 50% mix that
// alternates loads and stores runs at 0.935 of the copy's rate,
// unexplained. A launch that writes more than [MaxWriteShare] of its
// bytes and less than it reads is declined: between 25% and 50% no
// record says that times add.
// Bandwidth does
// not grow in proportion to SMs, so the whole-device rate scaled by the
// share is never used for it: without a usable record for the count, a
// confined launch that moves DRAM bytes is declined. The record is of a
// launch that reaches every SM of its share, and one that reaches fewer
// is declined too. Its other work scales with the SMs it reaches, as
// before. A launch that is not confined is priced as it always was. The
// DRAM bandwidths one candidate reads must come from one run of a probe:
// runs differ by more than the effects their arms measure, so a
// candidate whose records come from two is declined.
//
// Launches that share a [Launch.Overlap] name run at the same time, each
// confined to its own SMs, as stages on separate green contexts do, the
// first launch on the device's first SMs. Each is priced on its own
// share. A group of two launches that each move DRAM bytes, none meant
// to hit in L2, and are bound by them takes as long as the slower or as
// long as their DRAM bytes take at the bandwidth the device sustains for
// the two at once ([FactDRAMPair]), whichever is longer. That bandwidth
// is a device record for the pair's split of SMs, never the single-launch
// rate divided. A group of one such launch and one that does scalar
// FLOPs and moves no bytes takes as long as the slower side at the share
// of its alone rate the device kept for it beside the other
// ([FactDRAMBesideFMA], [FactFMABesideDRAM]); those records are of a copy
// beside a chain of dependent FMAs, and are used for any DRAM-bound
// launch beside any scalar FLOPs. A launch of scalar FLOPs that also
// moves DRAM bytes, and is bound by its FLOPs, is priced as the FMA
// side too; the DRAM-bound side then moves its bytes as well, at its own
// alone rate. That is an assumption: the records hold FMAs that move no
// bytes. Without a usable record for the split and, on an equal split,
// the order, the candidate is declined, and so is a group of more than
// two, and every other work beside DRAM traffic: L2 traffic, tensor-core
// work, frame traffic, and FLOPs beside FLOPs. Every launch of a
// group still pays the launch floor, as if the launches did not overlap
// at their ends.
//
// # Staged candidates
//
// A candidate whose [Staging] runs a region of its launches as a
// pipeline is priced by the same rules, a step at a time: step t runs
// segment i of microbatch t-i on every segment that has one, each pool a
// lane that runs its segments' launches one after another, and each step
// does one microbatch's share of their work. A step on one pool is
// priced as confined launches alone are, and a step on two as a group of
// two is, the lower-numbered pool on the device's first SMs, so a staging
// is priced only where every step maps to a record: the alone record for
// each pool's SMs, and the pair or beside records for every two pools
// that run at once. A step that runs three or more pools at once is
// declined, as is a step of two that a group of two would be declined
// for, or whose pool runs DRAM traffic and FLOPs in one step. A staging
// of one microbatch runs no two pools at once.
//
// The steps are priced as if every pool waited for the others at each
// step, which the staging's orderings allow; a pipeline that does not
// wait has launches that overlap for only part of their spans, and no
// record measures that. The price errs both ways, by amounts no record
// gives: a pipeline that does not wait may finish sooner, and the pair
// record holds the two sides' sum, not each side's share, so a step
// whose sides differ in size is priced too short. The staging's waits on
// another pool follow by
// [EventWait] and are priced, at a boundary that includes submission
// gaps, only from the device's record of that kind, each as if it did
// not overlap the work beside it. A staging is a span from the first
// launch's start to the last one's end, so it is declined at a
// [KernelSum] or [KernelSpan] boundary; [DeviceSpan] and [Wall] enclose
// it, and a staged and an unstaged candidate of one decision share that
// boundary.
//
// The GB10's bandwidth facts come from two bwprobe records, whose copies
// touch each counted byte once within reach of L2. The owned-slice
// record holds one copy alone on 8, 16, 24 and 48 SMs (230.4 to 220.6
// bytes per ns) and two at once on 8+40, 16+32 and 24+24 (217.8 to
// 218.6). Two DRAM-bound copies at once move 0.99 of what one moves alone
// on all 48 SMs, so splitting them to run at once, or staged over two or
// more microbatches, never ranks faster. (Staged over one, they run one
// after another on 24 SMs each, priced 1% under the whole device: alone
// on 24 reads 1% above alone on 48, inside the record's A/A spread.)
// The mix record, testdata/gb10-mix.json, holds one copy alone on 32 and
// 40 SMs (219.2 and 218.0), a read-only stream alone on 8 to 48 (233.6
// to 237.3, flat), and a copy beside a chain of dependent FMAs on 8+40,
// 16+32 and 24+24 in both orders: the copy keeps 0.983 to 0.995 of its
// alone rate and the FMAs 0.9994 to 0.9999. Its run reads 1 to 2.4%
// below the owned-slice one, so the copy splits 8+40 and 16+32, whose
// larger side is in the mix record only, are declined. Its absolute FMA
// rates are not facts: its chain runs in other blocks than the kernels
// it would price.
//
// Against the cudaplan two-stage record (testdata/gb10-twostage.json),
// a memory stage of read-only streams staged beside a compute stage of
// dependent FMAs, with the compute stage priced from the record's own
// time alone on 48 SMs, every arm is priced within 0.1 to 4.0% of its time
// and its ratio to the arm on 48 SMs within 0.8 to 4.4%. The error is the
// memory stage's: the stream's record prices it at 0.92 to 0.94 of the
// record's time for it alone, and priced at that time instead every arm
// is within 0.8%.
//
// # What is not modelled
//
// The model prices bytes by memory level, FLOPs, frame bytes and launches
// on one device. It declines, rather than guesses, in these cases:
//
//   - Depth. Candidates that leave a different number of warps resident
//     on each SM are a class of their own; see [Model].
//   - Code past the knee. Kernel text that one group of SMs sharing
//     instruction-cache capacity cycles through costs nothing extra under
//     the knee and more than its sum past it. The model has the bounds
//     and no rate, so a candidate at or past the knee is declined. The
//     quantity that meets the knee is the distinct text one sharing group
//     executes per step ([Structure.GroupCodeBytes]), which needs the
//     placement of blocks on SMs to be measured; without it the text of
//     every kernel the candidate launches is an upper bound that can
//     clear a candidate and cannot convict one. Which SMs share capacity
//     is still being measured on the one device with a record, and under
//     the knee blocks of equal size differ in time per byte by up to 12%
//     for a reason not found.
//   - Cold code. A launch records how much other traffic passed since its
//     kernel last ran ([Launch.ReuseBytes]). Past the L2 capacity the
//     text is fetched again, at a cost that grows with the kernel's size
//     and has no rate here.
//   - Launch boundaries of a kind the device has no record for, and a
//     dependent launch released part way through the kernel before it
//     ([Launch.Trigger]): the device records the two ends only.
//   - Launches that reach different shares of the device, or that
//     overlap, unless each records its own work ([Launch.Work]); work
//     stated for the whole candidate cannot be divided among them.
//   - Overlapping launches other than two bound by DRAM or one bound by
//     DRAM beside scalar FLOPs that move no bytes: L2 traffic, tensor-core
//     work or frame traffic beside DRAM traffic, a launch bound by its
//     FLOPs that moves DRAM bytes, and FLOPs beside FLOPs.
//   - Three or more pools at once, and a pipeline that runs without
//     waiting at each step. Instruction-cache capacity shared by pools
//     that split a group of SMs is not recorded per pool either.
//   - Cache policy. [Launch.CachePolicy] records how a load treats the
//     caches and no rate prices it. Candidates that differ in it are a
//     class of their own.
//   - Barriers, serial paths, staging copies and preloads. [Structure]
//     records them and [Differences] names them; no term prices them.
//   - Anything across devices. No feature here describes a link. When one
//     is added it must be a round-trip time or a transfer time read at the
//     receiver: two devices share no clock, so a one-way latency is not a
//     measurement. Every communication constant in the tree's other cost
//     models (hop and switch latency, collective launch cost, link
//     bandwidth) is a datasheet figure or an assumption.
//
// Every sample carries a [Marking], the source's statement of how the
// value is known, and every decision a custody: held here by capture
// digest, relayed from another party's account, or synthetic. A record
// must waive, item by item, what [Decision.Missing] says it lacks.
//
// Two corpora are in testdata. l4-planted.jsonl is drawn from 171 CUPTI
// captures of planted kernels on one NVIDIA L4, generated by
// cmd/kernelrankcorpus from the advisecheck corpus. synthetic.jsonl is an
// authored stand-in for decode-step decisions; its numbers are invented
// and it is evidence of nothing. Neither holds a serving workload; [Owed]
// lists the experiments the corpus lacks. Decisions held outside the
// repository are scored by setting KERNELRANK_EXTERNAL_CORPUS to a file
// in this format when running the tests.
//
//	ds, err := kernelrank.Read(f)
//	m := kernelrank.Calibrate("NVIDIA L4", ds, true)
//	tally, _ := kernelrank.Score(ds, m.Rank, kernelrank.HeldOutPairs)
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package rank
