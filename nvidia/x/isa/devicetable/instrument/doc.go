// Package instrument says, for each hardware value the planners in this
// module read, what measures it on the device it describes.
//
// A value is a field of
// [github.com/tmc/lib/nvidia/x/isa/devicetable.Profile], a field of a
// hardware description such as tcgen05.GB300Spec or nvl72.PodSpec, or a
// constant of package nvl72. [All] lists one [Measure] per value: the
// instrument (a package and the function, method or test in it), the
// command that runs it, the scope it needs (one GPU, two GPUs of a node, a
// rack), and what the instrument reads compared with the figure the code
// holds. A value no instrument here measures is listed too, with Missing
// set and the instrument it would take, or with Scope [NotMeasurable] and
// the reason software cannot read it.
//
// The instruments read three kinds of thing. A [Reading] reports the value
// the figure states, such as a driver attribute. An [Achieved] value is a
// rate a workload sustains: it is at most the cited peak, and it is kept
// beside that peak, labelled, never in its place. A [Timed] value is a
// figure that is itself a measurement, such as a copy rate, and has no
// datasheet peak to compare with.
//
// The tests of this package check that every such value has a Measure,
// that each instrument named exists in the source tree, and that the
// set of missing instruments is the one written down. The runbook
// directory holds the script that runs the multi-GPU and rack instruments
// on an NVL72 node and writes the records
// [github.com/tmc/lib/nvidia/x/isa/devicetable.ReadFacts] reads.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package instrument
