// Tracesummary prints a table of the span tree in OTLP/JSON trace files,
// or compares two of them.
//
// Usage:
//
//	tracesummary [-trim prefix] file...
//	tracesummary -diff [-trim prefix] old new
//
// Tracesummary reads OTLP/JSON ExportTraceServiceRequest documents, such
// as those written by package spantrace or an OpenTelemetry Collector
// file exporter, and groups spans by their path of names from the root:
// all "shard" spans under "load" form one row. It prints one row per
// path, indented under its parent's row, in order of first start, with
// the count of spans, their total, mean, minimum and maximum duration in
// milliseconds, how many failed, and the attributes whose value every
// span in the row shares.
//
// A span carrying trace.folded.count stands for that many folded spans,
// as spantrace exports them: it adds its count to the row, its
// trace.folded.total_ms to the total, and its trace.folded.failed to the
// failures. The minimum and maximum cover only spans that were not
// folded, and print as "-" when every span in a row was.
//
// With -diff, tracesummary reads two files and prints, for each path in
// either, the count and total milliseconds in each and the change in
// total, in milliseconds and percent.
//
// The -trim flag removes a prefix from span names and attribute keys,
// such as the namespace of one program's attributes.
package tracesummarycmd
