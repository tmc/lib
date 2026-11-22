// Package modelceiling computes the decode ceiling of a model: the most
// tokens per second a device can produce when a decode step can go no
// faster than the device can read the weights the step needs.
//
// A [Shape] says which tensors of a checkpoint a step reads and how often.
// [Shape.Bind] joins it to the stored sizes of the checkpoint's tensors,
// and [Compute] divides the bytes a step reads by a measured streaming-read
// bandwidth record. A ceiling never comes from a table: the record is the
// only source of bandwidth, and it is carried in the [Report] so a reader
// can see where and when it was measured.
//
// The arithmetic assumes:
//
//   - Every visit of a looped group reads its weights from memory again.
//     That holds while a group is much larger than the device's cache. A
//     small group is counted too often, which makes the ceiling too low
//     and can put an op above 100% of it.
//   - The experts of a group are the same size.
//   - The expected number of distinct experts a batch touches assumes
//     uniform, independent routing. Routing is skewed in practice, so a
//     measured mean can be given instead; see [MeasuredUnion].
//   - Activations, logits and writes to the KV history are not counted.
//     The byte count is a lower bound on a step's memory traffic.
//
// [Report.Rates] divides each op's bytes by its device time, for a profile
// that wants to know how far each op is from the ceiling.
package modelceiling
