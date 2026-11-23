// Package disagg implements single-host disaggregated prefill and decode
// serving over loopback framed KV transfers.
//
// Scope and evidence boundary: this package is verified only on a single host
// over loopback TCP or Unix-domain sockets ([LoopbackTransport]). It makes no
// cross-node, NVLink, or RDMA bandwidth claim. Modelled rack-scale GB200,
// GB300, and Vera Rubin NVL72 operational procedures live in
// nvidia/x/fabric/nvl72/runbooks/.
//
// # Architecture
//
// Disaggregated serving splits each request across two worker roles orchestrated
// by a [Router]:
//
//   - [PrefillWorker] runs a [PrefillEngine] to evaluate the prompt, produce
//     the first token and KV cache ([KVBundle]), and transmit the framed KV
//     payload directly to the assigned [DecodeWorker] over a [KVTransport].
//     KV bytes never traverse the [Router].
//   - [DecodeWorker] reserves bounded active slots before prefill begins,
//     receives framed KV payloads with geometry and CRC32C verification
//     ([ReadKVFrame]), and streams continuation tokens via a [DecodeEngine].
//   - [Router] separates compute-bound prefill scheduling (prefix affinity and
//     lowest queued prompt tokens) from memory-bound decode scheduling (most
//     free active slots), enforces backpressure before dispatching prefill, and
//     supports graceful draining ([Router.DrainWorker]).
//
// # Basic usage
//
//	tr, err := disagg.NewLoopbackTransport(disagg.LoopbackTransportConfig{})
//	if err != nil {
//		log.Fatal(err)
//	}
//	dw, err := disagg.NewDecodeWorker(disagg.DecodeWorkerConfig{
//		ID: "decode-0", Engine: decEng, Transport: tr, MaxActive: 8,
//	})
//	if err != nil {
//		log.Fatal(err)
//	}
//	dw.Start(ctx)
//	defer dw.Close()
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package disagg
