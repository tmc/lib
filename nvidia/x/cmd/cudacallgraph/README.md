# cudacallgraph

Read a PyTorch or Kineto Chrome trace, including SGLang’s compressed
`.trace.json.gz` output.

    cudacallgraph -format=json worker.trace.json.gz

Original Kineto traces can be read directly. The importer streams events and
limits the decoded JSON to 1 GiB. It uses the SHA-256 of the decoded bytes for
artifact identity and preserves each launch's original event index. Numeric
and string process, thread, and correlation IDs are distinct during matching.


The importer uses recorded CUDA correlation IDs and host external IDs.
A CUDA correlation ID with multiple candidate API calls leaves the host
unresolved.

Report kernel sample coverage by process in a cudaprof capture.

    cudacallgraph -profile=run.pprof -coverage -expected-processes=123,124

For larger captures, set `-capture-file-bytes` or `-capture-total-bytes`
to an explicit bound. Unset limits use the capture reader's defaults.

Counts describe profile samples. A capture can aggregate multiple launches
into one sample. CUDA Graph node counts come from recorded node IDs.

To count samples in caller-selected NVTX scopes, pass `-scopes scopes.json`.
Each element in the JSON array has a string `process` and a string `range`.
Use unique range names if each scope should refer to a single step. A sample
can count toward several nested ranges.
