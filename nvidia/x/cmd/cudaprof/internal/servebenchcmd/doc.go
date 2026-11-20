// Command servebench drives an OpenAI-compatible inference server with a
// fixed, seeded workload and records per-request latency, so that two
// engines can be compared on identical hardware, model and traffic.
//
// Usage:
//
//	servebench run -url URL -engine NAME -model ID [-allow-contended] [-require-environment] [flags]
//	servebench ladder -url URL -model ID -lo R -hi R -slo-ttft-p99 D -slo-itl-p99 D [flags]
//	servebench compare [-allow-contended] [-allow-clock-drift] [-require-environment] A.json[,A2.json...] B.json[,B2.json...]
//	servebench summary R.json
//	servebench mock [-addr A] [-ttft D] [-itl D] [-chunk N] [-diverge-at N] [-cache=false]
//	servebench trace -url URL -model ID -out DIR (-trace FILE | -synth SHAPE | -mooncake TRACE) [-vocab tokenizer.json] [-session-* flags] [flags]
//
// Run sends streaming requests to URL/v1/chat/completions (or
// URL/v1/completions with -api completions) at each concurrency level in
// -concurrency, or at a Poisson request rate with -rate (and uncapped
// open-loop Poisson arrivals with -arrival poisson -rate/-qps/-rates, marked
// offered_load_bound in the summary). Prompts are built
// from a seeded word list (-prompt-len, -output-len take "N",
// "uniform:LO:HI" or "normal:MEAN:SD") or read from a JSON Lines file
// (-dataset, one {"prompt": ..., "max_tokens": N} per line).
//
// Each load point sends its own synthetic prompts, drawn from -seed,
// -repeat and the point's index, so that an engine's prefix cache cannot
// serve one point from another; the -warmup prompts sent before a point
// are drawn apart from its measured prompts. Give each repeat of an ABBA
// run its own -repeat (1, 2, ...) and the same value to the two engines'
// arms of that repeat. With -dataset every point sends the same file: the
// first -warmup prompts warm the server and the rest are measured.
//
// The same flags always produce byte-identical request bodies. The
// workload hash is the SHA-256 of the bodies at repeat 0, so it names the
// workload definition and is shared by all repeats; each point's record
// also holds the SHA-256 of the bodies it measured (prompt_set_sha256).
//
// Around each point, run reads the server's Prometheus /metrics and
// records the prefix-cache hit rate from counter deltas: vLLM's
// vllm:prefix_cache_hits_total over vllm:prefix_cache_queries_total, or
// SGLang's sglang:cached_tokens_total over sglang:prompt_tokens_total
// (SGLang needs --enable-metrics). SGLang's sglang:cache_hit_rate gauge,
// which covers recent requests rather than the point, is used only when
// no counters are exposed, and is recorded as approximate. A point whose
// hit rate exceeds 1% is invalid unless -allow-prefix-hits is given.
// A vLLM or SGLang server, known by its -engine name, the owned_by field
// of GET /v1/models, or a vllm: or sglang: metric family, must expose
// these metrics: without them the point is invalid unless
// -allow-missing-prefix-metrics is given. For other engines missing
// metrics are recorded as unavailable.
//
// For each request run records the time to first token (first chunk that
// carries generated text, not the role-only chunk), the gaps between
// text-bearing chunks (inter-token latency), the time per output token
// after the first, the end-to-end latency, and the output token count from
// the stream, cross-checked against the usage block when the server
// returns one. A chunk holds one token unless it carries token_step_ids
// or a running usage count that says otherwise. It also records the
// SHA-256 of the generated text. Per load point it reports request and
// token throughput and goodput: requests per second that met the
// -slo-ttft and -slo-tpot limits.
// Percentiles are linearly interpolated (p50, p90, p99).
//
// The record stamps the engine (-engine, -engine-version, -engine-commit,
// plus whatever GET /version and /v1/models report), the model
// (-model, -model-revision, -dtype), the GPU (nvidia-smi name, UUID, driver,
// clocks), the loaded CUDA shared library versions (libcublasLt.so,
// libnvrtc.so, libcuda.so, libcudart.so from /proc/<engine-pid>/maps or the
// dynamic linker), and the compute processes on that GPU, sampled before and
// after each load point (and periodically during the run with -sample-every).
// Between-point nvidia-smi checks are paired with a zero-perturbation /proc
// contention timeline (-timeline-every, -proc-root) that scans /proc/*/fd for
// mid-run foreign /dev/nvidia* bursts, records the engine's mapped CUDA shared
// libraries from /proc/<pid>/maps, and on unified-memory GPUs (-unified-memory
// or Grace Blackwell GB10) flags non-engine host-CPU contention from
// /proc/*/stat and /proc/loadavg. A process on the measured GPU that is not the
// engine (-engine-pid and its descendants), or on a unified-memory GPU (such as
// NVIDIA GB10) a non-engine host CPU process at or above 50% CPU, marks the
// record contended.
//
// With the default -nvidia-smi, run also watches the measured GPU through
// NVML with a telemetry.ArmObserver, one arm per load point: the compute
// processes on it at both ends of the point and while it runs, and its SM
// clock and clocks-event reasons over the point. The verdict is the record's
// run_environment: void when a process that is not the engine was seen or
// the driver reported a clock-reducing event, unchecked when the evidence is
// missing (NVML did not open, the nvidia-smi path is a fixture, or no
// -engine-pid tells the engine from another process), clear otherwise. When
// -engine-pid is given, run refuses to measure a load point that starts with
// a foreign process on the GPU; -allow-contended measures it anyway and
// leaves the record void. -require-environment makes run fail, after writing
// the record, unless the environment is clear.
//
// Ladder finds goodput at an SLO with a goodput.Ladder, the search
// the pdsim policy search also uses, so predicted and measured goodput
// share one definition. Each run sends -n open-loop Poisson requests at
// the ladder's rate, from a prompt set of its own: no rung or run repeats
// another's prompts, or those of servebench run. A rate passes only if
// every one of its -runs runs measures -n requests, none failed, stopped
// short under -ignore-eos or showed no text, and the p99 TTFT and ITL meet
// -slo-ttft-p99 and -slo-itl-p99. The record holds the search result,
// with every run's p99s, and each run's prompt-set hash and summary.
// Ladder does not read /metrics or sample the GPU.
//
// A stream that reaches [DONE] with no text is a failure, unless its usage
// reports generated tokens: a server that decodes only special tokens shows
// none of them. Such a request completes with outcome empty_visible_output,
// takes its token count from usage, adds no TTFT, TPOT or ITL sample, is
// not good for goodput (in ladder, it fails its run), and is counted in the
// summary (empty_visible_output, and empty_visible= in the report and trace
// lines).
//
// A load point with any failed request, any short output under
// -ignore-eos, no request with a first token, a prefix-cache hit rate above 1%, missing prefix-cache
// metrics from vLLM or SGLang, or no requests is invalid: its summary is
// withheld and compare refuses it. Compare also refuses two records whose
// workload hash, model, dtype, GPU name or driver differ, and contended records unless -allow-contended is given,
// in which case the table is labelled CONTENDED. Several comma-separated
// records per side (repeats of one engine, such as the A and A' arms of an
// ABBA run) are pooled. The sides must pair: at each point, the prompt-set
// hashes of one side's records must be those of the other's, counted with
// multiplicity, as when both sides hold one record of each -repeat.
// Compare refuses records without prompt-set hashes, which predate
// per-point prompt sets. For each point it also compares the generated
// text, recorded per request as a SHA-256, and lists the requests whose
// outputs differ between the sides; it reports but does not refuse them.
//
// Compare judges the run_environment arms of both sides together, each
// concurrency level against the same level of the other side. A foreign
// process counts as contention, under -allow-contended. A clock-reducing
// event, or SM clocks more than telemetry.DefaultClockTolerance apart
// between the records of a level, is an error unless -allow-clock-drift is
// given, in which case the table is labelled DRIFT. Records without a
// run_environment, or with missing evidence, are labelled UNCHECKED and
// are an error only under -require-environment.
//
// Mock serves a deterministic stand-in for an inference server at -addr,
// so that a run, ladder or compare can be tried without a GPU. It answers
// streaming completions and chat requests with max_tokens tokens that are
// a hash of the prompt, sending -chunk tokens per chunk, the first chunk
// after -ttft and the rest -itl apart. With -diverge-at N, tokens from
// index N on differ, as a server whose outputs break parity at that token
// would. Its /metrics serves SGLang's token counters; its prefix cache
// counts a repeated prompt as cached, unless -cache=false, in those counters
// and in each response's usage.prompt_tokens_details.cached_tokens.
//
// Trace replays an agent trace in the Evolving Infra replay format (see
// package agenttrace), or a synthetic one with -synth, with -concurrency
// task slots, recorded waits scaled by -delay-scale and, with -warm-start,
// the stationary warm start. Token prompts are sent as text to
// /v1/completions: -vocab names a tokenizer.json whose single-token
// lowercase words form the token pool, so the server tokenizes the text to
// the same ids, which the prompt_tokens it reports checks (-prompt-offset
// is the count of tokens it adds, such as a BOS token). Block traces
// without their own pool expand into that pool; with -map-tokens, recorded
// token ids are mapped into it modulo its size, which keeps equal ids
// equal but can make distinct ids equal. -tokens-per-block shrinks every
// block to its leading tokens, which keeps the prefix structure and scales
// prompt lengths down, and -max-prompt-tokens skips longer generates.
// Message prompts are flattened to text and sent to /v1/chat/completions.
//
// -synth long-session generates agenttrace's long-session shape, a scaled
// synthetic shape of long multi-turn conversations modelled on published
// aggregate statistics, not anyone's traffic. -session-median-tokens,
// -session-turns, -session-ttl, -session-long-gaps and -session-cold-starts
// set its parameters, and other shapes refuse them. Its lengths are in
// tokens at its 16-token block size: -tokens-per-block scales them by the
// ratio. Every turn of a conversation is longer than the one before, so a
// -max-prompt-tokens below the longest prompt (about 3.8 times the median,
// plus up to 64 output tokens) skips the tail of the longest conversations
// and changes both the length ratios and h*; leave it at 0 and start the
// server with a context to match (llama-infer -max-seq-len 32768 for the
// default median of 8192). The idle gaps that exceed -session-ttl are user
// waits, which -max-user-delay clips (120 s by default): to keep them longer
// than a server's TTL, pass -max-user-delay 0 and scale all waits together
// with -delay-scale.
//
// -mooncake replays a Mooncake FAST'25 trace (agenttrace.ReadMooncake):
// "toolagent" downloads the tool-and-agent trace from
// github.com/kvcache-ai/Mooncake at a pinned commit into -mooncake-dir
// (default ~/tmp/mooncake-fast25) and checks its SHA-256; it is never
// vendored. Any other value is a trace file. Its requests go out at their
// recorded arrivals, an open loop that -concurrency does not limit;
// -delay-scale compresses time, -tasks takes the first n requests, and
// -tokens-per-block scales the 512-token blocks down as it does any
// trace's.
//
// Trace writes the lifecycle log, trie-lifecycle-0.jsonl, scored as the
// reference score.py scores it, and summary.json: the server's prefix-cache
// hit rate over the run from /metrics (h), the ideal-cache hit rate over
// the same requests at send time (h*), the ideal ceiling of the tasks in
// recorded order, the lost reuse 1 - h/h*, and the longest decode stall,
// the longest wait between two streamed tokens of any measured
// (not warm-start) request. With -slo-ttft and -slo-itl, it adds the SLO
// attainment: the fraction of measured requests whose time to first token
// and mean inter-token latency both meet their bounds, failed requests
// counting as misses.
//
// Trace also writes requests.jsonl, one JSON object per request sent,
// warm-start requests included, ordered by task, cycle, agent and index.
// Its fields are the lifecycle log's measurements of the request, not a
// second measurement:
//
//	key                   experiment_request_id in trie-lifecycle-0.jsonl
//	warmup                a one-token -warm-start request
//	outcome               ok, empty_visible_output, failed or cancelled
//	prompt_tokens         tokens sent (0 for chat prompts)
//	cached_prompt_tokens  usage.prompt_tokens_details.cached_tokens (null if not reported)
//	ideal_cached_tokens   tokens an ideal cache held at send time (0 for chat prompts)
//	ttft_ns               time to the first text chunk (0 if none)
//	e2e_ns                time to [DONE] (0 if the request failed)
//	max_itl_ns            the longest wait between streamed tokens (0 if fewer than two)
//	completion_tokens     generated tokens (0 if the request failed)
//	output_sha256         "sha256:" and the hex SHA-256 of the generated text ("" if the request failed)
//	schema                "servebench.trace-request.v1"
//	task, agent           the task and agent ids of the trace
//	cycle                 the replay cycle (0 unless -duration re-admits a task)
//	index                 the request's position among its agent's generates
//	server_prompt_tokens  usage.prompt_tokens (null if not reported)
//	error                 the failure, if any
//
// The key depends only on the trace and the request, so the rows of two
// replays of the same trace with the same -seed and -warm-start pair one
// to one. With -duration, which tasks are admitted and how often depends
// on timing, and some rows may have no partner.
package servebenchcmd
