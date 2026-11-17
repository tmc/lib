// Command runbook packs, runs, redacts and validates self-contained bundles
// for hosts we cannot reach, such as a GB300 NVL72 rack at a site that
// returns results only as files.
//
// Usage:
//
//	runbook pack -plan plan.json -o dir [-module dir] [-platform linux/arm64] [-allow-dirty]
//	runbook run -bundle dir -results dir [-label text] [-gpus n]
//	runbook redact -results dir [-bundle dir] [-deny file] [-key file]
//	runbook validate -bundle dir [-results dir] [-allow-dirty]
//	runbook weights -dir dir [-o weights.json]
//
// Pack builds the plan's Go binaries with CGO_ENABLED=0 for each platform
// from the module's working tree, which must be clean (its commit is the
// bundle's pin), and writes the bundle with its manifest. It reads each
// linux binary's ELF interpreter and DT_NEEDED entries (what readelf -d
// shows) into bundle.json: the supervisor must have none, and a tool that
// loads the site's libcuda and NVML through purego may need only the
// system C library (libc, libdl, libpthread, libm). The bundle carries
// none of our shared libraries and installs nothing. Pack refuses a step
// without a time limit, an expected-output list or a pass rule.
//
// Run is the supervisor that run.sh executes after checking the manifest.
// It checks the manifest again, then free disk space and, if the bundle
// has a weights manifest, the files under $RUNBOOK_WEIGHTS. It runs each
// step in its own process group under the step's time limit, writes the
// step's status.json as NOT_RUN "started" before the step starts and
// rewrites it at the end, and keeps summary.json complete after every
// step. A preflight step that does not pass makes every later step NOT_RUN
// with that reason; so does a GPU check that fails after a GPU step, for
// later GPU steps. A step needing more GPUs than preflight found is
// NOT_RUN. Failures are recorded, not returned: run exits 0 when it wrote
// a complete results tree.
//
// Redact rewrites the results in place, replacing hostnames, IPv4, IPv6
// and MAC addresses, GPU and cluster UUIDs, PCI bus IDs, serials, clique
// IDs, usernames and home or site paths with keyed hashes such as
// [site-1f2e3d4c], stable within one invocation (or across invocations,
// with -key). It then scans every file and file name again, for the same
// classes, for secret shapes (private keys, tokens) and for the -deny
// terms, and writes redaction.json with counts per class and the verdict.
// It never records a replaced value, a deny term or the key. Any hit
// fails redaction and the command exits 1.
//
// Validate checks a bundle (manifest, commit, layout, steps, linux
// binary linkage) and, with -results, the returned results: the commit and
// manifest hash in bundle.json and every status.json, one summary row and
// one status.json per step, each passing step's expected outputs and their
// record schemas, and the redaction verdict, with its own scan for the
// patterns redact replaces. It prints one line per check and exits 1 if
// any fails.
//
// Weights writes the manifest (name, size, sha256 of every file) of a
// checkpoint directory. Put it in the plan as "weights"; the bundle never
// carries the weights themselves, and the directory path never enters
// the results.
//
// # Bundle layout
//
//	bundle-<commit>-<date>/
//	  README.txt          what it runs, how long, what it writes, how to stop it
//	  MANIFEST.sha256     every other file, sha256sum format
//	  bundle.json         commit, dirty flag, platforms, binaries and their ELF facts
//	  run.sh              POSIX sh entry: checks the manifest, runs, redacts
//	  weights.json        optional weights manifest
//	  bin/<os>-<arch>/    runbook and the step binaries
//	  cubin/...           files the plan copies in
//	  steps/NN-name.json  one file per step
//
// # Results layout
//
//	results/
//	  bundle.json              commit, manifest hash, label, start and end time
//	  preflight/               runbook.json (manifest, disk, GPU count, weights)
//	  steps/NN-name/           status.json, stdout.txt, stderr.txt, step outputs
//	  redaction.json           counts per class and the verdict
//	  summary.json             one row per step, no exceptions
//
// # Steps
//
// A step file holds:
//
//	{
//	  "name": "01-doctor",
//	  "command": "bin/${PLATFORM}/nvl72doctor",
//	  "args": ["-json", "-save-facts", "facts.json", "-compile=false"],
//	  "timeout": "10m",
//	  "outputs": [{"path": "facts.json", "schema": "json"}],
//	  "pass": "exit0",
//	  "gpus": 0,
//	  "preflight": true
//	}
//
// The name is NN-word, and steps run in name order. A command with a
// slash is relative to the bundle; ${BUNDLE}, ${RESULTS}, ${STEP_DIR} and
// ${PLATFORM} expand in the command and arguments, and other ${VAR}s from
// the environment, so a site launcher template or weights directory is
// supplied at run time and never written into the bundle. The step runs in
// its step directory. Output paths are relative to it and must stay inside
// the results. A schema is "text" (exists), "json" (one JSON value),
// "jsonl" (one or more lines, each a JSON object) or "otlp-jsonl" (one or
// more spans with x/cudaotlp's trace_id, span_id, name, start_ns and
// end_ns). The only pass rule is "exit0": exit status 0 and
// every output present and valid.
//
// Each status.json holds PASS, FAIL, TIMEOUT, SKIPPED or NOT_RUN, a reason
// for every status but PASS, and the bundle's commit and manifest hash.
// A timed-out step's process group gets SIGTERM, then SIGKILL after 10s.
package runbookcmd
