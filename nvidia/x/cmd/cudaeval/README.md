# cudaeval

Build `cudaeval` and `../cudalspmcp` from their respective Go modules.
Use the two executable paths in the examples below.

```sh
cudaeval canary -server /path/to/cudalspmcp
cudaeval run -mode claude-mcp-only -task testdata/tasks/T1 \
  -server /path/to/cudalspmcp -out-dir /path/to/new-run
cudaeval grade -stream /path/to/new-run/stream.jsonl /path/to/new-run/latest.txtar
```

Mode A uses the configured `claude-mcp-only` wrapper and requires its
initial tool list to match the CUDA MCP inventory. Set `-wrapper` if the
wrapper lives outside the default location.

Mode B uses the same MCP tools over stdio. Choose `-provider openai`,
`anthropic`, or `gemini` and pass `-model`. The adapters read
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`, respectively.
For offline execution, pass `-replay` with a JSON array of replies. A
reply contains `calls` (objects with `id`, `name`, and `arguments`) or
final `text`. `-max-turns` and `-timeout` bound both modes.

Each task has a seed and explicit writable paths. T1, T4, and T7-M0 use
a public HostEmu fixture (`cudalspmcp -fixture`) and a private holdout
(`cudalspmcp -holdout-fixture`).
T2 and T3 run public static checks and grade private contracts against
the final archive. Supply `grade -task` to reapply task-specific checks. Keep the private fixture out of the
seed archive and the model prompt. The holdout oracle returns a verdict,
fixture digest, and an aggregate error when available.

HostEmu compiles and executes candidate C++ as a local subprocess.
Run untrusted candidates on an isolated host or worker. Phase 1 grades
host correctness and static evidence. GPU performance stays unmeasured.
