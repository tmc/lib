#!/usr/bin/env python3
"""Bind a reviewed snapshot adapter to the offline VM bootstrap."""
import hashlib
import json
from pathlib import Path
import sys

LIMIT = 2 << 20


def read(path):
    with Path(path).open("rb") as stream:
        data = stream.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("input exceeds binding limit")
    return data


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("reviewed snapshot adapter shape changed")
    return text.replace(before, after, 1)


def bind(raw, expected, settings):
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("snapshot template digest mismatch")
    config = json.loads(settings)
    if "bwrap" in config:
        raise ValueError("offline profile cannot pin a nested launcher")
    source = raw.decode()
    start, end = source.index("def copy_pinned("), source.index("def number(")
    source = source[:start] + '''def pinned_readonly(path, want):
    require(absolute(path) and sha(want), "input requires a canonical path and exact SHA-256")
    require(os.statvfs(path).f_flag & os.ST_RDONLY, "input filesystem must be read-only")
    require(read_file(path, MAX_FILE, True) == want, "projected input differs from SHA-256 pin")
    return path


def snapshot_tool(name, scratch):
    spec = CONFIG[name]
    require(set(spec) == {"path", "sha256"}, "invalid pinned tool record")
    return pinned_readonly(spec["path"], spec["sha256"])


def snapshots(files, scratch):
    require(isinstance(files, dict) and 0 < len(files) <= 2048, "invalid signed artifact manifest")
    mapped = {}
    used = 0
    reserved = ("/dev", "/proc", "/sys", "/tmp", "/replay-tools", "/replay-meta")
    for path, want in sorted(files.items()):
        require(absolute(path) and any(path.startswith(root + "/") for root in CONFIG["evidence_roots"]) and
                not any(path == root or path.startswith(root + "/") for root in reserved),
                "evidence path outside the configured review roots")
        mapped[path] = pinned_readonly(path, want)
        used += os.stat(path).st_size
        require(used <= MAX_SNAPSHOT, "signed evidence exceeds total size bound")
    return mapped


def runtime_files(scratch):
    return {path: pinned_readonly(pin["path"], pin["sha256"])
            for path, pin in CONFIG["runtime_files"].items()}


def sandbox(mapping, args, *, payload=None, output=None):
    # The guest bootstrap has already projected and write-protected input and
    # executable paths. Per-invocation metadata files live in bounded /tmp.
    require(args[0] in {"/replay-tools/" + name for name in ("ssh_keygen", "cudaprof", "cudavet")},
            "unexpected replay tool")
    for name, snapshot in mapping.items():
        if not name.startswith("/replay-meta/"):
            require(read_file(name, MAX_FILE, True) == read_file(snapshot, MAX_FILE, True),
                    "projected bytes differ from verified snapshot")
    argv = [mapping[arg] if arg.startswith("/replay-meta/") else arg for arg in args]
    return checked_tool(argv, payload=payload, output=output)


''' + source[end:]
    source = replace_once(source, '        launcher = snapshot_tool("bwrap", scratch)\n', '')
    if source.count("sandbox(launcher, ") != 3:
        raise ValueError("snapshot adapter sandbox call set changed")
    source = source.replace("sandbox(launcher, ", "sandbox(")
    source = replace_once(source, 'separators=(",", ":")))', 'sort_keys=True, separators=(",", ":")))')
    start, end = source.index("def checked_tool("), source.index("def main(")
    source = source[:start] + '''def checked_tool(command, *, payload=None, output=None):
    # RLIMIT_FSIZE and the /tmp tmpfs bound subprocess file writes. Keep
    # captured output on those files rather than accumulating child pipes.
    with tempfile.TemporaryFile() as err, tempfile.TemporaryFile() as out:
        result = subprocess.run(command, input=payload,
                                stdout=out if output == subprocess.PIPE else output,
                                stderr=err, env=ENV, timeout=80, check=True)
        if output == subprocess.PIPE:
            out.seek(0)
            result.stdout = out.read(8193)
            require(len(result.stdout) <= 8192, "digest output exceeds bound")
        return result


''' + source[end:]
    source = replace_once(source,
                          '        captured = os.path.join(scratch, "campaign.json")\n'
                          '        with open(captured, "xb") as out:\n'
                          '            out.write(campaign_raw)\n',
                          '        captured = campaign_path\n')
    # repr preserves a literal dict without invoking the template's interpreter.
    return replace_once(source, "CONFIG = @PINNED_CONFIG@", "CONFIG = " + repr(config))


def main():
    if len(sys.argv) != 5:
        raise ValueError("usage: bind-profile.py TEMPLATE TEMPLATE_SHA256 CONFIG OUTPUT")
    _, template, digest, config, output = sys.argv
    source = bind(read(template), digest, read(config))
    with Path(output).open("xb") as sink:
        sink.write(source.encode())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as err:
        raise SystemExit(str(err))
