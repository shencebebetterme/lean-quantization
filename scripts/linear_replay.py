"""Optional independent check of freshly generated linear proof modules."""

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from replay import CONFIG, ROOT, confirm


def replay_module(module: str, root: str, path: Path, *, check_export=None):
    env = os.environ.copy()
    env["LEAN_PATH"] = os.pathsep.join([str(path), *filter(None, [env.get("LEAN_PATH")])])

    def run(*cmd, stdin=None, stdout=subprocess.PIPE):
        result = subprocess.run(["lake", "env", *cmd], cwd=ROOT, env=env,
                                stdin=stdin, stdout=stdout, stderr=subprocess.PIPE, timeout=900)
        if result.returncode or result.stderr.strip():
            log = result.stderr or result.stdout or b"(no diagnostic)"
            raise ValueError(f"{cmd[0]} failed ({result.returncode}): {log.decode(errors='replace')[:1500]}")
        return result.stdout

    run("leanchecker", module)
    config = path / "nanoda.json"
    config.write_text(json.dumps(CONFIG), encoding="utf-8")
    with tempfile.TemporaryFile() as stream:
        run("leanexport", module, "--", root, stdout=stream)
        stream.seek(0)
        confirm(stream, [root])
        stream.seek(0)
        if check_export is not None:
            check_export(stream)
            stream.seek(0)
        result = run("nanoda_bin", str(config), stdin=stream).decode()
    matched = re.search(r"Checked ([1-9][0-9]*) declarations with no errors", result)
    if not matched:
        raise ValueError(f"Incomplete Nanoda replay: {result[-1000:]}")
    return {"root": root, "declarations": int(matched[1])}
