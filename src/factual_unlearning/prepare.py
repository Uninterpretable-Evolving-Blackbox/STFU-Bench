"""Explicit, verified preparation. Evaluation itself stays offline."""

import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from . import assets as files
from . import reference
from ._protein.calibration import sha256_file

MODEL_REPO = "https://github.com/Uninterpretable-Evolving-Blackbox/STFU-Bench.git"
MODEL_REVISION = "0e8cdf154921e45f746a92b372dab0ffdd90214f"
_TOKENIZER = "https://huggingface.co/EleutherAI/pythia-70m/resolve/a39f36b100fe8a5377810d56c3f4789b9c53ac42/tokenizer.json"
_SHARDS = "https://huggingface.co/datasets/EleutherAI/pile-deduped-pythia-preshuffled/resolve/4647773ea142ab1ff5694602fa104bbf49088408/"
_BACKGROUND_SIZE = 512 * 2049 * 2


def _fetch(destination, url, byte_range=None):
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}"
    limit = _BACKGROUND_SIZE if byte_range else 3 * 1024 * 1024
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
        if not r.geturl().startswith("https://"):
            raise OSError("Expected an HTTPS download.")
        if byte_range:
            span = r.headers.get("Content-Range", "").split("/")[0]
            if r.status != 206 or span != f"bytes {start}-{end}":
                raise OSError(
                    "Server did not return the requested byte range. Stopped before downloading the shard."
                )
        data = r.read(limit + 1)
        if len(data) > limit or (byte_range and len(data) != limit):
            raise OSError("Unexpected download size.")
        destination.write(data)


def _background(step):
    # The preshuffled corpus has 1,024 sequences per training step. The first
    # 512 of each designated step lie entirely within one 30 GB shard.
    shard, start = divmod(step * 1024 * 2049 * 2, 30_000_000_000)
    return _SHARDS + f"document-{shard:05d}-of-00020.bin", (start, start + _BACKGROUND_SIZE - 1)


def _checkout(path, needed):
    if not shutil.which("git") or not shutil.which("git-lfs"):
        raise FileNotFoundError(
            "Install Git and Git LFS, or supply a local model bundle with --source."
        )

    def git(*args):
        subprocess.run(
            ["git", "-C", str(path), *args],
            check=True,
            env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"),
        )

    try:
        git("init", "--quiet")
        # Configure only the disposable checkout. With an installed binary
        # but no global filters, "lfs pull" otherwise leaves pointer files.
        git("lfs", "install", "--local", "--skip-repo")
        git("remote", "add", "origin", MODEL_REPO)
        git("fetch", "--quiet", "--depth=1", "--no-tags", "origin", MODEL_REVISION)
        git("checkout", "--quiet", "--detach", MODEL_REVISION)
        if any(p.endswith(".safetensors") for p in needed):
            git("lfs", "pull", "--include=" + ",".join(needed), "--exclude=", "origin")
    except subprocess.CalledProcessError as exc:
        raise OSError(
            "Cannot obtain the pinned model bundle. Check repository access and Git LFS, or use --source."
        ) from exc


def _install(target, rel, expected, writer):
    # Never replace an existing file or expose a partly downloaded model.
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as d:
        staging = Path(d) / "staged"
        with staging.open("xb") as f:
            writer(f)
        if not files.matches(rel, sha256_file(staging), expected):
            hint = (
                " Use Git LFS to fetch the actual weights."
                if staging.stat().st_size < 1024 and rel.endswith(".safetensors")
                else ""
            )
            raise ValueError(f"Checksum mismatch for {rel}.{hint}")
        staging.chmod(0o600)
        os.link(staging, target)


def prepare(assets=None, *, tier="initial", source=None, download=False, diagnostics=False):
    """Copy missing verified files from a bundle. Network access is opt-in.

    With download=True the model source uses Git LFS. Public dependencies
    and two small Pythia slices come from their respective pinned upstreams.
    """
    root = files.directory(assets)
    src = Path(source).expanduser().resolve() if source is not None else None
    if src and not src.is_dir():
        raise FileNotFoundError(f"Missing bundle directory {src}")
    required = files.inventory(tier, diagnostics=diagnostics)
    web = {"tokenizer/tokenizer.json": (_TOKENIZER, None), files.HELD: _background(133000)}
    if tier == "full":
        # The packaged rule carries a compact numerical reference. Keep
        # legacy assets available when a local P2 bundle supplies them.
        if not (root / "att/O_s2_0").exists() and (
            (src is not None and (src / reference.REFERENCE).is_file())
            or (src is None and download)
        ):
            required[reference.REFERENCE] = reference.PORTABLE
        web[files.WANDA] = _background(131000)
        for rel, (url, expected) in files.VENDOR.items():
            required["vendor_src/" + rel] = expected
            web["vendor_src/" + rel] = (url, None)
    missing = []
    for rel, h in required.items():
        dest = root / rel
        if dest.is_file():
            if not files.matches(rel, sha256_file(dest), h):
                raise ValueError(f"Existing file differs: {rel}. Use a fresh --assets directory.")
        else:
            if dest.is_symlink() or not dest.resolve().is_relative_to(root):
                raise ValueError(f"Refusing to write via a redirected path: {rel}")
            missing.append(rel)
    if not missing:
        return files.verify_assets(root, tier=tier, diagnostics=diagnostics)
    local = {rel: src / rel for rel in missing if src and (src / rel).is_file()}
    absent = [rel for rel in missing if rel not in local]
    if absent and not download:
        raise FileNotFoundError(
            "Missing inputs: "
            + ", ".join(absent)
            + ". Use --source DIR or explicitly enable --download."
        )
    if src and any(rel not in web for rel in absent):
        raise FileNotFoundError(
            "The supplied bundle is missing " + ", ".join(rel for rel in absent if rel not in web)
        )
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        repo = Path(tmp)
        needed = [rel for rel in absent if rel not in web]
        if needed:
            _checkout(repo, needed)
        for rel in missing:
            if rel in absent and rel in web:
                _install(
                    root / rel,
                    rel,
                    required[rel],
                    lambda stream, src=web[rel]: _fetch(stream, *src),
                )
            else:
                with local.get(rel, repo / rel).open("rb") as f:
                    _install(
                        root / rel,
                        rel,
                        required[rel],
                        lambda stream, reader=f: shutil.copyfileobj(reader, stream, 1024 * 1024),
                    )
    return files.verify_assets(root, tier=tier, diagnostics=diagnostics)
