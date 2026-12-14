"""Build CPython 3.13 wheels and reuse the runtime Torch/CUDA in an isolated venv."""
import argparse
from email.parser import BytesParser
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import venv
from zipfile import ZipFile

# This file is usable with system Python before dependencies are installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.mt5.offline import digest, dump

TARGET_TORCH = "2.11.0+cu130"
BINARY_PREFIXES = ("nvidia-", "cuda-", "pytorch-triton", "triton")
TORCH_PROBE = """
import json, torch
from pathlib import Path
available = torch.cuda.is_available()
d = dict(torch=torch.__version__, torch_file=str(Path(torch.__file__).resolve()),
         cuda=torch.version.cuda, available=available)
if available:
    p = torch.cuda.get_device_properties(0)
    x = torch.ones(8, 8, device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = x @ x
    torch.cuda.synchronize()
    d.update(gpu=p.name, vram_bytes=p.total_memory, capability=list(torch.cuda.get_device_capability()),
             bf16=torch.cuda.is_bf16_supported(), matmul_dtype=str(y.dtype), matmul_sum=float(y.sum()))
print(json.dumps(d))
"""


def target():
    libc, version = platform.libc_ver()
    if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 13)
            or sys.platform != "linux" or platform.machine() != "x86_64"
            or libc != "glibc" or tuple(map(int, version.split(".")[:2])) < (2, 28)
            or getattr(sys, "abiflags", "")):
        raise RuntimeError("I06 requires regular Linux x86_64 CPython 3.13 and glibc >= 2.28")
    return dict(python=sys.version, abi="cp313", platform=platform.platform(), glibc=version)


def pip(python, *args, env=None):
    subprocess.run([str(python), "-m", "pip", "--disable-pip-version-check", "--no-cache-dir",
                    *map(str, args)], env=env, check=True)


def wheel_metadata(path):
    from packaging.tags import sys_tags
    from packaging.utils import canonicalize_name, parse_wheel_filename

    name, version, _, tags = parse_wheel_filename(path.name)
    # Kaggle was observed at glibc 2.39; do not emit a wheel usable only on a newer host.
    supported = {tag for tag in sys_tags() if not tag.platform.startswith("manylinux_2_")
                 or int(tag.platform.split("_")[2]) <= 39}
    if not supported.intersection(tags):
        raise ValueError(f"Incompatible wheel: {path.name}")
    with ZipFile(path) as archive:
        [metafile] = [n for n in archive.namelist() if n.count("/") == 1 and n.endswith(".dist-info/METADATA")]
        item = BytesParser().parsebytes(archive.read(metafile))
    if canonicalize_name(item["Name"]) != name or item["Version"] != str(version):
        raise ValueError(f"Invalid wheel identity: {path.name}")
    return dict(name=name, version=str(version), file=path.name, bytes=path.stat().st_size,
                sha256=digest(path), requires=item.get_all("Requires-Dist", []))


def build_wheels(requirements, wheelhouse):
    info = target()
    wheelhouse.mkdir()
    with tempfile.TemporaryDirectory(prefix="i06-rouge-build-") as package:
        # PyPI publishes rouge-score 0.1.2 as sdist. Build its pure wheel on CPU only.
        pip(sys.executable, "wheel", "--no-deps", "--wheel-dir", package, "rouge-score==0.1.2")
        pip(sys.executable, "download", "--only-binary=:all:", "--find-links", package,
            "--dest", wheelhouse, "-r", requirements)
    packages = sorted((wheel_metadata(path) for path in wheelhouse.glob("*.whl")), key=lambda x: x["name"])
    if len({item["name"] for item in packages}) != len(packages):
        raise ValueError("Expected exactly one wheel per distribution")
    if any(x["name"] == "torch" or x["name"].startswith(BINARY_PREFIXES) for x in packages):
        raise ValueError("Wheelhouse should only contain non-runtime dependencies")
    lock = "".join(f'{x["name"]}=={x["version"]} --hash=sha256:{x["sha256"]}\n' for x in packages)
    (wheelhouse / "resolved.txt").write_text(lock, encoding="utf-8")
    dump(wheelhouse / "dependencies.json", dict(target=info, wheels=packages,
                                                 wheel_bytes=sum(x["bytes"] for x in packages)))


def probe(python, env=None):
    output = subprocess.check_output([str(python), "-c", TORCH_PROBE], text=True, env=env)
    return json.loads(output.strip().splitlines()[-1])


def linked_torch_distributions():
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    pending = [("torch", "")]
    visited, selected = set(), {}
    while pending:
        name, extra = pending.pop()
        if (name, extra) in visited:
            continue
        visited.add((name, extra))
        dist = metadata.distribution(name)
        selected[name] = dist
        for value in dist.requires or ():
            req = Requirement(value)
            child = canonicalize_name(req.name)
            if child.startswith(BINARY_PREFIXES) and (req.marker is None or req.marker.evaluate({"extra": extra})):
                installed = metadata.version(child)
                if req.specifier and not req.specifier.contains(installed, prereleases=True):
                    raise RuntimeError(f"System {name} requires {req}; installed {installed}")
                pending.extend((child, tag) for tag in {""} | req.extras)
    return selected


def link_torch(python):
    site = Path(subprocess.check_output([str(python), "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip())
    linked = {}
    for name, dist in linked_torch_distributions().items():
        if not dist.files:
            raise RuntimeError(f"Missing wheel RECORD for system {name}")
        entries = {p.parts[0] for p in dist.files if p.parts[0] not in (".", "..", "__pycache__")}
        for entry in sorted(entries):
            source = Path(dist.locate_file(entry)).resolve(strict=True)
            dest = site / entry
            if dest.is_symlink() and dest.resolve() == source:
                continue  # Shared nvidia/cuda namespace in a single runtime site-packages.
            if dest.exists() or dest.is_symlink():
                raise RuntimeError(f"Isolated runtime package already owns {dest}")
            dest.symlink_to(source, target_is_directory=source.is_dir())
        linked[name] = dist.version
    return linked


IMPORT_PROBE = """
import importlib.metadata as md
import json, sys
import datasets, transformers, sentencepiece, google.protobuf, huggingface_hub, tokenizers
import safetensors, numpy, pyarrow, yaml, matplotlib, pytest
from rouge_score import rouge_scorer
from transformers import T5Tokenizer, MT5ForConditionalGeneration
packages = json.load(open(sys.argv[1]))['wheels']
versions = {entry['name']: md.version(entry['name']) for entry in packages}
if any(versions[e['name']] != e['version'] for e in packages):
    raise RuntimeError('Installed versions differ from wheelhouse')
modules = (datasets, transformers, sentencepiece, google.protobuf, huggingface_hub,
           tokenizers, safetensors, numpy, pyarrow, yaml, matplotlib, pytest, rouge_scorer)
print(json.dumps(dict(versions=versions, imports={m.__name__:m.__file__ for m in modules})))
"""


def bootstrap(wheelhouse, runtime, *, gpu):
    from models.mt5.offline import offline_env
    import shutil

    info = target()
    env = offline_env(runtime / "cache")
    before = probe(sys.executable, env)
    if gpu:
        if (before["torch"] != TARGET_TORCH or before["cuda"] != "13.0" or not before["available"]
                or "RTX PRO 6000 Blackwell" not in before["gpu"] or before["capability"] != [12, 0]
                or not before["bf16"] or before["matmul_dtype"] != "torch.bfloat16" or before["matmul_sum"] != 512):
            raise RuntimeError(f"Kaggle GPU runtime differs from verified project target: {before}")
    elif before["available"] or not before["torch"].split("+")[0].startswith("2."):
        raise RuntimeError(f"Use a CPU runtime with Torch >= 2.6: {before}")
    from packaging.version import Version
    if Version(before["torch"]) < Version("2.6"):
        raise RuntimeError("Pinned PyTorch weight format requires torch >= 2.6")
    runtime.mkdir()
    if shutil.disk_usage(runtime).free < 2 * (1 << 30):
        raise OSError(f"Need at least 2 GiB available on runtime volume: {runtime}")
    venv.EnvBuilder(with_pip=False).create(runtime / "venv")
    python = runtime / "venv/bin/python"
    wheel_manifest = wheelhouse / "dependencies.json"
    recorded = json.loads(wheel_manifest.read_text(encoding="utf-8"))
    actual = sorted((wheel_metadata(p) for p in wheelhouse.glob("*.whl")), key=lambda x: x["name"])
    if actual != recorded["wheels"]:
        raise ValueError("Wheelhouse does not match dependency manifest")
    pip(sys.executable, "--python", python, "--isolated", "install", "--no-index", "--only-binary=:all:", "--require-hashes",
        "--find-links", wheelhouse, "-r", wheelhouse / "resolved.txt", env=env)
    linked = link_torch(python)
    pip(sys.executable, "--python", python, "--isolated", "check", env=env)
    after = probe(python, env)
    if before != after:
        raise RuntimeError(f"PyTorch/CUDA changed: before={before}, after={after}")
    loaded = subprocess.check_output([str(python), "-c", IMPORT_PROBE, str(wheel_manifest)], env=env, text=True)
    dump(runtime / "runtime.json", dict(target=info, before=before, after=after, linked=linked,
                                       driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip() if gpu else None,
                                       pip_check="PASS", **json.loads(loaded.strip().splitlines()[-1])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("requirements", type=Path)
    build.add_argument("wheelhouse", type=Path)
    install = sub.add_parser("install")
    install.add_argument("wheelhouse", type=Path)
    install.add_argument("runtime", type=Path)
    install.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        build_wheels(args.requirements, args.wheelhouse)
    else:
        bootstrap(args.wheelhouse, args.runtime, gpu=args.gpu)


if __name__ == "__main__":
    main()
