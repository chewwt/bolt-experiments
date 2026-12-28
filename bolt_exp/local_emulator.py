"""Redirect emulator and dataset downloads to local directories, without touching `bolt`.

The problem classes always pull their emulator (or tabular dataset) from the HF
hub, and that is the behaviour the public bolt package should keep. To benchmark
one before publishing it, this module patches `hf_hub_download` and
`load_dataset` in the modules bolt imports them into, so a chosen repo id
resolves to a local directory instead. Nothing in `bolt/` changes, and with the
env var unset nothing is patched at all.

Configure with BOLT_LOCAL_EMULATORS, a comma-separated list of `repo=dir`:

    export BOLT_LOCAL_EMULATORS="chewwt/hpo_qwen8b_emulator=models/staged/hpo_qwen8b_gbt"

The directory must hold the filenames the hub repo would. For an emulator that
is `model.safetensors`, `config.json`, `model_standardize.csv` (or
`noise_model.safetensors` for noise repos), or a non-MLP staged emulator
exported by `bolt-data`'s `bolt_data/ablation/export_emulator.py`. For a
tabular dataset repo it is the parquet the card points at, which
`bolt_data/parallel_config/prep_data.py` builds in `bolt-data`.

Use it as a launcher, which needs no edits to the benchmark runners:

    python -m bolt_exp.local_emulator -m bolt_exp.runners.test_w_botorch_mixed \
        --problem hpo --acq_fn ei --results_folder ablations/emu_families/hpo_emu_gbt

or pass a script path directly:

    python -m bolt_exp.local_emulator path/to/script.py [args...]

or call `bolt_exp.local_emulator.enable()` from a script that opts in.
"""

import json
import os
from pathlib import Path
import runpy
import sys

ENV_VAR = "BOLT_LOCAL_EMULATORS"

_patched = False
_active: dict[str, Path] = {}


def local_version(repo_id: str) -> str | None:
    """Version label for an actively overridden ``repo_id``, or ``None``.

    Reads ``<local_dir>/VERSION`` when present and non-empty; otherwise falls
    back to ``local:<local_dir>`` so locally staged emulators are never
    misattributed to the published Hub revision.
    """
    local_dir = _active.get(repo_id)
    if local_dir is None:
        return None
    version_file = local_dir / "VERSION"
    if version_file.is_file():
        text = version_file.read_text().strip()
        if text:
            return text
    return f"local:{local_dir}"


def overrides() -> dict[str, Path]:
    """Parse ``BOLT_LOCAL_EMULATORS`` into a ``{repo_id: local_dir}`` mapping."""
    spec = os.environ.get(ENV_VAR, "").strip()
    if not spec:
        return {}

    parsed = {}
    for entry in spec.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(f"{ENV_VAR} entries must be 'repo=dir', got {entry!r}")
        repo, _, path = entry.partition("=")
        repo, path = repo.strip(), Path(path.strip()).expanduser().resolve()
        if not path.is_dir():
            raise NotADirectoryError(
                f"{ENV_VAR} maps {repo!r} to {path}, which is not a directory"
            )
        parsed[repo] = path
    return parsed


def enable(verbose: bool = True) -> dict[str, Path]:
    """Patch `hf_hub_download` and `load_dataset` so overridden repos resolve
    locally. Idempotent."""
    global _patched, _active

    mapping = overrides()
    if not mapping:
        return mapping
    if _patched:
        return dict(_active)

    import huggingface_hub

    real_download = huggingface_hub.hf_hub_download

    def local_first(repo_id, filename, *args, **kwargs):
        local_dir = mapping.get(repo_id)
        if local_dir is None:
            return real_download(repo_id, filename, *args, **kwargs)
        path = local_dir / filename
        if filename == "model.safetensors" and not path.exists():
            # A non-MLP staged emulator (bolt-data's export_emulator.py) has no
            # safetensors; its config.json names the model file and its kind, and
            # bolt_exp.emulator_functions.make_function builds the matching Function.
            cfg_path = local_dir / "config.json"
            if cfg_path.exists():
                with open(cfg_path) as f:
                    model_file = json.load(f).get("model_file")
                if model_file:
                    path = local_dir / model_file
        if not path.exists():
            raise FileNotFoundError(
                f"local emulator {local_dir} for repo {repo_id!r} is missing {filename}"
            )
        return str(path)

    # bolt does `from huggingface_hub import hf_hub_download`, so the name has to be
    # rebound in each module that holds its own reference, not just on the package.
    import bolt._utils
    import bolt.problems.data_mixture

    for module in (huggingface_hub, bolt._utils, bolt.problems.data_mixture):
        if hasattr(module, "hf_hub_download"):
            module.hf_hub_download = local_first

    # Tabular problems take a different route to the hub: `load_dataset(repo_id)`,
    # which never calls hf_hub_download, so patching that alone would silently
    # leave them on the published data.
    import datasets
    import bolt.functions.tabular

    real_load_dataset = datasets.load_dataset

    def local_first_dataset(path, *args, **kwargs):
        local_dir = mapping.get(path) if isinstance(path, str) else None
        if local_dir is None:
            return real_load_dataset(path, *args, **kwargs)
        local_kwargs = {k: v for k, v in kwargs.items() if k != "revision"}
        return real_load_dataset(str(local_dir), *args, **local_kwargs)

    for module in (datasets, bolt.functions.tabular):
        if hasattr(module, "load_dataset"):
            module.load_dataset = local_first_dataset

    # The problem classes construct `MLPFunction(...)` by name. Rebind it to a
    # factory that returns the real MLPFunction for a safetensors checkpoint and a
    # kernel-ridge / GP / tree / law wrapper for a staged non-MLP emulator (see
    # bolt_exp.emulator_functions). Inert for every MLP run: same class, same args.
    import bolt.problems.hpo
    from bolt_exp import emulator_functions

    for module in (bolt.problems.hpo, bolt.problems.data_mixture):
        if hasattr(module, "MLPFunction"):
            module.MLPFunction = emulator_functions.make_function

    _active = dict(mapping)
    _patched = True
    if __name__ == "__main__":
        # Expose this module under its importable name so target scripts
        # launched via `python -m bolt_exp.local_emulator ...` see `_active`.
        sys.modules.setdefault("bolt_exp.local_emulator", sys.modules[__name__])
    if verbose:
        for repo, local_dir in mapping.items():
            print(f"[local_emulator] {repo} -> {local_dir}", file=sys.stderr)
    return mapping


def main() -> None:
    usage = (
        "usage: python -m bolt_exp.local_emulator -m <module> [args...]\n"
        "       python -m bolt_exp.local_emulator <script.py> [args...]"
    )
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(f"{usage}\n\n{__doc__}")

    if sys.argv[1] == "-m":
        if len(sys.argv) < 3:
            sys.exit(f"{usage}\n\n{__doc__}")
        is_module = True
        target = sys.argv[2]
        target_argv = sys.argv[2:]
    else:
        is_module = False
        target = sys.argv[1]
        target_argv = sys.argv[1:]

    if not overrides():
        print(
            f"[local_emulator] {ENV_VAR} is unset — running {target} against the "
            "published emulators",
            file=sys.stderr,
        )
    enable()

    sys.argv = target_argv
    if is_module:
        runpy.run_module(target, run_name="__main__", alter_sys=True)
    else:
        runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
