import datetime
import os
import re
import shutil
from pathlib import Path


def resolve_path(path) -> Path:
    """Return *path* as an absolute ``Path``.

    ``None`` or an empty string means the current working directory. ``~`` and environment
    variables (e.g. ``$WORK``) are expanded; relative paths are taken relative to the current
    working directory.
    """
    if path is None or str(path).strip() == "":
        return Path.cwd()
    return Path(os.path.expandvars(str(path))).expanduser().resolve()


def get_config_path(config, key: str) -> Path:
    """Resolve ``config.paths.<key>`` with :func:`resolve_path` (missing section/entry = cwd)."""
    paths = getattr(config, "paths", None)
    return resolve_path(getattr(paths, key, None) if paths is not None else None)


def _get_next_exp_number(base_path: Path, run_name: str) -> int:
    """Return the next ``_expN`` number for runs that share the name of *run_name*
    (ignoring the leading ``YYYYMMDDHHmm_`` timestamp), or 0 when there is none yet."""
    if not base_path.exists():
        return 0

    match = re.match(r"^\d{12}_(.+)$", run_name)
    name_suffix = match.group(1) if match else run_name
    pattern = re.compile(rf"^\d{{12}}_{re.escape(name_suffix)}_exp(\d+)$")

    max_num = -1
    for item in base_path.iterdir():
        if item.is_dir():
            m = pattern.match(item.name)
            if m:
                max_num = max(max_num, int(m.group(1)))

    return max_num + 1 if max_num >= 0 else 0


def create_run_dir(config, config_path: str, base_results_dir: str) -> str:
    """Create a unique run directory ``YYYYMMDDHHmm_AWI_to_ICON_diffusion_<target vars>[_expN]``
    below *base_results_dir* with ``plots/`` and ``checkpoints/`` sub-directories and a copy of
    the training config (read by ``inference.py``). Returns the absolute path of the run directory."""
    base = Path(base_results_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M")
    target_vars = "_".join(config.processing.target_variables)
    run_name = f"{timestamp}_AWI_to_ICON_diffusion_{target_vars}"

    exp_num = _get_next_exp_number(base, run_name)
    if exp_num > 0:
        run_name = f"{run_name}_exp{exp_num}"

    run_dir = base / run_name
    (run_dir / "plots").mkdir(parents=True)
    (run_dir / "checkpoints").mkdir(parents=True)
    shutil.copy2(config_path, run_dir / "config.yaml")

    return str(run_dir)
