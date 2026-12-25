"""Runtime paths are independent of the locations recorded in historical evidence."""

import errno
import os
from pathlib import Path, PureWindowsPath


def resolve_dataset_root(project_root, dataset_root=None):
    """Resolve an explicit override, the environment, or the repository's data/."""
    project_root = Path(project_root).resolve()
    if dataset_root is None:
        dataset_root = os.environ.get("OXFORD_PET_DATA_ROOT") or "data"
    root = (project_root / Path(dataset_root).expanduser()).resolve()
    missing = [name for name in ("images", "annotations") if not (root / name).is_dir()]
    if missing:
        raise FileNotFoundError(
            errno.ENOENT,
            f"Oxford-IIIT Pet dataset is missing {', '.join(missing)}. "
            "Extract images.tar.gz and annotations.tar.gz into the repository's data/ "
            "or set OXFORD_PET_DATA_ROOT to their parent directory",
            str(root),
        )
    return root


def require_file(path, kind, remedy):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(errno.ENOENT, f"Missing {kind}. {remedy}", str(path))
    return path


def require_feature_cache(path):
    return require_file(path, "feature cache", "Restore the original feature files for this run")


def repository_artifact(project_root, recorded_path):
    """Use only a repository-relative artifact path, accepting legacy separators."""
    portable = str(recorded_path).replace(chr(92), "/")
    relative = Path(portable)
    if relative.root or PureWindowsPath(portable).drive or ".." in relative.parts:
        raise ValueError(f"Expected a repository-relative artifact path, got: {recorded_path}")
    return Path(project_root).resolve() / relative


def require_checkpoint(path):
    return require_file(path, "checkpoint", "Restore the checkpoint for this run at the expected path")
