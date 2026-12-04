"""Phase 0 contract tests for packaging, zero import-time IO, overrides, registries, and serialization."""

from __future__ import annotations

import builtins
import hashlib
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import yaml

from madgan.core import (
    LatentOutput,
    PROJECT_ROOT,
    Registry,
    SerializableMixin,
    apply_overrides,
    atomic_write_file,
    clone,
    load_base_config,
    load_config,
    load_packaged_defaults,
    parse_cli_overrides,
    resolve_run_id_with_overrides,
    sha256_file,
)


class _DummyInner(SerializableMixin):
    def __init__(self, width: int = 32, act: str = "relu") -> None:
        self.width = int(width)
        self.act = str(act)


class _DummyOuter(SerializableMixin):
    def __init__(self, inner: _DummyInner, latent_dim: int = 128) -> None:
        self.inner = inner
        self.latent_dim = int(latent_dim)


def test_import_madgan_does_not_read_base_yaml(monkeypatch):
    """Importing madgan and madgan.core must perform zero disk reads of base.yaml."""
    opened_paths: list[str] = []
    real_open = builtins.open

    def _spy_open(file, *args, **kwargs):
        opened_paths.append(str(file))
        return real_open(file, *args, **kwargs)

    # Fresh subprocess from /tmp guarantees clean import-time behavior.
    code = (
        "import builtins; "
        "reads = []; "
        "real_open = builtins.open; "
        "builtins.open = lambda f, *a, **kw: (reads.append(str(f)), real_open(f, *a, **kw))[1]; "
        "import madgan, madgan.core; "
        "yaml_reads = [p for p in reads if 'base.yaml' in p or 'defaults.yaml' in p]; "
        "assert yaml_reads == [], f'Unexpected YAML reads on import: {yaml_reads}'"
    )
    subprocess.run([sys.executable, "-c", code], cwd="/tmp", check=True)

    monkeypatch.setattr(builtins, "open", _spy_open)
    _ = LatentOutput(z=[1, 2])
    assert not any("base.yaml" in p or "defaults.yaml" in p for p in opened_paths)


def test_setuptools_discovers_only_madgan_packages():
    """pyproject.toml find_packages must include madgan* and ignore legacy src/* folders."""
    from setuptools.config.pyprojecttoml import read_configuration

    pyproject = PROJECT_ROOT / "pyproject.toml"
    cfg = read_configuration(pyproject)
    found = cfg["tool"]["setuptools"]["packages"]
    assert "madgan" in found
    assert "madgan.core" in found
    assert "madgan.analysis" in found
    assert all(pkg == "madgan" or pkg.startswith("madgan.") for pkg in found)
    for legacy in ("models", "engine", "cli", "utils", "data", "losses", "preprocessing"):
        assert legacy not in found
    assert cfg["tool"]["setuptools"]["package-data"] == {"madgan": ["core/defaults.yaml"]}

    src_entries = {
        p.name
        for p in (PROJECT_ROOT / "src").iterdir()
        if p.name != "__pycache__" and not p.name.endswith(".egg-info")
    }
    assert src_entries == {"madgan"}


def test_packaged_defaults_matches_base_yaml():
    """Bundled defaults.yaml must stay strictly in sync with configs/base.yaml."""
    repo_base = yaml.safe_load((PROJECT_ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    packaged = load_packaged_defaults()
    assert packaged == repo_base


def test_load_base_config_falls_back_to_packaged_defaults(tmp_path, monkeypatch):
    """When cwd and DEFAULT_BASE_CONFIG_PATH lack base.yaml, load_base_config uses packaged defaults."""
    import madgan.core.config as cfg_mod

    monkeypatch.delenv("MADGAN_BASE_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cfg_mod, "DEFAULT_BASE_CONFIG_PATH", tmp_path / "missing_base.yaml")

    loaded = load_base_config()
    assert loaded == load_packaged_defaults()


def test_apply_overrides_and_cli_parsing():
    base = {"run_id": "ae_run", "model": {"latent_dim": 128, "dropout": 0.2}, "train": {"epochs": 40}}
    merged = apply_overrides(
        base,
        {
            "model.latent_dim": 64,
            "train": {"noise_std": 0.15, "epochs": 5},
        },
    )
    assert merged["model"]["latent_dim"] == 64
    assert merged["model"]["dropout"] == 0.2
    assert merged["train"] == {"epochs": 5, "noise_std": 0.15}
    # Original config not mutated
    assert base["model"]["latent_dim"] == 128

    cli_ov = parse_cli_overrides(["model.latent_dim=32", "train.noise_std=0.1", "run_id=custom"])
    assert cli_ov == {"model": {"latent_dim": 32}, "train": {"noise_std": 0.1}, "run_id": "custom"}

    with pytest.raises(ValueError, match="Conflicting override"):
        apply_overrides(base, {"model": 123, "model.latent_dim": 64})


def test_resolve_run_id_with_overrides_is_unbypassable():
    """Passing overrides via load_config or directly triggers __ov_<hash8> unless run_id is set."""
    cfg_path = PROJECT_ROOT / "configs" / "m1_ae_d128.yaml"
    cfg_via_load = load_config(cfg_path, overrides={"model.latent_dim": 64, "train.noise_std": 0.1})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_id_1, guarded_1 = resolve_run_id_with_overrides(cfg_via_load)
    assert guarded_1 is True
    assert run_id_1.startswith("m1_ae_d128__ov_")
    assert len(run_id_1.split("__ov_")[-1]) == 8
    assert len(caught) == 1

    # Equivalent nested override yields the exact same deterministic hash suffix.
    raw_cfg = load_config(cfg_path)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        run_id_2, guarded_2 = resolve_run_id_with_overrides(
            raw_cfg,
            extra_overrides={"model": {"latent_dim": 64}, "train": {"noise_std": 0.1}},
        )
    assert guarded_2 is True
    assert run_id_1 == run_id_2

    # Explicit run_id disables suffixing and emits no warning.
    cfg_explicit = load_config(cfg_path, overrides={"run_id": "my_debug_run", "train.epochs": 2})
    with warnings.catch_warnings(record=True) as caught_explicit:
        warnings.simplefilter("always")
        run_id_3, guarded_3 = resolve_run_id_with_overrides(cfg_explicit)
    assert guarded_3 is False
    assert run_id_3 == "my_debug_run"
    assert len(caught_explicit) == 0


def test_latent_output_is_plain_dataclass():
    out = LatentOutput(z="z_tensor", x_recon="recon_tensor")
    assert out.z == "z_tensor"
    assert out.x_recon == "recon_tensor"
    assert out.mu is None
    assert out.logvar is None
    assert not hasattr(out, "__getitem__")
    assert not hasattr(out, "keys")


def test_registry_register_override_and_build():
    reg = Registry("test_components")

    @reg.register("dummy")
    class _Item:
        def __init__(self, scale: int = 1) -> None:
            self.scale = scale

    with pytest.raises(ValueError, match="Duplicate entry"):
        reg.register("dummy")(_Item)

    @reg.register("dummy", override=True)
    class _ItemV2:
        def __init__(self, scale: int = 2) -> None:
            self.scale = scale

    inst = reg.build({"type": "dummy", "scale": 5})
    assert isinstance(inst, _ItemV2) and inst.scale == 5
    assert reg.build("dummy").scale == 2

    with pytest.raises(KeyError, match="Unknown test_components"):
        reg.get("nonexistent")


def test_serializable_mixin_and_clone_round_trip():
    obj = _DummyOuter(inner=_DummyInner(width=64, act="gelu"), latent_dim=256)
    cfg = obj.get_config()
    rebuilt = _DummyOuter.from_config(cfg)
    assert isinstance(rebuilt, _DummyOuter)
    assert isinstance(rebuilt.inner, _DummyInner)
    assert rebuilt.latent_dim == 256
    assert rebuilt.inner.width == 64
    assert rebuilt.inner.act == "gelu"

    deep_params = obj.get_params(deep=True)
    assert deep_params["latent_dim"] == 256
    assert deep_params["inner__width"] == 64

    cloned = clone(obj)
    assert cloned is not obj
    assert cloned.inner is not obj.inner
    cloned.set_params(latent_dim=128, inner__width=16)
    assert cloned.latent_dim == 128 and cloned.inner.width == 16
    assert obj.latent_dim == 256 and obj.inner.width == 64


def test_atomic_write_and_sha256_file(tmp_path: Path):
    target = tmp_path / "sub" / "hello.bin"
    payload = b"madgan-phase-0-integrity"
    atomic_write_file(target, lambda p: p.write_bytes(payload))
    assert target.read_bytes() == payload
    assert sha256_file(target) == hashlib.sha256(payload).hexdigest()

    # Failed write must clean up temp file and leave existing target untouched.
    def _boom(p: Path) -> None:
        p.write_bytes(b"corrupt")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        atomic_write_file(target, _boom)
    assert target.read_bytes() == payload
    assert not list((tmp_path / "sub").glob(".tmp_*"))
