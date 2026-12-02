from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import app_env
import autotag
import florence2_backend
import main as launcher


def _make_fake_torch(
    *,
    cuda_ok: bool = False,
    hip_ver: str | None = None,
    cuda_name: str = "GPU",
    xpu_ok: bool = False,
    xpu_name: str = "Intel Arc",
    mps_ok: bool = False,
):
    version_ns = types.SimpleNamespace(hip=hip_ver)
    cuda_ns = types.SimpleNamespace(
        is_available=lambda: cuda_ok,
        get_device_name=lambda idx=0: cuda_name,
    )
    xpu_ns = types.SimpleNamespace(
        is_available=lambda: xpu_ok,
        get_device_name=lambda idx=0: xpu_name,
    )
    mps_ns = types.SimpleNamespace(is_available=lambda: mps_ok)
    backends_ns = types.SimpleNamespace(mps=mps_ns)
    return types.SimpleNamespace(
        version=version_ns,
        cuda=cuda_ns,
        xpu=xpu_ns,
        backends=backends_ns,
        float16="fp16",
        float32="fp32",
    )


class DeviceResolutionTests(unittest.TestCase):
    def test_auto_prefers_cuda_and_distinguishes_rocm(self) -> None:
        nvidia = _make_fake_torch(cuda_ok=True, hip_ver=None, cuda_name="RTX 4070")
        self.assertEqual(app_env.resolve_device(nvidia, "auto"), ("cuda", "CUDA (RTX 4070)"))

        radeon = _make_fake_torch(cuda_ok=True, hip_ver="6.2.41133", cuda_name="Radeon RX 7800 XT")
        self.assertEqual(
            app_env.resolve_device(radeon, "auto"),
            ("cuda", "ROCm (Radeon RX 7800 XT)"),
        )
        self.assertEqual(
            app_env.resolve_device(radeon, "rocm"),
            ("cuda", "ROCm (Radeon RX 7800 XT)"),
        )

    def test_auto_detects_intel_xpu_mps_and_cpu(self) -> None:
        intel = _make_fake_torch(xpu_ok=True, xpu_name="Intel Arc B580")
        self.assertEqual(app_env.resolve_device(intel, "auto"), ("xpu", "Intel XPU (Intel Arc B580)"))
        self.assertEqual(app_env.resolve_device(intel, "xpu"), ("xpu", "Intel XPU (Intel Arc B580)"))

        apple = _make_fake_torch(mps_ok=True)
        self.assertEqual(app_env.resolve_device(apple, "auto"), ("mps", "Apple MPS"))

        cpu_only = _make_fake_torch()
        self.assertEqual(app_env.resolve_device(cpu_only, "auto"), ("cpu", "CPU"))
        self.assertEqual(app_env.resolve_device(intel, "cpu"), ("cpu", "CPU"))

    def test_explicit_unavailable_device_raises(self) -> None:
        nvidia_only = _make_fake_torch(cuda_ok=True, hip_ver=None)
        with self.assertRaises(RuntimeError):
            app_env.resolve_device(nvidia_only, "rocm")
        with self.assertRaises(RuntimeError):
            app_env.resolve_device(nvidia_only, "xpu")
        with self.assertRaises(ValueError):
            app_env.resolve_device(nvidia_only, "tpu")


class FrozenPathsTests(unittest.TestCase):
    def test_frozen_paths_fallback_to_bundle_and_user_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe_dir = root / "ro_bin"
            bundle_dir = root / "meipass"
            user_dir = root / "xdg_data"
            exe_dir.mkdir()
            bundle_dir.mkdir()
            (bundle_dir / "tags_fr.json").write_text('{"cat": "chat"}', encoding="utf-8")

            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.object(sys, "_MEIPASS", str(bundle_dir), create=True),
                mock.patch.object(sys, "executable", str(exe_dir / "PhAutoTagger")),
                mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(user_dir)}, clear=False),
                mock.patch("app_env._is_dir_writable", return_value=False),
            ):
                self.assertTrue(app_env.is_frozen())
                self.assertEqual(app_env.get_bundle_dir(), bundle_dir.resolve())
                self.assertEqual(app_env.get_app_dir(), exe_dir.resolve())
                self.assertEqual(
                    app_env.resolve_resource_read_path("tags_fr.json"),
                    bundle_dir.resolve() / "tags_fr.json",
                )
                self.assertEqual(
                    app_env.resolve_writable_file_path("tags_fr_todo.json"),
                    user_dir / app_env.APP_NAME / "tags_fr_todo.json",
                )

    def test_frozen_binary_in_dist_finds_parent_models_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist_dir = root / "dist"
            models_dir = root / "models"
            dist_dir.mkdir()
            models_dir.mkdir()

            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.object(sys, "executable", str(dist_dir / "PhAutoTagger")),
                mock.patch("pathlib.Path.cwd", return_value=root / "elsewhere" if (root / "elsewhere").exists() else dist_dir),
            ):
                self.assertEqual(app_env.resolve_models_dir(), models_dir.resolve())


class TagAndBackendTests(unittest.TestCase):
    def test_finalize_predicted_tags_filters_translates_and_records_todo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            todo_path = Path(tmp) / "todo.json"
            store = autotag.TodoTagStore(todo_path)
            result = app_env.finalize_predicted_tags(
                raw_terms=["Photo", "Dog", "dog", "Sunset ", "unknown item"],
                translate_fr=True,
                prefix="auto|",
                tag_map_fr={"dog": "chien", "sunset": "coucher de soleil"},
                stop_tags={"photo"},
                todo_store=store,
            )
            self.assertEqual(result, ["auto|chien", "auto|coucher de soleil", "auto|unknown item"])
            self.assertEqual(store._entries, {"unknown item": ""})

    def test_florence_dtype_and_candidate_extraction(self) -> None:
        fake_torch = _make_fake_torch()
        self.assertEqual(florence2_backend._resolve_torch_dtype(fake_torch, "cuda"), "fp16")
        self.assertEqual(florence2_backend._resolve_torch_dtype(fake_torch, "xpu"), "fp16")
        self.assertEqual(florence2_backend._resolve_torch_dtype(fake_torch, "cpu"), "fp32")
        self.assertEqual(florence2_backend._resolve_torch_dtype(fake_torch, "mps"), "fp32")

        terms = florence2_backend._extract_candidate_terms(
            "A photograph of a red guitar on stage with bright spotlight."
        )
        self.assertIn("red guitar", terms)
        self.assertIn("stage", terms)

    def test_apply_mode_and_stem_matching(self) -> None:
        existing = ["portrait", "auto|old", "auto|old"]
        self.assertEqual(
            autotag.apply_mode_to_subjects(existing, "replace", ["auto|new", "auto|new"]),
            ["portrait", "auto|new"],
        )
        self.assertEqual(
            autotag.apply_mode_to_subjects(existing, "add", ["auto|new"]),
            ["portrait", "auto|old", "auto|new"],
        )
        self.assertEqual(
            autotag.apply_mode_to_subjects(existing, "remove"),
            ["portrait"],
        )
        self.assertTrue(autotag.matches_raw_stem("2026_A7C00476_V1", "A7C00476"))
        self.assertFalse(autotag.matches_raw_stem("A7C004761", "A7C00476"))

    def test_cli_parser_and_unified_launcher_version(self) -> None:
        parser = autotag.build_parser(
            Path("models/ram_plus_swin_large_14m.pth"),
            Path("tags_fr.json"),
            Path("tags_fr_todo.json"),
            Path("black_list.json"),
        )
        parsed = parser.parse_args(
            ["add", "/tmp", "--backend", "florence2", "--device", "xpu", "--dry-run"]
        )
        self.assertEqual(parsed.backend, "florence2")
        self.assertEqual(parsed.device, "xpu")
        self.assertTrue(parsed.dry_run)
        self.assertEqual(launcher.main(["--version"]), 0)


if __name__ == "__main__":
    unittest.main()
