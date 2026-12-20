import ast
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import yaml

from validate_registry import MAX_BYTES, ROOT, main, validate_registry


def engine():
    return {
        "id": "test-inference-server",
        "name": "Test inference server",
        "version": "  1.0  ",
        "formats": ["gguf"],
        "gpu_selection": "automatic",
        "launch": {"argv": ["test-server", "--port", "${port}"]},
        "variants": [{"id": "local"}],
    }


class RegistryValidationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "registry.yaml"

    def write(self, *engines, version=2, builtins=None):
        manifest = {"schema_version": version, "engines": list(engines)}
        if builtins is not None:
            manifest["builtins"] = builtins
        self.path.write_text(
            yaml.safe_dump(manifest),
            encoding="utf-8",
        )

    def test_checked_in_registry_and_new_engine_are_valid(self):
        self.assertEqual(validate_registry(ROOT / "engines.yaml"), 4)
        self.write(engine())
        self.assertEqual(validate_registry(self.path), 1)

    def test_checked_in_engines_have_standalone_recipes(self):
        manifest = yaml.safe_load((ROOT / "engines.yaml").read_text(encoding="utf-8"))
        self.assertNotIn("builtins", manifest)
        self.assertEqual(
            {entry["id"] for entry in manifest["engines"]},
            {"vllm-server", "sglang-server", "strata-server", "exllamav3"},
        )
        for entry in manifest["engines"]:
            with self.subTest(engine=entry["id"]):
                for variant in entry["variants"]:
                    self.assertTrue(variant["install"])
                argv = entry["launch"]["argv"]
                if "-c" in argv and (argv[0] == '${python}' or argv[0].endswith("/python")):
                    launcher = ast.parse(argv[argv.index("-c") + 1])
                    for node in ast.walk(launcher):
                        if isinstance(node, ast.Assign) and any(
                            isinstance(target, ast.Name) and target.id == "prepare_and_serve"
                            for target in node.targets
                        ):
                            ast.parse(node.value.value)

    def test_vllm_and_sglang_have_windows_wsl2_recipes(self):
        manifest = yaml.safe_load((ROOT / "engines.yaml").read_text(encoding="utf-8"))
        engines = {entry["id"]: entry for entry in manifest["engines"]}
        for key in ("vllm-server", "sglang-server"):
            with self.subTest(engine=key):
                variants = engines[key]["variants"]
                self.assertTrue(any(v["match"]["system"] == "Linux" for v in variants))
                self.assertTrue(any(
                    v.get("target") == "wsl2"
                    and v["match"] == {
                        "system": "Windows",
                        "architecture": "x86_64",
                        "gpu_platform": "cuda",
                        "min_nvidia_driver": 580,
                    }
                    for v in variants
                ))

    def test_builtin_references_and_recipe_badges(self):
        entry = {**engine(), "badge": " Preview "}
        self.write(entry, builtins=[{"id": "vllm", "badge": "BETA"}, {"id": "future-engine"}])
        self.assertEqual(validate_registry(self.path), 3)
        for badge in ("  ", "x" * 25, "line\nbreak", 123):
            with self.subTest(badge=badge):
                self.write(entry, builtins=[{"id": "vllm", "badge": badge}])
                with self.assertRaisesRegex(ValueError, r"builtins\[0\]\.badge"):
                    validate_registry(self.path)

    def test_rejects_duplicate_builtin_ids(self):
        self.write(engine(), builtins=[{"id": "vllm"}, {"id": "vllm"}])
        with self.assertRaisesRegex(ValueError, "duplicate engine ID"):
            validate_registry(self.path)
        self.write(engine(), builtins=[{"id": engine()["id"]}])
        with self.assertRaisesRegex(ValueError, "duplicate engine ID"):
            validate_registry(self.path)

    def test_rejects_bad_schema_versions(self):
        for version in (1, "2", 2.0):
            with self.subTest(version=version):
                self.write(engine(), version=version)
                with self.assertRaisesRegex(ValueError, "schema_version"):
                    validate_registry(self.path)

    def test_requires_named_fields_of_the_right_types(self):
        entry = engine()
        entry["formats"] = "gguf"
        self.write(entry)
        with self.assertRaisesRegex(ValueError, r"engines\[0\]\.formats"):
            validate_registry(self.path)

    def test_rejects_duplicate_and_reserved_ids(self):
        self.write(engine(), engine())
        with self.assertRaisesRegex(ValueError, "duplicate or reserved engine ID"):
            validate_registry(self.path)
        for reserved in ("default", "maya", "com1"):
            with self.subTest(reserved=reserved):
                self.write({**engine(), "id": reserved})
                with self.assertRaisesRegex(
                    ValueError, "duplicate or reserved engine ID"
                ):
                    validate_registry(self.path)

    def test_rejects_duplicate_variant_ids(self):
        entry = engine()
        entry["variants"].append(entry["variants"][0].copy())
        self.write(entry)
        with self.assertRaisesRegex(ValueError, "duplicate variant ID"):
            validate_registry(self.path)

    def test_checks_launch_templates_and_authentication(self):
        for args, env, auth_env, message in (
            (["server", "${model_path}"], {}, None, "use the"),
            (["server", "${port}", "${uv}"], {}, None, "unknown recipe variable"),
            (["server", "${port}", "${gpu_id}"], {}, None, "does not provide GPU IDs"),
            (
                ["server", "${port}"],
                {"secret": "value"},
                "SECRET",
                "Studio sets this variable",
            ),
            (["server", "${port}"], {"BAD-KEY": "value"}, None, "BAD-KEY"),
        ):
            with self.subTest(message=message):
                entry = engine()
                entry["launch"] = {"argv": args, "env": env, "auth_env": auth_env}
                self.write(entry)
                with self.assertRaisesRegex(ValueError, message):
                    validate_registry(self.path)

    def test_checks_host_and_readiness_conditions(self):
        entry = engine()
        entry["variants"][0]["match"] = {"min_nvidia_driver": 580}
        self.write(entry)
        with self.assertRaisesRegex(ValueError, "NVIDIA requirements"):
            validate_registry(self.path)
        entry = engine()
        entry["readiness"] = {"ready_field": [], "equals": "ready"}
        self.write(entry)
        with self.assertRaisesRegex(ValueError, "comparison needs a ready_field"):
            validate_registry(self.path)

    def test_validates_wsl2_targets(self):
        entry = engine()
        variant = entry["variants"][0]
        variant.update(target="wsl2", match={"system": "Windows", "architecture": "x86_64"})
        self.write(entry)
        self.assertEqual(validate_registry(self.path), 1)

        for match in ({"system": "Linux"}, {"architecture": "arm64"}):
            with self.subTest(match=match):
                variant["match"] = match
                self.write(entry)
                with self.assertRaisesRegex(ValueError, "Windows x86_64"):
                    validate_registry(self.path)

        variant["target"] = "wsl1"
        self.write(entry)
        with self.assertRaisesRegex(ValueError, r"variants\[0\]\.target"):
            validate_registry(self.path)

    def test_checks_archive_url_and_install_templates_without_running_them(self):
        entry = engine()
        step = {
            "kind": "archive",
            "url": "http://example.test/asset.zip",
            "format": "zip",
            "sha256": "a" * 64,
        }
        entry["variants"][0]["install"] = [step]
        self.write(entry)
        with self.assertRaisesRegex(ValueError, "expected HTTPS"):
            validate_registry(self.path)
        step["url"] = "https://example.test/asset.zip"
        entry["variants"][0]["install"].append(
            {"kind": "command", "argv": ["never-run-in-validation", "${install_dir}"]}
        )
        self.write(entry)
        self.assertEqual(validate_registry(self.path), 1)

    def test_yaml_loader_fails_on_duplicate_keys_aliases_and_large_files(self):
        for value, message in (
            (
                "schema_version: 2\nschema_version: 2\nengines: []\n",
                "Duplicate YAML key",
            ),
            (
                "schema_version: 2\nengines: &items [*items]\n",
                "aliases are unsupported",
            ),
            (" " * (MAX_BYTES + 1), "exceeds"),
        ):
            with self.subTest(message=message):
                self.path.write_text(value, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    validate_registry(self.path)

    def test_cli_reports_errors_on_stderr_and_returns_nonzero(self):
        self.write(engine(), version=1)
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            self.assertEqual(main([str(self.path)]), 1)
        self.assertIn(str(self.path), error.getvalue())
        self.assertIn("schema_version", error.getvalue())
