"""Validate a local Unsloth Studio engine registry without running its recipes."""

import argparse
import json
import re
import sys
from pathlib import Path
from string import Template
from urllib.parse import urlsplit

import yaml
from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import best_match

ROOT = Path(__file__).resolve().parent
SCHEMA_FILE = ROOT / "engines.schema.json"
MAX_BYTES = 256 * 1024
RESERVED_IDS = {"auto", "default", "maya"}
WINDOWS_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])\Z")
COMMON_VARS = {"install_dir", "python", "version", "exe_suffix"}
INSTALL_VARS = COMMON_VARS | {"uv", "link_mode"}
LAUNCH_VARS = COMMON_VARS | {
    "run_options",
    "work_dir",
    "host",
    "port",
    "model_path",
    "model_id",
    "context",
    "gpu_id",
    "gpu_ids",
    "gguf_file",
    "mtp",
    "parallel_requests",
}

# JSON Schema accepts integral floats. Studio's strict integer fields do not.
_StrictValidator = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda _checker, value: type(value) is int
    ),
)


class RegistryLoader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            event = self.peek_event()
            raise ValueError(
                f"YAML aliases are unsupported (line {event.start_mark.line + 1})."
            )
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        line = node.start_mark.line + 1
        if len(node.value) != len(mapping):
            raise ValueError(f"Duplicate YAML key in mapping on line {line}.")
        if any(not isinstance(key, str) for key in mapping):
            raise ValueError(f"YAML mapping keys must be strings (line {line}).")
        return mapping


def _command_variables(command, allowed, location):
    if not command["argv"][0].strip():
        raise ValueError(f"{location}.argv[0]: expected an executable.")
    env = command.get("env", {})
    bindings = dict.fromkeys(allowed, "")
    used = set()
    fields = [(f"argv[{index}]", arg) for index, arg in enumerate(command["argv"])]
    fields.extend((f"env.{key}", value) for key, value in env.items())
    for field, value in fields:
        template = Template(value)
        try:
            template.substitute(bindings)
        except KeyError as exc:
            raise ValueError(
                f"{location}.{field}: unknown recipe variable {exc.args[0]!r}."
            ) from exc
        except ValueError as exc:
            raise ValueError(f"{location}.{field}: invalid variable syntax.") from exc
        used.update(template.get_identifiers())
    return used


def _launch_variables(launch, location):
    used = _command_variables(launch, LAUNCH_VARS, location)
    if "port" not in used:
        raise ValueError(f"{location}: use the ${{port}} variable in argv or env.")
    auth_env = launch.get("auth_env")
    if auth_env and auth_env.upper() in {key.upper() for key in launch.get("env", {})}:
        raise ValueError(
            f"{location}.auth_env: Studio sets this variable; remove it from env."
        )
    return used


def _validate_run_options(options, location):
    seen = set()
    for index, option in enumerate(options):
        at = f"{location}.run_options[{index}]"
        key, kind = option["id"], option["kind"]
        if key in seen:
            raise ValueError(f"{at}.id: duplicate run option ID {key!r}.")
        seen.add(key)
        choices = [item["value"] for item in option.get("choices", [])]
        if kind == "choice":
            if not choices or len(set(choices)) != len(choices):
                raise ValueError(f"{at}.choices: expected distinct choices.")
        elif choices:
            raise ValueError(f"{at}.choices: only choice options accept choices.")
        low, high = option.get("minimum"), option.get("maximum")
        if (low is not None or high is not None) and (
            kind not in ("integer", "number")
            or any(not abs(limit) <= 2**53 - 1 for limit in (low, high) if limit is not None)
            or (low is not None and high is not None and low > high)
        ):
            raise ValueError(f"{at}: invalid numeric range.")
        default = option.get("default")
        if default is not None:
            if kind == "choice":
                valid = default in choices
            elif kind == "boolean":
                valid = type(default) is bool
            else:
                valid = (
                    (type(default) is int or (kind == "number" and type(default) is float))
                    and abs(default) <= 2**53 - 1
                    and (low is None or default >= low)
                    and (high is None or default <= high)
                )
            if not valid:
                raise ValueError(f"{at}.default: invalid run option value.")
        if option.get("args"):
            _command_variables({"argv": option["args"]}, {"value"}, f"{at}.args")


def _validate_engine(engine, location):
    options = engine.get("run_options", [])
    _validate_run_options(options, location)
    readiness = engine.get("readiness", {})
    if readiness.get("equals") is not None and readiness.get("ready_field") == []:
        raise ValueError(f"{location}.readiness: a comparison needs a ready_field.")

    shared = engine.get("launch")
    shared_vars = _launch_variables(shared, f"{location}.launch") if shared else None
    automatic = engine.get("gpu_selection") == "automatic"
    variant_ids = set()
    for index, variant in enumerate(engine["variants"]):
        at = f"{location}.variants[{index}]"
        variant_id = variant["id"]
        if variant_id in variant_ids:
            raise ValueError(f"{at}.id: duplicate variant ID {variant_id!r}.")
        variant_ids.add(variant_id)

        match = variant.get("match", {})
        platform = match.get("gpu_platform")
        nvidia = match.get("min_nvidia_driver") is not None or match.get(
            "nvidia_compute_capabilities"
        )
        if nvidia and platform != "cuda":
            raise ValueError(
                f"{at}.match: NVIDIA requirements need gpu_platform set to cuda."
            )
        if variant.get("target") == "wsl2" and (
            match.get("system") not in (None, "Windows")
            or match.get("architecture") not in (None, "x86_64")
        ):
            raise ValueError(f"{at}.match: WSL2 requires a Windows x86_64 host.")
        if automatic and platform:
            raise ValueError(
                f"{at}.match.gpu_platform: automatic device selection cannot use it."
            )

        launch = variant.get("launch")
        used = _launch_variables(launch, f"{at}.launch") if launch else shared_vars
        if used is None:
            raise ValueError(
                f"{at}: expected a launch command on the variant or engine."
            )
        if any(not option.get("args") for option in options) and "run_options" not in used:
            raise ValueError(f"{at}: launch command must accept run options.")
        if automatic and used & {"gpu_id", "gpu_ids"}:
            raise ValueError(
                f"{at}: automatic device selection does not provide GPU IDs."
            )

        for step_index, step in enumerate(variant.get("install", [])):
            step_at = f"{at}.install[{step_index}]"
            if step["kind"] == "command":
                _command_variables(step, INSTALL_VARS, step_at)
            else:
                try:
                    url = urlsplit(step["url"])
                except ValueError as exc:
                    raise ValueError(f"{step_at}.url: invalid archive URL.") from exc
                if (
                    url.scheme != "https"
                    or not url.hostname
                    or url.username is not None
                ):
                    raise ValueError(
                        f"{step_at}.url: expected HTTPS without embedded credentials."
                    )


def _trim_display_fields(document):
    # Studio strips these fields before enforcing their length constraints.
    if not isinstance(document, dict):
        return
    entries = document.get("engines")
    if not isinstance(entries, list):
        return
    for engine in entries:
        if isinstance(engine, dict):
            for field in ("name", "version", "badge"):
                if isinstance(engine.get(field), str):
                    engine[field] = engine[field].strip()


def validate_registry(path: Path) -> int:
    with path.open("rb") as source:
        data = source.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"Registry exceeds {MAX_BYTES} bytes.")
    document = yaml.load(data.decode("utf-8-sig"), Loader=RegistryLoader)
    _trim_display_fields(document)
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    _StrictValidator.check_schema(schema)
    if error := best_match(_StrictValidator(schema).iter_errors(document)):
        location = "$" + "".join(
            f"[{part}]" if isinstance(part, int) else f".{part}"
            for part in error.absolute_path
        )
        raise ValueError(f"{location}: {error.message}")

    seen = set()
    engines = document["engines"]
    for index, engine in enumerate(engines):
        location = f"engines[{index}]"
        engine_id = engine["id"]
        if engine_id in seen or engine_id in RESERVED_IDS or WINDOWS_DEVICE.fullmatch(engine_id):
            raise ValueError(
                f"{location}.id: duplicate or reserved engine ID {engine_id!r}."
            )
        seen.add(engine_id)
        _validate_engine(engine, location)
    return len(engines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", nargs="?", type=Path, default=ROOT / "engines.yaml")
    args = parser.parse_args(argv)
    try:
        count = validate_registry(args.registry)
    except (OSError, ValueError, RecursionError, yaml.YAMLError) as exc:
        print(f"{args.registry}: {exc}", file=sys.stderr)
        return 1
    print(f"{args.registry}: valid schema 2 registry ({count} engines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
