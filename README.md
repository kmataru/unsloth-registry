# Unsloth Studio inference registry

## ⚙️ Configure Studio

Studio loads the Official registry automatically. To use this checkout, open **Settings → System → Local registries → Add registry** and select the folder containing `engines.yaml` on the Studio host.

Install an engine in **Settings → System → More engines** and select it when loading a compatible model in chat. Use **Check for updates** in Settings to reread configured registries.

Use schema version 2 with the generic recipe runner. Update your configured file if it still uses schema version 1. Update installed engines in Studio after changing their recipes.
Studio can restore a previous install when it matches the configured recipe.

## ✅ Validate changes

Run the schema validator with Python 3.11 or newer from the registry checkout.

```bash
python -m pip install -r requirements.txt
python validate_registry.py engines.yaml
```

The validator checks YAML syntax, the schema, and recipe rules such as unique IDs, launch variables, and platform constraints. It exits with status 1 on an invalid file and reports the relevant field. GitHub Actions runs the validator and its tests on pushes and pull requests.

`engines.schema.json` comes from Studio's `_Registry.model_json_schema()`, with closed environment key maps. Refresh the schema and the validator's cross-field checks together when Studio's recipe contract changes.

## 🏷️ Engine IDs and badges

The vLLM, SGLang, Strata, and ExLlamaV3 recipes use Studio's existing engine IDs `vllm`, `sglang`, `strata`, and `tabbyapi`. Studio shows an existing installation under its registry entry. Update an installation in Studio if the registry recipe requires a different environment.

An optional `badge` such as `ALPHA`, `BETA`, or `Preview` is display text up to 24 characters. It can change independently of the recipe version.

## 🧩 Engine recipes

| Engine | Managed installation | Model formats |
| --- | --- | --- |
| vLLM | CUDA 13 Python wheels on Linux x86-64 or Windows x86-64 via Studio’s WSL2 distro, with NVIDIA driver R580 or newer | Compatible Safetensors checkpoints |
| SGLang | CUDA 13 Python wheels on Linux x86-64 with glibc 2.34 or newer, or Windows x86-64 via Studio’s WSL2 distro, with NVIDIA driver R580 or newer | Compatible Safetensors checkpoints |
| Strata | Verified terminal archives on Linux or Windows x86-64 with NVIDIA or AMD graphics | Strata-compatible GGUF checkpoints |
| ExLlamaV3 | Verified TabbyAPI source and isolated CUDA 12.8 wheels on Linux or Windows x86-64 with NVIDIA driver R570 or newer | Compatible EXL3 and Safetensors checkpoints |

Studio checks the registry’s version and recipe fields before exposing entries. Each engine has a unique ID and a pinned upstream version.

The Windows variants set up CUDA tooling in each engine’s guest environment. On native Linux, SGLang needs the CUDA 13 toolkit and development headers for kernels that compile at runtime. [vLLM GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) · [SGLang installation](https://docs.sglang.io/docs/get-started/install)

Strata prepares compatible model files through its pinned terminal and serves them in the foreground. ExLlamaV3 uses TabbyAPI’s CUDA 12.8 dependencies. [Strata v0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) · [TabbyAPI source at `5c1dcef`](https://github.com/theroyallab/tabbyAPI/tree/5c1dcef04a1049481a7f1aad4b27a51f396f51f1)

FreeToken and Seppia are available through the [community registry](https://github.com/kmataru/unsloth-community-registry).

## 📝 Write a recipe

Add an entry with an `id`, display `name`, `version`, accepted model `formats`, and one or more `variants`. Studio tries variants in file order and records the one it installs so later launches use the same variant. Optional `match` fields select an operating system, CPU architecture, Studio GPU platform, NVIDIA driver major version, and NVIDIA compute capabilities.

- **Execution target** — `target: wsl2` runs install and launch commands in Studio’s Linux guest on Windows x86-64. The `match` fields describe the Windows host. Path placeholders resolve inside the guest, and `${exe_suffix}` is empty. The default `target: native` runs on the Studio host.
- **Install** — Each variant can run an ordered list of `command` and `archive` steps. A command specifies `argv` and optional `env`. An archive specifies an HTTPS `url`, `sha256`, and one of `zip`, `tar`, `tar.gz`, `tar.bz2`, or `tar.xz`. Studio verifies the archive before unpacking it. Use a command step to check the installed executable when needed.
- **Launch** — Set a shared `launch` command or override it in a variant. Its process must keep running, bind to the assigned loopback port, and expose an OpenAI-compatible chat endpoint. Set `auth_env` to the environment variable where Studio should pass its generated API key.
- **Readiness** — Studio defaults to polling `/v1/models` for `data[0].id`. Set `path` and `ready_field` to use another endpoint and JSON field. An empty field uses HTTP 200 alone. Set `equals` to require a specific field value and `context_field` to read the server's chosen context size.
- **Devices** — `gpu_selection: studio` passes masked device indices, `physical` passes the engine the physical GPU indices it needs to set its own mask, and `automatic` lets the process choose devices. Use `single_gpu: true` to reject a multi-GPU selection.
- **Model compatibility** — Use `reject_quantizations` to exclude incompatible checkpoint methods.

Use `${variable}` placeholders in arguments and environment values. Studio runs each argv element as a separate argument. Use `$$` when you need a literal dollar sign.

| Commands | Available variables |
| --- | --- |
| Install and launch | `install_dir`, `python`, `version`, `exe_suffix` |
| Install only | `uv`, `link_mode` |
| Launch only | `work_dir`, `host`, `port`, `model_path`, `model_id`, `context`, `gpu_id`, `gpu_ids`, `gguf_file`, `mtp`, `parallel_requests`, `run_options` |

## 🎛️ Run settings

Declare `run_options` on an engine to show its settings in the model picker. Each option has an `id`, `label`, and `kind` of `choice`, `integer`, `number`, or `boolean`. Add a `description` when the setting needs context. Choices list `value` and `label` pairs. Numeric options can declare `minimum` and `maximum`. An optional `default` supplies the value when the user leaves the setting unset.

Use `args` to append CLI arguments to the launch command. Each argument can use `${value}`. Boolean arguments are appended when the setting is true. For options that need custom handling, receive `${run_options}` as one argument and parse it as a JSON object in the launcher. Keep option IDs stable so saved model settings continue to load.

Studio uses the installed recipe's run settings. If a registry update adds or changes options, use the engine's update action in System to install the new recipe.

Only configure registry files you trust. Recipe commands run with Studio’s local permissions when an engine is installed or loaded.

This example checks a server that is already on Studio's `PATH` and starts it using its own flags.

```yaml
schema_version: 2
engines:
  - id: local-chat-server
    name: Local Chat Server
    version: "1.0"
    formats: [gguf]
    gpu_selection: automatic
    launch:
      argv: [local-chat-server, --port, "${port}", --bind, "${host}", --model, "${model_path}"]
    variants:
      - id: system
        install:
          - kind: command
            argv: [local-chat-server, --version]
```
