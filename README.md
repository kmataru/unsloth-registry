# Unsloth Studio inference registry

## ⚙️ Configure Studio

Set `UNSLOTH_ENGINE_REGISTRY` to the absolute path of this checkout’s `engines.yaml` before starting Studio. Run the command for your shell from this checkout.

```bash
export UNSLOTH_ENGINE_REGISTRY="$PWD/engines.yaml"
```

```powershell
$env:UNSLOTH_ENGINE_REGISTRY = (Resolve-Path .\engines.yaml).Path
```

In Studio, open **Settings → System → Registry engines** to install an available engine. Select it when loading a compatible model in chat. Use **Check for updates** in Settings to reread the registry file.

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

The standalone vLLM, SGLang, Strata, and ExLlamaV3 recipes use the IDs `vllm-server`, `sglang-server`, `strata-server`, and `exllamav3`. Studio manages a separate installation for each registry recipe alongside any existing built-in installation.

An optional `badge` such as `ALPHA`, `BETA`, or `Preview` is display text up to 24 characters. It can change independently of the recipe version.

## 🧩 Engine recipes

| Engine | Managed installation | Model formats |
| --- | --- | --- |
| vLLM | CUDA 13 Python wheels on Linux x86-64 with NVIDIA driver R580 or newer | Compatible Safetensors checkpoints |
| SGLang | CUDA 13 Python wheels on Linux x86-64 with glibc 2.34 or newer and NVIDIA driver R580 or newer | Compatible Safetensors checkpoints |
| Strata | Verified terminal archives on Linux or Windows x86-64 with NVIDIA or AMD graphics | Strata-compatible GGUF checkpoints |
| ExLlamaV3 | Verified TabbyAPI source and isolated CUDA 12.8 wheels on Linux or Windows x86-64 with NVIDIA driver R570 or newer | Compatible EXL3 and Safetensors checkpoints |
| FreeToken | Isolated Python environment on Linux or Windows x86-64 with NVIDIA driver R580 or newer | Compatible Safetensors checkpoints |
| Seppia | Verified release archives on Linux or Windows x86-64 with NVIDIA compute capability 8.6, 8.9, or 12.0 and driver R570 or newer | Compatible Safetensors, EXL3, and GGUF checkpoints |

Studio checks the registry’s version and recipe fields before exposing entries. Each engine has a unique ID and a pinned upstream version. FreeToken and Seppia use one GPU. Seppia uses CUDA 13.4 archives on R580 or newer and CUDA 12.8 archives on earlier supported drivers.

The vLLM and SGLang recipes run on Linux. SGLang needs the CUDA 13 toolkit and development headers for kernels that compile at runtime. [vLLM GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) · [SGLang installation](https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/install.mdx)

Strata prepares compatible model files through its pinned terminal and serves them in the foreground. ExLlamaV3 uses TabbyAPI’s CUDA 12.8 dependencies. [Strata v0.2.35](https://github.com/Niko1221/Strata/releases/tag/v0.2.35) · [TabbyAPI source at `5c1dcef`](https://github.com/theroyallab/tabbyAPI/tree/5c1dcef04a1049481a7f1aad4b27a51f396f51f1)

On Windows, Studio installs FreeToken’s native runtime and kernel-cache wheels from the upstream Desktop release channel. The recipe uses CUDA 13 PyTorch and starts the installed `ft.exe` directly. Windows needs the Microsoft Visual C++ x64 Redistributable. The wheel filenames and checksums are pinned to build `g8a920adc1`. Update the pins together if upstream rotates those assets. [FreeToken Desktop release](https://github.com/FlashML-org/FreeToken-Web/releases/tag/v0.2.0-beta.29)

See the upstream model and platform requirements. [FreeToken install guide](https://github.com/FlashML-org/FreeToken/blob/main/docs/install.md) · [Seppia v0.8.0 release](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.0)

## 📝 Write a recipe

Add an entry with an `id`, display `name`, `version`, accepted model `formats`, and one or more `variants`. Studio tries variants in file order and records the one it installs so later launches use the same variant. Optional `match` fields select an operating system, CPU architecture, Studio GPU platform, NVIDIA driver major version, and NVIDIA compute capabilities.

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
| Launch only | `work_dir`, `host`, `port`, `model_path`, `model_id`, `context`, `gpu_id`, `gpu_ids` |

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
