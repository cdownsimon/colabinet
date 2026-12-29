# colabinet

Run open-weight LLMs on Google Colab GPUs and use them from your own machine as a local, OpenAI-compatible
endpoint, with a web console that keeps the compute-unit (CU) bill under control.

colabinet creates and stops Colab runtimes through Google's official
[`google-colab-cli`](https://github.com/googlecolab/google-colab-cli), installs an inference engine
(llama.cpp, ExLlamaV3 or Strata) on the VM, serves the model through a private SSH tunnel on a local port, meters
every request into a local SQLite database, and stops sessions on idle time, a deadline, a per-session CU cap or a
daily CU cap.

![New session: GPU classes that cannot run the chosen model are greyed out, with measured speeds](docs/images/new-session-gpus.png)

## Features

- **One-click sessions:** pick a preset or any Hugging Face model, a GPU class, context and KV cache; colabinet
  creates the runtime, installs the engine, downloads the model and opens the tunnel.
- **GPU suitability:** GPU classes that cannot run the chosen model and settings are greyed out, and each class
  shows the speed measured on real Colab runtimes.
- **Cost guards:** idle stop, deadline, per-session and daily CU caps, low-balance alerts, and confirmed stops.
- **OpenAI-compatible endpoint** on `127.0.0.1` for any client, with streaming, vision and reasoning effort.
- **Metrics:** tokens, latency and speed for every request, with a query builder, read-only SQL and CSV export.
- **Playground**, live runtime resources (CPU, RAM, disk, GPU), engine logs, multiple Google accounts, and a
  terminal CLI (`colabinet ctl`) for everything the console does.

## How it works

```
your machine                                          Google Colab runtime
┌──────────────────────────────────┐                 ┌──────────────────────────────┐
│ colabinet console :7860          │  colab CLI      │ llama-server / TabbyAPI /    │
│  supervisor, guards, SQLite      │ ──────────────▶ │ Strata on 127.0.0.1:8090     │
│ metering proxy 127.0.0.1:3080/v1 │ ◀── SSH tunnel ─│                              │
└──────────────────────────────────┘                 └──────────────────────────────┘
        ▲ OpenAI-compatible clients
```

Everything listens on `127.0.0.1`. The tunnel goes through `colab ssh`; no third-party tunnel service is used.

## Requirements

- macOS (the supported host) with Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/)
- [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) ≥ 0.7.4, signed in to your Google account
- An Ed25519 SSH key usable without a passphrase prompt (Colab rejects RSA keys)
- **Paid Colab access with a positive compute-unit balance** for real sessions: Colab only allows SSH to paid
  runtimes. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

No local GPU, CUDA or PyTorch is needed.

## Quick start

The [installation guide](docs/installation.md) walks through every step on a fresh Mac, including Google
sign-in, multiple accounts, SSH keys and troubleshooting. In short:

```bash
# 1. uv and Python
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12

# 2. Google's Colab CLI (a separate tool)
uv tool install --python 3.12 --upgrade 'google-colab-cli>=0.7.4'
uv tool update-shell                      # then open a new terminal

# 3. colabinet
git clone https://github.com/cdownsimon/colabinet.git
cd colabinet
uv sync --frozen --python 3.12

# 4. Sign in, prepare an SSH key and check the setup (none of this allocates a runtime)
uv run colabinet login
ssh-keygen -t ed25519 -f ~/.ssh/colabinet_ed25519 -N '' -C colabinet
uv run colabinet doctor --ssh-key ~/.ssh/colabinet_ed25519

# 5. Start the console
uv run colabinet --ssh-key ~/.ssh/colabinet_ed25519 --stop-on-exit
```

Open **http://127.0.0.1:7860**, go to **New session**, choose a preset and a GPU, set an idle stop and a CU cap,
and confirm **Create**. Creating a session is the step that spends compute units. Once it is **ready**, its
endpoint is shown on the session page.

Without `--stop-on-exit`, quitting the console with Control-C leaves its sessions running; the console's guards
only work while it runs.

## Use a session

Any OpenAI-compatible client works. The endpoint ignores the API key, but some clients require one:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:3080/v1", api_key="none")
reply = client.chat.completions.create(
    model="qwen/qwen3.8-27b",
    messages=[{"role": "user", "content": "Explain KV caches in one paragraph."}],
)
print(reply.choices[0].message.content)
```

```bash
curl http://127.0.0.1:3080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen/qwen3.8-27b", "messages": [{"role": "user", "content": "Hello"}]}'
```

The Playground page shows ready-to-copy Python and curl snippets for each session. Images go in OpenAI
`image_url` content parts; `reasoning_effort` (`none`, `low`, `medium`, `high`) controls thinking on Qwen3.8.

## Terminal CLI

Every console action is also available from a terminal while the console runs:

```bash
uv run colabinet ctl create --name llm --gpu L4 --preset qwen38-27b-q4km --idle 20 --cap 1
uv run colabinet ctl list                 # sessions, states and endpoints
uv run colabinet ctl alerts
uv run colabinet ctl stats
uv run colabinet ctl stop 1
```

`ctl create` shows the rate and worst-case cost and asks for confirmation. Run `uv run colabinet ctl --help` for
the full list, including reconfigure, restart, logs and stopping runtimes colabinet does not manage.

## Try it without Colab

```bash
uv sync --group dev
uv run python scripts/demo_console.py     # http://127.0.0.1:7869
```

The demo runs the real console against fake Colab and engine processes. It needs no Google account or GPU and
spends no compute units; Control-C cleans everything up.

## Models and GPUs

Presets in [`presets.toml`](presets.toml) include Qwen3.8-27B as llama.cpp GGUF and ExLlamaV3 EXL3,
Qwen3.8-Flash-Next as llama.cpp GGUF and three Strata quants, Qwen3.6-35B-A3B as Strata UD-Q4_K_XL,
and both **Qwen4-35B-A3B** and **Inkling 2 Mini** across all three engines.
The engine pins are llama.cpp b13368 (v1.2.0), ExLlamaV3 1.7.6 with TabbyAPI e3fead4, and Strata v0.2.44.
Strata offers Qwen4 Compact, Balanced and Ultra plus five Inkling variants with DFlash2.
See [engine setup and fit](docs/engines.md) for package versions and memory requirements.
Each preset sets per-GPU context and KV-cache defaults and records speeds measured on real runtimes.
Any other Hugging Face model can be launched from New session; Models then offers a TOML snippet to save it as
a preset.

<!-- dec27-live -->
The [December 27 benchmark refresh](docs/benchmarks/2026-12-27-colab-matrix.md) includes 62 GPU measurements and one CPU diagnostic.
The Models and Metrics pages show the measurement date for each GPU. All 21 eligible presets ran on A100 40 GB. The 80 GB A100 and G4 remain unmeasured in this round.
The table shows **prefill / generation** in tokens per second. A dash means no paired result.

| Preset | T4 | T4-HIGHMEM | L4 | A100 40 GB |
|---|---:|---:|---:|---:|
| `inkling-2-mini-exl3-310bpw` | — | — | 1,400.3 / 54.51† | 2,497.0 / 75.58 |
| `inkling-2-mini-exl3-410bpw` | — | — | 1,750.9 / 48.89† | 2,485.8 / 73.03† |
| `inkling-2-mini-sq-10` | 557.6 / 22.56 | 642.4 / 23.59 | 1,413.3 / 42.16 | 3,680.5 / 80.34 |
| `inkling-2-mini-sq-15` | 409.7 / 16.40 | 433.0 / 18.04 | 1,520.5 / 37.51 | 3,919.3 / 67.37 |
| `inkling-2-mini-sq-20` | 196.2 / 9.07 | 362.2 / 26.84 | 1,358.7 / 35.45 | 3,780.7 / 79.07 |
| `inkling-2-mini-strata-iq3-s` | 90.0 / 29.79 | 92.5 / 30.36 | 1,288.3 / 49.03 | 2,283.2 / 90.61 |
| `inkling-2-mini-strata-ud-q4-k-xl` | 177.3 / 8.39† | 294.8 / 27.74 | 1,192.5 / 34.89 | 3,275.4 / 75.97 |
| `inkling-2-mini-ud-q4-k-xl` | 251.3 / 16.02 | 241.2 / 25.93 | 1,062.9 / 43.31† | 1,456.1 / 65.99 |
| `qwen36-35b-a3b-strata-ud-q4-k-xl` | — | 851.8 / 63.26 | — | 6,245.1 / 203.98 |
| `qwen38-27b-abl-exl3-4bpw` | — | — | 829.9 / 15.70 | 2,307.7 / 52.98 |
| `qwen38-27b-abl-q4k` | 183.8 / 1.48 | 202.5 / 4.61 | 799.2 / 14.81 | 1,248.9 / 47.77 |
| `qwen38-27b-exl3-4bpw` | — | — | 1,122.8 / 15.62 | 3,886.5 / 52.98 |
| `qwen38-27b-q4km` | 195.0 / 1.37 | 211.6 / 4.27 | 824.7 / 15.21 | 1,260.2 / 52.01 |
| `qwen38-flash-next-abl-q4k-xl` | — | — | — | 84.3 / 19.56 |
| `qwen38-flash-next-strata-iq2-xs` | — | 706.2 / 27.16 | — | 2,614.5 / 73.96 |
| `qwen38-flash-next-strata-iq3-s` | — | 58.2 / 11.13 | 115.2 / 14.76 | 1,951.6 / 60.18 |
| `qwen38-flash-next-strata-iq3-xxs` | — | 83.2 / 13.38 | — | 2,698.2 / 76.99 |
| `qwen4-35b-a3b-strata-balanced` | — | 699.3 / 29.81 | 2,123.1 / 48.32 | 5,229.3 / 84.90 |
| `qwen4-35b-a3b-strata-compact` | — | 942.6 / 35.79 | 2,315.6 / 53.76 | 7,249.1 / 140.30 |
| `qwen4-35b-a3b-strata-ultra` | — | 647.7 / 25.15 | 1,578.5 / 35.52 | 5,071.4 / 77.76 |
| `qwen4-35b-a3b-ud-q4-k-xl` | — | 265.7 / 25.17 | 1,107.7 / 40.57 | 3,255.4 / 104.59 |

† Partial run or unconfirmed vision. See the linked measurements for individual request results.
On standard T4, Inkling UD-Q4_K_XL passed vision with llama.cpp. Strata completed text but stopped on both image attempts.
The four-token CPU diagnostic measured 0.023 tok/s with llama.cpp b13368.
<!-- /dec27-live -->

In a separate [Qwen4 comparison on T4 High RAM and A100 40 GB](docs/benchmarks/2026-12-27-qwen4-mtp.md),
multi-token prediction (MTP) increased generation speed by 19–24% across all three Strata tiers on T4 High RAM.
On A100 40 GB, Compact rose from 140.30 to 167.79 tok/s and Ultra from 77.76 to 123.12 tok/s.
Balanced changed little, from 84.90 to 84.54 tok/s. The Qwen4 presets and table above use MTP off.

The table below summarizes earlier runs. Refer to Models for each measurement’s date and engine details.

| GPU class | VRAM | host RAM | rate (CU/h) | generation speed |
|---|---:|---:|---:|---|
| CPU | — | 13.6 GB | 0.08 | 27B UD-Q4_K_M at 0.028 tok/s in a four-token diagnostic |
| T4 | 16 GB | 13.6 GB | 1.07 | 27B GGUF at 1.4–1.5 tok/s |
| T4-HIGHMEM | 16 GB | 54.8 GB | 1.27 | 27B GGUF at 4.0–4.3 tok/s, Strata Flash-Next at 11.2–28.1 tok/s, Qwen3.6 at 53.3 tok/s |
| L4 | 22.5 GB | 56.9 GB | 1.54 | 27B at 14.4–16.5 tok/s, Strata Flash-Next at 24.0–47.6 tok/s, Qwen3.6 at 65.4 tok/s |
| A100 | 40 GB | 89.6 GB | 5.30 | 27B at 46.1–50.2 tok/s, Strata Flash-Next at 70.0–79.1 tok/s, Qwen3.6 at 135.1 tok/s |
| A100-80 | 80 GB | 179.4 GB | 6.77 | 27B at 48.2–52.3 tok/s, Strata Flash-Next at 69.0–88.8 tok/s, Qwen3.6 at 139.8 tok/s |
| G4 (RTX PRO 6000) | 96 GB | 189.9 GB | 8.90 | October 2026 figures for 27B (~70 tok/s) and Flash-Next (50–90 tok/s) |

The November 19, 2026 sweep measured generation and prefill on Colab. The
[live Colab preset matrix](docs/benchmarks/2026-11-19-colab-preset-matrix.md) has both speeds for each preset,
including the llama.cpp Flash-Next results. Rates and allocations vary by account and over time.
See [engines and presets](docs/engines.md) for the preset format, fit rules and engine options.

The [Inkling 2 Mini Colab benchmark](docs/benchmarks/2026-11-23-colab-inkling-2-mini.md) records generation,
prefill and VRAM for the native Strata packs on v0.2.19 at 8K context. On December 19 the L4 measured
37.0, 31.4 and 31.3 tok/s generation for SQ-10, SQ-15 and SQ-20, respectively. Prefill reached
1,018, 893 and 766 tok/s in the same order. SQ-20 also ran with host RAM offload at 4.0 tok/s on T4
and 9.0 tok/s on T4 High-Memory, with 363 tok/s prefill on both.

<!-- inkling-dspark-benchmark -->
The [Inkling 2 Mini DSpark comparison](docs/benchmarks/2026-11-23-colab-inkling-dspark.md) uses Strata v0.2.20. The medians below show generation in tok/s with DSpark off and on where both were measured.

- T4 SQ-10 19.9 / 22.9
- T4-HIGHMEM SQ-10 20.8 / 21.9
- L4 SQ-15 34.1 / 38.0
- L4 SQ-20 33.8 / 38.3 (13.5% faster generation, 759 / 763 tok/s prefill)
<!-- /inkling-dspark-benchmark -->

## Safety, cost and privacy

- Creating, reconfiguring, retrying and stopping sessions all require explicit confirmation.
- Guards stop a session on its idle limit, deadline or CU cap, and a daily cap (10 CU by default) covers all
  managed sessions; it can be raised for the rest of the day. Stops are confirmed against `colab sessions`, and
  runtimes colabinet did not create are flagged rather than adopted.
- Cost shown in the console is an estimate (rate × runtime). Colab's own balance is authoritative.
- SQLite stores metrics and lifecycle events, never prompt or response bodies or Playground history.
- All state lives in the data directory: `data/` in a source checkout, else `~/.local/share/colabinet`
  (override with `--data-dir`). It holds the database and logs, plus two owner-only secrets: the console's API
  token and, for accounts added in Settings, their Google OAuth credentials. Keep it out of version control and
  shared folders.
- Browser actions are protected by Host/Origin checks and a per-process CSRF secret; JSON clients use the API
  token in the data directory.

## Development

```bash
uv sync --group dev
uv run pytest                 # unit and integration tests with fake Colab, fake engines and a local tunnel
uv run ruff check src tests
```

The test suite never talks to Colab. Browser regression tests need Google Chrome and Node.js and are skipped
without them. Don't run the suite alongside the demo console or another test run: their fake tunnels compete
for ports.

| path | contents |
|---|---|
| `src/colabinet/` | supervisor, CLI wrapper, tunnels, metering proxy, guards, store, web console |
| `src/colabinet/vm/` | scripts that run on the Colab VM: engine setup, status and detached launcher |
| `src/colabinet/engines/` | per-engine adapters |
| `presets.toml` | default model presets |
| `tests/` | unit and integration tests, fakes and recorded fixtures |
| `docs/` | installation, Colab facts, engines and benchmarks |

## Documentation

- [Installation and Google sign-in](docs/installation.md)
- [Engines, presets and GPU suitability](docs/engines.md)
- [Colab facts colabinet relies on](docs/colab-facts.md)
- [Benchmarks](docs/benchmarks/)

## Disclaimer

colabinet is an independent project, not affiliated with or endorsed by Google. Using it spends your Colab
compute units, and you are responsible for following Colab's terms of service and each model's licence.

## License

[MIT](LICENSE)
