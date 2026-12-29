# Colab preset measurements for December 27, 2026

The refresh covers 62 GPU runs and one four-token CPU diagnostic. Of the GPU runs, 57
completed every request and five provided usable timings with at least one incomplete
answer. The image check passed on 61 runs.

| Runtime | Measured presets | Vision passed | Partial runs |
|---|---:|---:|---:|
| T4 | 8 | 7 | 1 |
| T4 High RAM | 16 | 16 | 0 |
| L4 | 17 | 17 | 3 |
| A100 40 GB | 21 | 21 | 1 |

On A100 40 GB, Qwen3.6 UD-Q4_K_XL led generation at 203.98 tok/s with MTP.
Qwen4 Compact generated 140.30 tok/s with drafting off and
[167.79 tok/s with MTP](2026-12-27-qwen4-mtp.md). Among the eight Inkling presets,
Strata IQ3_S led generation (90.61 tok/s) and SQ-15 led prefill (3,919.32 tok/s).
Inkling EXL3 4.10 bpw reached its 1,280-token limit without visible text on the
first run’s cold request and the retry’s third warm request. The retry median uses
two warm replies. Both runs passed the two long prompts and the image check.

On L4, Inkling EXL3 3.10 bpw had the highest measured generation rate (54.51 tok/s).
EXL3 4.10 bpw had the highest Inkling prefill rate (1,750.94 tok/s). Both runs were partial.
Among the complete Inkling runs, Strata IQ3_S led generation (49.03 tok/s) and SQ-15
led prefill (1,520.53 tok/s). Quantization and reasoning behavior vary across these runs.

## Method

Only measured combinations appear here. A missing row indicates no verified result in this round.
The [request measurements](2026-12-27-colab-matrix.json) record token counts, timings and GPU details.

Each GPU run starts with a cold request. Generation is the median of up to three warmed short requests
about autumn leaves. Long-prompt prefill uses up to two differently ordered prompts, counting at least
2,500 uncached input tokens and fewer than 125 cached tokens. Rates use engine-reported times.
The CPU control uses just four generated tokens and has no long-prompt result.
Inkling uses temperature 1. Initial runs allowed 768 tokens for short requests and 192 for long
requests. Runs marked 1280/768 raised those limits to allow reasoning to finish.
Other models use temperature 0 and
a 160-token limit, reduced to 64 for warmed requests below 2 tokens/s. Vision checks look for a yellow
triangle and a purple circle. Both throughput columns are tokens per second.
A partial run can report valid engine timings even when a long response reached its limit while reasoning.
On T4 High RAM, both original Inkling GGUF long responses exhausted the 192-token allowance
while reasoning. The retry returned visible answers for both 4,768-token prompts.
Generation counts closed streams with visible text, including replies that reached their token limit. A 499 indicates the proxy recorded a disconnect.
A passing vision check refers to the returned answer. Where a pair ran twice, the table shows the later
run. The earlier measurements are included under `prior_run` in the JSON file.

| Preset | GPU | Build and sample | Prefill | Generation | Vision |
|---|---|---|---:|---:|---|
| inkling-2-mini-exl3-310bpw | A100 | 3 warmed requests, 1.7.6 + TabbyAPI e3fead4, proxy disconnect, 1280/768 token limits | 2497.015 | 75.582 | Pass |
| inkling-2-mini-exl3-310bpw | L4 | 3 warmed requests, 1.7.6 + TabbyAPI e3fead4, partial run, proxy disconnect | 1400.254 | 54.507 | Pass |
| inkling-2-mini-exl3-410bpw | A100 | 2 warmed requests, 1.7.6 + TabbyAPI e3fead4, partial run (third warm reply reached token limit), proxy disconnect, 1280/768 token limits | 2485.753 | 73.031 | Pass |
| inkling-2-mini-exl3-410bpw | L4 | 2 warmed requests, 1.7.6 + TabbyAPI e3fead4, partial run, proxy disconnect | 1750.939 | 48.886 | Pass |
| inkling-2-mini-sq-10 | A100 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2, proxy disconnect, 1280/768 token limits | 3680.462 | 80.339 | Pass |
| inkling-2-mini-sq-10 | L4 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2, proxy disconnect | 1413.324 | 42.16 | Pass |
| inkling-2-mini-sq-10 | T4 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2 | 557.577 | 22.562 | Pass |
| inkling-2-mini-sq-10 | T4-HIGHMEM | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2 | 642.391 | 23.595 | Pass |
| inkling-2-mini-sq-15 | A100 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2, 1280/768 token limits | 3919.319 | 67.365 | Pass |
| inkling-2-mini-sq-15 | L4 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2 | 1520.527 | 37.511 | Pass |
| inkling-2-mini-sq-15 | T4 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, drafting off, proxy disconnect | 409.721 | 16.396 | Pass |
| inkling-2-mini-sq-15 | T4-HIGHMEM | 3 warmed requests, v0.2.44 / Inkling 0.1.83, drafting off | 432.98 | 18.042 | Pass |
| inkling-2-mini-sq-20 | A100 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2, 1280/768 token limits | 3780.732 | 79.067 | Pass |
| inkling-2-mini-sq-20 | L4 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2 | 1358.671 | 35.455 | Pass |
| inkling-2-mini-sq-20 | T4 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, drafting off, proxy disconnect | 196.154 | 9.069 | Pass |
| inkling-2-mini-sq-20 | T4-HIGHMEM | 3 warmed requests, v0.2.44 / Inkling 0.1.83, drafting off | 362.248 | 26.835 | Pass |
| inkling-2-mini-strata-iq3-s | A100 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2, proxy disconnect, 1280/768 token limits | 2283.209 | 90.606 | Pass |
| inkling-2-mini-strata-iq3-s | L4 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2 | 1288.323 | 49.031 | Pass |
| inkling-2-mini-strata-iq3-s | T4 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2, proxy disconnect | 90.04 | 29.787 | Pass |
| inkling-2-mini-strata-iq3-s | T4-HIGHMEM | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2 | 92.478 | 30.358 | Pass |
| inkling-2-mini-strata-ud-q4-k-xl | A100 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2, proxy disconnect, 1280/768 token limits | 3275.431 | 75.974 | Pass |
| inkling-2-mini-strata-ud-q4-k-xl | L4 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, DFlash2, proxy disconnect | 1192.517 | 34.893 | Pass |
| inkling-2-mini-strata-ud-q4-k-xl | T4 | 3 warmed requests, v0.2.44 / Inkling 0.1.83, drafting off, vision failed twice (SIGKILL), partial run, proxy disconnect, 1280/768 token limits | 177.26 | 8.385 | Failed |
| inkling-2-mini-strata-ud-q4-k-xl | T4-HIGHMEM | 3 warmed requests, v0.2.44 / Inkling 0.1.83, drafting off | 294.767 | 27.739 | Pass |
| inkling-2-mini-ud-q4-k-xl | A100 | 3 warmed requests, b13368, 1280/768 token limits | 1456.051 | 65.992 | Pass |
| inkling-2-mini-ud-q4-k-xl | L4 | 3 warmed requests, b13368, partial run, proxy disconnect | 1062.917 | 43.309 | Pass |
| inkling-2-mini-ud-q4-k-xl | T4 | 3 warmed requests, b13368, proxy disconnect, 1280/768 token limits | 251.302 | 16.018 | Pass |
| inkling-2-mini-ud-q4-k-xl | T4-HIGHMEM | 3 warmed requests, b13368, 1280/768 token limits | 241.203 | 25.931 | Pass |
| qwen36-35b-a3b-strata-ud-q4-k-xl | A100 | 3 warmed requests, v0.2.44 / 0.1.94, MTP, CPU vision, proxy disconnect | 6245.102 | 203.978 | Pass |
| qwen36-35b-a3b-strata-ud-q4-k-xl | T4-HIGHMEM | 3 warmed requests, v0.2.44 / 0.1.94, MTP, CPU vision, proxy disconnect | 851.75 | 63.264 | Pass |
| qwen38-27b-abl-exl3-4bpw | A100 | 3 warmed requests, 1.7.6 + TabbyAPI e3fead4, proxy disconnect | 2307.7 | 52.98 | Pass |
| qwen38-27b-abl-exl3-4bpw | L4 | 3 warmed requests, 1.7.6 + TabbyAPI e3fead4 | 829.93 | 15.702 | Pass |
| qwen38-27b-abl-q4k | A100 | 3 warmed requests, b13368 | 1248.922 | 47.77 | Pass |
| qwen38-27b-abl-q4k | L4 | 3 warmed requests, b13368 | 799.244 | 14.811 | Pass |
| qwen38-27b-abl-q4k | T4 | 1 warmed request, b13368 | 183.814 | 1.484 | Pass |
| qwen38-27b-abl-q4k | T4-HIGHMEM | 3 warmed requests, b13368 | 202.522 | 4.611 | Pass |
| qwen38-27b-exl3-4bpw | A100 | 3 warmed requests, 1.7.6 + TabbyAPI e3fead4, proxy disconnect | 3886.495 | 52.98 | Pass |
| qwen38-27b-exl3-4bpw | L4 | 3 warmed requests, 1.7.6 + TabbyAPI e3fead4 | 1122.792 | 15.625 | Pass |
| qwen38-27b-q4km | A100 | 3 warmed requests, b13368, proxy disconnect | 1260.164 | 52.014 | Pass |
| qwen38-27b-q4km | CPU | 4-token CPU diagnostic, b13368 | — | 0.023 | — |
| qwen38-27b-q4km | L4 | 3 warmed requests, b13368 | 824.656 | 15.213 | Pass |
| qwen38-27b-q4km | T4 | 1 warmed request, b13368 | 194.97 | 1.372 | Pass |
| qwen38-27b-q4km | T4-HIGHMEM | 3 warmed requests, b13368 | 211.552 | 4.269 | Pass |
| qwen38-flash-next-abl-q4k-xl | A100 | 3 warmed requests, b13368 | 84.341 | 19.558 | Pass |
| qwen38-flash-next-strata-iq2-xs | A100 | 3 warmed requests, v0.2.44 / 0.1.94, MTP, proxy disconnect | 2614.526 | 73.964 | Pass |
| qwen38-flash-next-strata-iq2-xs | T4-HIGHMEM | 3 warmed requests, v0.2.44 / 0.1.94, MTP | 706.195 | 27.155 | Pass |
| qwen38-flash-next-strata-iq3-s | A100 | 3 warmed requests, v0.2.44 / 0.1.94, MTP, proxy disconnect | 1951.626 | 60.182 | Pass |
| qwen38-flash-next-strata-iq3-s | L4 | 3 warmed requests, v0.2.44 / 0.1.94, MTP | 115.222 | 14.756 | Pass |
| qwen38-flash-next-strata-iq3-s | T4-HIGHMEM | 3 warmed requests, v0.2.44 / 0.1.94, MTP | 58.167 | 11.132 | Pass |
| qwen38-flash-next-strata-iq3-xxs | A100 | 3 warmed requests, v0.2.44 / 0.1.94, MTP, proxy disconnect | 2698.193 | 76.993 | Pass |
| qwen38-flash-next-strata-iq3-xxs | T4-HIGHMEM | 3 warmed requests, v0.2.44 / 0.1.94, MTP | 83.194 | 13.379 | Pass |
| qwen4-35b-a3b-strata-balanced | A100 | 3 warmed requests, v0.2.44 / 0.1.94, strata-q4-lite, drafting off | 5229.298 | 84.899 | Pass |
| qwen4-35b-a3b-strata-balanced | L4 | 3 warmed requests, v0.2.44 / 0.1.94, strata-q4-lite, drafting off | 2123.136 | 48.318 | Pass |
| qwen4-35b-a3b-strata-balanced | T4-HIGHMEM | 3 warmed requests, v0.2.44 / 0.1.94, strata-q4-lite, drafting off | 699.287 | 29.814 | Pass |
| qwen4-35b-a3b-strata-compact | A100 | 3 warmed requests, v0.2.44 / 0.1.94, strata-q4-lite, drafting off | 7249.096 | 140.302 | Pass |
| qwen4-35b-a3b-strata-compact | L4 | 3 warmed requests, v0.2.44 / 0.1.94, strata-q4-lite, drafting off | 2315.558 | 53.756 | Pass |
| qwen4-35b-a3b-strata-compact | T4-HIGHMEM | 3 warmed requests, v0.2.44 / 0.1.94, strata-q4-lite, drafting off, proxy disconnect | 942.554 | 35.786 | Pass |
| qwen4-35b-a3b-strata-ultra | A100 | 3 warmed requests, v0.2.44 / 0.1.94, strata-q4-lite, drafting off | 5071.385 | 77.764 | Pass |
| qwen4-35b-a3b-strata-ultra | L4 | 3 warmed requests, v0.2.44 / 0.1.94, strata-q4-lite, drafting off | 1578.548 | 35.52 | Pass |
| qwen4-35b-a3b-strata-ultra | T4-HIGHMEM | 3 warmed requests, v0.2.44 / 0.1.94, strata-q4-lite, drafting off | 647.662 | 25.154 | Pass |
| qwen4-35b-a3b-ud-q4-k-xl | A100 | 3 warmed requests, b13368, proxy disconnect | 3255.363 | 104.593 | Pass |
| qwen4-35b-a3b-ud-q4-k-xl | L4 | 3 warmed requests, b13368 | 1107.672 | 40.567 | Pass |
| qwen4-35b-a3b-ud-q4-k-xl | T4-HIGHMEM | 3 warmed requests, b13368 | 265.724 | 25.167 | Pass |

## Coverage and limitations

- Colab returned HTTP 503 for A100 80 GB and G4. A separate G4 request with high RAM
  was rejected. These are allocation failures. They give no evidence about model compatibility.
- L4 became available on retry. All eight Inkling variants ran there. Qwen4 EXL3 3.65 bpw
  needs more VRAM than L4 provides. Its performance remains unmeasured.
- Three eligible L4 results are missing. Qwen3.6 failed to fetch its vision projector.
  Flash-Next IQ2_XS was still downloading near the first L4 runtime's stop limit and
  IQ3_XXS had yet to start. Requests for a replacement L4 returned HTTP 503, including
  after the spending limit was lifted. The console retains the previous dated results.
- L4 Flash-Next IQ3_S generated at 8.83, 14.76 and 27.09 tok/s across its warm requests.
  The spread makes this median particularly sensitive to warmup.
- Flash-Next IQ3_S on T4 High RAM needed about 143 GB of free disk for setup. After the other
  models ran, only 92 GB remained. The fresh VM passed the storage check and completed the run.
- Inkling EXL3 3.10 bpw installed on T4 High RAM, then failed prefill. ExLlamaV3 1.7.6 requires
  69,632 bytes of shared memory per block for its smallest fused relative-bias tile. T4 provides
  65,536 bytes. This also applies to standard T4. The app flags both Inkling EXL3 presets there.
- The standard T4 had 12.67 GiB host RAM. Strata's Qwen4 planner required disk spill at 8K context
  for Compact, Balanced and Ultra. The adapter rejects that placement.
- Standard T4 completed all six text requests with Strata Inkling UD-Q4_K_XL. Both image
  requests ended with SIGKILL, including the retry after restart. The same model passed
  vision on llama.cpp. Strata SQ-10 also passed on T4.
- SQ-20 uses the SQv2-20 pack in this refresh. The [earlier benchmark](2026-11-23-colab-inkling-2-mini.md)
  records the original pack. DFlash2 may turn off when Strata offloads experts to host memory.
