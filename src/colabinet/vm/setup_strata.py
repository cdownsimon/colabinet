# Runs on the Colab VM via bg.py. Upstream owns formats and inference; this script owns parallel setup/lifecycle.
import ctypes
import hashlib
import importlib.util
import json
import os
import platform
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

E = os.environ.get
ROOT = Path(E("COLABINET_ROOT", "/content/colabinet"))
RELEASE = "464a7bde8c67caf98a65a971fa8bc9856720941c"
CHECKOUT = ROOT / f"Strata-{RELEASE[:7]}"
SOURCE = CHECKOUT / "terminal"
DATA = ROOT / "strata-data"
EVENTS = E("EVENTS", str(ROOT / "setup.jsonl"))
ENGINE_LOG = E("ENGINE_LOG", str(ROOT / "engine.log"))
REPO = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
QWEN36_REPO = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"
QWEN36_QUANT = "UD-Q4_K_XL"
QWEN36_FILE = f"Qwen3.6-35B-A3B-{QWEN36_QUANT}.gguf"
INKLING_REPO = "strata-engine/Inkling-2-Mini-Strata"
QWEN4 = "qwen4-35b-a3b"
# The v0.2.44 feed reuses different releases for each Linux CUDA 13 engine.
ENGINE_VERSION = "0.1.94"
INKLING_VERSION = "0.1.83"
RELEASE_ASSETS = "https://github.com/Niko1221/Strata/releases/download/v0.2.42"
ENGINE_URL = f"{RELEASE_ASSETS}/strata-engine-{ENGINE_VERSION}-linux-x86_64-cuda-cuda13.tar.gz"
ENGINE_SHA256 = "67a45d7d7e1c9b5e15f13ee402eae61053db774ef8bf48f707d7fbeb00120740"
QWEN4_MANIFEST_SHA256 = "c6c4f8305247f90436a0f0b42602fc28cce83ae39b1145300ccbbab438cdfc28"
ENGINE_ARCHS = {75, 80, 86, 89, 90, 120}
INKLING_SHA256 = "d2122af7192c21bc59660f2582f84bfb0232dca13b22f5d19103661e88e54e3a"
ENGINE_PACKAGE_MARKER = ".colabinet-package-sha256"
T0 = time.monotonic()
STOP_PATTERNS = ("[l]lama-server", "[t]abbyAPI/main.py", "[s]erve/server.py.*--engine strata",
                 "[/]engine/strata([ -]|$)", "[/]engine/strata-vision([ ]|$)",
                 "[/]inkling-engine/strata-inkling([ ]|$)")
EVENT_LOCK = threading.Lock()
OUTPUT_LOCK = threading.Lock()


def event(kind, **kw):
    record = {"t": round(time.monotonic() - T0, 1), "event": kind, **kw}
    line = json.dumps(record)
    with EVENT_LOCK:
        with open(EVENTS, "a") as handle:
            handle.write(line + "\n")
        print(line, flush=True)


def log_tail(count=4000):
    try:
        with open(ENGINE_LOG, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - count))
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return ""


def run(cmd, cwd=None, env=None, timeout=3600, cancel=None, label=None):
    """Stream setup output while a guard cancels the entire child process group on timeout or sibling failure."""
    prefix = f"[{label}] " if label else ""
    with OUTPUT_LOCK:
        print("+ " + prefix + " ".join(map(str, cmd)), flush=True)
    with open(ENGINE_LOG, "a") as log:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        finished, timed_out, sibling_failed = threading.Event(), threading.Event(), threading.Event()

        def guard():
            deadline = time.monotonic() + timeout
            while not finished.wait(0.2):
                if cancel is not None and cancel.is_set():
                    sibling_failed.set()
                    terminate(proc)
                    return
                if time.monotonic() >= deadline:
                    timed_out.set()
                    terminate(proc)
                    return

        watcher = threading.Thread(target=guard, name=f"guard-{label or cmd[0]}", daemon=True)
        watcher.start()
        output = ""
        try:
            for line in proc.stdout:
                output = (output + line)[-4000:]
                with OUTPUT_LOCK:
                    print(prefix + line, end="", flush=True)
                    log.write(prefix + line)
                    log.flush()
            proc.wait()
        except BaseException:
            terminate(proc)
            raise
        finally:
            finished.set()
            watcher.join()
            proc.stdout.close()
        if timed_out.is_set() or sibling_failed.is_set() or proc.returncode:
            failure = ("timed out" if timed_out.is_set() else "cancelled after another setup branch failed"
                       if sibling_failed.is_set() else f"failed: exit {proc.returncode}")
            raise RuntimeError(f"{cmd[0]} {failure}: {output[-1500:]}")
        return output


def terminate(proc):
    # The upstream engine and vision encoder inherit this session; kill the entire group even if the server exited.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            time.sleep(2)
    proc.wait()


def port_busy(port):
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", int(port))) == 0


def stop_engines(port):
    for pattern in STOP_PATTERNS:
        subprocess.run(["pkill", "-f", pattern], capture_output=True, text=True)
    time.sleep(2)
    # A closed listening socket does not mean the engine/vision children have exited.
    for pattern in STOP_PATTERNS:
        subprocess.run(["pkill", "-f", pattern, "--signal", "KILL"], capture_output=True, text=True)
    for _ in range(30):
        if not port_busy(port):
            return True
        time.sleep(1)
    return False


def checkout(release):
    if release != RELEASE:
        raise ValueError(f"unsupported Strata source: expected {RELEASE}")
    CHECKOUT.mkdir(parents=True, exist_ok=True)
    if not (CHECKOUT / ".git").is_dir():
        run(["git", "init", "-q", str(CHECKOUT)])
    head = subprocess.run(["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode or head.stdout.strip() != release:
        run(["git", "fetch", "-q", "--depth", "1", "https://github.com/Niko1221/Strata.git", release], cwd=CHECKOUT)
        run(["git", "checkout", "-q", "--detach", release], cwd=CHECKOUT)


def select_drafting(requested, choice_of, quant, gpu, args):
    if requested not in ("auto", "off", "dflash2", "mtp"):
        raise ValueError("Strata drafting must be auto, off, dflash2 or mtp")
    selected = choice_of(requested, model_name=f"qwen3.8-flash-next-{quant.lower()}",
                         family="qwen", backend="cuda", archs=[f"sm_{gpu['arch']}"],
                         vram_mib=gpu["vram_gb"] * 1024, args=args)
    if requested == "dflash2" and selected != requested:
        raise RuntimeError(f"DFlash2 is unavailable for Strata {quant} on {gpu['name']}")
    return selected


def check_hardware(upstream, quant, ctx, low_ram, choose_drafting, family="qwen"):
    """Use the pinned upstream's GPU, CPU and low-RAM policies before installing/downloading anything large."""
    gpu = upstream.gpu_info()
    if not gpu:
        raise RuntimeError("Strata requires an NVIDIA GPU; CPU sessions are unsupported")
    problem = upstream.gpu_problem(gpu)
    if problem:
        raise RuntimeError(f"Strata GPU {gpu['name']}: {problem}")
    if upstream.driver_major(gpu) < upstream.MIN_DRIVER:
        raise RuntimeError(f"Strata requires NVIDIA driver {upstream.MIN_DRIVER}+; detected {gpu['driver']}")
    cpu, avx2, _ = upstream.cpu_info()
    if not avx2:
        raise RuntimeError(f"Strata requires an AVX2 CPU; detected {cpu}")
    ram = upstream.ram_gb()
    if family == QWEN4:
        event("gpu_info", nvidia_smi=f"{gpu['name']}, {gpu['vram_gb'] * 1024:.0f}, {gpu['driver']}",
              ram_gb=round(ram, 1), low_ram=False)
        return False, gpu, "off"
    if family == "qwen36":
        model = upstream.OWN_PATH_FAMILIES[family]
        required = model["models"][quant]["ram_gb"]
        if ram < required:
            raise RuntimeError(f"Strata Qwen3.6 {quant} requires {required} GiB host RAM; detected {ram:.1f} GiB")
        warning = upstream.own_path_context_warning(model, quant, gpu["vram_gb"], ctx)
        if warning:
            raise RuntimeError(warning)
        event("gpu_info", nvidia_smi=f"{gpu['name']}, {gpu['vram_gb'] * 1024:.0f}, {gpu['driver']}",
              ram_gb=round(ram, 1), low_ram=False)
        return False, gpu, "mtp"
    drafting = choose_drafting(gpu)
    if low_ram not in ("auto", "on", "off"):
        raise ValueError("Strata low-RAM mode must be auto, on or off")
    low = low_ram == "on" or (low_ram == "auto" and upstream.low_ram_needed(quant, ram))
    if low and not upstream.low_ram_fits(quant, ram, gpu["vram_gb"], mtp=drafting != "off"):
        raise RuntimeError(f"Strata {quant} cannot fit {ram:.1f} GiB host RAM and {gpu['vram_gb']:.1f} GiB VRAM "
                           "under upstream's low-RAM policy")
    if not low and ram < upstream.MODELS[quant]["ram_gb"] - 4:
        raise RuntimeError(f"Strata {quant} requires about {upstream.MODELS[quant]['ram_gb']} GiB host RAM")
    needed = upstream.MODELS[quant]["arena_gb"] + ctx * 13 * 1056 / 1e9 + 24
    if quant in ("IQ3_XXS", "IQ3_S") and ctx > 131072 and ram < needed:
        raise RuntimeError(f"Strata host RAM guard rejects requested context {ctx} with {ram:.1f} GiB RAM; "
                           f"about {needed:.1f} GiB is required")
    event("gpu_info", nvidia_smi=f"{gpu['name']}, {gpu['vram_gb'] * 1024:.0f}, {gpu['driver']}",
          ram_gb=round(ram, 1), low_ram=low)
    return low, gpu, drafting


def prepare(env):
    """Validate the VM and install the prerequisites shared by the setup branches."""
    started = time.monotonic()
    checkout(env["STRATA_RELEASE"])
    module_spec = importlib.util.spec_from_file_location("strata_setup", SOURCE / "setup.py")
    upstream = importlib.util.module_from_spec(module_spec)
    sys.path.insert(0, str(SOURCE))
    try:
        module_spec.loader.exec_module(upstream)
        from strata_control.drafting import choice_of
    finally:
        sys.path.pop(0)
    requested = env["STRATA_DRAFTING"]
    quant = env["STRATA_QUANT"]
    args = ["--max-context", env["STRATA_CTX"], "--kv", env["STRATA_KV"],
            *json.loads(env["STRATA_EXTRA_ARGS"])]
    low_ram, gpu, drafting = check_hardware(upstream, quant, int(env["STRATA_CTX"]), env["STRATA_LOW_RAM"],
                                           lambda gpu: select_drafting(requested, choice_of, quant, gpu, args),
                                           env["STRATA_FAMILY"])
    env["STRATA_DRAFTING"] = drafting
    event("drafting_selected", requested=requested, selected=drafting)
    if env["STRATA_FAMILY"] == QWEN4:
        if not prebuilt_supported(gpu):
            raise RuntimeError("Qwen4 requires a supported Linux CUDA 13 runtime")
        # Use the same placement policy and table as setup. Never permit a disk-backed fallback.
        plan = upstream.qwen4_fit.advise(gpu["vram_gb"], upstream.ram_gb(), ctx=int(env["STRATA_CTX"]),
                                          build=quant, ple="Q4", vision=env["STRATA_VISION"] != "none",
                                          mtp=False, backend="cuda", kv="int8", on_main=True)
        if plan["mode"] == "drive" or plan["kv"] != "int8" or plan["build"] != quant:
            raise RuntimeError(f"Qwen4 {quant} cannot fit the requested KV/context without disk spill")
        event("qwen4_fit", quant=quant, mode=plan["mode"], ram_need_gib=plan["ram_need_gib"])
        # Upstream checks free disk for the tier, conversion and table before fetching.
    else:
        check_storage(upstream, env, low_ram)
    python = setup_python(env)
    event("setup_prepare_done", seconds=round(time.monotonic() - started, 1), low_ram=low_ram)
    return python, low_ram, gpu, started


def setup_python(env):
    python = SOURCE / ".venv" / "bin" / "python"
    if not python.exists():
        # Colab omits ensurepip. Upstream setup.sh accepts an already bootstrapped private venv.
        run([sys.executable, "-m", "venv", "--without-pip", str(SOURCE / ".venv")])
    pip = subprocess.run([str(python), "-m", "pip", "--version"], capture_output=True, text=True)
    if pip.returncode:
        bootstrap = ROOT / "get-pip.py"
        urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", bootstrap)
        try:
            run([str(python), str(bootstrap), "--quiet"], timeout=600)
        finally:
            bootstrap.unlink(missing_ok=True)
    run([str(python), "-u", "-c", "import setup as S; "
         "S.pip_install(S.runtime_packages(), 'python packages')"],
        cwd=SOURCE, env=env, timeout=float(env.get("INSTALL_TIMEOUT", "3600")))
    return str(python)


def dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def model_artifacts(env):
    models = DATA / "models"
    if env.get("STRATA_FAMILY") == QWEN4:
        return [models / QWEN4 / env["STRATA_FILE"]]
    if env.get("STRATA_FAMILY") == "qwen36":
        folder = models / f"qwen36-{QWEN36_QUANT}"
        files = [folder / QWEN36_FILE]
        if env["STRATA_VISION"] != "none":
            files.append(folder / "mmproj-F16.gguf")
        return files
    first = models / env["STRATA_FILE"]
    second = first.with_name(first.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))
    files = [first, second]
    if env["STRATA_VISION"] != "none":
        files.append(models / "mmproj-Qwen3.8-Flash-Next-BF16.gguf")
    return files


def finished_file(path):
    marker = path.with_name(path.name + ".done")
    return path.is_file() and path.stat().st_size > 0 and marker.is_file()


def pack_complete(quant, low_ram):
    pack = DATA / "packs" / quant.lower()
    required = [pack / "native_experts.txt", pack / "tokenizer" / "vocab.json"]
    if low_ram:
        required.append(pack / "experts.bin")
    return all(path.is_file() and path.stat().st_size > 0 for path in required)


def check_storage(upstream, env, low_ram):
    """Apply upstream's free-space policy before any parallel branch starts writing."""
    DATA.mkdir(parents=True, exist_ok=True)
    quant = env["STRATA_QUANT"]
    artifacts = model_artifacts(env)
    if env.get("STRATA_FAMILY") == "qwen36":
        pins = upstream.OWN_PATH_FAMILIES["qwen36"]["sha256"]
        needed = sum(pins[path.name][0] / 1e9 for path in artifacts
                     if not finished_file(path) or path.stat().st_size != pins[path.name][0]) + 8
    else:
        model_gb = 0 if all(finished_file(path) for path in artifacts[:2]) else upstream.MODELS[quant]["download_gb"]
        vision_gb = 1 if len(artifacts) == 3 and not finished_file(artifacts[2]) else 0
        pack_gb = upstream.MODELS[quant]["arena_gb"] + 1 if low_ram and not pack_complete(quant, True) else 0
        needed = model_gb + vision_gb + pack_gb + 8
    free = shutil.disk_usage(DATA).free / 1e9
    if free < needed:
        raise RuntimeError(
            f"Strata {quant} parallel setup needs about {needed:.0f} GB free; {free:.0f} GB is available")
    event("storage_check", free_gb=round(free, 1), needed_gb=round(needed, 1))


def prebuilt_supported(gpu, archs=ENGINE_ARCHS):
    driver = tuple(int(part) for part in gpu["driver"].split(".")[:2] if part.isdecimal())
    return (sys.platform == "linux" and platform.machine() == "x86_64"
            and int(gpu["arch"]) in archs and driver >= (580, 65))


def probe_prebuilt(engine, env, cancel):
    meta = json.loads((engine / "BUILD.json").read_text())
    if meta.get("version") != ENGINE_VERSION:
        raise RuntimeError(f"Strata package has unexpected engine version {meta.get('version')}")
    executables = [engine / "strata"]
    if env["STRATA_VISION"] != "none":
        executables.append(engine / "strata-vision")
    libs = os.pathsep.join(filter(None, (str(engine), env.get("LD_LIBRARY_PATH"))))
    probe_env = {**env, "LD_LIBRARY_PATH": libs}
    for executable in executables:
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise RuntimeError(f"Strata package is missing executable {executable.name}")
        output = run(["ldd", str(executable)], env=probe_env, timeout=30, cancel=cancel, label="engine")
        if "not found" in output:
            raise RuntimeError(f"Strata package cannot load the libraries for {executable.name}")
    output = run([str(executables[0]), "--families"], env=probe_env, timeout=30, cancel=cancel, label="engine")
    arch = "qwen35moe" if env.get("STRATA_FAMILY") == "qwen36" else "qwen4exp"
    if arch not in output.split():
        raise RuntimeError(f"Strata package does not advertise {arch} support")


def install_prebuilt(engine, env, cancel, *, url=None, sha256=None, probe=None):
    url = url or ENGINE_URL
    sha256 = sha256 or ENGINE_SHA256
    probe = probe or probe_prebuilt
    cached = engine / ENGINE_PACKAGE_MARKER
    if cached.is_file() and cached.read_text() == sha256:
        probe(engine, env, cancel)
        return True
    with tempfile.TemporaryDirectory(prefix=".engine-install-", dir=SOURCE) as folder:
        archive = Path(folder) / "engine.tar.gz"
        run(["curl", "-fL", "--silent", "--show-error", "--retry", "2", "--connect-timeout", "20",
             "--output", str(archive), url],
            timeout=min(600, float(env.get("INSTALL_TIMEOUT", "3600"))), cancel=cancel, label="engine")
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                raise RuntimeError("Strata engine archive failed SHA-256 verification")
        staged = Path(folder) / "engine"
        with tarfile.open(archive, "r:gz") as package:
            for member in package:
                if cancel.is_set():
                    raise RuntimeError("Strata package extraction cancelled")
                package.extract(member, staged, filter="data")
        probe(staged, env, cancel)
        (staged / ENGINE_PACKAGE_MARKER).write_text(sha256)
        if engine.exists():
            shutil.rmtree(engine)
        staged.rename(engine)
    return False


def build_engine(python, env, gpu, cancel):
    started = time.monotonic()
    engine = SOURCE / "engine"
    stamp = engine / "BUILD.json"
    if prebuilt_supported(gpu):
        try:
            skipped = install_prebuilt(engine, env, cancel)
            return {"seconds": round(time.monotonic() - started, 1), "skipped": skipped, "source": "prebuilt"}
        except (OSError, ValueError, RuntimeError, tarfile.TarError) as exc:
            if cancel.is_set():
                raise
            event("engine_prebuilt_fallback", reason=str(exc)[:1000])
    else:
        event("engine_prebuilt_fallback", reason=f"CUDA package does not cover {gpu['name']} driver {gpu['driver']}")
    if (engine / ENGINE_PACKAGE_MARKER).exists():
        shutil.rmtree(engine)
    before = stamp.stat().st_mtime_ns if stamp.exists() else None
    # CUDA-capable vision also runs on the CPU and can be reused when switching back to GPU vision.
    build_vision = "gpu" if env["STRATA_VISION"] == "cpu" else env["STRATA_VISION"]
    run([python, "-u", "-c", "import setup as S; "
         "S.build_engine(S.gpu_info(), " + repr(build_vision) + ", True, S.llama_override())"],
        cwd=SOURCE, env=env, timeout=float(env.get("INSTALL_TIMEOUT", "3600")), cancel=cancel, label="engine")
    after = stamp.stat().st_mtime_ns if stamp.exists() else None
    return {"seconds": round(time.monotonic() - started, 1), "skipped": before is not None and before == after,
            "source": "source"}


def probe_inkling(engine, env, cancel):
    executable = engine / "strata-inkling"
    libs = os.pathsep.join(filter(None, (str(engine), env.get("LD_LIBRARY_PATH"))))
    probe_env = {**env, "LD_LIBRARY_PATH": libs}
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise RuntimeError("Strata package is missing strata-inkling")
    linked = run(["ldd", str(executable)], env=probe_env, timeout=30, cancel=cancel, label="engine")
    if "not found" in linked:
        raise RuntimeError("Strata Inkling package has unresolved libraries")
    version = run([str(executable), "--version"], env=probe_env, timeout=30, cancel=cancel, label="engine")
    if INKLING_VERSION not in version:
        raise RuntimeError(f"Unexpected Strata Inkling engine version: {version.strip()}")


def install_inkling(env, started):
    checkout(env["STRATA_RELEASE"])
    sys.path.insert(0, str(SOURCE))
    try:
        import setup as upstream
        from strata_control import inkling_family, inkling_fit
    finally:
        sys.path.pop(0)
    quant = env["STRATA_QUANT"]
    repo = {"GSQ-RCO-IQ3_S": inkling_family.GSQ_REPO, "UD-Q4_K_XL": "unsloth/Inkling-2-Mini-GGUF"}
    if (env["STRATA_REPO"] != repo.get(quant, INKLING_REPO) or not inkling_family.is_offered(quant)
            or env["STRATA_FILE"] != inkling_family.build_file(quant)):
        raise ValueError("Strata Inkling requires a pinned Inkling 2 Mini pack")
    if (env["STRATA_KV"], env["STRATA_DRAFTING"], env["STRATA_PROJECTION"]) != ("fp16", "dflash2", "off"):
        raise ValueError("Strata Inkling uses FP16 KV and DFlash2")
    gpu = upstream.gpu_info()
    if not gpu or not prebuilt_supported(gpu, ENGINE_ARCHS - {90}):
        raise RuntimeError("Inkling requires a supported Linux x86-64 NVIDIA GPU and CUDA 13 driver")
    cpu, avx2, _ = upstream.cpu_info()
    if not avx2:
        raise RuntimeError(f"Strata requires an AVX2 CPU; detected {cpu}")
    ram = upstream.ram_gb()
    ctx = int(env["STRATA_CTX"])
    vision = env["STRATA_VISION"] != "none"
    placed = inkling_fit.place(quant, gpu["vram_gb"], ram, ctx=ctx, vision=vision,
                              backend="cuda", sm=int(gpu["arch"]), fp8_kv=False)
    if not placed.get("kv_fits", True):
        raise RuntimeError(f"Inkling {quant} at context {ctx} cannot fit FP16 KV on this GPU")
    if placed["ssd_gb"] > 0.05:
        raise RuntimeError(f"Inkling {quant} at context {ctx} would spill about {placed['ssd_gb']} GB to disk")
    event("gpu_info", nvidia_smi=f"{gpu['name']}, {gpu['vram_gb'] * 1024:.0f}, {gpu['driver']}", ram_gb=round(ram, 1))
    event("inkling_fit", quant=quant, ctx=ctx, vision=vision, **placed)
    env["STRATA_HOST_EXPERTS"] = "1" if placed["ram_gb"] > 0.05 else "0"
    python = setup_python(env)
    engine = SOURCE / "inkling-engine"
    archive = ("https://github.com/Niko1221/Strata/releases/download/v0.2.33/"
               f"strata-inkling-{INKLING_VERSION}-linux-x86_64-cuda-cuda13.tar.gz")
    skipped = install_prebuilt(engine, env, threading.Event(), url=archive, sha256=INKLING_SHA256, probe=probe_inkling)
    event("install_done", engine="strata", release=f"v0.2.44 / strata-inkling {INKLING_VERSION}",
          seconds=round(time.monotonic() - started, 1), skipped=skipped, source="prebuilt")
    path = SOURCE / f"strata-inkling-2-mini-{quant.lower()}.json"
    model_started = time.monotonic()
    # Use the pinned upstream's weight-integrity and tokenizer preparation with the checked engine.
    script = '''
import json, sys
from pathlib import Path
from types import SimpleNamespace
import setup as S
from strata_control import inkling_family as F

path, data, engine = map(Path, sys.argv[1:4])
quant, alias, ctx, vision, vram, ram = sys.argv[4:]
names = F.files_of(quant, vision == "yes", drafter=True)
folder = data / "models" / F.FAMILY
folder.mkdir(parents=True, exist_ok=True)
options = SimpleNamespace(gguf_dir=None)
cached = all(S.inkling_have(options, folder / name) for name in names)
if S.free_gb(folder) < sum(F.size_of(n) for n in names if not S.inkling_have(options, folder / n)) / 1e9 + 1:
    raise RuntimeError("Insufficient VM disk space for the Inkling model and vision pack")
files = {name: S.inkling_fetch(options, name, folder, False) for name in names}
model = files[names[0]]
exe = engine / "strata-inkling"
tok_dir = data / "packs" / F.model_key(quant) / "tokenizer"
tok = S.inkling_tokenizer_dir(options, model, folder, tok_dir, exe, False, data=data)
if not tok:
    raise RuntimeError("Strata did not provision the Inkling tokenizer")
args = ["--native", str(model), "--max-context", ctx, "--kv", "fp16",
        "--vram-experts-gb", vram, "--ram-experts-gb", ram]
if vision == "yes":
    args += ["--vision", str(files[F.VISION_FILE])]
cfg = {"exe": str(exe), "args": args, "cwd": str(S.ROOT), "tokenizer": str(tok), "model_name": alias,
       "arch": F.ARCH, "lib_dirs": [str(engine)], "drafting": F.DEFAULT_DRAFTER, "parallel": 1}
cfg.update(download_cached=cached, download_bytes=sum(p.stat().st_size for p in files.values()))
path.write_text(json.dumps(cfg))
'''
    path.unlink(missing_ok=True)
    run([python, "-u", "-c", script, str(path), str(DATA), str(engine), quant, env["STRATA_ALIAS"], str(ctx),
         "yes" if vision else "no", str(placed["vram_gb"]), str(placed["ram_gb"])], cwd=SOURCE, env=env,
        timeout=float(env.get("FINALIZE_TIMEOUT", "1800")), label="model")
    config = json.loads(path.read_text())
    event("download_done", file=env["STRATA_FILE"], gb=round(config["download_bytes"] / 1e9, 3),
          seconds=round(time.monotonic() - model_started, 1), skipped=config["download_cached"])
    return python, path, config


def prepare_model(python, env, low_ram, cancel):
    started = time.monotonic()
    artifacts = model_artifacts(env)
    initial = dir_bytes(DATA / "models")
    skipped = all(finished_file(path) for path in artifacts)
    progress_done = threading.Event()

    def progress():
        while not progress_done.wait(10):
            got = max(0, dir_bytes(DATA / "models") - initial)
            event("download", file=env["STRATA_FILE"], done_gb=round(got / 1e9, 2),
                  mb_s=round(got / max(1, time.monotonic() - started) / 1e6, 1))

    reporter = threading.Thread(target=progress, name="strata-download-progress", daemon=True)
    reporter.start()
    try:
        download = """
import os
import sys
from pathlib import Path
import setup as S

quant, models_dir, vision = sys.argv[1:]
models = Path(models_dir)
family = S.FAMILIES["qwen"]
shards = [models / quant / family["file"].format(q=quant, i=i) for i in (1, 2)]
if not shards[1].exists():
    for candidate in models.glob("*/Qwen3.8-Flash-Next-GSQ-RCO-*-00002-of-00002.gguf"):
        if candidate != shards[1] and S.done(candidate):
            try:
                shards[1].parent.mkdir(parents=True, exist_ok=True)
                os.link(candidate, shards[1])
                S.mark(shards[1])
                break
            except OSError:
                pass
for shard in shards:
    S.download(family["hf"].format(q=quant) + shard.name, shard)
try:
    S.check_shards(shards)
except BaseException:
    for shard in shards:
        shard.with_name(shard.name + ".done").unlink(missing_ok=True)
    raise
artifacts = list(shards)
if vision != "none":
    projector = models / family["mmproj"]
    S.download(family["mmproj_hf"] + projector.name, projector, "vision encoder")
    artifacts.append(projector)
for artifact in artifacts:
    if not artifact.is_file() or artifact.stat().st_size == 0 or not S.done(artifact):
        artifact.with_name(artifact.name + ".done").unlink(missing_ok=True)
        raise RuntimeError(f"incomplete model artifact: {artifact}")
"""
        run([python, "-u", "-c", download, env["STRATA_QUANT"], str(DATA / "models"),
             env["STRATA_VISION"]], cwd=SOURCE, env=env,
            timeout=float(env.get("DOWNLOAD_TIMEOUT", "7200")), cancel=cancel, label="model")
    finally:
        progress_done.set()
        reporter.join()

    quant = env["STRATA_QUANT"]
    pack = DATA / "packs" / quant.lower()
    if not pack_complete(quant, low_ram):
        temporary = pack.with_name(pack.name + ".parallel-part")
        shutil.rmtree(temporary, ignore_errors=True)
        try:
            run([python, "-u", "tools/iq_pack.py", "--gguf", str(artifacts[0]), "--out", str(temporary)],
                cwd=SOURCE, env=env, timeout=float(env.get("PACK_TIMEOUT", "3600")),
                cancel=cancel, label="model")
            if low_ram:
                run([python, "-u", "tools/iq_pack.py", "--gguf", str(artifacts[0]), "--out", str(temporary),
                    "--experts-bin"], cwd=SOURCE, env=env, timeout=float(env.get("PACK_TIMEOUT", "3600")),
                    cancel=cancel, label="model")
            required = [temporary / "native_experts.txt", temporary / "tokenizer" / "vocab.json"]
            if low_ram:
                required.append(temporary / "experts.bin")
            if any(not path.is_file() or path.stat().st_size == 0 for path in required):
                raise RuntimeError("Strata model pack did not produce every required artifact")
            shutil.rmtree(pack, ignore_errors=True)
            os.replace(temporary, pack)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    seconds = round(time.monotonic() - started, 1)
    return {"seconds": seconds, "skipped": skipped,
            "gb": round(sum(path.stat().st_size for path in artifacts[:2]) / 1e9, 2)}


def prepare_mtp(python, env, cancel):
    started = time.monotonic()
    mtp = DATA / "mtp"
    runtime = mtp / "rt"
    if (runtime / "experts.bin").is_file() and (runtime / "experts.bin").stat().st_size > 0:
        return {"seconds": 0, "skipped": True, "download_bytes": 0}
    mtp.mkdir(parents=True, exist_ok=True)
    packed = mtp / "mtp-q2_0.gguf"
    packed_part = mtp / "mtp-q2_0.gguf.parallel-part"
    runtime_part = mtp / "rt.parallel-part"
    packed_part.unlink(missing_ok=True)
    shutil.rmtree(runtime_part, ignore_errors=True)
    try:
        initial = dir_bytes(mtp / "tensors")
        run([python, "-u", "tools/mtp_fetch.py", "fetch", "--out", str(mtp)], cwd=SOURCE, env=env,
            timeout=float(env.get("MTP_TIMEOUT", "3600")), cancel=cancel, label="mtp")
        download_bytes = max(0, dir_bytes(mtp / "tensors") - initial)
        run([python, "-u", "tools/mtp_pack.py", "--src", str(mtp), "--experts", "q2_0",
             "--out", str(packed_part)], cwd=SOURCE, env=env,
            timeout=float(env.get("MTP_TIMEOUT", "3600")), cancel=cancel, label="mtp")
        run([python, "-u", "tools/mtp_rt.py", "--gguf", str(packed_part), "--out", str(runtime_part)],
            cwd=SOURCE, env=env, timeout=float(env.get("MTP_TIMEOUT", "3600")),
            cancel=cancel, label="mtp")
        experts = runtime_part / "experts.bin"
        if not experts.is_file() or experts.stat().st_size == 0:
            raise RuntimeError("Strata MTP preparation did not produce runtime experts")
        os.replace(packed_part, packed)
        shutil.rmtree(runtime, ignore_errors=True)
        os.replace(runtime_part, runtime)
    except BaseException:
        packed_part.unlink(missing_ok=True)
        shutil.rmtree(runtime_part, ignore_errors=True)
        raise
    return {"seconds": round(time.monotonic() - started, 1), "skipped": False, "download_bytes": download_bytes}


def prepare_dflash2(python, env, cancel):
    started = time.monotonic()
    # ensure() validates the pinned checkpoint and deletes its source files once packed. Count
    # new payload bytes at the transfer boundary, before the source files are removed.
    script = """
import json
import sys
from strata_control import drafting, drafting_fetch

download = drafting_fetch.transfer.download
download_bytes = 0

def record(url, path, **kwargs):
    global download_bytes
    before = path.stat().st_size if path.exists() else 0
    result = download(url, path, **kwargs)
    download_bytes += max(0, path.stat().st_size - before)
    return result

skipped = drafting.pack_ready(sys.argv[1])
drafting_fetch.transfer.download = record
drafting_fetch.ensure(sys.argv[1])
print(json.dumps({"skipped": skipped, "download_bytes": download_bytes}))
"""
    output = run([python, "-u", "-c", script, str(DATA)], cwd=SOURCE, env=env,
                 timeout=float(env.get("MTP_TIMEOUT", "3600")), cancel=cancel, label="dflash2")
    return {**json.loads(output.splitlines()[-1]), "seconds": round(time.monotonic() - started, 1)}


def parallel_setup(python, env, low_ram, gpu, install_started):
    """Run the selected cold-setup branches and cancel siblings after the first failure."""
    started = time.monotonic()
    cancel = threading.Event()
    failures = []
    failure_lock = threading.Lock()

    def execute(name, function):
        task_started = time.monotonic()
        event("setup_task_start", task=name)
        try:
            result = function()
        except BaseException as exc:
            with failure_lock:
                primary = not failures
                failures.append((name, exc))
                cancel.set()
            event("setup_task_failed", task=name, primary=primary, seconds=round(time.monotonic() - task_started, 1),
                  error=str(exc)[:1000])
            raise
        result["finished_at"] = time.monotonic()
        event("setup_task_done", task=name, seconds=result["seconds"], skipped=result.get("skipped", False))
        return result

    drafting = env["STRATA_DRAFTING"]
    tasks = {
        "engine": lambda: build_engine(python, env, gpu, cancel),
        "model": lambda: prepare_model(python, env, low_ram, cancel),
    }
    draft_task = {"mtp": prepare_mtp, "dflash2": prepare_dflash2}.get(drafting)
    if draft_task:
        tasks[drafting] = lambda: draft_task(python, env, cancel)
    event("parallel_setup_start", tasks=list(tasks), drafting=drafting)
    pool = ThreadPoolExecutor(max_workers=len(tasks), thread_name_prefix="strata-setup")
    futures = {pool.submit(execute, name, function): name for name, function in tasks.items()}
    results = {}
    try:
        for future in as_completed(futures):
            if future.exception() is None:
                results[futures[future]] = future.result()
    except BaseException:
        cancel.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if failures:
        name, exc = failures[0]
        raise RuntimeError(f"parallel Strata setup failed in {name}: {exc}") from exc
    engine, model = results["engine"], results["model"]
    event("install_done", engine="strata", release=env["STRATA_RELEASE"],
          seconds=round(engine["finished_at"] - install_started, 1), skipped=engine["skipped"], source=engine["source"])
    event("download_done", file=env["STRATA_FILE"], gb=model["gb"], seconds=model["seconds"],
          skipped=model["skipped"])
    draft = results.get(drafting, {"seconds": 0, "skipped": True, "download_bytes": 0})
    event("drafting_done", mode=drafting, seconds=draft["seconds"], skipped=draft["skipped"],
          download_bytes=draft["download_bytes"])
    event("parallel_setup_done", seconds=round(time.monotonic() - started, 1),
          branches={name: results[name]["seconds"] for name in tasks})
    return results


def argument(args, flag, default=None):
    for i in range(len(args) - 1, -1, -1):
        if args[i] == flag:
            if i + 1 == len(args):
                raise ValueError(f"missing value for {flag}")
            return args[i + 1]
    return default


def configure(config, env):
    """Check upstream choices and apply only settings upstream's CLI cannot express."""
    args = config["args"]
    qwen36 = env.get("STRATA_FAMILY") == "qwen36"
    qwen4 = env.get("STRATA_FAMILY") == QWEN4
    if int(argument(args, "--max-context", "0")) != int(env["STRATA_CTX"]):
        raise RuntimeError("Strata setup changed the requested context; refusing silently clamped configuration")
    if qwen36:
        if config.get("arch") != "qwen35moe" or "--kv" in args or argument(args, "--mtp") != "2":
            raise RuntimeError("Strata setup did not retain the Qwen3.6 loader with fixed FP32 KV and embedded MTP")
    elif "--kv" in args:
        if argument(args, "--kv") != env["STRATA_KV"]:
            raise RuntimeError("Strata setup changed the requested KV format")
    else:
        # Flash-Next setup can omit --kv at a small context.
        args += ["--kv", env["STRATA_KV"]]
    native = Path(argument(args, "--native", ""))
    if qwen4:
        folder = DATA / "models" / QWEN4
        tier = env["STRATA_QUANT"]
        if config.get("exe") != "component:strata-q4-lite" or config.get("arch") != "qwen4exp_q4_lite":
            raise RuntimeError("Strata setup selected a different Qwen4 engine")
        if (native != folder / "main" / tier.lower() / f"{tier}.gguf" or not native.is_file()
                or not (folder / env["STRATA_FILE"]).is_file()
                or argument(args, "--ple-gguf") != str(folder / "Qwen4-35B-A3B-PLE-Q4.gguf")):
            raise RuntimeError("Strata setup selected a different Qwen4 tier or lookup table")
    elif native.name != Path(env["STRATA_FILE"]).name or (qwen36 and native != model_artifacts(env)[0]):
        raise RuntimeError("Strata setup selected a different model file")
    vision = env["STRATA_VISION"]
    vision_config = config.get("vision") or {}
    if vision != "none":
        if vision_config.get("gpu") is not (vision == "gpu") or "--vision" not in args:
            raise RuntimeError(f"Strata setup did not enable the requested {vision.upper()} vision encoder")
        if qwen36 and (vision_config.get("model") != str(native)
                       or vision_config.get("mmproj") != str(model_artifacts(env)[1])):
            raise RuntimeError("Strata setup selected a different Qwen3.6 vision model or projector")
    elif vision_config or "--vision" in args:
        raise RuntimeError("Strata setup retained vision while vision was disabled")
    projection = env["STRATA_PROJECTION"] == "on"
    loaded = "--control-vector-scaled" in args
    if projection != loaded:
        raise RuntimeError("Strata setup did not honor refusal_projection on/off")
    if projection:
        layer = args.index("--control-vector-layer-range") if "--control-vector-layer-range" in args else -1
        if (layer < 0 or args[layer + 1:layer + 3] != ["4", "44"] or argument(args, "--cvec-mode") != "project"
                or argument(args, "--cvec-dir") != "per-layer"):
            raise RuntimeError("Strata setup did not use the bundled per-layer projection profile")
    if not qwen36 and not qwen4:
        # Direct PLE I/O is the safe default on low-RAM Colab machines.
        args += ["--ple-io", "direct"]
    args += json.loads(env.get("STRATA_EXTRA_ARGS", "[]"))
    drafting = env["STRATA_DRAFTING"]
    if ("--mtp" in args) != (drafting == "mtp"):
        raise RuntimeError("Strata setup did not honor the requested MTP layer setting")
    config["drafting"] = drafting
    config["mtp"] = drafting == "mtp"
    config["parallel"] = 1
    config.pop("user_args", None)
    config["model_name"] = env["STRATA_ALIAS"]
    # stderr reaches the persistent tee below, so native, vision and API logs go to engine.log AND setup.out.
    config["log"] = "/dev/stderr"
    config["host"] = "127.0.0.1"
    config["port"] = int(env["STRATA_PORT"])
    config["api_key"] = ""
    return config


def finalize_model(python, env, low_ram, engine_source):
    """Let pinned upstream prepare or verify the model and write its launch configuration."""
    started = time.monotonic()
    family = env.get("STRATA_FAMILY", "qwen")
    qwen36 = family == "qwen36"
    quant = env["STRATA_QUANT"]
    tag = f"{family}-{quant.lower()}" if qwen36 or family == QWEN4 else quant.lower()
    path = SOURCE / f"strata-{tag}.json"
    path.unlink(missing_ok=True)
    path.with_suffix(".shared-settings.json").unlink(missing_ok=True)
    mtp = env["STRATA_DRAFTING"] == "mtp"
    script = "import setup as S\n"
    if engine_source == "prebuilt":
        # The checked portable package ships its CUDA libs. Upstream's zip installer normally gets them from pip.
        script += "S.pip_cuda_libs = lambda *args: None\n"
        # Qwen3.6 upstream also probes --families while generating the config.
        libs = os.pathsep.join(filter(None, (str(SOURCE / "engine"), env.get("LD_LIBRARY_PATH"))))
        env = {**env, "LD_LIBRARY_PATH": libs}
    if not mtp:
        # v0.2.15 otherwise repairs a cached MTP layer even when --mtp off was explicit.
        script += "S.mtp_corrupt = lambda *args: False\nS.refresh_draft_vocab = lambda *args: None\n"
    script += "raise SystemExit(S.main())\n"
    engine_args = ["--build"] if engine_source == "source" else ["--prebuilt", "", "--cuda", "13"]
    flash_next = [] if qwen36 else ["--kv", env["STRATA_KV"],
                                    "--experimental-speed-projection", env["STRATA_PROJECTION"],
                                    "--low-ram", "mmap" if low_ram else "off", "--mtp", "on" if mtp else "off"]
    if family == QWEN4:
        flash_next = ["--kv", "int8", "--ple", "q4", "--mtp", "off", "--loop", "off"]
    run([python, "-u", "-c", script, "--family", family, "--model", quant,
         "--context", env["STRATA_CTX"], "--vision", env["STRATA_VISION"], *flash_next,
         "--parallel", "1", "--port", env["STRATA_PORT"],
         "--host", "127.0.0.1", "--data-dir", str(DATA), *engine_args, "--yes", "--no-start"],
        cwd=SOURCE, env=env, timeout=float(env.get("FINALIZE_TIMEOUT", "1800")), label="finalize")
    artifacts = model_artifacts(env)
    if qwen36:
        for artifact in artifacts:
            if not finished_file(artifact):
                raise RuntimeError(f"Strata Qwen3.6 setup failed to verify {artifact.name}")
    if family == "qwen" and any(not shard.is_file() for shard in artifacts[:2]):
        raise RuntimeError("Strata setup did not retain both official GGUF shards")
    config = configure(json.loads(path.read_text()), env)
    if family == QWEN4:
        # Qwen4's geometry-specific component shares the base version but has different binaries.
        engine = Path(env["STRATA_COMPONENTS_DIR"]) / "shapes/q4_lite/engine" / (
            f"{ENGINE_VERSION}-linux-x86_64-cuda-cuda13")
        manifest = engine / "engine-component.json"
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != QWEN4_MANIFEST_SHA256:
            raise RuntimeError("Unexpected Qwen4 CUDA engine manifest")
        run([python, "-c", "import sys; from pathlib import Path; from strata_control import engine_component as ec; "
             "ec.verify(ec.read_manifest(Path(sys.argv[1]), 'strata-q4-lite'), full=True)", str(engine)],
            cwd=SOURCE, env=env, timeout=90, label="engine")
        config["exe"] = str(engine / "strata")
        if config.get("vision"):
            config["vision"]["exe"] = str(engine / "strata-vision")
        config["lib_dirs"] = [str(engine)]
    elif engine_source == "prebuilt":
        engine = SOURCE / "engine"
        meta = json.loads((engine / "BUILD.json").read_text())
        if Path(config["exe"]) != engine / "strata" or meta.get("version") != ENGINE_VERSION:
            raise RuntimeError("Strata setup did not retain the checked prebuilt engine")
        config["lib_dirs"] = [str(engine)]
    path.write_text(json.dumps(config, indent=1))
    event("setup_finalize_done", seconds=round(time.monotonic() - started, 1))
    return path, config


def read_json(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as response:
        return json.loads(response.read())


def confirm_capabilities(health, models, env, metrics):
    if health.get("status") != "ok" or health.get("model") != env["STRATA_ALIAS"]:
        raise RuntimeError("Strata health did not confirm the requested model alias")
    if health.get("loaded") is False:
        raise RuntimeError("Strata health did not confirm a loaded model")
    if health.get("max_context") != int(env["STRATA_CTX"]):
        raise RuntimeError(f"Strata loaded context {health.get('max_context')} "
                           f"differs from requested {env['STRATA_CTX']}")
    model = next((m for m in models.get("data", []) if m.get("id") == env["STRATA_ALIAS"]), None)
    if (not model or model.get("status", {}).get("value") == "unloaded"
            or model.get("meta", {}).get("n_ctx") != int(env["STRATA_CTX"])):
        raise RuntimeError("Strata model metadata did not confirm the requested loaded model/context")
    wants_vision = env["STRATA_VISION"] != "none"
    images = "image" in model.get("architecture", {}).get("input_modalities", [])
    if health.get("images") is not wants_vision or images != wants_vision:
        raise RuntimeError("Strata health/model metadata did not confirm the requested vision capability")
    engine = metrics.get("engine", {})
    if env.get("STRATA_FAMILY") == "inkling":
        if (engine.get("arch"), engine.get("model"), engine.get("kv_dtype"), engine.get("drafting")) != (
                "inkling2_loop", env["STRATA_FILE"], env["STRATA_KV"], env["STRATA_DRAFTING"]):
            raise RuntimeError(f"Strata metrics did not confirm the requested Inkling pack, KV and DFlash2: {engine}")
        return {"vision": wants_vision}
    # Qwen3.6 has fixed FP32 KV and no projection. Its native READY protocol omits those metrics.
    if env.get("STRATA_FAMILY") != "qwen36":
        if engine.get("kv") != env["STRATA_KV"]:
            raise RuntimeError("Strata engine did not confirm the requested loaded KV format")
        expected = "project:4-44" if env["STRATA_PROJECTION"] == "on" else "0"
        if str(engine.get("cvec")) != expected:
            raise RuntimeError("Strata engine did not confirm the requested refusal projection profile")
    if engine.get("drafting") != env["STRATA_DRAFTING"]:
        raise RuntimeError(f"Strata loaded drafting mode {engine.get('drafting')!r}; "
                           f"expected {env['STRATA_DRAFTING']}: {engine.get('drafting_note', '')}")
    return {"vision": wants_vision}


def cached_bytes(path):
    """Measure Linux file-cache residency, not merely bytes read during warmup."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    with open(path, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        page = os.sysconf("SC_PAGE_SIZE")
        address = libc.mmap(None, size, 1, 1, handle.fileno(), 0)
        if address == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "cannot map table to check cache residency")
        try:
            vector = (ctypes.c_ubyte * ((size + page - 1) // page))()
            if libc.mincore(address, size, vector):
                raise OSError(ctypes.get_errno(), "cannot check table cache residency")
            return min(size, sum(v & 1 for v in vector) * page)
        finally:
            libc.munmap(address, size)


def warm_table(config, proc, deadline=None):
    if argument(config["args"], "--ple-io") != "ram":
        return
    path = Path(argument(config["args"], "--ple-gguf"))
    size = path.stat().st_size
    with open("/proc/meminfo") as handle:
        available = next(int(line.split()[1]) * 1024 for line in handle if line.startswith("MemAvailable:"))
    if available + cached_bytes(path) < size:
        raise RuntimeError("--ple-io ram requested but available host RAM cannot retain the PLE table after model load")
    started = time.monotonic()
    buffer = bytearray(16 * 2**20)
    total = 0
    with path.open("rb", buffering=0) as handle:
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError("Strata load timed out during PLE table warmup")
            if proc.poll() is not None:
                raise RuntimeError(f"Strata server exited with {proc.returncode} during table warmup")
            count = handle.readinto(buffer)
            if not count:
                break
            total += count
    if total != size or path.stat().st_size != size:
        raise RuntimeError("PLE table changed during warmup")
    resident = cached_bytes(path)
    event("table_warm", bytes=total, cached_bytes=resident, seconds=round(time.monotonic() - started, 1))
    if resident != size:
        raise RuntimeError(f"--ple-io ram warmup completed but only {resident}/{size} bytes remain cached")


def serve(python, path, config, env):
    started = time.monotonic()
    deadline = started + float(env.get("LOAD_TIMEOUT", "1800"))
    # tee stays alive with the server after setup exits. No daemon thread owns a pipe needed by inference.
    command = [python, "-u", "serve/server.py", "--engine", "strata", "--config", str(path),
               "--host", "127.0.0.1", "--port", env["STRATA_PORT"]]
    pipeline = shlex.join(command) + " 2>&1 | tee -a " + shlex.quote(ENGINE_LOG)
    proc = subprocess.Popen(["bash", "-o", "pipefail", "-c", pipeline], cwd=SOURCE, env=env,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Strata server exited with {proc.returncode}: {log_tail()}")
            try:
                health = read_json(env["STRATA_PORT"], "/health")
            except (OSError, ValueError):
                time.sleep(3)
                continue
            metrics = read_json(env["STRATA_PORT"], "/metrics")
            engine = metrics.get("engine", {})
            # On split placements the CUDA engine can decline DFlash2 to preserve expert residency.
            if (env.get("STRATA_FAMILY") == "inkling" and env.get("STRATA_HOST_EXPERTS") == "1"
                    and engine.get("drafting") == "off"):
                event("drafting_selected", requested=env["STRATA_DRAFTING"], selected="off",
                      reason=engine.get("drafting_note", "Host expert offload"))
                env = {**env, "STRATA_DRAFTING": "off"}
            modalities = confirm_capabilities(health, read_json(env["STRATA_PORT"], "/v1/models"), env, metrics)
            warm_table(config, proc, deadline)
            # Warmup may be lengthy; recheck the live service rather than announce a dead process.
            if proc.poll() is not None:
                raise RuntimeError(f"Strata server exited with {proc.returncode} before readiness")
            confirm_capabilities(read_json(env["STRATA_PORT"], "/health"), read_json(env["STRATA_PORT"], "/v1/models"),
                                 env, read_json(env["STRATA_PORT"], "/metrics"))
            if time.monotonic() >= deadline:
                raise RuntimeError("Strata load timed out before capability confirmation completed")
            memory = {}
            if env.get("STRATA_FAMILY") == "inkling":
                used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout.strip()
                memory = {"vram_used_mib": int(used)} if used.isdigit() else {}
            event("server_ready", seconds=round(time.monotonic() - started, 1), modalities=modalities, **memory,
                  refusal_projection=env["STRATA_PROJECTION"] == "on", cmd=" ".join(config["args"]))
            return
        raise RuntimeError(f"Strata health/load timed out after {env.get('LOAD_TIMEOUT', '1800')}s: {log_tail()}")
    except BaseException:
        terminate(proc)
        raise


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    quant = env["STRATA_QUANT"]
    family = env.setdefault("STRATA_FAMILY", "qwen")
    if family == "inkling":
        if env["STRATA_VISION"] not in ("gpu", "none"):
            raise ValueError("Inkling uses its integrated vision engine")
    elif family == QWEN4:
        if (quant not in ("Compact", "Balanced", "Ultra")
                or env["STRATA_REPO"] != "strata-engine/Qwen4-35B-A3B-Strata"
                or env["STRATA_FILE"] != f"Qwen4-35B-A3B-{quant}.strata"
                or (env["STRATA_KV"], env["STRATA_DRAFTING"], env["STRATA_PROJECTION"]) != ("int8", "off", "off")
                or env["STRATA_VISION"] not in ("gpu", "none") or json.loads(env["STRATA_EXTRA_ARGS"])):
            raise ValueError("Strata Qwen4 requires a pinned tier, int8 KV and managed options")
        env["STRATA_QWEN4_ON_MAIN"] = "1"
    elif family == "qwen36":
        if (env["STRATA_REPO"], env["STRATA_FILE"], quant) != (QWEN36_REPO, QWEN36_FILE, QWEN36_QUANT):
            raise ValueError("Strata Qwen3.6 requires the pinned UD-Q4_K_XL MTP GGUF")
        if (env["STRATA_KV"], env["STRATA_DRAFTING"], env["STRATA_LOW_RAM"], env["STRATA_PROJECTION"]) != (
                "f32", "mtp", "auto", "off") or env["STRATA_VISION"] not in ("cpu", "none"):
            raise ValueError("Strata Qwen3.6 uses fixed FP32 KV, embedded MTP, and optional CPU vision")
    else:
        if family != "qwen" or env["STRATA_REPO"] != REPO or quant not in ("IQ2_XS", "IQ3_XXS", "IQ3_S"):
            raise ValueError("Strata requires the original official repository and supported IQ quant")
        if env["STRATA_FILE"] != f"{quant}/Qwen3.8-Flash-Next-GSQ-RCO-{quant}-00001-of-00002.gguf":
            raise ValueError("Strata requires the exact official first-shard path")
    if not stop_engines(env["STRATA_PORT"]):
        raise RuntimeError(f"port {env['STRATA_PORT']} is still busy after stopping all engines")
    # Isolate upstream's persistent setup choices, and clear request auth inherited from Colab exec.
    # Upstream rejects an explicitly empty STRATA_API_KEY: remove the cleared Colab variable in the child env.
    env.pop("STRATA_API_KEY", None)
    env.pop("STRATA_PREBUILT_URL", None)
    env.pop("STRATA_INKLING_SOURCE", None)
    env.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
               XDG_CONFIG_HOME=str(ROOT / "strata-settings"))
    if family == "inkling":
        python, path, config = install_inkling(env, time.monotonic())
        serve(python, path, config, env)
        return
    python, low_ram, gpu, install_started = prepare(env)
    if family in ("qwen36", QWEN4):
        if family == QWEN4:
            env["STRATA_COMPONENTS_DIR"] = str(SOURCE / "components")
            source = "component"
        else:
            result = build_engine(python, env, gpu, threading.Event())
            source = result["source"]
            event("install_done", engine="strata", release=env["STRATA_RELEASE"],
                  seconds=round(time.monotonic() - install_started, 1), skipped=result["skipped"], source=source)
        started = time.monotonic()
        model_files = model_artifacts(env)
        skipped = all(finished_file(artifact) for artifact in model_files)
        path, config = finalize_model(python, env, low_ram, source)
        if family == QWEN4:
            event("install_done", engine="strata", release=env["STRATA_RELEASE"],
                  seconds=round(time.monotonic() - install_started, 1), skipped=False, source=source)
        event("download_done", file=env["STRATA_FILE"], gb=round(model_files[0].stat().st_size / 1e9, 2),
              seconds=round(time.monotonic() - started, 1), skipped=skipped)
        event("drafting_done", mode=env["STRATA_DRAFTING"], seconds=0, skipped=True, download_bytes=0)
    else:
        branches = parallel_setup(python, env, low_ram, gpu, install_started)
        path, config = finalize_model(python, env, low_ram, branches["engine"]["source"])
    serve(python, path, config, env)


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise RuntimeError(f"Strata setup interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        main()
    except Exception as exc:
        event("error", message=str(exc)[:1000], log_tail=log_tail())
        sys.exit(1)
