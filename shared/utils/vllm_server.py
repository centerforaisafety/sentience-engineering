"""Auto-start and manage a local vLLM OpenAI-compatible HTTP server for evaluation runs."""

from __future__ import annotations

import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import time
from typing import Optional

import requests
import yaml


def _find_free_port() -> int:
    """Find a free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _wait_for_server(url: str, timeout: float = 600, poll_interval: float = 5, process=None) -> bool:
    """Poll the vLLM health endpoint until it responds or timeout."""
    deadline = time.time() + timeout
    health_url = f"{url}/health"
    while time.time() < deadline:
        if process is not None and process.poll() is not None:
            return False
        try:
            resp = requests.get(health_url, timeout=5)
            if resp.status_code == 200:
                return True
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(poll_interval)
    return False


class VLLMServer:
    """Manages a vLLM server subprocess.

    Usage::

        server = VLLMServer(model_path, gpu_count=4)
        server.start()        # blocks until healthy
        # ... use server.url ...
        server.stop()         # or let atexit handle it

    The server is automatically killed on:
    - Normal exit (atexit)
    - SIGTERM / SIGINT
    - Context manager __exit__
    """

    def __init__(
        self,
        model_path: str,
        gpu_count: int = 1,
        port: Optional[int] = None,
        dtype: str = "bfloat16",
        host: str = "0.0.0.0",
        extra_args: Optional[list] = None,
        startup_timeout: float = 600,
        log_dir: Optional[str] = None,
        enable_prompt_embeds: bool = True,
        enable_prefix_caching: bool = False,
    ):
        self.model_path = model_path
        self.gpu_count = gpu_count
        self.port = port or _find_free_port()
        self.dtype = dtype
        self.host = host
        self.extra_args = extra_args or []
        self.startup_timeout = startup_timeout
        self.log_dir = log_dir
        self.enable_prompt_embeds = enable_prompt_embeds
        self.enable_prefix_caching = enable_prefix_caching

        self._process: Optional[subprocess.Popen] = None
        self._log_file = None
        self._pid_file: Optional[str] = None
        self._registered_atexit = False
        self._prev_sigterm = None
        self._prev_sigint = None
        self._stopping = False  # re-entrancy guard for stop()

    @property
    def url(self) -> str:
        return f"http://localhost:{self.port}"

    def start(self) -> str:
        """Start the vLLM server and block until healthy.

        Returns:
            The server URL (e.g. ``http://localhost:8042``).
        """
        if self._process is not None:
            raise RuntimeError("Server already started")

        _env = os.environ.copy()

        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            self.model_path,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--tensor-parallel-size",
            str(self.gpu_count),
            "--dtype",
            self.dtype,
            "--trust-remote-code",
            "--enforce-eager",
            # Custom all-reduce requires P2P peer access between TP GPUs; NCCL all-reduce is the portable default.
            "--disable-custom-all-reduce",
            "--limit-mm-per-prompt",
            '{"image": 0, "video": 0}',
            *self.extra_args,
        ]
        # Pass the prefix-caching flag explicitly in both directions.
        cmd.append(
            "--enable-prefix-caching"
            if self.enable_prefix_caching
            else "--no-enable-prefix-caching"
        )
        if self.enable_prompt_embeds:
            cmd.append("--enable-prompt-embeds")

        # Match the in-process engine: FlashInfer GDN prefill can hang on these adapters.
        from utils.inference import gdn_prefill_backend_kwargs

        backend = gdn_prefill_backend_kwargs().get("gdn_prefill_backend")
        if backend and "--gdn-prefill-backend" not in self.extra_args:
            cmd.extend(["--gdn-prefill-backend", backend])

        # Set up log file (default: beside the calling experiment, which the
        # dispatcher chdirs into; vllm_logs/ is gitignored)
        log_dir = self.log_dir or os.path.join(os.getcwd(), "vllm_logs")
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, f"vllm_server_port{self.port}.log")

        print(f"[VLLMServer] Starting: {' '.join(cmd)}")
        print(f"[VLLMServer] Port: {self.port}")
        print(f"[VLLMServer] Log: {self.log_path}")

        self._log_file = open(self.log_path, "w")
        self._process = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=_env,
            # Own process group so killpg() terminates server child processes without hitting the parent.
            preexec_fn=os.setpgrp,
        )

        # Write PID file for bash-level cleanup
        self._pid_file = os.path.join(log_dir, f"vllm_server_port{self.port}.pid")
        with open(self._pid_file, "w") as pf:
            pf.write(str(self._process.pid))
        print(f"[VLLMServer] PID file: {self._pid_file}")

        # Register cleanup handlers
        self._register_cleanup()

        print(
            f"[VLLMServer] Waiting for server to become healthy (timeout={self.startup_timeout}s) ..."
        )
        if not _wait_for_server(self.url, timeout=self.startup_timeout, process=self._process):
            # Server didn't start — dump output and abort
            self.stop()
            from pathlib import Path
            tail = Path(self.log_path).read_text(errors="replace")[-6000:]
            raise RuntimeError(
                f"vLLM server failed to start within {self.startup_timeout}s. "
                f"Check log: {self.log_path}\n{tail}"
            )

        print(f"[VLLMServer] Ready at {self.url}")
        return self.url

    def stop(self):
        """Kill the server process and all children."""
        if self._process is None or self._stopping:
            return
        self._stopping = True

        pid = self._process.pid
        print(f"[VLLMServer] Stopping server (pid={pid}) ...")

        try:
            # Kill the entire process group to catch child workers
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

        try:
            self._process.terminate()
            self._process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=5)
        except Exception:
            pass

        self._process = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        if self._pid_file is not None:
            try:
                os.remove(self._pid_file)
            except OSError:
                pass
            self._pid_file = None
        self._stopping = False
        print("[VLLMServer] Stopped.")

    def _register_cleanup(self):
        """Register atexit and signal handlers for cleanup."""
        if not self._registered_atexit:
            atexit.register(self.stop)
            self._registered_atexit = True

        # Wrap signal handlers to call stop() then re-raise
        def _signal_handler(signum, frame):
            self.stop()
            # Restore and re-raise
            prev = self._prev_sigterm if signum == signal.SIGTERM else self._prev_sigint
            if callable(prev):
                prev(signum, frame)
            else:
                sys.exit(128 + signum)

        self._prev_sigterm = signal.getsignal(signal.SIGTERM)
        self._prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGTERM, _signal_handler)
        signal.signal(signal.SIGINT, _signal_handler)

    def is_healthy(self, timeout: float = 5) -> bool:
        """Return True if the server responds to a health check."""
        if self._process is None:
            return False
        # Also check if the process is still alive
        if self._process.poll() is not None:
            return False
        try:
            resp = requests.get(f"{self.url}/health", timeout=timeout)
            return resp.status_code == 200
        except (requests.ConnectionError, requests.Timeout):
            return False

    def restart(self) -> str:
        """Stop the server and start a fresh one on a new port.

        Returns:
            The new server URL.
        """
        print("[VLLMServer] Restarting server ...")
        self.stop()
        # Pick a new port to avoid bind conflicts with zombie processes
        self.port = _find_free_port()
        url = self.start()
        os.environ["VLLM_URL"] = url
        return url

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False


def ensure_vllm_server(
    model_key: str,
    port: Optional[int] = None,
    startup_timeout: float = 600,
    model_path_override: Optional[str] = None,
    enable_prompt_embeds: bool = False,
    enable_prefix_caching: bool = False,
) -> VLLMServer:
    """Start a vLLM server for a model if VLLM_URL is not already set.

    Loads model config from configs/models.yaml to get the path.
    Sets ``VLLM_URL`` so HTTP-based eval harnesses pick it up.

    Args:
        model_key: Model key from models.yaml.
        port: Optional fixed port (auto-selected if None).
        startup_timeout: Max seconds to wait for server health.
        model_path_override: Serve this path instead of the one in models.yaml.
        enable_prompt_embeds: Whether to start with ``--enable-prompt-embeds``
            (off by default; this repo has no soft-prompt injection).
        enable_prefix_caching: Whether to enable vLLM prefix caching (APC).

    Returns:
        VLLMServer instance (caller should keep a reference to prevent GC).
        Call ``.stop()`` when done, or rely on atexit.
    """
    from utils.model_utils import get_model_config, effective_max_model_len
    from utils.gpu import effective_tp

    model_config = get_model_config(model_key)

    model_path = model_path_override or model_config["path"]
    # VLLM_TENSOR_PARALLEL_SIZE when the dispatcher set it, else the visible count as before
    gpu_count = effective_tp()

    # `vllm serve` takes flags where the in-process loaders take kwargs, so the registry's
    # vllm_kwargs is translated here rather than read directly. This is the whole of a key's
    # engine config on this path: vllm_extra_args below is the older spelling and no key in
    # either registry file uses it, so without this translation a served model takes none of its
    # registry settings and falls back to whatever its weights declare.
    extra_args = list(model_config.get("vllm_extra_args", []))
    if "--chat-template" not in extra_args:
        from utils.chat_template import resolve_chat_template_path
        tpl = resolve_chat_template_path(cfg=model_config, model_path=model_path)
        if tpl is not None:
            extra_args += ["--chat-template", str(tpl)]
    max_model_len, source = effective_max_model_len(model_config)
    print(f"[VLLMServer] max_model_len={max_model_len} ({source})")
    for key, value in (model_config.get("vllm_kwargs") or {}).items():
        if key == "max_model_len":
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                extra_args.append(flag)
        else:
            extra_args += [flag, json.dumps(value) if isinstance(value,(dict,list)) else str(value)]
    # one --max-model-len reaches vLLM, whatever vllm_extra_args asked for
    cleaned, skip = [], False
    for a in extra_args:
        if skip:
            skip = False
            continue
        if a == "--max-model-len":
            skip = True
            continue
        cleaned.append(a)
    extra_args = cleaned + ["--max-model-len", str(max_model_len)]

    dtype = model_config.get("dtype", "bfloat16")
    from utils.lora import lora_plan

    plan = None if model_path_override else lora_plan(model_key)
    if plan is not None:
        print(
            f"[VLLMServer] LoRA: {plan.name} -> {plan.path} (r={plan.declared_r}, "
            f"alpha_baked={plan.alpha})"
        )
        extra_args = extra_args + plan.server_args

    server = VLLMServer(
        model_path=model_path,
        gpu_count=gpu_count,
        port=port,
        dtype=dtype,
        startup_timeout=model_config.get("vllm_startup_timeout", startup_timeout),
        extra_args=extra_args or None,
        enable_prompt_embeds=enable_prompt_embeds,
        enable_prefix_caching=enable_prefix_caching,
    )
    server.start()

    os.environ["VLLM_URL"] = server.url
    return server
