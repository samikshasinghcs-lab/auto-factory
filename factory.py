from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx


ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "factory_runs"

STATUS_VERIFIED = "VERIFIED"
STATUS_IMPLEMENTED_UNVERIFIED = "IMPLEMENTED_BUT_UNVERIFIED"
STATUS_PARTIAL = "PARTIALLY_IMPLEMENTED"
STATUS_BLOCKED = "BLOCKED"
STATUS_NOT_IMPLEMENTED = "NOT_IMPLEMENTED"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def strip_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_.-]*\s*\n", "", cleaned)
        cleaned = re.sub(r"\n```\s*$", "", cleaned).strip()
    return cleaned


def parse_json_payload(raw_text: str) -> Dict[str, Any]:
    cleaned = strip_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if not match:
        raise ValueError("Response did not contain a valid JSON object.")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Top-level JSON value must be an object.")
    return parsed


def safe_resolve_path(base_dir: Path, rel_path: str) -> Path:
    rel_clean = rel_path.strip().lstrip("/")
    if not rel_clean:
        raise ValueError("Empty relative file path is not allowed.")
    parts = Path(rel_clean).parts
    if ".." in parts:
        raise ValueError(f"Path traversal blocked: {rel_path}")
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / Path(rel_clean)).resolve()
    if resolved_target == resolved_base or resolved_base not in resolved_target.parents:
        raise ValueError(f"Target escapes workspace boundary: {rel_path}")
    return resolved_target


def write_workspace_file(project_dir: Path, rel_path: str, content: str) -> Path:
    target = safe_resolve_path(project_dir, rel_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def build_sandbox_env(work_dir: Path, include_venv_bin: Optional[Path] = None) -> Dict[str, str]:
    blocked_exact = {
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
    }
    safe_env: Dict[str, str] = {}
    for k, v in os.environ.items():
        upper = k.upper()
        if k in blocked_exact or "SECRET" in upper or "TOKEN" in upper or "API_KEY" in upper:
            continue
        safe_env[k] = v

    path_parts: List[str] = []
    if include_venv_bin and include_venv_bin.exists():
        path_parts.append(str(include_venv_bin))
    if os.environ.get("PATH"):
        path_parts.append(os.environ["PATH"])
    safe_env["PATH"] = os.pathsep.join(path_parts)
    safe_env["PYTHONDONTWRITEBYTECODE"] = "1"
    safe_env["FACTORY_SANDBOX_DIR"] = str(work_dir.resolve())
    return safe_env


def run_command(
    cmd: List[str],
    cwd: Path,
    timeout_sec: int = 60,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env if env is not None else build_sandbox_env(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            start_new_session=True,
        )
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        return proc.returncode, combined.strip()[-4000:]
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout_sec}s: {' '.join(cmd)}"
    except Exception as exc:
        return 1, f"EXEC_ERROR: {exc}"


@dataclass
class RouteAttemptResult:
    ok: bool
    content: str
    error_class: str
    detail: str


class ModelRouter:
    """Provider-independent router with error classification and quota preservation."""

    def __init__(self, state: Dict[str, Any], state_path: Path):
        self.state = state
        self.state_path = state_path
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.groq_key = os.getenv("GROQ_API_KEY", "").strip()

        gemini_models = [
            m.strip()
            for m in os.getenv("GEMINI_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite").split(",")
            if m.strip()
        ]
        groq_models = [
            m.strip()
            for m in os.getenv("GROQ_MODELS", "llama-3.3-70b-versatile,llama-3.1-8b-instant").split(",")
            if m.strip()
        ]

        targets: List[Dict[str, Any]] = []
        if self.gemini_key:
            for m in gemini_models:
                targets.append({"id": f"gemini:{m}", "provider": "gemini", "model": m})
        if self.groq_key:
            for m in groq_models:
                targets.append({"id": f"groq:{m}", "provider": "groq", "model": m})

        self.targets = targets
        router_state = self.state.setdefault(
            "router",
            {
                "calls": 0,
                "prompt_chars": 0,
                "completion_chars": 0,
                "disabled_targets": [],
                "events": [],
            },
        )
        router_state.setdefault("calls", 0)
        router_state.setdefault("prompt_chars", 0)
        router_state.setdefault("completion_chars", 0)
        router_state.setdefault("disabled_targets", [])
        router_state.setdefault("events", [])

    def classify_http_error(self, status_code: Optional[int], body: str) -> str:
        text = body.lower()
        if status_code == 429:
            if any(k in text for k in ("per day", "daily", "rpd", "quota exceeded", "billing")):
                return "DAILY_QUOTA"
            return "RATE_LIMIT"
        if status_code in (401, 403):
            return "AUTH_ERROR"
        if status_code == 404:
            return "MODEL_UNAVAILABLE"
        if status_code in (408, 425, 500, 502, 503, 504):
            return "TRANSIENT_SERVER"
        if status_code is None:
            return "NETWORK_ERROR"
        return f"HTTP_{status_code}"

    def _call_gemini(self, model: str, system_prompt: str, user_prompt: str) -> RouteAttemptResult:
        endpoint = f"[https://generativelanguage.googleapis.com/v1beta/models/](https://generativelanguage.googleapis.com/v1beta/models/){model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(endpoint, params={"key": self.gemini_key}, json=payload)
            if resp.status_code != 200:
                err_cls = self.classify_http_error(resp.status_code, resp.text[:500])
                return RouteAttemptResult(False, "", err_cls, resp.text[:250])
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return RouteAttemptResult(False, "", "EMPTY_RESPONSE", "No candidates in response")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and "text" in p)
            if not text.strip():
                return RouteAttemptResult(False, "", "EMPTY_RESPONSE", "Empty text in candidate parts")
            return RouteAttemptResult(True, text, "OK", "")
        except Exception as exc:
            err_cls = self.classify_http_error(None, str(exc))
            return RouteAttemptResult(False, "", err_cls, str(exc)[:250])

    def _call_groq(self, model: str, system_prompt: str, user_prompt: str) -> RouteAttemptResult:
        endpoint = "[https://api.groq.com/openai/v1/chat/completions](https://api.groq.com/openai/v1/chat/completions)"
        headers = {
            "Authorization": f"Bearer {self.groq_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(endpoint, headers=headers, json=payload)
            if resp.status_code != 200:
                err_cls = self.classify_http_error(resp.status_code, resp.text[:500])
                return RouteAttemptResult(False, "", err_cls, resp.text[:250])
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return RouteAttemptResult(False, "", "EMPTY_RESPONSE", "No choices in response")
            text = (choices[0].get("message") or {}).get("content") or ""
            if not text.strip():
                return RouteAttemptResult(False, "", "EMPTY_RESPONSE", "Empty message content")
            return RouteAttemptResult(True, text, "OK", "")
        except Exception as exc:
            err_cls = self.classify_http_error(None, str(exc))
            return RouteAttemptResult(False, "", err_cls, str(exc)[:250])

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        expect_json: bool = False,
        budget_checker: Optional[Any] = None,
    ) -> str:
        rstate = self.state["router"]
        disabled = set(rstate.get("disabled_targets", []))
        last_error = "No AI API keys configured (set GEMINI_API_KEY and/or GROQ_API_KEY)."

        for target in self.targets:
            tid = target["id"]
            if tid in disabled:
                continue

            current_user_prompt = user_prompt
            for retry_idx in range(2):
                if budget_checker is not None:
                    budget_checker()

                if target["provider"] == "gemini":
                    res = self._call_gemini(target["model"], system_prompt, current_user_prompt)
                else:
                    res = self._call_groq(target["model"], system_prompt, current_user_prompt)

                rstate["calls"] += 1
                rstate["prompt_chars"] += len(system_prompt) + len(current_user_prompt)
                if res.ok:
                    rstate["completion_chars"] += len(res.content)

                if res.ok and expect_json:
                    try:
                        _ = parse_json_payload(res.content)
                    except Exception as j_err:
                        res = RouteAttemptResult(False, "", "INVALID_JSON", str(j_err)[:200])

                rstate["events"].append(
                    {
                        "ts": utc_now(),
                        "target": tid,
                        "attempt": retry_idx + 1,
                        "status": res.error_class,
                        "detail": res.detail[:140],
                    }
                )
                rstate["events"] = rstate["events"][-100:]
                save_json(self.state_path, self.state)

                if res.ok:
                    return res.content

                last_error = f"{tid} -> {res.error_class}: {res.detail}"

                if res.error_class in ("DAILY_QUOTA", "AUTH_ERROR", "MODEL_UNAVAILABLE"):
                    disabled.add(tid)
                    rstate["disabled_targets"] = sorted(disabled)
                    save_json(self.state_path, self.state)
                    break
                if res.error_class == "INVALID_JSON":
                    current_user_prompt = (
                        user_prompt
                        + "\n\nSTRICT FORMAT REQUIREMENT: Output ONLY a single valid JSON object. "
                        + "Do not wrap in markdown or add prose before/after."
                    )
                    continue
                if res.error_class in ("RATE_LIMIT", "TRANSIENT_SERVER", "NETWORK_ERROR"):
                    time.sleep(2.0 * (retry_idx + 1))
                    continue
                break

        self.state["status"] = "PAUSED_QUOTA"
        self.state["pause_reason"] = last_error
        save_json(self.state_path, self.state)
        raise RuntimeError(f"QUOTA_OR_PROVIDER_EXHAUSTED: {last_error}")


class BudgetGuard:
    def __init__(self, state: Dict[str, Any], state_path: Path, max_minutes: int):
        self.state = state
        self.state_path = state_path
        self.max_seconds = max(60, max_minutes * 60)
        self.start_mono = time.monotonic()

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_mono

    def check(self) -> None:
        if self.elapsed_seconds() >= self.max_seconds:
            self.state["status"] = "PAUSED_TIME_BUDGET"
            self.state["pause_reason"] = f"Reached soft time budget ({self.max_seconds}s)."
            save_json(self.state_path, self.state)
            raise RuntimeError("TIME_BUDGET_EXCEEDED")


def plan_prototypes(
    router: ModelRouter,
    prompt: str,
    mode: str,
    count: int,
    budget: BudgetGuard,
) -> List[Dict[str, Any]]:
    sys_prompt = (
        "You are a principal software architect creating distinct, high-craft hackathon software prototypes. "
        "Never output generic 'AI chat wrapper' clones. Each prototype must have a distinct problem mechanism, "
        "data model, workflow, and UI layout."
    )
    user_prompt = f"""
Create {count} distinct software prototype specifications for this request.
User Prompt: {prompt}
Mode: {mode}

Return STRICT JSON matching this exact structure:
{{
  "prototypes": [
    {{
      "id": "proto_1",
      "name": "Product Name",
      "distinct_angle": "Concrete architectural and workflow difference from other prototypes",
      "problem_and_solution": "2-3 sentences on core mechanism and value",
      "design_architecture": {{
        "visual_language": "Palette, typography feel, spacing rhythm",
        "layout_structure": "Primary views, navigation, and interaction hierarchy",
        "required_ui_states": ["loading", "empty", "error", "success"]
      }},
      "features": [
        {{
          "id": "F1",
          "name": "Feature Name",
          "workflow": "Concrete user/API flow",
          "acceptance_criteria": ["Testable criterion 1", "Testable criterion 2"],
          "test_name": "test_f1_core_behavior"
        }}
      ],
      "dependencies": ["stdlib_or_pip_package_names"],
      "build_order": [
        "models.py",
        "app.py",
        "web/index.html",
        "tests/test_app.py",
        "README.md"
      ]
    }}
  ]
}}

Rules:
- Include 3 to 4 concrete features per prototype.
- Keep dependencies lightweight and installable via pip (prefer Python stdlib + fastapi/uvicorn or flask/sqlite3/httpx if needed; avoid heavy ML/vision packages).
- Ensure test_name is a valid snake_case pytest function name in tests/test_app.py.
"""
    raw = router.complete(sys_prompt, user_prompt, expect_json=True, budget_checker=budget.check)
    parsed = parse_json_payload(raw)
    protos = parsed.get("prototypes")
    if not isinstance(protos, list) or not protos:
        raise ValueError("Planner produced no valid prototypes.")
    return protos[:count]


def generate_module_file(
    router: ModelRouter,
    proto: Dict[str, Any],
    file_path: str,
    prior_files: Dict[str, str],
    budget: BudgetGuard,
) -> str:
    sys_prompt = (
        "You are a senior software engineer writing complete, runnable production-grade prototype files. "
        "Never use TODO, pass stubs, NotImplementedError, or hardcoded fake answers when real logic is expected. "
        "Match existing module names, function signatures, and imports in prior files. "
        "Return ONLY raw file content without markdown code fences."
    )
    prior_excerpts: Dict[str, str] = {}
    for fname, content in prior_files.items():
        prior_excerpts[fname] = content[:2500]

    user_prompt = f"""
Prototype Spec:
{json.dumps(proto, indent=2)}

Target File to Generate: {file_path}

Existing Files Already Written in Dependency Order:
{json.dumps(prior_excerpts, indent=2)}

Instructions:
- Write complete, clean, runnable code for `{file_path}`.
- If `{file_path}` is `tests/test_app.py`, import from the generated modules (`models.py`, `app.py`) and write concrete pytest functions covering each feature's `test_name` and acceptance criteria (including edge/error cases).
- Do not embed secrets or API keys.
"""
    raw = router.complete(sys_prompt, user_prompt, expect_json=False, budget_checker=budget.check)
    return strip_fences(raw)


def static_and_security_scan(project_dir: Path) -> List[str]:
    findings: List[str] = []
    secret_regexes = [
        (r"AIza[0-9A-Za-z\-_]{20,}", "Possible Google API key literal"),
        (r"gsk_[0-9A-Za-z]{20,}", "Possible Groq API key literal"),
        (r"sk-[A-Za-z0-9]{20,}", "Possible secret token literal"),
        (r"-----BEGIN (RSA |EC )?PRIVATE KEY-----", "Embedded private key"),
    ]
    stub_regexes = [
        (r"\bTODO\b", "Leftover TODO marker"),
        (r"\bFIXME\b", "Leftover FIXME marker"),
        (r"\bNotImplementedError\b", "Unimplemented NotImplementedError"),
        (r"f?[\"'](SELECT|INSERT|UPDATE|DELETE)\b[^\"']*\{", "Possible SQL string interpolation"),
    ]

    for path in sorted(project_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part in {".venv", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        if path.suffix.lower() not in {".py", ".js", ".ts", ".html", ".css", ".json", ".md", ".sql"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = str(path.relative_to(project_dir))
        for pat, desc in secret_regexes:
            if re.search(pat, text):
                findings.append(f"[SECURITY] {rel}: {desc}")
        for pat, desc in stub_regexes:
            if re.search(pat, text):
                findings.append(f"[QUALITY] {rel}: {desc}")
    return findings


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def prepare_project_venv(project_dir: Path, declared_deps: List[str], budget: BudgetGuard) -> Tuple[Path, Optional[str]]:
    venv_dir = project_dir / ".venv"
    venv_python = venv_dir / "bin" / "python"
    if not venv_python.exists():
        code, out = run_command(
            [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
            project_dir,
            timeout_sec=45,
        )
        if code != 0:
            return Path(sys.executable), f"venv creation failed ({code}): {out}"
        return Path(sys.executable), None

    req_file = project_dir / "requirements.txt"
    pkgs: List[str] = []
    if req_file.exists():
        for line in req_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            clean = line.strip()
            if clean and not clean.startswith("#") and not clean.startswith("-"):
                pkgs.append(clean)
    for d in declared_deps:
        d_cl
