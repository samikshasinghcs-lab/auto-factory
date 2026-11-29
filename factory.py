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
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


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
    if not rel_clean or ".." in Path(rel_clean).parts:
        raise ValueError(f"Unsafe or empty path blocked: {rel_path}")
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


def build_sandbox_env(work_dir: Path) -> Dict[str, str]:
    blocked = {"GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "GITHUB_TOKEN", "GH_TOKEN"}
    safe_env = {
        k: v
        for k, v in os.environ.items()
        if k not in blocked and not any(s in k.upper() for s in ("SECRET", "TOKEN", "API_KEY"))
    }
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
    def __init__(self, state: Dict[str, Any], state_path: Path):
        self.state = state
        self.state_path = state_path
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.groq_key = os.getenv("GROQ_API_KEY", "").strip()

        gemini_models = [
            m.strip()
            for m in os.getenv("GEMINI_MODELS", "gemini-3.8-flash,gemini-3.5-flash-lite").split(",")
            if m.strip()
        ]
        groq_models = [
            m.strip()
            for m in os.getenv("GROQ_MODELS", "llama-3.3-70b-versatile,llama-3.1-8b-instant").split(",")
            if m.strip()
        ]

        self.targets: List[Dict[str, str]] = []
        if self.gemini_key:
            self.targets.extend({"id": f"gemini:{m}", "provider": "gemini", "model": m} for m in gemini_models)
        if self.groq_key:
            self.targets.extend({"id": f"groq:{m}", "provider": "groq", "model": m} for m in groq_models)

        rstate = self.state.setdefault(
            "router",
            {"calls": 0, "prompt_chars": 0, "completion_chars": 0, "disabled_targets": [], "events": []},
        )
        for key, default_val in [("calls", 0), ("prompt_chars", 0), ("completion_chars", 0), ("disabled_targets", []), ("events", [])]:
            rstate.setdefault(key, default_val)

    def classify_http_error(self, status_code: Optional[int], body: str) -> str:
        text = body.lower()
        if status_code == 429:
            return "DAILY_QUOTA" if any(k in text for k in ("per day", "daily", "rpd", "quota exceeded", "billing")) else "RATE_LIMIT"
        if status_code in (401, 403):
            return "AUTH_ERROR"
        if status_code == 404:
            return "MODEL_UNAVAILABLE"
        if status_code in (408, 425, 500, 502, 503, 504):
            return "TRANSIENT_SERVER"
        return "NETWORK_ERROR" if status_code is None else f"HTTP_{status_code}"

    def _call_gemini(self, model: str, system_prompt: str, user_prompt: str) -> RouteAttemptResult:
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(endpoint, params={"key": self.gemini_key}, json=payload)
            if resp.status_code != 200:
                return RouteAttemptResult(False, "", self.classify_http_error(resp.status_code, resp.text[:500]), resp.text[:250])
            candidates = resp.json().get("candidates") or []
            if not candidates:
                return RouteAttemptResult(False, "", "EMPTY_RESPONSE", "No candidates in response")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and "text" in p)
            return RouteAttemptResult(True, text, "OK", "") if text.strip() else RouteAttemptResult(False, "", "EMPTY_RESPONSE", "Empty text")
        except Exception as exc:
            return RouteAttemptResult(False, "", self.classify_http_error(None, str(exc)), str(exc)[:250])

    def _call_groq(self, model: str, system_prompt: str, user_prompt: str) -> RouteAttemptResult:
        endpoint = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.groq_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(endpoint, headers=headers, json=payload)
            if resp.status_code != 200:
                return RouteAttemptResult(False, "", self.classify_http_error(resp.status_code, resp.text[:500]), resp.text[:250])
            choices = resp.json().get("choices") or []
            if not choices:
                return RouteAttemptResult(False, "", "EMPTY_RESPONSE", "No choices in response")
            text = (choices[0].get("message") or {}).get("content") or ""
            return RouteAttemptResult(True, text, "OK", "") if text.strip() else RouteAttemptResult(False, "", "EMPTY_RESPONSE", "Empty text")
        except Exception as exc:
            return RouteAttemptResult(False, "", self.classify_http_error(None, str(exc)), str(exc)[:250])

    def complete(self, system_prompt: str, user_prompt: str, expect_json: bool = False, budget_checker: Optional[Any] = None) -> str:
        rstate = self.state["router"]
        disabled = set(rstate.get("disabled_targets", []))
        last_error = "No AI API keys configured (set GEMINI_API_KEY and/or GROQ_API_KEY)."

        for target in self.targets:
            tid = target["id"]
            if tid in disabled:
                continue
            current_prompt = user_prompt
            for retry_idx in range(2):
                if budget_checker is not None:
                    budget_checker()
                res = (
                    self._call_gemini(target["model"], system_prompt, current_prompt)
                    if target["provider"] == "gemini"
                    else self._call_groq(target["model"], system_prompt, current_prompt)
                )
                rstate["calls"] += 1
                rstate["prompt_chars"] += len(system_prompt) + len(current_prompt)
                if res.ok:
                    rstate["completion_chars"] += len(res.content)
                if res.ok and expect_json:
                    try:
                        _ = parse_json_payload(res.content)
                    except Exception as j_err:
                        res = RouteAttemptResult(False, "", "INVALID_JSON", str(j_err)[:200])

                rstate["events"].append({"ts": utc_now(), "target": tid, "attempt": retry_idx + 1, "status": res.error_class, "detail": res.detail[:140]})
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
                    current_prompt = user_prompt + "\n\nCRITICAL: Output ONLY a single valid JSON object without markdown fences."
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

    def check(self) -> None:
        if (time.monotonic() - self.start_mono) >= self.max_seconds:
            self.state["status"] = "PAUSED_TIME_BUDGET"
            self.state["pause_reason"] = f"Reached soft time budget ({self.max_seconds}s)."
            save_json(self.state_path, self.state)
            raise RuntimeError("TIME_BUDGET_EXCEEDED")


def plan_prototypes(router: ModelRouter, prompt: str, mode: str, count: int, budget: BudgetGuard) -> List[Dict[str, Any]]:
    sys_prompt = (
        "You are a principal software architect creating distinct hackathon software prototypes. "
        "Never output generic 'AI chat wrapper' clones. Each prototype must have a distinct mechanism, data model, workflow, and UI."
    )
    user_prompt = f"""
Create {count} distinct software prototype specifications for this request.
User Prompt: {prompt}
Mode: {mode}

Return STRICT JSON:
{{
  "prototypes": [
    {{
      "id": "proto_1",
      "name": "Product Name",
      "distinct_angle": "Architectural and workflow difference from other prototypes",
      "problem_and_solution": "2-3 sentences on core mechanism and value",
      "design_architecture": {{
        "visual_language": "Palette, typography, spacing",
        "layout_structure": "Primary views and interaction hierarchy",
        "required_ui_states": ["loading", "empty", "error", "success"]
      }},
      "features": [
        {{
          "id": "F1",
          "name": "Feature Name",
          "workflow": "User/API flow",
          "acceptance_criteria": ["Criterion 1", "Criterion 2"],
          "test_name": "test_f1_core_behavior"
        }}
      ],
      "dependencies": ["stdlib_or_pip_package_names"],
      "build_order": ["models.py", "app.py", "web/index.html", "tests/test_app.py", "README.md"]
    }}
  ]
}}
Rules: 3-4 concrete features per prototype; lightweight pip/stdlib dependencies; valid snake_case pytest function names.
"""
    parsed = parse_json_payload(router.complete(sys_prompt, user_prompt, expect_json=True, budget_checker=budget.check))
    protos = parsed.get("prototypes")
    if not isinstance(protos, list) or not protos:
        raise ValueError("Planner produced no valid prototypes.")
    return protos[:count]


def generate_module_file(router: ModelRouter, proto: Dict[str, Any], file_path: str, prior_files: Dict[str, str], budget: BudgetGuard) -> str:
    sys_prompt = (
        "You are a senior software engineer writing complete, runnable prototype files. "
        "Never use TODO, pass stubs, NotImplementedError, or hardcoded fake answers. "
        "Match existing module names and signatures in prior files. Return ONLY raw file content without markdown fences."
    )
    prior_excerpts = {k: v[:2500] for k, v in prior_files.items()}
    user_prompt = f"""
Prototype Spec:
{json.dumps(proto, indent=2)}

Target File to Generate: {file_path}

Existing Files Already Written:
{json.dumps(prior_excerpts, indent=2)}

Write complete, runnable code for `{file_path}`. If `{file_path}` is `tests/test_app.py`, write pytest functions covering each feature's `test_name` and acceptance criteria. Do not embed secrets.
"""
    return strip_fences(router.complete(sys_prompt, user_prompt, expect_json=False, budget_checker=budget.check))


def static_and_security_scan(project_dir: Path) -> List[str]:
    findings: List[str] = []
    secrets = [(r"AIza[0-9A-Za-z\-_]{20,}", "Google API key"), (r"gsk_[0-9A-Za-z]{20,}", "Groq API key"), (r"sk-[A-Za-z0-9]{20,}", "Secret token")]
    stubs = [(r"\bTODO\b", "TODO marker"), (r"\bFIXME\b", "FIXME marker"), (r"\bNotImplementedError\b", "NotImplementedError"), (r"f?[\"'](SELECT|INSERT|UPDATE|DELETE)\b[^\"']*\{", "SQL string interpolation")]
    for path in sorted(project_dir.rglob("*")):
        if not path.is_file() or any(p in {".venv", "__pycache__", ".pytest_cache"} for p in path.parts):
            continue
        if path.suffix.lower() not in {".py", ".js", ".ts", ".html", ".css", ".json", ".md", ".sql"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = str(path.relative_to(project_dir))
        findings.extend(f"[SECURITY] {rel}: {desc}" for pat, desc in secrets if re.search(pat, text))
        findings.extend(f"[QUALITY] {rel}: {desc}" for pat, desc in stubs if re.search(pat, text))
    return findings


def install_project_deps(project_dir: Path, declared_deps: List[str], budget: BudgetGuard) -> Optional[str]:
    pkgs: List[str] = []
    req_file = project_dir / "requirements.txt"
    if req_file.exists():
        pkgs.extend(ln.strip() for ln in req_file.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.strip().startswith(("#", "-")))
    for d in declared_deps:
        clean = d.strip()
        if clean and clean.lower() not in {"stdlib", "python", "sqlite3"} and clean not in pkgs:
            pkgs.append(clean)
    if not pkgs:
        return None
    budget.check()
    code, out = run_command([sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *pkgs[:12]], project_dir, timeout_sec=120)
    return None if code == 0 else f"pip install failed ({code}): {out}"


def smoke_test_app(project_dir: Path, env: Dict[str, str]) -> Tuple[bool, str]:
    app_file = project_dir / "app.py"
    if not app_file.exists():
        return True, "No app.py found; skipped HTTP server smoke test."
    app_text = app_file.read_text(encoding="utf-8", errors="ignore")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    if "FastAPI" in app_text or "uvicorn" in app_text:
        cmd = [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(port)]
    elif "Flask" in app_text:
        cmd = [sys.executable, "-c", f"import app; app.app.run(host='127.0.0.1', port={port})"]
    else:
        code, out = run_command([sys.executable, "app.py"], project_dir, timeout_sec=10, env=env)
        return code == 0, f"Direct app.py run exit={code}\n{out}"

    proc = subprocess.Popen(cmd, cwd=str(project_dir), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        url = f"http://127.0.0.1:{port}/"
        last_err = ""
        for _ in range(15):
            if proc.poll() is not None:
                _, err_out = proc.communicate(timeout=5)
                return False, f"Server exited early (code={proc.returncode}): {err_out[-1500:]}"
            try:
                with urllib.request.urlopen(url, timeout=1.5) as resp:
                    if 200 <= resp.status < 500:
                        return True, f"Smoke HTTP check passed on {url} (status={resp.status})."
            except Exception as exc:
                last_err = str(exc)
                time.sleep(0.4)
        return False, f"Server did not respond on {url} ({last_err})."
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()


def verify_prototype(project_dir: Path, proto: Dict[str, Any], budget: BudgetGuard) -> Tuple[bool, str, List[Dict[str, Any]]]:
    logs: List[str] = []
    overall_ok = True

    dep_err = install_project_deps(project_dir, proto.get("dependencies", []), budget)
    logs.append(f"[dependencies]\n{dep_err}" if dep_err else "[dependencies]\nEnvironment ready.")
    if dep_err:
        overall_ok = False

    py_files = [str(p.relative_to(project_dir)) for p in sorted(project_dir.rglob("*.py")) if ".venv" not in p.parts]
    if py_files:
        code, out = run_command([sys.executable, "-m", "py_compile", *py_files], project_dir, timeout_sec=30)
        logs.append(f"[py_compile exit={code}]\n{out}")
        if code != 0:
            overall_ok = False
    else:
        logs.append("[py_compile]\nNo Python files found.")
        overall_ok = False

    sandbox_env = build_sandbox_env(project_dir)
    test_output = ""
    tests_passed = False
    if list(project_dir.rglob("test_*.py")):
        code, out = run_command([sys.executable, "-m", "pytest", "-v"], project_dir, timeout_sec=75, env=sandbox_env)
        test_output = out
        tests_passed = code == 0
        logs.append(f"[pytest exit={code}]\n{out}")
        if not tests_passed:
            overall_ok = False
    else:
        logs.append("[pytest]\nNo test_*.py files found.")
        overall_ok = False

    smoke_ok, smoke_log = smoke_test_app(project_dir, sandbox_env)
    logs.append(f"[smoke_test ok={smoke_ok}]\n{smoke_log}")
    if not smoke_ok:
        overall_ok = False

    audit_issues = static_and_security_scan(project_dir)
    logs.append("[static_and_security]\n" + ("\n".join(audit_issues) if audit_issues else "Passed static and security checks."))
    if audit_issues:
        overall_ok = False

    feature_records: List[Dict[str, Any]] = []
    for feat in proto.get("features", []):
        tname = feat.get("test_name", "")
        matched = bool(tname and tname in test_output and "FAILED" not in test_output)
        if overall_ok and (tests_passed or matched):
            f_status, ev = STATUS_VERIFIED, f"Verified via suite ({tname or 'project tests'})."
        elif tests_passed and not audit_issues:
            f_status, ev = STATUS_IMPLEMENTED_UNVERIFIED, f"Suite ran, but '{tname}' was not explicitly confirmed."
        else:
            f_status, ev = STATUS_PARTIAL, "Verification checks did not all pass yet."
        feature_records.append({"id": feat.get("id", "F?"), "name": feat.get("name", "Feature"), "test_name": tname, "status": f_status, "evidence": ev})

    return overall_ok, "\n\n".join(logs), feature_records


def critic_and_repair_cycle(router: ModelRouter, proto: Dict[str, Any], project_dir: Path, verification_log: str, budget: BudgetGuard) -> None:
    file_map = {
        str(p.relative_to(project_dir)): p.read_text(encoding="utf-8", errors="ignore")[:3000]
        for p in sorted(project_dir.rglob("*"))
        if p.is_file() and not any(part in {".venv", "__pycache__", ".pytest_cache"} for part in p.parts)
        and p.suffix.lower() in {".py", ".js", ".ts", ".html", ".css", ".json", ".md", ".txt"}
    }
    sys_prompt = "You are an independent software critic and repair engineer. Return STRICT JSON with complete updated contents for files that must change."
    user_prompt = f"Prototype Spec:\n{json.dumps(proto, indent=2)}\n\nVerification Log:\n{verification_log}\n\nFiles:\n{json.dumps(file_map, indent=2)}\n\nReturn JSON: {{\"critique_summary\": \"...\", \"file_updates\": {{\"path.py\": \"COMPLETE updated file\"}}}}"
    parsed = parse_json_payload(router.complete(sys_prompt, user_prompt, expect_json=True, budget_checker=budget.check))
    updates = parsed.get("file_updates") or {}
    if isinstance(updates, dict):
        for rel_path, content in updates.items():
            if isinstance(content, str) and content.strip():
                write_workspace_file(project_dir, rel_path, strip_fences(content))


def write_reports(run_dir: Path, project_dir: Path, proto: Dict[str, Any], state: Dict[str, Any], verified: bool, repairs_used: int, max_repairs: int, feature_records: List[Dict[str, Any]], evidence: str) -> None:
    proj_status = STATUS_VERIFIED if verified else (STATUS_BLOCKED if repairs_used >= max_repairs else STATUS_PARTIAL)
    rows = "\n".join(f"| {r['id']} | {r['name']} | `{r['status']}` | `{r['test_name']}` | {r['evidence']} |" for r in feature_records)
    (project_dir / "REPORT.md").write_text(
        f"# Prototype Report: {proto.get('name', 'Prototype')}\n\n- **Project Status:** `{proj_status}`\n- **Deployment Status:** `LOCAL / REPOSITORY DELIVERY`\n- **Distinct Angle:** {proto.get('distinct_angle', 'N/A')}\n- **Repair Cycles Used:** `{repairs_used}` / `{max_repairs}`\n\n## Overview\n{proto.get('problem_and_solution', '')}\n\n## Per-Feature Verification\n| ID | Feature | Status | Test Name | Evidence |\n| --- | --- | --- | --- | --- |\n{rows}\n\n## Verification Log\n```text\n{evidence}\n```\n",
        encoding="utf-8",
    )
    summary_lines = [
        f"## Run `{state.get('run_id')}` — Status: `{state.get('status')}`",
        f"- **Prompt:** {state.get('prompt')}",
        "",
        "| Prototype | Status | Repairs | Report |",
        "| --- | --- | --- | --- |",
    ]
    for item in state.get("prototypes", []):
        spec = item.get("spec", {})
        summary_lines.append(f"| {spec.get('name', item.get('proto_id'))} | `{item.get('status')}` | {item.get('repairs_used', 0)} | `{item.get('folder_name', '')}/REPORT.md` |")
    (run_dir / "SUMMARY.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def run_factory() -> int:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    prompt = os.getenv("FACTORY_PROMPT", "").strip()
    mode = os.getenv("FACTORY_MODE", "multi_prototype").strip()
    count = max(1, min(3, int(os.getenv("FACTORY_COUNT", "2") or "2")))
    max_repairs = max(0, min(4, int(os.getenv("FACTORY_MAX_REPAIRS", "3") or "3")))
    max_minutes = max(5, min(22, int(os.getenv("FACTORY_MAX_MINUTES", "18") or "18")))
    requested_run_id = os.getenv("FACTORY_RUN_ID", "").strip()

    if requested_run_id:
        run_id = requested_run_id
        run_dir = RUNS_DIR / run_id
        state_path = run_dir / "state.json"
        if not state_path.exists():
            print(f"ERROR: Requested FACTORY_RUN_ID '{run_id}' does not have state.json.")
            return 2
        state = load_json(state_path, {})
    else:
        if not prompt:
            print("ERROR: FACTORY_PROMPT is required for a new run.")
            return 2
        digest = hashlib.sha256(f"{prompt}:{mode}:{count}:{utc_now()}".encode()).hexdigest()[:8]
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{digest}"
        run_dir = RUNS_DIR / run_id
        state_path = run_dir / "state.json"
        state = {"run_id": run_id, "created_at": utc_now(), "status": "running", "prompt": prompt, "mode": mode, "count": count, "max_repairs": max_repairs, "prototypes": []}

    print(f"Starting run_id={run_id} mode={state.get('mode')} count={count}")
    state["status"] = "running"
    state["updated_at"] = utc_now()
    save_json(state_path, state)

    router = ModelRouter(state, state_path)
    budget = BudgetGuard(state, state_path, max_minutes=max_minutes)

    try:
        budget.check()
        if not state.get("prototypes"):
            planned = plan_prototypes(router, state["prompt"], state["mode"], count, budget)
            state["prototypes"] = [
                {"proto_id": p.get("id", f"proto_{i + 1}"), "folder_name": f"{i + 1}_{p.get('id', f'proto_{i + 1}')}", "spec": p, "status": STATUS_NOT_IMPLEMENTED, "repairs_used": 0, "features": [], "last_evidence": ""}
                for i, p in enumerate(planned)
            ]
            save_json(state_path, state)

        for item in state["prototypes"]:
            budget.check()
            if item.get("status") == STATUS_VERIFIED:
                continue
            proto = item["spec"]
            project_dir = run_dir / (item.get("folder_name") or proto.get("id", "proto"))
            project_dir.mkdir(parents=True, exist_ok=True)

            build_order = proto.get("build_order") or ["models.py", "app.py", "web/index.html", "tests/test_app.py", "README.md"]
            completed_files: List[str] = list(item.get("completed_files") or [])
            written_contents = {
                rel: safe_resolve_path(project_dir, rel).read_text(encoding="utf-8", errors="ignore")
                for rel in completed_files
                if safe_resolve_path(project_dir, rel).exists()
            }

            for rel_file in build_order:
                budget.check()
                if rel_file in completed_files and safe_resolve_path(project_dir, rel_file).exists():
                    continue
                item["status"] = "BUILDING"
                save_json(state_path, state)
                code_text = generate_module_file(router, proto, rel_file, written_contents, budget)
                write_workspace_file(project_dir, rel_file, code_text)
                written_contents[rel_file] = code_text
                completed_files.append(rel_file)
                item["completed_files"] = completed_files
                save_json(state_path, state)

            item["status"] = "VERIFYING"
            save_json(state_path, state)
            verified, evidence, feat_records = verify_prototype(project_dir, proto, budget)
            repairs_used = int(item.get("repairs_used", 0))

            while not verified and repairs_used < max_repairs:
                budget.check()
                repairs_used += 1
                item["repairs_used"] = repairs_used
                item["status"] = "REPAIRING"
                save_json(state_path, state)
                critic_and_repair_cycle(router, proto, project_dir, evidence, budget)
                verified, evidence, feat_records = verify_prototype(project_dir, proto, budget)

            item["features"] = feat_records
            item["last_evidence"] = evidence
            item["status"] = STATUS_VERIFIED if verified else (STATUS_BLOCKED if repairs_used >= max_repairs else STATUS_PARTIAL)
            save_json(state_path, state)
            write_reports(run_dir, project_dir, proto, state, verified, repairs_used, max_repairs, feat_records, evidence)

        all_verified = all(p.get("status") == STATUS_VERIFIED for p in state.get("prototypes", []))
        state["status"] = "COMPLETED_VERIFIED" if all_verified else "COMPLETED_WITH_GAPS"
        state["completed_at"] = utc_now()
        save_json(state_path, state)
        print(f"Finished run_id={run_id} status={state['status']}")
        return 0
    except RuntimeError as exc:
        msg = str(exc)
        if "QUOTA_OR_PROVIDER_EXHAUSTED" in msg or "TIME_BUDGET_EXCEEDED" in msg:
            print(f"Checkpointed cleanly: {msg}")
            return 0
        state["status"] = "FAILED"
        state["last_error"] = msg
        save_json(state_path, state)
        print(f"ERROR: {msg}")
        return 1


if __name__ == "__main__":
    sys.exit(run_factory())
