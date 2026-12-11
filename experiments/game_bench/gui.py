"""Local Game Bench browser: tasks, prompts, runs, checks, and games.

Run with ``python -m experiments.game_bench.cli serve`` or::

    python -m experiments.game_bench.gui --results experiments/game_bench/results

The GUI is read-only. It never executes generated code server-side; games are
served as files and opened in a sandboxed iframe.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from experiments.game_bench import report as report_lib
from experiments.game_bench.suite import SuiteError, load_suite

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "results"

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hive Game Bench</title>
<style>
  :root{--bg:#08090d;--panel:#0f121b;--panel2:#141927;--line:#252d40;--ink:#eef1f7;--dim:#8b95aa;--yellow:#ffdd00;--cyan:#5eead4;--pink:#f472b6;--good:#7fe3a3;--bad:#ff6b6b}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 ui-sans-serif,system-ui,sans-serif}
  header{display:flex;justify-content:space-between;align-items:center;padding:14px 20px;border-bottom:1px solid var(--line);background:#0b0d14;position:sticky;top:0;z-index:2}
  .brand{font-weight:800;letter-spacing:.12em;font-size:13px}.brand b{color:var(--yellow)}
  main{display:grid;grid-template-columns:280px minmax(0,1fr);min-height:calc(100vh - 52px)}
  aside{border-right:1px solid var(--line);padding:14px;overflow:auto;background:#0a0c12}
  h1{font-size:20px;margin:0 0 4px} h2{font-size:13px;margin:18px 0 8px;color:var(--dim);text-transform:uppercase;letter-spacing:.1em}
  .muted{color:var(--dim);font-size:12px}
  .task,.run{border:1px solid var(--line);border-radius:9px;padding:9px 10px;margin-bottom:7px;cursor:pointer;background:var(--panel)}
  .task:hover,.run:hover{border-color:#46506a}.task.active,.run.active{border-color:var(--yellow);background:#17150b}
  .task b,.run b{display:block;font-size:12.5px}.task span,.run span{font-size:10.5px;color:var(--dim);font-family:monospace}
  .content{padding:20px 24px 60px;overflow:auto}
  .panel{border:1px solid var(--line);border-radius:12px;background:var(--panel);padding:16px;margin-bottom:16px}
  pre{white-space:pre-wrap;word-break:break-word;font:11.5px/1.6 ui-monospace,Consolas,monospace;color:#cbd3e2;max-height:420px;overflow:auto;margin:8px 0 0}
  table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line)}
  th{color:var(--dim);font-weight:500;font-size:10.5px;text-transform:uppercase;letter-spacing:.06em}
  .ok{color:var(--good)}.bad{color:var(--bad)}.tag{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:1px 7px;font-size:10px;color:var(--dim)}
  .row{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.2fr);gap:16px}
  iframe{width:960px;height:540px;border:0;display:block;background:#000;transform-origin:center}
  .stage{position:relative;aspect-ratio:16/9;overflow:hidden;border:1px solid var(--line);border-radius:9px;background:#000}
  .stage iframe{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%) scale(var(--stage-scale,1))}
  img{max-width:100%;border:1px solid var(--line);border-radius:9px}
  button{background:transparent;border:1px solid var(--line);color:var(--ink);border-radius:7px;padding:6px 10px;font:inherit;font-size:12px;cursor:pointer}
  button:hover{border-color:var(--cyan);color:var(--cyan)}
  @media(max-width:850px){main{grid-template-columns:1fr}aside{border-right:0;border-bottom:1px solid var(--line)}.row{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><div class="brand"><b>HIVE</b> / GAME BENCH</div><div class="muted" id="status">loading…</div></header>
<main>
  <aside>
    <h2>Tasks</h2><div id="tasks"></div>
    <h2>Runs</h2><div id="runs"></div>
  </aside>
  <section class="content">
    <h1 id="title">Pick a task or run</h1>
    <p class="muted" id="sub">Frozen A0/A1 tasks, deterministic checks, and local artifacts.</p>
    <div id="view"></div>
  </section>
</main>
<script>
const $ = s => document.querySelector(s);
let suite = null, runs = [], selected = null;
const esc = v => String(v == null ? "" : v).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
async function getJSON(url){ const r = await fetch(url); const d = await r.json().catch(()=>({})); if(!r.ok) throw new Error(d.detail||r.status); return d; }
function taskRow(t){
  return `<div class="task" data-task="${esc(t.id)}"><b>${esc(t.title)}</b><span>${esc(t.family)} · ${esc(t.level)} · ${esc(t.prompt_sha256.slice(0,10))}</span></div>`;
}
function runRow(r){
  const s = r.summary || {};
  return `<div class="run" data-run="${esc(r.name)}"><b>${esc(r.name)}</b><span>${esc(r.model||"?")} · ${s.passed||0}/${s.total||0} pass</span></div>`;
}
function renderSidebar(){
  $("#tasks").innerHTML = Object.values(suite.families).flatMap(f => f.tasks.map(taskRow)).join("") || '<p class="muted">no tasks</p>';
  $("#runs").innerHTML = runs.map(runRow).join("") || '<p class="muted">no runs yet</p>';
  document.querySelectorAll("[data-task]").forEach(el => el.onclick = () => openTask(el.dataset.task));
  document.querySelectorAll("[data-run]").forEach(el => el.onclick = () => openRun(el.dataset.run));
}
function findTask(id){
  for (const f of Object.values(suite.families)) for (const t of f.tasks) if (t.id === id) return t;
  return null;
}
async function openTask(id){
  selected = {kind:"task", id};
  document.querySelectorAll(".task").forEach(e => e.classList.toggle("active", e.dataset.task===id));
  document.querySelectorAll(".run").forEach(e => e.classList.remove("active"));
  const t = findTask(id); if(!t) return;
  $("#title").textContent = t.title;
  $("#sub").textContent = `${t.family} · ${t.level} · prompt ${t.prompt_sha256.slice(0,16)}…`;
  const data = await getJSON(`/api/task/${encodeURIComponent(id)}`);
  $("#view").innerHTML = `<div class="panel"><div class="row"><div><h2>Prompt</h2><pre>${esc(data.prompt)}</pre></div><div><h2>Task package</h2><table><tr><th>id</th><td>${esc(t.id)}</td></tr><tr><th>family</th><td>${esc(t.family)}</td></tr><tr><th>level</th><td>${esc(t.level)}</td></tr><tr><th>provided</th><td>${esc((t.provided||[]).join(", "))}</td></tr><tr><th>max tokens</th><td>${esc(t.max_tokens)}</td></tr><tr><th>temperature</th><td>${esc(t.temperature)}</td></tr><tr><th>prompt sha</th><td class="mono">${esc(t.prompt_sha256)}</td></tr></table></div></div></div>`;
}
async function openRun(name){
  selected = {kind:"run", id:name};
  document.querySelectorAll(".run").forEach(e => e.classList.toggle("active", e.dataset.run===name));
  document.querySelectorAll(".task").forEach(e => e.classList.remove("active"));
  const data = await getJSON(`/api/run/${encodeURIComponent(name)}`);
  $("#title").textContent = name;
  $("#sub").textContent = `${data.model || "?"} · ${data.summary?.passed || 0}/${data.summary?.total || 0} passed · ${data.started || ""}`;
  const rows = (data.tasks||[]).map(t => `<tr><td><b>${esc(t.id)}</b><div class="muted">${esc(t.family||"")} ${esc(t.level||"")}</div></td><td>${t.passed?'<span class="ok">PASS</span>':'<span class="bad">FAIL</span>'}</td><td>${esc(t.failure_category||"")}</td><td>${esc(t.score??"")}</td><td>${esc(t.usage?.completion_tokens??"")}</td><td>${esc(t.wall_s??"")}</td><td>${Object.entries(t.checks||{}).map(([k,v])=>`<span class="tag ${v?'ok':'bad'}">${esc(k)}</span>`).join(" ")}</td></tr>`).join("");
  const first = (data.tasks||[])[0];
  const gameUrl = first ? `/game/${encodeURIComponent(name)}/${encodeURIComponent(first.id)}` : "";
  const shotUrl = first ? `/artifact/${encodeURIComponent(name)}/${encodeURIComponent(first.id)}/screenshot.png` : "";
  $("#view").innerHTML = `<div class="panel"><h2>Tasks</h2><table><tr><th>task</th><th>result</th><th>failure</th><th>score</th><th>tokens</th><th>wall</th><th>checks</th></tr>${rows}</table></div>
    ${first?`<div class="panel"><h2>Artifact</h2><div class="row"><div><div class="stage"><iframe sandbox="allow-scripts" scrolling="no" data-game src="${gameUrl}" title="game"></iframe></div></div><div><img src="${shotUrl}" alt="screenshot"><p class="muted">The iframe is sandboxed; the GUI never executes generated code on the server.</p></div></div></div>`:""}
    <div class="panel"><h2>Raw report</h2><pre>${esc(JSON.stringify(data, null, 2))}</pre></div>`;
  fitStages();
}
function fitStages(){
  document.querySelectorAll(".stage").forEach(stage => {
    const frame = stage.querySelector("iframe");
    if (!frame) return;
    const scale = Math.min(1, stage.clientWidth / 960, stage.clientHeight / 540);
    frame.style.setProperty("--stage-scale", String(scale));
  });
}
window.addEventListener("resize", fitStages);
async function boot(){
  try{
    suite = await getJSON("/api/suite");
    runs = await getJSON("/api/runs");
    $("#status").textContent = `${suite.task_count} tasks · ${runs.length} runs`;
    renderSidebar();
  }catch(e){ $("#status").textContent = "error: " + e.message; }
}
boot();
</script>
</body>
</html>"""


def _safe_child(base: Path, *parts: str) -> Path:
    target = (base.joinpath(*parts)).resolve()
    root = base.resolve()
    if target != root and root not in target.parents:
        raise HTTPException(404, "artifact not found")
    return target


def create_app(results_root: Optional[Path | str] = None,
               suite_root: Optional[Path | str] = None) -> FastAPI:
    results = Path(results_root) if results_root else DEFAULT_RESULTS
    suite = load_suite(suite_root) if suite_root else load_suite()
    app = FastAPI(title="Hive Game Bench", version="2.0")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/favicon.ico")
    def favicon():
        return HTMLResponse(status_code=204)

    @app.get("/api/suite")
    def api_suite():
        return {**suite.manifest(), "errors": suite.validate()}

    @app.get("/api/tasks")
    def api_tasks():
        return {"tasks": [task.to_dict() for task in suite.tasks()]}

    @app.get("/api/task/{task_id}")
    def api_task(task_id: str):
        rows = suite.select(task_id=task_id)
        if not rows:
            raise HTTPException(404, f"no such task: {task_id}")
        task = rows[0]
        return {**task.to_dict(), "prompt": task.prompt}

    @app.get("/api/runs")
    def api_runs():
        return [report_lib.summarize(run)
                for run in report_lib.load_runs(results)]

    @app.get("/api/run/{name}")
    def api_run(name: str):
        run = report_lib.find_run(report_lib.load_runs(results), name)
        if run is None:
            raise HTTPException(404, f"no such run: {name}")
        return report_lib.summarize(run)

    @app.get("/artifact/{name}/{path:path}")
    def artifact(name: str, path: str):
        run_dir = _safe_child(results, name)
        target = _safe_child(run_dir, path)
        if not target.is_file():
            raise HTTPException(404, "artifact not found")
        return FileResponse(target)

    @app.get("/game/{name}/{task_id}")
    def game(name: str, task_id: str):
        run_dir = _safe_child(results, name)
        target = _safe_child(run_dir, task_id, "index.html")
        if not target.is_file():
            raise HTTPException(404, "game not found")
        return FileResponse(target, media_type="text/html")

    return app


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8180)
    ap.add_argument("--results", default=str(DEFAULT_RESULTS))
    args = ap.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is required for the GUI: pip install uvicorn")
        return 2
    uvicorn.run(create_app(args.results), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
