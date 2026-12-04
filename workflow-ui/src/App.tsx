import { useEffect, useRef, useState } from "react";
import { fetchJson } from "./api";
import { useRun } from "./store";
import { ArchGraph } from "./views/ArchGraph";
import { HldGraph } from "./views/HldGraph";
import { Timeline } from "./views/Timeline";
import type { XY } from "./views/FlowView";

interface RunRow { run_id: string; stream: string; status: string; started_at: string; ms: number | null; llm_calls: number }
type Tab = "hld" | "arch" | "timeline";
const TABS: [Tab, string][] = [["hld", "HLD"], ["arch", "Kiến trúc"], ["timeline", "Timeline"]];
const q = new URLSearchParams(location.search);

const Json = ({ v }: { v: unknown }) => <pre>{v === undefined ? "-" : JSON.stringify(v, null, 2)}</pre>;

export function App() {
  const [users, setUsers] = useState<{ id: number }[]>([]);
  const [user, setUser] = useState<number | null>(q.get("user") ? Number(q.get("user")) : null);
  const [runs, setRuns] = useState<RunRow[]>([]);
  const [runId, setRunId] = useState<string | null>(q.get("run"));
  const [tab, setTab] = useState<Tab>("arch");
  const [sel, setSel] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const { graph, detail, error } = useRun(runId);
  const dragged = useRef<{ hld: Record<string, XY>; arch: Record<string, XY> }>({ hld: {}, arch: {} });

  useEffect(() => {
    fetchJson("/api/users").then(u => { setUsers(u); setUser(c => c ?? u[0]?.id ?? null); }).catch(e => setErr(e.message));
  }, []);
  const loadRuns = (pick?: string) => {
    if (user === null) return;
    fetchJson(`/api/users/${user}/runs?limit=20`).then((r: RunRow[]) => {
      setRuns(r);
      setRunId(c => pick ?? c ?? r[0]?.run_id ?? null);
    }).catch(e => setErr(e.message));
  };
  useEffect(loadRuns, [user]);
  useEffect(() => { dragged.current = { hld: {}, arch: {} }; setSel(null); }, [runId]);

  const start = (n: number) => {
    if (user === null) return;
    fetchJson("/api/runs", { user_id: user, stream: `s${n}` }).then(r => { setErr(null); loadRuns(r.run_id); })
      .catch(e => setErr(e.message));
  };
  const step = detail?.steps.find(s => s.step === sel);
  const node = graph.archNodes.find(n => n.id === sel);
  const r = graph.run;

  return (
    <div className="app">
      <div className="bar">
        <b className="brand">K3 Agent Workflow</b>
        <div className="tabs" role="tablist">
          {TABS.map(([k, label]) => (
            <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}>{label}</button>
          ))}
        </div>
        <label className="ctl">Người dùng
          <select value={user ?? ""} onChange={e => { setUser(Number(e.target.value)); setRunId(null); }}>
            {users.map(u => <option key={u.id} value={u.id}>{u.id}</option>)}
            {user !== null && !users.some(u => u.id === user) && <option value={user}>{user}</option>}
          </select>
        </label>
        <label className="ctl">Lần chạy
          <select value={runId ?? ""} onChange={e => setRunId(e.target.value)}>
            {runId && !runs.some(x => x.run_id === runId) && <option value={runId}>{runId}</option>}
            {runs.map(x => <option key={x.run_id} value={x.run_id}>{x.stream} · {x.status} · {x.run_id.slice(0, 8)}</option>)}
          </select>
        </label>
        <button className="btn" onClick={() => loadRuns()}>Làm mới</button>
        {[1, 2, 3].map(n => <button key={n} className="btn primary" onClick={() => start(n)}>Chạy luồng {n}</button>)}
      </div>
      <div className="status">
        {err || error ? <span className="err">{err || error}</span>
          : r ? `Trạng thái: ${r.status} · ${r.label || "-"} · ${r.ms ?? "..."} ms · ${r.llmCalls} lần gọi LLM`
            : "Chưa chọn lần chạy"}
      </div>
      <div className="main">
        <div className="canvas">
          {tab === "hld" && <HldGraph key={runId} graph={graph} dragged={dragged.current.hld} />}
          {tab === "arch" && <ArchGraph key={runId} graph={graph} dragged={dragged.current.arch} onSelect={setSel} />}
          {tab === "timeline" && <Timeline graph={graph} />}
        </div>
        {tab === "arch" && (
          <aside className="card detail">
            <h3>Chi tiết bước</h3>
            {node ? (
              <div className="body">
                <dl>
                  <dt>Bước</dt><dd>{node.id}</dd><dt>Loại</dt><dd>{node.kind}</dd>
                  <dt>Agent</dt><dd>{node.agent ?? "-"}</dd><dt>Thời gian</dt><dd>{node.ms ?? "..."} ms</dd>
                  <dt>Token</dt><dd>{node.tokensIn} vào / {node.tokensOut} ra</dd>
                </dl>
                {step?.error && <p className="err">{step.error}</p>}
                <h4>Đầu vào</h4><Json v={step?.input} />
                <h4>Đầu ra</h4><Json v={step?.output} />
              </div>
            ) : <p className="empty">Bấm một nút để xem chi tiết.</p>}
          </aside>
        )}
      </div>
    </div>
  );
}
