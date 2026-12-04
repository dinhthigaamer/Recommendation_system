import type { ArchNode, Component, Graph, HldEdge, HldNode, RunEvent } from "./types";

export const COMPONENTS: readonly Component[] = ["ui", "api", "controller", "tools", "profiler", "planner",
  "verifier", "critic", "webscout", "openai", "sqlite"];

export const EMPTY: Graph = { lastSeq: -1, lastT: 0, run: null, hldNodes: [], hldEdges: [], archNodes: [], archEdges: [],
  bars: [] };

const isComponent = (s: string): s is Component => (COMPONENTS as readonly string[]).includes(s);

function hldNode(g: Graph, id: Component): HldNode {
  let n = g.hldNodes.find(x => x.id === id);
  if (!n) g.hldNodes.push(n = { id, active: false, calls: 0 });
  return n;
}

function light(g: Graph): void {
  const running = new Set(g.archNodes.filter(n => n.status === "running").map(n => n.id));
  const streamLive = g.run?.status === "running";
  for (const e of g.hldEdges) e.active = running.has(e.label) || (streamLive && e.label === g.run!.stream);
  const lit = new Set<string>(g.archNodes.filter(n => n.status === "running").map(n => n.component));
  for (const e of g.hldEdges) if (e.active) { lit.add(e.from); lit.add(e.to); }
  for (const n of g.hldNodes) n.active = lit.has(n.id);
}

/** Pure: folds events into a new graph; events at or below `lastSeq` are skipped. */
export function reduce(prev: Graph, events: RunEvent[]): Graph {
  const g = structuredClone(prev);
  for (const e of events) {
    if (e.seq <= g.lastSeq) continue;
    g.lastSeq = e.seq;
    g.lastT = Math.max(g.lastT, e.t_ms);
    switch (e.type) {
      case "run_started":
        g.run = { stream: e.payload.stream, userId: e.payload.user_id, status: "running", label: "", ms: null,
          llmCalls: 0 };
        break;
      case "step_started": {
        const p = e.payload;
        g.archNodes.push({ id: p.step, kind: p.kind, agent: p.agent, component: p.component, status: "running",
          ms: null, tokensIn: 0, tokensOut: 0 });
        for (const f of p.from) g.archEdges.push({ id: `${f}->${p.step}`, from: f, to: p.step, label: "", loop: false });
        // backend agent names are capitalised ("Verifier"); lanes match component ids
        g.bars.push({ step: p.step, lane: (p.agent ?? p.component).toLowerCase(), start: e.t_ms, ms: null, status: "running" });
        hldNode(g, p.component).calls += 1;
        break;
      }
      case "step_finished": {
        const p = e.payload;
        const n = g.archNodes.find(x => x.id === p.step) as ArchNode | undefined;
        if (n) Object.assign(n, { status: p.status, ms: p.ms, tokensIn: p.tokens_in, tokensOut: p.tokens_out });
        const b = g.bars.find(x => x.step === p.step);
        if (b) Object.assign(b, { status: p.status, ms: p.ms });
        break;
      }
      case "edge": {
        const { from, to, label } = e.payload;
        if (isComponent(from) && isComponent(to)) {
          const id = `${from}->${to}`;
          let h = g.hldEdges.find(x => x.id === id) as HldEdge | undefined;
          if (!h) g.hldEdges.push(h = { id, from, to, count: 0, label, active: false });
          h.count += 1;
          h.label = label;
          hldNode(g, from);
          hldNode(g, to);
        } else {
          g.archEdges.push({ id: `${from}->${to}`, from, to, label, loop: true });
        }
        break;
      }
      case "run_finished":
        if (g.run) Object.assign(g.run, { status: e.payload.status, label: e.payload.label, ms: e.payload.ms,
          llmCalls: e.payload.llm_calls });
        break;
    }
  }
  light(g);
  return g;
}
