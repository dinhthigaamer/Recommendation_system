import fallback from "./fixtures/s1-fallback.json";
import { EMPTY, reduce } from "./reduce";
import type { Graph, RunEvent } from "./types";
import revision from "./fixtures/s1-revision.json";
const F = fallback as RunEvent[], R = revision as RunEvent[];

test("fallback run: one arch node per step, statuses and bars", () => {
  const g = reduce(EMPTY, F);
  expect(g.archNodes.map(n => n.id)).toEqual(["S0", "S1", "S2", "S3", "S4", "S5", "S8", "S9"]);
  const status = Object.fromEntries(g.archNodes.map(n => [n.id, n.status]));
  expect([status.S1, status.S3, status.S4]).toEqual(["fallback", "ok", "fallback"]);
  expect(g.archEdges.filter(e => !e.loop).map(e => e.id)).toContain("S3->S4");
  expect(g.bars).toHaveLength(8);
  expect(g.bars.find(b => b.step === "S4")).toMatchObject({ lane: "verifier", status: "fallback" });
  expect(g.run).toMatchObject({ stream: "s1", status: "fallback", llmCalls: 0 });
});

test("revision fixture: loop edge S7 -> S3 is marked", () => {
  const g = reduce(EMPTY, R);
  expect(g.archEdges.filter(e => e.loop)).toEqual([{ id: "S7->S3", from: "S7", to: "S3", label: "vòng sửa", loop: true }]);
  expect(g.archNodes.map(n => n.id)).toEqual(expect.arrayContaining(["S6", "S7"]));
});

test("HLD: one node per component, edge counts, lit only while a step runs", () => {
  const i = R.findIndex(e => e.type === "step_started" && e.payload.step === "S4");
  const j = R.findIndex(e => e.type === "step_finished" && e.payload.step === "S4");
  const during = reduce(EMPTY, R.slice(0, j)), after = reduce(EMPTY, R.slice(0, j + 1));
  const node = (g: Graph, id: string) => g.hldNodes.find(n => n.id === id)!;
  expect(i).toBeGreaterThan(0);
  expect([node(during, "verifier").active, node(during, "openai").active]).toEqual([true, true]);
  expect([node(after, "verifier").active, node(after, "openai").active]).toEqual([false, false]);
  expect(during.hldEdges.find(e => e.id === "verifier->openai")).toMatchObject({ active: true, label: "S4" });
  const all = reduce(EMPTY, R);
  expect(new Set(all.hldNodes.map(n => n.id)).size).toBe(all.hldNodes.length);
  expect(all.hldEdges.find(e => e.id === "verifier->openai")!.count).toBe(2);          // S4 và S7
  expect(all.hldNodes.every(n => !n.active)).toBe(true);
});

test("idempotent and incremental", () => {
  const once = reduce(EMPTY, R);
  expect(reduce(once, R)).toEqual(once);
  expect(reduce(reduce(EMPTY, R.slice(0, 7)), R.slice(5))).toEqual(once);
});

test("pure: does not mutate the input graph", () => {
  const g = reduce(EMPTY, R.slice(0, 9)), copy = structuredClone(g);
  reduce(g, R.slice(9));
  expect(g).toEqual(copy);
  expect(EMPTY.lastSeq).toBe(-1);
});

test("unknown event types are skipped but advance lastSeq", () => {
  const odd = { seq: 0, t_ms: 0, type: "future_thing", payload: {} } as unknown as RunEvent;
  expect(reduce(EMPTY, [odd])).toMatchObject({ lastSeq: 0, archNodes: [] });
});
