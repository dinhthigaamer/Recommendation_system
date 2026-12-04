import revision from "./fixtures/s1-revision.json";
import { EMPTY, reduce } from "./reduce";
import { pollOnce, type FetchJson } from "./store";
import type { RunEvent } from "./types";
const R = revision as RunEvent[];

test("pollOnce asks after lastSeq, reduces, and reports done", async () => {
  const calls: string[] = [];
  const pages = [{ events: R.slice(0, 5), done: false }, { events: R.slice(5), done: true }];
  const fake: FetchJson = async path => { calls.push(path); return pages.shift(); };
  const a = await pollOnce(fake, "r1", EMPTY);
  const b = await pollOnce(fake, "r1", a.graph);
  expect(calls).toEqual(["/api/runs/r1/events?after=-1", `/api/runs/r1/events?after=${R[4].seq}`]);
  expect([a.done, b.done]).toEqual([false, true]);
  expect(b.graph).toEqual(reduce(EMPTY, R));
});

test("pollOnce with no new events returns the same graph object", async () => {
  const a = await pollOnce(async () => ({ events: R, done: false }), "r1", EMPTY);
  const b = await pollOnce(async () => ({ events: [], done: false }), "r1", a.graph);
  expect(b.graph).toBe(a.graph);
});

test("lastT is the newest t_ms seen", () => {
  expect(reduce(EMPTY, R).lastT).toBe(Math.max(...R.map(e => e.t_ms)));
});
