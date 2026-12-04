import { useEffect, useState } from "react";
import { fetchJson } from "./api";
import { EMPTY, reduce } from "./reduce";
import type { Graph } from "./types";

export type FetchJson = (path: string, body?: unknown) => Promise<any>;
export interface StepDetail { step: string; input: unknown; output: unknown; status: string; error: string | null }
export interface RunDetail { run: Record<string, unknown>; steps: StepDetail[] }

export async function pollOnce(fetch: FetchJson, runId: string, g: Graph): Promise<{ graph: Graph; done: boolean }> {
  const r = await fetch(`/api/runs/${runId}/events?after=${g.lastSeq}`);
  return { graph: r.events.length ? reduce(g, r.events) : g, done: r.done };
}

/** One shared store for all tabs: polls every second until done, then loads step input/output once. */
export function useRun(runId: string | null): { graph: Graph; detail: RunDetail | null; error: string | null } {
  const [s, setS] = useState<{ graph: Graph; detail: RunDetail | null; error: string | null }>(
    { graph: EMPTY, detail: null, error: null });
  useEffect(() => {
    setS({ graph: EMPTY, detail: null, error: null });
    if (!runId) return;
    let stop = false, timer: ReturnType<typeof setTimeout>, g = EMPTY;
    const tick = async () => {
      try {
        const r = await pollOnce(fetchJson, runId, g);
        if (stop) return;
        g = r.graph;
        setS(p => ({ ...p, graph: g, error: null }));
        if (r.done) {
          const detail = await fetchJson(`/api/runs/${runId}`);
          if (!stop) setS(p => ({ ...p, detail }));
          return;
        }
      } catch (e) {
        if (stop) return;
        setS(p => ({ ...p, error: (e as Error).message }));
      }
      timer = setTimeout(tick, 1000);
    };
    tick();
    return () => { stop = true; clearTimeout(timer); };
  }, [runId]);
  return s;
}
