export type Component = "ui" | "api" | "controller" | "tools" | "profiler" | "planner" | "verifier" | "critic"
  | "webscout" | "openai" | "sqlite";
export type StepStatus = "ok" | "fallback" | "skipped" | "error";
export type Kind = "code" | "llm" | "tool";
type Ev<T extends string, P> = { seq: number; t_ms: number; type: T; payload: P };
export type RunEvent =
  | Ev<"run_started", { stream: string; user_id: number; flags: Record<string, boolean> }>
  | Ev<"step_started", { step: string; kind: Kind; agent: string | null; component: Component; from: string[] }>
  | Ev<"step_finished", { step: string; status: StepStatus; ms: number; tokens_in: number; tokens_out: number }>
  | Ev<"edge", { from: string; to: string; label: string }>
  | Ev<"run_finished", { status: "ok" | "fallback" | "failed"; label: string; ms: number; llm_calls: number }>;

export interface HldNode { id: Component; active: boolean; calls: number }
export interface HldEdge { id: string; from: Component; to: Component; count: number; label: string; active: boolean }
export interface ArchNode { id: string; kind: Kind; agent: string | null; component: Component;
  status: StepStatus | "running"; ms: number | null; tokensIn: number; tokensOut: number }
export interface ArchEdge { id: string; from: string; to: string; label: string; loop: boolean }
export interface Bar { step: string; lane: string; start: number; ms: number | null; status: StepStatus | "running" }
export interface RunInfo { stream: string; userId: number; status: "running" | "ok" | "fallback" | "failed";
  label: string; ms: number | null; llmCalls: number }
export interface Graph { lastSeq: number; lastT: number; run: RunInfo | null; hldNodes: HldNode[]; hldEdges: HldEdge[];
  archNodes: ArchNode[]; archEdges: ArchEdge[]; bars: Bar[] }
