import type { Graph } from "../types";

/** One row per lane; bar left and width are percentages of the run length. */
export function Timeline({ graph }: { graph: Graph }) {
  const ends = graph.bars.map(b => b.start + (b.ms ?? 0));
  // running bars stretch to the newest event time
  const total = Math.max(1, graph.run?.ms ?? 0, graph.lastT, ...ends);
  const lanes = [...new Set(graph.bars.map(b => b.lane))];
  if (!lanes.length) return <p className="empty">Chưa có bước nào.</p>;
  return (
    <div className="tl">
      {lanes.map(lane => (
        <div className="lane" key={lane}>
          <span className="ln">{lane}</span>
          <div className="track">
            {graph.bars.filter(b => b.lane === lane).map(b => {
              const w = ((b.ms ?? Math.max(0, total - b.start)) / total) * 100;
              return (
                <div key={b.step} className={`tb bar-${b.status}`} title={`${b.step}: ${b.ms ?? "..."} ms`}
                  style={{ left: `${(b.start / total) * 100}%`, width: `max(2px, ${w}%)` }}>{b.step}</div>
              );
            })}
          </div>
        </div>
      ))}
      <div className="axis"><span>0 ms</span><span>{Math.round(total)} ms</span></div>
    </div>
  );
}
