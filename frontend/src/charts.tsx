/** Small dependency-free SVG charts that inherit the theme through CSS variables. */

export interface Series { key: string; label: string; color: string }

export function StackedColumns({ data, series, height = 180 }: { data: Record<string, any>[]; series: Series[]; height?: number }) {
  const width = 640;
  const pad = { top: 8, right: 8, bottom: 24, left: 28 };
  const innerH = height - pad.top - pad.bottom;
  const totals = data.map((d) => series.reduce((s, k) => s + (d[k.key] ?? 0), 0));
  const max = Math.max(1, ...totals);
  const slot = (width - pad.left - pad.right) / Math.max(data.length, 1);
  const barW = Math.max(4, slot * 0.62);
  const ticks = [0, Math.ceil(max / 2), max];
  return (
    <>
      <div className="legend">
        {series.map((s) => <span key={s.key}><i style={{ background: s.color }} />{s.label}</span>)}
      </div>
      <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Documents per day by outcome">
        {ticks.map((t) => {
          const y = pad.top + innerH - (t / max) * innerH;
          return (
            <g key={t}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} stroke="var(--rule)" />
              <text x={pad.left - 6} y={y + 4} textAnchor="end">{t}</text>
            </g>
          );
        })}
        {data.map((d, i) => {
          let y = pad.top + innerH;
          const x = pad.left + i * slot + (slot - barW) / 2;
          return (
            <g key={d.date}>
              {series.map((s) => {
                const h = ((d[s.key] ?? 0) / max) * innerH;
                y -= h;
                return h > 0 ? <rect key={s.key} x={x} y={y} width={barW} height={h} fill={s.color}><title>{`${d.date}: ${d[s.key]} ${s.label.toLowerCase()}`}</title></rect> : null;
              })}
              {i % Math.ceil(data.length / 7) === 0 ? <text x={x + barW / 2} y={height - 6} textAnchor="middle">{d.date.slice(5)}</text> : null}
            </g>
          );
        })}
      </svg>
    </>
  );
}

export function HBars({ rows, format = (v: number) => String(v) }: { rows: { label: string; value: number; title?: string }[]; format?: (v: number) => string }) {
  const max = Math.max(1, ...rows.map((r) => r.value));
  return (
    <div className="hbars">
      {rows.map((r) => (
        <div className="hbar" key={r.label} title={r.title}>
          <span>{r.label}</span>
          <span className="value">{format(r.value)}</span>
          <span className="track"><i style={{ width: `${(r.value / max) * 100}%` }} /></span>
        </div>
      ))}
    </div>
  );
}

export function Histogram({ buckets, height = 120 }: { buckets: { bucket: string; count: number }[]; height?: number }) {
  const width = 320;
  const max = Math.max(1, ...buckets.map((b) => b.count));
  const w = width / buckets.length;
  return (
    <svg className="chart" viewBox={`0 0 ${width} ${height + 18}`} role="img" aria-label="Confidence distribution">
      {buckets.map((b, i) => {
        const h = (b.count / max) * height;
        const color = Number(b.bucket) >= 0.9 ? "var(--ok)" : Number(b.bucket) >= 0.7 ? "var(--warn)" : "var(--bad)";
        return (
          <g key={b.bucket}>
            <rect x={i * w + 2} y={height - h} width={w - 4} height={h} fill={color}><title>{`${b.bucket}: ${b.count}`}</title></rect>
            {i % 2 === 0 ? <text x={i * w + 2} y={height + 14}>{b.bucket}</text> : null}
          </g>
        );
      })}
      <text x={width} y={height + 14} textAnchor="end">1.0</text>
    </svg>
  );
}

export function Reliability({ bins, size = 240 }: { bins: { bin: string; avg_confidence: number; accuracy: number; count: number }[]; size?: number }) {
  const p = 28;
  const s = (v: number) => p + v * (size - p * 1.5);
  const y = (v: number) => size - p - v * (size - p * 1.5);
  return (
    <svg className="chart" viewBox={`0 0 ${size} ${size}`} role="img" aria-label="Reliability diagram: confidence against accuracy" style={{ maxWidth: 320 }}>
      <line x1={s(0)} y1={y(0)} x2={s(1)} y2={y(1)} stroke="var(--rule-strong)" strokeDasharray="4 4" />
      <line x1={s(0)} y1={y(0)} x2={s(1)} y2={y(0)} stroke="var(--rule-strong)" />
      <line x1={s(0)} y1={y(0)} x2={s(0)} y2={y(1)} stroke="var(--rule-strong)" />
      {[0, 0.5, 1].map((t) => <text key={t} x={s(t)} y={size - 10} textAnchor="middle">{t}</text>)}
      {[0.5, 1].map((t) => <text key={t} x={p - 6} y={y(t) + 4} textAnchor="end">{t}</text>)}
      {bins.map((b) => (
        <circle key={b.bin} cx={s(b.avg_confidence)} cy={y(b.accuracy)} r={Math.min(11, 3 + Math.sqrt(b.count))} fill="var(--accent)" fillOpacity="0.75">
          <title>{`${b.bin}: confidence ${b.avg_confidence}, accuracy ${b.accuracy}, ${b.count} predictions`}</title>
        </circle>
      ))}
    </svg>
  );
}
