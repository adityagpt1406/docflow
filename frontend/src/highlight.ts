/** Split document text into segments so overlapping evidence marks can be rendered as nested highlights. */

export type MarkTone = "high" | "medium" | "low" | "alert";

export interface Mark {
  key: string;
  start: number;
  end: number;
  tone: MarkTone;
}

export interface Segment {
  start: number;
  end: number;
  text: string;
  marks: Mark[];
}

export function segment(text: string, marks: Mark[]): Segment[] {
  const valid = marks.filter((m) => m.start >= 0 && m.end <= text.length && m.start < m.end);
  const cuts = new Set<number>([0, text.length]);
  valid.forEach((m) => { cuts.add(m.start); cuts.add(m.end); });
  const points = [...cuts].sort((a, b) => a - b);
  const segments: Segment[] = [];
  for (let i = 0; i < points.length - 1; i++) {
    const start = points[i];
    const end = points[i + 1];
    if (start === end) continue;
    segments.push({ start, end, text: text.slice(start, end), marks: valid.filter((m) => m.start <= start && m.end >= end) });
  }
  return segments;
}
