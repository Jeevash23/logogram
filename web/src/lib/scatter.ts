// A scatter plot's labels and its movement from the keyboard.

export interface Spot {
  x: number;
  y: number;
}

export interface PlacedLabel {
  x: number;
  y: number;
  anchor: "start" | "middle" | "end";
}

/** A rectangle, or a line as a thin one. */
export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

const overlap = (a: Box, b: Box) => Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0)) * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));

/** Where each label goes: beside its dot, on the side where it covers the least of the other dots, of
 * the lines given, of the labels placed before it and of the plot's edge. Labels are placed in the
 * order given. */
export function placeLabels(
  labels: { at: number; width: number }[],
  spots: Spot[],
  frame: { width: number; height: number },
  lines: Box[] = [],
  { height = 12, gap = 7, dot = 3.5 } = {},
): PlacedLabel[] {
  const dots = spots.map((s) => ({ x0: s.x - dot, x1: s.x + dot, y0: s.y - dot, y1: s.y + dot }));
  const taken: Box[] = [];
  return labels.map(({ at, width }) => {
    const { x, y } = spots[at];
    const far = gap + height / 2;
    // The corners first: a dot's own intervals run straight across and straight up.
    const near = height / 2 + 3;
    const sides: PlacedLabel[] = [
      { x: x + 4, y: y - near, anchor: "start" },
      { x: x + 4, y: y + near, anchor: "start" },
      { x: x - 4, y: y - near, anchor: "end" },
      { x: x - 4, y: y + near, anchor: "end" },
      { x: x + gap, y, anchor: "start" },
      { x: x - gap, y, anchor: "end" },
      { x, y: y - far, anchor: "middle" },
      { x, y: y + far, anchor: "middle" },
    ];
    let best = { cost: Infinity, side: sides[0], box: dots[at] };
    for (const side of sides) {
      const x0 = side.anchor === "start" ? side.x : side.anchor === "end" ? side.x - width : side.x - width / 2;
      const box = { x0, x1: x0 + width, y0: side.y - height / 2, y1: side.y + height / 2 };
      const outside = Math.max(0, -box.x0) + Math.max(0, box.x1 - frame.width) + Math.max(0, -box.y0) + Math.max(0, box.y1 - frame.height);
      const cost = outside * 100
        + taken.reduce((sum, b) => sum + 4 * overlap(box, b), 0)
        + lines.reduce((sum, b) => sum + overlap(box, b), 0)
        + dots.reduce((sum, b, i) => sum + (i === at ? 0 : overlap(box, b)), 0);
      if (cost < best.cost - 1e-9) best = { cost, side, box };
    }
    taken.push(best.box);
    return best.side;
  });
}

/** Which point a key moves to: left and right to the next one across, up and down to the next one up
 * or down, Home and End to the first and last across. Null for any other key. */
export function nextPoint(points: Spot[], current: number, key: string): number | null {
  const axis = key === "ArrowUp" || key === "ArrowDown" ? "y" : "x";
  if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(key)) return null;
  const order = points.map((_, i) => i).sort((a, b) => points[a][axis] - points[b][axis] || a - b);
  if (key === "Home") return order[0];
  if (key === "End") return order[order.length - 1];
  const step = key === "ArrowRight" || key === "ArrowUp" ? 1 : -1;
  return order[Math.min(order.length - 1, Math.max(0, order.indexOf(current) + step))];
}
