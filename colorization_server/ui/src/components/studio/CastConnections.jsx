import { useId } from 'react';
import { castColorsByBox } from './cast_colors';

const center = ([x, y, width, height]) => [x + width / 2, y + height / 2];

function edgeToward(box, [x, y]) {
  const [cx, cy] = center(box);
  const dx = x - cx;
  const dy = y - cy;
  const scale = Math.max(Math.abs(2 * dx / box[2]), Math.abs(2 * dy / box[3]), 1);
  return [cx + dx / scale, cy + dy / scale];
}

function connection(from, to) {
  const [x1, y1] = edgeToward(from, center(to));
  const [x2, y2] = edgeToward(to, center(from));
  return { x1, y1, x2, y2 };
}

export default function CastConnections({ analysis, showBoxes = true }) {
  const arrowId = useId();
  const detections = analysis.detections;
  const colors = castColorsByBox(detections);
  // Sized in page units so the tag keeps a steady on-screen size at any zoom.
  const tag = Math.max(8, Math.round(Math.max(analysis.width, analysis.height) * 0.03));
  const byId = new Map(detections.map((box) => [box.id, box]));
  const priorInGroup = new Map();
  const groupLinks = [];
  for (const box of detections) {
    if (box.group_id == null) continue;
    const prior = priorInGroup.get(box.group_id);
    if (prior) groupLinks.push({ id: box.id, from: prior.bbox, to: box.bbox });
    priorInGroup.set(box.group_id, box);
  }
  return (
    <svg aria-label="MAGIv2 character groups and speaker links" role="img"
      viewBox={`0 0 ${analysis.width} ${analysis.height}`}
      className="pointer-events-none absolute inset-0 z-10 h-full w-full">
      {groupLinks.map(({ id, from, to }) => (
        <line key={id} {...connection(from, to)} data-cast-group-link=""
          stroke={colors.get(id)} strokeWidth="2.5" vectorEffect="non-scaling-stroke" />
      ))}
      {(analysis.speaker_links || []).map(({ text_bbox, detection_id }, index) => {
        const target = byId.get(detection_id);
        if (!target) return null;
        const [x, y, width, height] = text_bbox;
        const color = colors.get(detection_id);
        const markerId = `${arrowId}-${index}`;
        return (
          <g key={index} data-cast-speaker-link="">
            <defs>
              <marker id={markerId} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
                <path d="M0 0 L8 4 L0 8 Z" fill={color} />
              </marker>
            </defs>
            <rect x={x} y={y} width={width} height={height} fill="none" stroke={color}
              strokeWidth="1.5" strokeDasharray="3 3" vectorEffect="non-scaling-stroke" />
            <line {...connection(text_bbox, target.bbox)} markerEnd={`url(#${markerId})`}
              stroke={color} strokeWidth="2.5" strokeDasharray="5 3" vectorEffect="non-scaling-stroke" />
          </g>
        );
      })}
      {showBoxes && detections.map(({ id, bbox: [x, y, width, height] }) => (
        <rect key={id} data-cast-detection="" x={x} y={y} width={width} height={height}
          fill="none" stroke={colors.get(id)} strokeWidth="2" vectorEffect="non-scaling-stroke" />
      ))}
      {showBoxes && detections.map(({ id, bbox: [x, y], name }) => {
        if (!name) return null;
        const top = y >= tag ? y - tag : y;
        const textWidth = name.length * tag * 0.56 + tag * 0.5;
        return (
          <g key={`tag-${id}`} data-cast-name-tag="">
            <rect x={x} y={top} width={Math.min(textWidth, analysis.width - x)} height={tag} rx={tag * 0.15} fill="#0f172a" />
            <text x={x + tag * 0.25} y={top + tag * 0.74} fill="#fff" fontSize={tag * 0.7} fontWeight="600"
              fontFamily="Outfit, -apple-system, sans-serif">{name}</text>
          </g>
        );
      })}
    </svg>
  );
}
