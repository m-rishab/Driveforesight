import {
  useEffect,
  useId,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from "react";
import type { Actor, Frame, Point } from "./contracts";

function Tile({
  title,
  children,
  note,
  explanation,
  expanded,
  expand,
}: {
  title: string;
  children?: ReactNode;
  note?: string;
  explanation: string;
  expanded?: boolean;
  expand: () => void;
}) {
  return (
    <section
      className={expanded ? "perception-tile tile-expanded" : "perception-tile"}
      aria-label={title}
      aria-description={explanation}
    >
      <h3 title={explanation}>{title}</h3>
      <button
        className="tile-expand"
        aria-label={expanded ? `Restore ${title}` : `Enlarge ${title}`}
        aria-expanded={expanded}
        onClick={expand}
      >
        {expanded ? "Restore" : "Enlarge"}
      </button>
      {children}
      {note && <span className="tile-note">{note}</span>}
    </section>
  );
}

function Footage({ packet }: { packet: Frame }) {
  return (
    <img
      className="tile-footage"
      src={`data:image/jpeg;base64,${packet.image}`}
      alt=""
    />
  );
}

function Flow({ packet }: { packet: Frame }) {
  const arrowId = useId();
  const [width, height] = packet.resolution;
  return (
    <svg
      className="flow-arrows"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      aria-label="Measured motion arrows"
    >
      <defs>
        <marker
          id={arrowId}
          markerWidth="5"
          markerHeight="6"
          refX="4"
          refY="3"
          orient="auto"
        >
          <path d="M0 0L4 3L0 6" stroke="context-stroke" fill="none" />
        </marker>
      </defs>
      {packet.flow_vectors.map(([x, y, dx, dy], index) => {
        const length = Math.hypot(dx, dy);
        const scale = Math.min(3, 0.07 / Math.max(length, 0.001));
        const angle = Math.atan2(dy, dx);
        return (
          <line
            key={index}
            x1={x * width}
            y1={y * height}
            x2={(x + dx * scale) * width}
            y2={(y + dy * scale) * height}
            stroke={`hsl(${((angle * 180) / Math.PI + 500) % 360} 90% 57%)`}
            strokeWidth="1.3"
            vectorEffect="non-scaling-stroke"
            markerEnd={`url(#${arrowId})`}
          />
        );
      })}
    </svg>
  );
}

function DepthLayer({ encoded }: { encoded: string | null }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    if (!encoded) {
      context.clearRect(0, 0, 96, 54);
      return;
    }
    const image = new Image();
    image.onload = () => {
      context.drawImage(image, 0, 0, 96, 54);
      const values = context.getImageData(0, 0, 96, 54);
      const palette = [
        [73, 57, 183],
        [29, 164, 234],
        [48, 220, 144],
        [249, 219, 76],
        [239, 63, 45],
      ];
      for (let index = 0; index < values.data.length; index += 4) {
        const position = (values.data[index] / 255) * (palette.length - 1);
        const lower = Math.floor(position);
        const upper = Math.min(palette.length - 1, lower + 1);
        for (let channel = 0; channel < 3; channel++) {
          values.data[index + channel] =
            palette[lower][channel] +
            (palette[upper][channel] - palette[lower][channel]) *
              (position - lower);
        }
        values.data[index + 3] = 166;
      }
      context.putImageData(values, 0, 0);
    };
    image.src = `data:image/png;base64,${encoded}`;
    return () => {
      image.onload = null;
    };
  }, [encoded]);
  return (
    <canvas
      ref={canvas}
      width={96}
      height={54}
      className="depth-points"
      aria-label="Color-coded relative depth samples"
    />
  );
}

function projectTrajectory([x, y]: Point): Point {
  return [
    210 + Math.max(-1, Math.min(1, x)) * 172,
    179 - Math.sqrt(Math.max(0, Math.min(1.2, y)) / 1.2) * 133,
  ];
}

function pickTrajectory(actors: Actor[]) {
  function score(actor: Actor) {
    const [x1, y1, x2, y2] = actor.box;
    return (
      ((x2 - x1) * (y2 - y1) * actor.confidence) /
      (1 + 2 * Math.abs(actor.position[0]))
    );
  }
  return actors
    .filter(
      (actor) =>
        actor.label !== "person" && actor.trajectory_history.length >= 8,
    )
    .sort((a, b) => score(b) - score(a))[0];
}

function Trajectory({
  packet,
  reviewTrackId,
}: {
  packet: Frame | null;
  reviewTrackId?: number;
}) {
  const [locked, setLocked] = useState<Actor>();
  const [showForecast, setShowForecast] = useState(false);
  const vehicles =
    packet?.objects.filter((actor) => actor.label !== "person") ?? [];
  const current = vehicles.find(
    (actor) => actor.id === (reviewTrackId ?? locked?.id),
  );
  useEffect(() => {
    if (!packet) return;
    setLocked((previous) => {
      if (previous)
        return (
          packet.objects.find((actor) => actor.id === previous.id) ?? previous
        );
      return pickTrajectory(packet.objects);
    });
  }, [packet]);
  const actor = current ?? (reviewTrackId === undefined ? locked : undefined);
  const observed = actor?.trajectory_history ?? [];
  const future =
    showForecast && current
      ? (current.futures[
          current.mode_probabilities.reduce(
            (best, score, idx) =>
              score > current.mode_probabilities[best] ? idx : best,
            0,
          )
        ] ?? [])
      : [];
  const last = observed[observed.length - 1];
  const path = (points: Point[]) =>
    points.map((point) => projectTrajectory(point).join(",")).join(" ");
  const [x, y] = last ? projectTrajectory(last) : [210, 179];
  return (
    <>
      <svg
        className="local-path"
        viewBox="0 0 420 222"
        aria-label={
          actor
            ? `Local trajectory for ${actor.label} ${actor.id}`
            : "Local trajectory axes"
        }
      >
        <path
          d="M38 45V179H382 M38 113H382 M210 45V179"
          fill="none"
          stroke="#4c5760"
          strokeDasharray="4 5"
        />
        <text x="42" y="55">
          ↑ Farther ahead
        </text>
        <text x="40" y="171">
          ← Left
        </text>
        <text x="380" y="171" textAnchor="end">
          Right →
        </text>
        <text x="210" y="191" textAnchor="middle">
          Camera reference
        </text>
        {observed.length > 1 && (
          <polyline
            points={path(observed)}
            fill="none"
            stroke="#62dcd1"
            strokeWidth="3"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}
        {last && future.length > 0 && (
          <polyline
            points={path([last, ...future])}
            fill="none"
            stroke="#e2c88c"
            strokeWidth="2.5"
            strokeDasharray="6 4"
          />
        )}
        {last && (
          <circle
            cx={x}
            cy={y}
            r="4.5"
            fill={current ? "#ff9d74" : "#83919b"}
            stroke="#fff"
            strokeWidth="1.5"
          />
        )}
        <text x="40" y="209">
          {actor
            ? current
              ? future.length
                ? "Observed trail · dashed model estimate"
                : "Observed trail · relative positions"
              : "Track out of view · last observed trail"
            : "Waiting for a stable vehicle track"}
        </text>
      </svg>
      {packet && (
        <div className="trajectory-controls">
          <select
            aria-label="Trajectory vehicle"
            value={actor?.id ?? ""}
            disabled={reviewTrackId !== undefined}
            onChange={(event) =>
              setLocked(
                vehicles.find(
                  (vehicle) => vehicle.id === Number(event.target.value),
                ) ?? pickTrajectory(vehicles),
              )
            }
          >
            <option value="">Auto-pick vehicle</option>
            {locked && !current && (
              <option value={locked.id}>
                {locked.label} #{locked.id} · out of view
              </option>
            )}
            {vehicles.map((vehicle) => (
              <option key={vehicle.id} value={vehicle.id}>
                {vehicle.label} #{vehicle.id}
              </option>
            ))}
          </select>
          <button
            aria-pressed={showForecast}
            onClick={() => setShowForecast(!showForecast)}
          >
            Model path
          </button>
        </div>
      )}
    </>
  );
}

function layerNote(available: boolean, age: number | null) {
  if (!available) return "Model unavailable";
  return age ? `Updated ${age} frame${age === 1 ? "" : "s"} ago` : undefined;
}

export function PerceptionGrid({
  packet,
  reviewTrackId,
}: {
  packet: Frame | null;
  reviewTrackId?: number;
}) {
  const [expanded, setExpanded] = useState<string>();
  const expansion = (key: string) => ({
    expanded: expanded === key,
    expand: () =>
      setExpanded((previous) => (previous === key ? undefined : key)),
  });
  const style = {
    "--perception-aspect": packet ? packet.resolution.join(" / ") : "16 / 9",
  } as CSSProperties;
  const reviewed = packet?.objects.find((actor) => actor.id === reviewTrackId);
  function highlight() {
    if (!reviewed || !packet) return null;
    const [width, height] = packet.resolution;
    const [x1, y1, x2, y2] = reviewed.box;
    return (
      <svg
        className="review-highlight"
        viewBox={`0 0 ${width} ${height}`}
        aria-label={`Highlighted ${reviewed.label} ${reviewed.id}`}
      >
        <rect
          x={x1 * width}
          y={y1 * height}
          width={(x2 - x1) * width}
          height={(y2 - y1) * height}
          stroke="#ffae48"
          vectorEffect="non-scaling-stroke"
          strokeWidth="2.5"
          fill="none"
        />
      </svg>
    );
  }
  return (
    <div
      className="perception-grid"
      aria-label="Synchronized perception views"
      style={style}
    >
      <Tile
        title="Optical Flow"
        explanation="Arrows show movement in the image, including movement from the camera."
        {...expansion("flow")}
        note={
          packet?.optical_flow === null
            ? "Waiting for the next frame"
            : undefined
        }
      >
        {packet && (
          <>
            <Footage packet={packet} />
            <Flow packet={packet} />
            <span className="tile-key">
              Arrows show image motion, including camera movement.
            </span>
            {highlight()}
          </>
        )}
      </Tile>
      <Tile
        title="Semantic Segmentation"
        explanation="Colors label parts of the scene such as road, vehicles and vegetation."
        {...expansion("segmentation")}
        note={
          (packet &&
            layerNote(
              packet.segmentation_available,
              packet.semantic_age_frames,
            )) ||
          undefined
        }
      >
        {packet && <Footage packet={packet} />}
        {packet?.semantic_mask && (
          <img
            className="semantic-layer"
            alt="Color-coded scene classes"
            src={`data:image/png;base64,${packet.semantic_mask}`}
          />
        )}
        {highlight()}
        {packet?.semantic_mask && (
          <span className="tile-key">
            Purple road · green vegetation · blue vehicles
          </span>
        )}
      </Tile>
      <Tile
        title="Relative Depth"
        explanation="Cool colors are farther away and warm colors are closer. This view uses a relative scale."
        {...expansion("depth")}
        note={
          (packet &&
            layerNote(packet.depth_available, packet.depth_age_frames)) ||
          undefined
        }
      >
        {packet && (
          <>
            <Footage packet={packet} />
            <DepthLayer encoded={packet.depth_map} />
          </>
        )}
        {packet?.depth_map && (
          <span className="tile-key">
            <i className="depth-ramp" /> Farther → closer
          </span>
        )}
        {highlight()}
      </Tile>
      <Tile
        title="Local Trajectory"
        {...expansion("trajectory")}
        explanation="Cyan shows the selected vehicle’s observed trail. The optional dashed line is a model estimate."
      >
        <Trajectory packet={packet} reviewTrackId={reviewTrackId} />
      </Tile>
      {!packet && (
        <div className="grid-empty">Run a sample or upload a video.</div>
      )}
    </div>
  );
}
