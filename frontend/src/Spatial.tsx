import { useEffect, useId, useRef, useState } from "react";
import * as THREE from "three";
import {
  CSS2DObject,
  CSS2DRenderer,
} from "three/addons/renderers/CSS2DRenderer.js";
import type { Actor, Point } from "./contracts";

const EGO_DEPTH = 0.65;
const ROAD_FRONT = -12;
const MAP_CENTER = 200;
const MAP_BOTTOM = 209;

type Layers = {
  guide: boolean;
  heat: boolean;
  trails: boolean;
  forecasts: boolean;
};
type SceneProps = {
  actors: Actor[];
  selected: number | null;
  layers: Layers;
  onSelect: (id: number) => void;
};

function relativeDepth(z: number) {
  return 12 * Math.sqrt(Math.max(0, Math.min(z, 1)));
}

function toWorld([x, z]: Point, height = 0.06) {
  return new THREE.Vector3(x * 6, height, -relativeDepth(z));
}

function mapPoint([x, z]: Point) {
  return [MAP_CENTER + x * 158, MAP_BOTTOM - relativeDepth(z) * 14] as const;
}

function selectedPaths(actor: Actor, layers: Layers) {
  const lines = [];
  if (layers.trails && actor.history.length > 1) {
    lines.push({ points: actor.history, color: "#74d8eb", dashed: false });
  }
  if (layers.forecasts) {
    for (const [index, future] of actor.futures.entries()) {
      lines.push({
        points: [actor.position, ...future] as Point[],
        color: ["#a8a7ff", "#d6a7ff", "#8195ff"][index % 3],
        dashed: true,
      });
    }
  }
  return lines;
}

function boxColor(actor: Actor, layers: Layers) {
  if (layers.heat && actor.assessment.overlap === "possible") return "#ffc278";
  return actor.label === "person" ? "#c4a7ff" : "#70e8d9";
}

function TopMap({ actors, selected, layers, onSelect }: SceneProps) {
  const heatId = useId();
  return (
    <svg
      className="top-map"
      viewBox="0 0 400 246"
      aria-label="Top-down relative road scene"
    >
      <defs>
        <radialGradient id={heatId}>
          <stop stopColor="#ff9958" stopOpacity=".78" />
          <stop offset=".5" stopColor="#ff9c55" stopOpacity=".38" />
          <stop offset="1" stopColor="#ff9c55" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect
        x="52"
        y="29"
        width="296"
        height="204"
        rx="10"
        className="map-surface"
      />
      {[58, 97, 136, 175, 214].map((y) => (
        <line key={y} x1="52" x2="348" y1={y} y2={y} className="map-grid" />
      ))}
      <text x="200" y="20" className="map-note" textAnchor="middle">
        ↑ Road ahead
      </text>
      <text x="11" y="53" className="map-note">
        Farther
      </text>
      <text x="11" y="210" className="map-note">
        Closer
      </text>
      {layers.guide && (
        <rect
          x="176"
          y="37"
          width="48"
          height="182"
          rx="7"
          className="map-guide"
        />
      )}
      {layers.heat &&
        actors
          .filter((actor) => actor.assessment.overlap === "possible")
          .map((actor) => {
            const [x, y] = mapPoint(actor.position);
            return (
              <ellipse
                key={actor.id}
                className="map-heat-spot"
                cx={x}
                cy={y}
                rx="42"
                ry="31"
                fill={`url(#${heatId})`}
              />
            );
          })}
      {actors
        .filter((actor) => actor.id === selected)
        .flatMap((actor) =>
          selectedPaths(actor, layers).map(
            ({ points, color, dashed }, index) => (
              <polyline
                key={index}
                points={points
                  .map((point) => mapPoint(point).join(","))
                  .join(" ")}
                fill="none"
                stroke={color}
                strokeWidth="2"
                strokeDasharray={dashed ? "3 4" : undefined}
                opacity=".85"
              />
            ),
          ),
        )}
      {actors.map((actor) => {
        const [x, y] = mapPoint(actor.position);
        const focused = selected === actor.id;
        const tint = boxColor(actor, layers);
        const marked =
          focused || (layers.heat && actor.assessment.overlap === "possible");
        const name = `${actor.label} #${actor.id}`;
        return (
          <g
            key={actor.id}
            className="scene-target"
            role="button"
            tabIndex={focused ? 0 : -1}
            aria-label={`Inspect ${name}`}
            onClick={() => onSelect(actor.id)}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                onSelect(actor.id);
              }
            }}
          >
            <title>{name}</title>
            <rect
              x={x - 5}
              y={y - 8}
              width="10"
              height="16"
              rx="2"
              fill={tint}
              stroke={focused ? "#fff" : "#15202b"}
              strokeWidth={focused ? 2 : 1}
            />
            {marked && (
              <text
                x={x + 9}
                y={y - 6}
                className="map-vehicle-label"
                fill={tint}
              >
                {name}
              </text>
            )}
          </g>
        );
      })}
      {!actors.length && (
        <text x="200" y="120" className="map-note" textAnchor="middle">
          Waiting for tracked vehicles
        </text>
      )}
      <rect x="193" y="216" width="14" height="20" rx="3" fill="#a4b0ff" />
      <path d="M195 220 L200 214 L205 220" fill="#eef1ff" />
      <text x="213" y="230" className="map-note">
        You
      </text>
    </svg>
  );
}

function clear(group: THREE.Group) {
  for (const item of [...group.children]) {
    if (item instanceof THREE.Mesh || item instanceof THREE.Line) {
      item.geometry.dispose();
      const materials: THREE.Material[] = Array.isArray(item.material)
        ? item.material
        : [item.material];
      materials.forEach((material) => material.dispose());
    }
    group.remove(item);
  }
}

function Perspective(props: SceneProps) {
  const { actors, selected, layers, onSelect } = props;
  const host = useRef<HTMLDivElement>(null);
  const state = useRef<{
    renderer: THREE.WebGLRenderer;
    labels: CSS2DRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    dynamic: THREE.Group;
  } | null>(null);
  const [fallback, setFallback] = useState(false);

  useEffect(() => {
    if (!host.current) return;
    const container = host.current;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setFallback(true);
      return;
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0x101a27);
    renderer.domElement.setAttribute(
      "aria-label",
      "Perspective relative road scene",
    );
    const labels = new CSS2DRenderer();
    labels.domElement.className = "scene-labels";
    container.append(renderer.domElement, labels.domElement);
    const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 80);
    camera.position.set(4.4, 11.5, 9);
    camera.lookAt(0, 0, -5.5);
    const scene = new THREE.Scene();
    const road = new THREE.GridHelper(16, 16, 0x344760, 0x26374c);
    road.position.z = -5.5;
    scene.add(road);
    const dynamic = new THREE.Group();
    scene.add(dynamic);
    state.current = { renderer, labels, camera, scene, dynamic };
    const observer = new ResizeObserver(([item]) => {
      const { width, height } = item.contentRect;
      if (!width || !height) return;
      renderer.setSize(width, height);
      labels.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.render(scene, camera);
      labels.render(scene, camera);
    });
    observer.observe(container);
    return () => {
      observer.disconnect();
      clear(dynamic);
      road.geometry.dispose();
      road.material.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      labels.domElement.remove();
      state.current = null;
    };
  }, []);

  useEffect(() => {
    const current = state.current;
    if (!current) return;
    const { scene, camera, renderer, labels, dynamic } = current;
    clear(dynamic);
    function plate(
      width: number,
      length: number,
      color: string,
      opacity: number,
      x: number,
      z: number,
    ) {
      const slab = new THREE.Mesh(
        new THREE.PlaneGeometry(width, length),
        new THREE.MeshBasicMaterial({
          color,
          transparent: true,
          opacity,
          depthWrite: false,
        }),
      );
      slab.rotation.x = -Math.PI / 2;
      slab.position.set(x, 0.021, z);
      dynamic.add(slab);
    }
    function tag(text: string, at: THREE.Vector3, id?: number) {
      const element = document.createElement(
        id === undefined ? "span" : "button",
      );
      element.className = "perspective-label";
      element.textContent = text;
      if (id !== undefined) {
        element.setAttribute("aria-label", `Inspect ${text}`);
        element.addEventListener("click", () => onSelect(id));
      }
      const label = new CSS2DObject(element);
      label.position.copy(at);
      dynamic.add(label);
    }
    if (layers.guide)
      plate(
        1.8,
        EGO_DEPTH - ROAD_FRONT,
        "#3b8bd8",
        0.22,
        0,
        (EGO_DEPTH + ROAD_FRONT) / 2,
      );
    const ego = new THREE.Mesh(
      new THREE.BoxGeometry(0.72, 0.35, 1.1),
      new THREE.MeshBasicMaterial({ color: "#a4b0ff" }),
    );
    ego.position.set(0, 0.175, EGO_DEPTH);
    dynamic.add(ego);
    tag("You", new THREE.Vector3(0, 0.8, EGO_DEPTH));
    for (const actor of actors) {
      const focused = actor.id === selected;
      const color = boxColor(actor, layers);
      const flagged = layers.heat && actor.assessment.overlap === "possible";
      if (flagged) {
        const position = toWorld(actor.position);
        plate(2.3, 2.2, "#ff9c55", 0.28, position.x, position.z);
        plate(1.5, 1.4, "#ffb561", 0.38, position.x, position.z);
      }
      const box = new THREE.Mesh(
        new THREE.BoxGeometry(
          actor.label === "person" ? 0.25 : 0.5,
          0.32,
          0.75,
        ),
        new THREE.MeshBasicMaterial({ color }),
      );
      if (focused) box.scale.setScalar(1.3);
      box.position.copy(toWorld(actor.position, 0.23));
      dynamic.add(box);
      if (focused || flagged)
        tag(
          `${actor.label} #${actor.id}`,
          toWorld(actor.position, 0.83),
          actor.id,
        );
      if (!focused) continue;
      for (const line of selectedPaths(actor, layers)) {
        const geometry = new THREE.BufferGeometry().setFromPoints(
          line.points.map((point) => toWorld(point)),
        );
        const material = line.dashed
          ? new THREE.LineDashedMaterial({
              color: line.color,
              dashSize: 0.16,
              gapSize: 0.15,
            })
          : new THREE.LineBasicMaterial({ color: line.color });
        const path = new THREE.Line(geometry, material);
        if (line.dashed) path.computeLineDistances();
        dynamic.add(path);
      }
    }
    renderer.render(scene, camera);
    labels.render(scene, camera);
  }, [actors, selected, layers, onSelect]);

  return fallback ? (
    <TopMap {...props} />
  ) : (
    <div className="spatial" ref={host} />
  );
}

export function Spatial({
  actors,
  selected,
  top,
  onSelect,
}: Omit<SceneProps, "layers"> & { top: boolean }) {
  const [layers, setLayers] = useState<Layers>({
    guide: true,
    heat: true,
    trails: true,
    forecasts: false,
  });
  const options: [keyof Layers, string][] = [
    ["guide", "Path guide"],
    ["heat", "Overlap heat"],
    ["trails", "Observed trail"],
    ["forecasts", "Model paths"],
  ];
  const context = { actors, selected, onSelect, layers };
  return (
    <>
      <div className="scene-controls" aria-label="Road scene layers">
        {options.map(([key, label]) => (
          <button
            key={key}
            aria-pressed={layers[key]}
            onClick={() =>
              setLayers((previous) => ({ ...previous, [key]: !previous[key] }))
            }
          >
            {label}
          </button>
        ))}
      </div>
      <div className="scene-viewport">
        {top ? <TopMap {...context} /> : <Perspective {...context} />}
      </div>
      <div className="scene-key">
        <span>
          <i className="scene-ego" /> You
        </span>
        <span>
          <i className="scene-track" /> Tracked vehicle
        </span>
        {layers.heat && (
          <span>
            <i className="scene-heat" /> Possible overlap
          </span>
        )}
        {layers.trails && (
          <span>
            <i className="scene-trail" /> Selected vehicle trail
          </span>
        )}
        {layers.forecasts && (
          <span>
            <i className="scene-model" /> Synthetic model paths
          </span>
        )}
      </div>
    </>
  );
}
