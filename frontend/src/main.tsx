import {
  type ChangeEvent,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowDownToLine,
  ArrowUpRight,
  Box,
  Camera,
  CircleDot,
  Clock3,
  Crosshair,
  Film,
  Focus,
  Pause,
  Play,
  Square,
  Upload,
} from "lucide-react";
import type {
  Actor,
  Frame,
  Message,
  ModelStatus,
  Observation,
  Session,
  Status,
  Video,
  WarningReview,
} from "./contracts";
import { clock, wsAddress } from "./format.mjs";
import { Spatial } from "./Spatial";
import { PerceptionGrid } from "./PerceptionGrid";
import "./style.css";

const testClips = {
  "trajectory-lane-change": {
    label: "Lane change",
    check:
      "Watch the silver car’s trail as it moves toward the left of the frame.",
    credit: "Wikimedia Commons · marked public domain",
    url: "https://commons.wikimedia.org/wiki/File:Multiple_cars_rear-end_collision_on_highway.webm",
  },
  "trajectory-follow-traffic": {
    label: "Following traffic",
    check:
      "Pick a car or truck, then check that the trail stays attached to that vehicle.",
    credit: "Illegitimate Barrister · CC BY-SA 4.0",
    url: "https://commons.wikimedia.org/wiki/File:Driving_from_Broad_Creek_to_Jennifer_Road_in_Annapolis,_Maryland_(1_June_2026).webm",
  },
  "dashcam-highway": {
    label: "Highway dashcam",
    check:
      "Compare the four views and check whether nearby vehicles are flagged as traffic slows.",
    credit: "Illegitimate Barrister · CC BY-SA 4.0",
    url: "https://commons.wikimedia.org/wiki/File:Driving_from_Broad_Creek_to_Jennifer_Road_in_Annapolis,_Maryland_(1_June_2026).webm",
  },
  "dashcam-town": {
    label: "Town dashcam",
    check:
      "Compare the road, vegetation and vehicles in the segmentation panel.",
    credit: "Renato Lozinšek · CC BY 3.0",
    url: "https://commons.wikimedia.org/wiki/File:On_the_Road-_Driving_through_Kranj.webm",
  },
  "dashcam-collision": {
    label: "Collision test · cut-in",
    check:
      "Watch the vehicle cutting in from the right. Compare the warning time with the manually marked impact around 3.5 s.",
    credit: "Wikimedia Commons · marked public domain",
    url: "https://commons.wikimedia.org/wiki/File:The_van_in_front_suddenly_changed_lanes_and_caused_the_vehicle_to_rear-end_collision.webm",
    impact: 3.5,
  },
  sample: {
    label: "Street traffic",
    check:
      "Check whether boxes stay with nearby buses and cars through the scene.",
    credit: "Editor · CC BY 3.0",
    url: "https://commons.wikimedia.org/wiki/File:Street_traffic.webm",
  },
};

const overlapLabels = {
  possible: "Yes · possible overlap",
  not_seen: "No overlap seen",
  unclear: "Cannot tell yet",
};

function gapLabel(actor: Actor) {
  const gap = actor.assessment.gap_m;
  return gap ? `About ${gap[0]}–${gap[1]} m` : "Can't estimate from this view";
}

function AssessmentPanel({
  actor,
  onSelect,
  others,
  ready,
  learnedAvailable,
}: {
  actor?: Actor;
  others: Actor[];
  ready: boolean;
  learnedAvailable: boolean;
  onSelect: (id: number) => void;
}) {
  return (
    <Panel title="Vehicle details" icon={null}>
      {actor ? (
        <div className="assessment-body">
          <div className="assessment-summary">
            <div>
              <span>Vehicle</span>
              <strong className="vehicle-label">
                {actor.label} #{actor.id}
              </strong>
            </div>
            <div>
              <span>Direction</span>
              <strong>{actor.assessment.direction}</strong>
            </div>
            <div>
              <span>Estimated gap from us</span>
              <strong>{gapLabel(actor)}</strong>
            </div>
            <div>
              <span>Projected overlap · next 2 s</span>
              <strong className={`overlap-${actor.assessment.overlap}`}>
                {overlapLabels[actor.assessment.overlap]}
              </strong>
            </div>
          </div>
          <div className="assessment-explanation">
            <strong>
              {actor.assessment.closing === "Unknown"
                ? "Why the estimate is uncertain"
                : actor.assessment.closing}
            </strong>
            <span>{actor.assessment.reason}</span>
          </div>
          {learnedAvailable &&
            ["car", "truck", "bus", "motorcycle"].includes(actor.label) && (
              <div className="assessment-explanation">
                <strong>Dashcam model · next 2 s · experimental</strong>
                <span>
                  {actor.learned_overlap
                    ? actor.learned_overlap.flagged
                      ? "Possible overlap flagged"
                      : "No flag from model"
                    : "Model needs more tracking history"}
                </span>
              </div>
            )}
          <div className="assessment-footer">
            <span>
              Distance is approximate. Overlap assumes we continue straight.
            </span>
            {others.length > 1 && (
              <select
                aria-label="Vehicle to inspect"
                value={actor.id}
                onChange={(event) => onSelect(Number(event.target.value))}
              >
                {others.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.label} #{item.id}
                    {item.assessment.overlap === "possible"
                      ? " · possible overlap"
                      : ""}
                    {item.learned_overlap?.flagged ? " · model flag" : ""}
                  </option>
                ))}
              </select>
            )}
          </div>
        </div>
      ) : (
        <div className="empty-line">
          {ready
            ? "No vehicle is reliably tracked in this frame."
            : "Start a video to see distance and possible overlap."}
        </div>
      )}
    </Panel>
  );
}

async function request<T>(
  path: string,
  form?: FormData | Record<string, unknown>,
): Promise<T> {
  const response = await fetch(
    `/api/v1${path}`,
    form
      ? {
          method: "POST",
          ...(form instanceof FormData
            ? { body: form }
            : {
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(form),
              }),
        }
      : undefined,
  );
  if (!response.ok) {
    const data: { detail?: unknown } = await response.json().catch(() => ({}));
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : `Request failed (${response.status})`,
    );
  }
  return response.json();
}

function uploadVideo(
  file: File,
  progress: (percentage: number) => void,
): Promise<Video> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/api/v1/videos/upload");
    request.responseType = "json";
    request.upload.onprogress = (event) => {
      if (event.lengthComputable)
        progress(Math.round((event.loaded * 100) / event.total));
    };
    request.onload = () => {
      if (request.status === 201) resolve(request.response as Video);
      else
        reject(
          new Error(
            request.response?.detail ?? `Upload failed (${request.status})`,
          ),
        );
    };
    request.onerror = () =>
      reject(new Error("The upload connection disconnected."));
    const form = new FormData();
    form.append("file", file);
    request.send(form);
  });
}

function Panel({
  title,
  icon,
  extra,
  children,
}: {
  title: string;
  icon: ReactNode;
  extra?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="panel">
      <header className="panel-head">
        {icon}
        <h2>{title}</h2>
        {extra}
      </header>
      {children}
    </section>
  );
}

function FrameView({
  packet,
  overlay,
  radar = false,
  showBoxes = true,
  selected,
  onSelect,
}: {
  packet: Frame | null;
  overlay: boolean;
  radar?: boolean;
  showBoxes?: boolean;
  selected: number | null;
  onSelect: (value: number) => void;
}) {
  const frame = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 1, height: 1 });
  useEffect(() => {
    if (!frame.current) return;
    const observer = new ResizeObserver(([item]) =>
      setSize({
        width: item.contentRect.width,
        height: item.contentRect.height,
      }),
    );
    observer.observe(frame.current);
    return () => observer.disconnect();
  }, []);
  const ratio = packet ? packet.resolution[0] / packet.resolution[1] : 1;
  const fitted = {
    width: Math.min(size.width, size.height * ratio),
    height: Math.min(size.height, size.width / ratio),
  };
  return (
    <div className="frame" ref={frame}>
      {packet ? (
        <div className="fitted" style={fitted}>
          <img
            src={`data:image/jpeg;base64,${packet.image}`}
            alt="Traffic source frame"
          />
          {overlay && (
            <svg
              viewBox="0 0 1000 1000"
              preserveAspectRatio="none"
              aria-label="Detected road users and road region"
            >
              <defs>
                <marker
                  id="track-motion-tip"
                  orient="auto"
                  markerWidth="7"
                  markerHeight="7"
                  refX="6"
                  refY="3"
                >
                  <path d="M0 0 L6 3 L0 6 Z" fill="#fff" />
                </marker>
              </defs>
              {radar &&
                packet.road.map((points, index) => (
                  <polygon
                    key={index}
                    points={points
                      .map(([x, y]) => `${x * 1000},${y * 1000}`)
                      .join(" ")}
                    fill="#23e8cf"
                    opacity=".18"
                  />
                ))}
              {radar && (
                <g className="radar-grid" aria-label="Simulated radar guide">
                  <path
                    className="radar-sector"
                    d="M 500 995 L 115 490 Q 500 175 885 490 Z"
                  />
                  <path d="M 375 831 Q 500 726 625 831 M 280 706 Q 500 526 720 706 M 195 594 Q 500 345 805 594 M 115 490 Q 500 175 885 490" />
                  <path className="radar-axis" d="M 500 995 V 335" />
                  <path className="radar-sweep" d="M 500 995 L 500 335" />
                  {packet.objects.map(
                    ({ id, box, label }) =>
                      ["car", "bus", "truck", "motorcycle", "bicycle"].includes(
                        label,
                      ) && (
                        <g
                          key={id}
                          transform={`translate(${(box[0] + box[2]) * 500} ${box[3] * 1000})`}
                        >
                          <ellipse rx="21" ry="28" />
                          <ellipse className="radar-echo" rx="31" ry="42" />
                        </g>
                      ),
                  )}
                </g>
              )}
              {showBoxes &&
                packet.objects.map((actor) => {
                  const [x, y, endX, endY] = actor.box.map(
                    (value) => value * 1000,
                  );
                  return (
                    <g key={actor.id}>
                      <rect
                        className="box"
                        x={x}
                        y={y}
                        width={endX - x}
                        height={endY - y}
                        stroke={
                          actor.assessment.overlap === "possible"
                            ? "#ffbd75"
                            : actor.id === selected
                              ? "#fff"
                              : "#62eddd"
                        }
                        strokeWidth="1.25"
                        vectorEffect="non-scaling-stroke"
                        onClick={() => onSelect(actor.id)}
                      >
                        <title>
                          {actor.label} #{actor.id} (
                          {Math.round(actor.confidence * 100)}%)
                        </title>
                      </rect>
                      {(actor.id === selected ||
                        actor.assessment.overlap === "possible") && (
                        <text
                          className="track-caption"
                          x={Math.min(x, 840)}
                          y={Math.max(38, y - 9)}
                        >
                          {actor.label} #{actor.id}
                        </text>
                      )}
                      {actor.id === selected &&
                        actor.assessment.motion_vector && (
                          <line
                            className="track-arrow"
                            x1={(x + endX) / 2}
                            y1={endY}
                            x2={
                              (x + endX) / 2 +
                              actor.assessment.motion_vector[0] * 1000
                            }
                            y2={endY + actor.assessment.motion_vector[1] * 1000}
                            markerEnd="url(#track-motion-tip)"
                          />
                        )}
                    </g>
                  );
                })}
            </svg>
          )}
        </div>
      ) : (
        <div className="empty">
          <Film size={20} />
          No video loaded
        </div>
      )}
    </div>
  );
}

function App() {
  const [page, setPage] = useState<"analysis" | "sessions" | "models">(
    "analysis",
  );
  const [session, setSession] = useState<Session | null>(null);
  const [history, setHistory] = useState<Session[]>([]);
  const [models, setModels] = useState<ModelStatus | null>(null);
  const [video, setVideo] = useState<Video | null>(null);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [review, setReview] = useState<WarningReview | null>(null);
  const [reviewMoment, setReviewMoment] = useState<
    "context" | "tracked" | "warning"
  >("warning");
  const [reviewLoading, setReviewLoading] = useState(false);
  const [events, setEvents] = useState<Observation[]>([]);
  const [status, setStatus] = useState<Status | "idle">("idle");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [radar, setRadar] = useState(false);
  const [boxes, setBoxes] = useState(true);
  const [fourViews, setFourViews] = useState(true);
  const [trajectoryRevision, setTrajectoryRevision] = useState(0);
  const [testClip, setTestClip] = useState<keyof typeof testClips>(() => {
    const requested = new URLSearchParams(location.search).get("clip");
    return requested && Object.hasOwn(testClips, requested)
      ? (requested as keyof typeof testClips)
      : "dashcam-highway";
  });
  const credits = video
    ? testClips[video.id as keyof typeof testClips]
    : undefined;
  const impact =
    video?.id === "dashcam-collision"
      ? testClips["dashcam-collision"].impact
      : null;
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [top, setTop] = useState(true);
  const [profile, setProfile] = useState("lite");
  const [seekPosition, setSeekPosition] = useState<number | null>(null);
  const [showTracks, setShowTracks] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  const socket = useRef<WebSocket | null>(null);
  const cameraSocket = useRef<WebSocket | null>(null);
  const camera = useRef<MediaStream | null>(null);
  const liveTimer = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );
  const current = useRef<Session | null>(null);
  const pendingEvents = useRef<Observation[]>([]);
  const reviewHeading = useRef<HTMLElement>(null);

  useEffect(() => {
    if (review) reviewHeading.current?.scrollIntoView({ block: "nearest" });
  }, [review]);

  function releaseCamera() {
    clearTimeout(liveTimer.current);
    cameraSocket.current?.close();
    cameraSocket.current = null;
    camera.current?.getTracks().forEach((track) => track.stop());
    camera.current = null;
  }

  useEffect(
    () => () => {
      socket.current?.close();
      releaseCamera();
    },
    [],
  );

  useEffect(() => {
    setError("");
    if (page === "sessions")
      request<Session[]>("/sessions")
        .then(setHistory)
        .catch((error) => setError(error.message));
    if (page === "models")
      request<ModelStatus>("/models")
        .then(setModels)
        .catch((error) => setError(error.message));
  }, [page]);

  function connect(id: string) {
    const stream = new WebSocket(wsAddress(id));
    socket.current = stream;
    let finished = false;
    stream.onmessage = ({ data }) => {
      if (socket.current !== stream) return;
      const packet = JSON.parse(data) as Message;
      if (packet.type === "frame") {
        setFrame(packet);
        if (packet.events.length) {
          pendingEvents.current = [
            ...pendingEvents.current,
            ...packet.events,
          ].slice(-200);
          setEvents(pendingEvents.current);
        }
      } else if (packet.type === "status") {
        setStatus(packet.status);
        if (packet.error) setError(packet.error);
        if (["complete", "stopped", "failed"].includes(packet.status)) {
          finished = true;
          releaseCamera();
          request<Observation[]>(`/sessions/${id}/events`)
            .then((rows) => {
              if (socket.current === stream) setEvents(rows.slice(-200));
            })
            .catch(() => {});
        }
      }
    };
    stream.onclose = () => {
      if (socket.current === stream && !finished)
        setError(
          `Analysis connection closed. Session: ${id}. Check the backend is running.`,
        );
    };
  }

  async function enableCamera(id: string, media: MediaStream) {
    camera.current = media;
    const capture = document.createElement("video");
    capture.muted = true;
    capture.playsInline = true;
    capture.srcObject = media;
    await capture.play();
    const canvas = document.createElement("canvas");
    canvas.width = 640;
    canvas.height = Math.round(
      (640 * capture.videoHeight) / capture.videoWidth,
    );
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Camera frame capture is unavailable.");
    const input = new WebSocket(wsAddress(id, true));
    cameraSocket.current = input;
    function push() {
      if (input.readyState !== WebSocket.OPEN) return;
      context!.drawImage(capture, 0, 0, canvas.width, canvas.height);
      canvas.toBlob(
        (blob) => {
          if (blob && input.readyState === WebSocket.OPEN) input.send(blob);
        },
        "image/jpeg",
        0.78,
      );
    }
    input.onopen = push;
    input.onmessage = ({ data }) => {
      const reply = JSON.parse(data);
      if (reply.type === "ack") liveTimer.current = setTimeout(push, 200);
      if (reply.type === "error") setError(reply.message);
    };
    input.onerror = () => {
      setError("The camera connection failed.");
      releaseCamera();
    };
  }

  async function analyze(source: "sample" | "live" | File) {
    setError("");
    setPage("analysis");
    setBusy(true);
    let media: MediaStream | undefined;
    let created: Session | undefined;
    let stage = "Test video";
    try {
      if (source === "live") {
        stage = "Camera access";
        if (!navigator.mediaDevices)
          throw new Error("Camera capture requires localhost or HTTPS.");
        media = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" } },
          audio: false,
        });
      }
      if (current.current) {
        await request(`/sessions/${current.current.id}/stop`, {}).catch(
          () => {},
        );
      }
      socket.current?.close();
      socket.current = null;
      releaseCamera();
      setFrame(null);
      setReview(null);
      setReviewLoading(false);
      setVideo(null);
      setEvents([]);
      setSelected(null);
      pendingEvents.current = [];
      setSeekPosition(null);
      let input: Video | null = null;
      if (source === "sample")
        input = await request<Video>(`/videos/sample?clip=${testClip}`, {});
      if (source instanceof File) {
        stage = "Video upload or format validation";
        setUploadProgress(0);
        input = await uploadVideo(source, setUploadProgress);
        setUploadProgress(null);
      }
      setVideo(input);
      stage = "Session setup";
      created = await request<Session>("/sessions", {
        mode: input ? "upload" : "live",
        video_id: input?.id,
        profile,
      });
      current.current = created;
      setSession(created);
      setStatus("created");
      connect(created.id);
      stage = "Model startup";
      await request(`/sessions/${created.id}/start`, {});
      if (media) {
        stage = "Camera streaming";
        await enableCamera(created.id, media);
      }
    } catch (problem) {
      media?.getTracks().forEach((track) => track.stop());
      if (created)
        await request(`/sessions/${created.id}/stop`, {}).catch(() => {});
      setError(
        `${stage} · ${problem instanceof Error ? problem.message : "Analysis could not start."}${created ? ` Session: ${created.id}.` : ""}`,
      );
    } finally {
      setUploadProgress(null);
      setBusy(false);
    }
  }

  function choose(event: ChangeEvent<HTMLInputElement>) {
    const input = event.target.files?.[0];
    event.target.value = "";
    if (input) void analyze(input);
  }

  async function command(action: string, value: Record<string, unknown> = {}) {
    if (!session) return;
    if (action === "seek") {
      setReview(null);
      setFrame(null);
      setTrajectoryRevision((revision) => revision + 1);
    }
    try {
      const updated = await request<Session>(
        `/sessions/${session.id}/${action}`,
        value,
      );
      setStatus(updated.status);
      if (action === "resume") setReview(null);
      if (action === "stop") releaseCamera();
    } catch (problem) {
      setError((problem as Error).message);
    }
  }

  async function reviewWarning(event: Observation) {
    if (!session || reviewLoading) return;
    setReviewLoading(true);
    setError("");
    const id = session.id;
    try {
      const saved = await request<WarningReview>(
        `/sessions/${id}/warnings/${event.frame_id}/${event.track_id}`,
      );
      if (current.current?.id !== id) return;
      const latest = await request<Session>(`/sessions/${id}`);
      if (latest.status === "running") {
        try {
          const paused = await request<Session>(`/sessions/${id}/pause`, {});
          setStatus(paused.status);
        } catch {
          const observed = await request<Session>(`/sessions/${id}`);
          if (observed.status === "running")
            throw new Error("Could not pause the session.");
          setStatus(observed.status);
        }
      }
      if (current.current?.id !== id) return;
      setReview(saved);
      setReviewMoment(
        saved.lead_up ? "tracked" : saved.context_start ? "context" : "warning",
      );
      setFourViews(true);
    } catch (problem) {
      setError((problem as Error).message);
    } finally {
      setReviewLoading(false);
    }
  }

  async function exportReport(id: string, format = "json") {
    try {
      const report = await request<{ url: string }>(`/sessions/${id}/export`, {
        format,
      });
      const link = document.createElement("a");
      link.href = report.url;
      link.download = "";
      link.click();
    } catch (problem) {
      setError((problem as Error).message);
    }
  }

  async function selectForecast(forecast: ModelStatus["selection"]) {
    try {
      setModels(await request<ModelStatus>("/models/select", { forecast }));
    } catch (problem) {
      setError((problem as Error).message);
    }
  }

  const reviewFrame =
    review &&
    (reviewMoment === "context"
      ? (review.context_start ?? review.frame)
      : reviewMoment === "tracked"
        ? (review.lead_up ?? review.frame)
        : review.frame);
  const warningActor = review?.frame.objects.find(
    (item) => item.id === review.warning.track_id,
  );
  const observedReviewActor = reviewFrame?.objects.find(
    (item) => item.id === review?.warning.track_id,
  );
  const displayedFrame =
    reviewFrame && warningActor
      ? {
          ...reviewFrame,
          objects: reviewFrame.objects.map((item) =>
            item.id === warningActor.id
              ? { ...item, label: warningActor.label }
              : item,
          ),
        }
      : reviewFrame || frame;
  const actors = displayedFrame?.objects ?? [];
  const vehicles = actors
    .filter((item) => item.label !== "person")
    .sort((a, b) => {
      const priority =
        Number(b.assessment.overlap === "possible") -
        Number(a.assessment.overlap === "possible");
      return (
        priority ||
        (a.assessment.gap_m?.[0] ?? 1000) - (b.assessment.gap_m?.[0] ?? 1000)
      );
    });
  const selectedActor = actors.find(
    (item) => item.id === (review?.warning.track_id ?? selected),
  );
  const actor = review ? selectedActor : (selectedActor ?? vehicles[0]);
  const inspectorActors =
    actor?.label === "person" ? [actor, ...vehicles] : vehicles;
  const active = status === "running" || status === "paused";
  const time = displayedFrame?.timestamp ?? 0;
  const duration = video?.duration ?? 0;
  const alerts = events.filter((item) => item.type === "possible_overlap");

  function commitSeek(value: number) {
    if (duration > 0 && active) {
      void command("seek", {
        timestamp: Math.max(0, Math.min(value, duration - 0.01)),
      });
    }
    setSeekPosition(null);
  }

  return (
    <>
      <header className="topbar">
        <a className="brand" href="/">
          DriveForesight
        </a>
        <nav className="site-nav" aria-label="Workspace">
          {(
            [
              ["analysis", "Analysis"],
              ["sessions", "Sessions"],
              ["models", "Models"],
            ] as const
          ).map(([id, name]) => (
            <button
              key={id}
              aria-current={page === id ? "page" : undefined}
              onClick={() => setPage(id)}
            >
              {name}
            </button>
          ))}
        </nav>
      </header>
      <div className="shell">
        <main>
          <div className="main-head">
            <div>
              <h1>
                {page === "analysis"
                  ? "Traffic analysis"
                  : page === "sessions"
                    ? "Session history"
                    : "Models"}
              </h1>
            </div>
            {page === "analysis" && (
              <div className="actions">
                <button disabled={busy} onClick={() => void analyze("live")}>
                  <Camera size={16} /> Live camera
                </button>
                <button
                  className="primary"
                  disabled={busy}
                  onClick={() => file.current?.click()}
                >
                  <Upload size={16} /> Upload video
                </button>
                <input
                  ref={file}
                  type="file"
                  accept=".mp4,.webm,.avi,.mkv,.mov"
                  hidden
                  onChange={choose}
                />
              </div>
            )}
          </div>
          {error && (
            <div className="alert" role="alert">
              {error}
            </div>
          )}
          {page === "analysis" && (
            <>
              <section
                className="source"
                onDragOver={(event) => {
                  if (event.dataTransfer.types.includes("Files"))
                    event.preventDefault();
                }}
                onDrop={(event) => {
                  if (!event.dataTransfer.types.includes("Files")) return;
                  event.preventDefault();
                  const droppedFile = event.dataTransfer.files[0];
                  if (!busy && droppedFile) void analyze(droppedFile);
                }}
              >
                <div className="source-label">
                  <div>
                    <strong>
                      {video?.name ??
                        (session?.mode === "live"
                          ? "Live camera"
                          : "Test video")}
                    </strong>
                    <span>
                      {uploadProgress !== null
                        ? `Uploading video · ${uploadProgress}%`
                        : busy
                          ? "Preparing analysis…"
                          : credits
                            ? credits.credit
                            : session
                              ? "Your recording"
                              : "Drop a video here or run the sample clip."}
                    </span>
                  </div>
                </div>
                <div className="source-actions">
                  <span className={`status ${status}`}>
                    <i />
                    {status === "idle" ? "Standby" : status}
                  </span>
                  {credits && (
                    <a
                      className="icon-button"
                      href={credits.url}
                      target="_blank"
                      rel="noreferrer"
                      title="Sample attribution"
                    >
                      <ArrowUpRight size={16} />
                    </a>
                  )}
                  <select
                    aria-label="Test clip"
                    value={testClip}
                    disabled={busy || active}
                    onChange={(event) =>
                      setTestClip(event.target.value as keyof typeof testClips)
                    }
                  >
                    <optgroup label="Drive samples">
                      {Object.entries(testClips)
                        .filter(([id]) => !id.startsWith("trajectory-"))
                        .map(([id, clip]) => (
                          <option key={id} value={id}>
                            {clip.label}
                          </option>
                        ))}
                    </optgroup>
                    <optgroup label="Local trajectory tests">
                      {Object.entries(testClips)
                        .filter(([id]) => id.startsWith("trajectory-"))
                        .map(([id, clip]) => (
                          <option key={id} value={id}>
                            {clip.label}
                          </option>
                        ))}
                    </optgroup>
                  </select>
                  <button
                    disabled={busy || active}
                    onClick={() => void analyze("sample")}
                  >
                    <Play size={15} /> Run sample
                  </button>
                </div>
              </section>
              {(!video || credits) && (
                <p className="test-case-note">
                  <strong>What to check</strong>{" "}
                  {(credits ?? testClips[testClip]).check}
                </p>
              )}
              {review && (
                <section
                  className="warning-review"
                  aria-label="Warning review"
                  ref={reviewHeading}
                >
                  <div>
                    <strong>
                      {review.warning.label} #{review.warning.track_id} ·
                      warning at {review.warning.timestamp.toFixed(1)} s
                    </strong>
                    <p>
                      {warningActor?.assessment.reason ??
                        "The app flagged a possible overlap for this vehicle."}
                    </p>
                    <small>
                      {`Paused at ${time.toFixed(1)} s`}
                      {reviewMoment !== "warning" &&
                        ` · ${(review.warning.timestamp - time).toFixed(1)} s before the warning`}
                      {!actor && " · Vehicle not tracked at this moment"}
                      {observedReviewActor &&
                        warningActor &&
                        observedReviewActor.label !== warningActor.label &&
                        ` · Earlier frame classified this same track as ${observedReviewActor.label}`}
                    </small>
                  </div>
                  <div className="player-options">
                    {review.context_start &&
                      review.context_start.frame_id !==
                        review.lead_up?.frame_id && (
                        <button
                          aria-pressed={reviewMoment === "context"}
                          onClick={() => setReviewMoment("context")}
                        >
                          Start of lead-up
                        </button>
                      )}
                    {review.lead_up && (
                      <button
                        aria-pressed={reviewMoment === "tracked"}
                        onClick={() => setReviewMoment("tracked")}
                      >
                        Before warning
                      </button>
                    )}
                    <button
                      aria-pressed={reviewMoment === "warning"}
                      onClick={() => setReviewMoment("warning")}
                    >
                      At warning
                    </button>
                    <button onClick={() => setReview(null)}>
                      Back to playback
                    </button>
                  </div>
                </section>
              )}
              <div
                className={
                  fourViews
                    ? "review-layout review-layout-grid"
                    : "review-layout"
                }
              >
                <div className="review-video">
                  <Panel
                    title={
                      fourViews
                        ? "Perception views"
                        : video?.id.startsWith("dashcam-") ||
                            session?.mode === "live"
                          ? "Front camera view"
                          : "Video"
                    }
                    icon={null}
                    extra={
                      <div className="player-options">
                        <button
                          className="inline"
                          aria-pressed={fourViews}
                          onClick={() => setFourViews(true)}
                        >
                          Four views
                        </button>
                        <button
                          className="inline"
                          aria-pressed={!fourViews}
                          onClick={() => setFourViews(false)}
                        >
                          Video
                        </button>
                        {!fourViews && (
                          <button
                            className="inline"
                            aria-pressed={boxes}
                            onClick={() => setBoxes(!boxes)}
                          >
                            Vehicle boxes
                          </button>
                        )}
                      </div>
                    }
                  >
                    {fourViews ? (
                      <PerceptionGrid
                        key={`${session?.id}-${trajectoryRevision}`}
                        packet={displayedFrame}
                        reviewTrackId={review?.warning.track_id}
                      />
                    ) : (
                      <FrameView
                        packet={displayedFrame}
                        overlay={boxes || radar || review !== null}
                        radar={radar}
                        showBoxes={boxes || review !== null}
                        selected={actor?.id ?? null}
                        onSelect={setSelected}
                      />
                    )}
                  </Panel>
                  <section className="transport" aria-label="Timeline controls">
                    <button
                      className="icon-button"
                      disabled={!active}
                      aria-label={status === "paused" ? "Resume" : "Pause"}
                      onClick={() =>
                        void command(status === "paused" ? "resume" : "pause")
                      }
                    >
                      {status === "paused" ? (
                        <Play size={17} />
                      ) : (
                        <Pause size={17} />
                      )}
                    </button>
                    <button
                      className="icon-button"
                      disabled={!active}
                      aria-label="Stop"
                      onClick={() => void command("stop")}
                    >
                      <Square size={14} />
                    </button>
                    <span>{clock(time)}</span>
                    <input
                      aria-label="Seek timestamp"
                      type="range"
                      min={0}
                      max={duration || Math.max(time, 1)}
                      step={0.1}
                      value={seekPosition ?? time}
                      disabled={!duration || !active}
                      onChange={(event) =>
                        setSeekPosition(Number(event.currentTarget.value))
                      }
                      onPointerUp={(event) =>
                        commitSeek(Number(event.currentTarget.value))
                      }
                      onKeyUp={(event) => {
                        if (
                          event.key.startsWith("Arrow") ||
                          event.key === "Home" ||
                          event.key === "End"
                        )
                          commitSeek(Number(event.currentTarget.value));
                      }}
                    />
                    <span>{video?.duration ? clock(video.duration) : "—"}</span>
                    <button
                      disabled={!session || !frame}
                      onClick={() => session && void exportReport(session.id)}
                    >
                      <ArrowDownToLine size={16} /> Export
                    </button>
                  </section>
                  {impact !== null && (
                    <div className="manual-impact-note">
                      <span>
                        Impact around {impact.toFixed(1)} s · manually marked
                      </span>
                      <button
                        disabled={!active}
                        onClick={() => commitSeek(impact - 2)}
                      >
                        Replay lead-up
                      </button>
                    </div>
                  )}
                </div>
                <div className="assessment">
                  <AssessmentPanel
                    actor={actor}
                    others={review && actor ? [actor] : inspectorActors}
                    ready={displayedFrame !== null}
                    learnedAvailable={
                      displayedFrame?.learned_overlap_available ?? false
                    }
                    onSelect={setSelected}
                  />
                </div>
              </div>
              <Panel title="Warnings" icon={null}>
                <div className="timeline">
                  {alerts.length ? (
                    [...alerts].reverse().map((item) => (
                      <button
                        key={`${item.frame_id}-${item.track_id}-${item.type}`}
                        className={
                          item.type === "possible_overlap"
                            ? "timeline-overlap"
                            : undefined
                        }
                        disabled={reviewLoading}
                        onClick={() => void reviewWarning(item)}
                      >
                        <span className="legend-dot" />
                        <span>
                          {item.label} #{item.track_id}{" "}
                          {item.type === "possible_overlap"
                            ? "· possible overlap"
                            : "entered view"}
                        </span>
                        <time>{item.timestamp.toFixed(1)} s</time>
                      </button>
                    ))
                  ) : (
                    <div className="empty-line">
                      No possible overlap flagged so far.
                    </div>
                  )}
                </div>
              </Panel>
              <details className="review-details">
                <summary>More tools</summary>
                <div className="tool-options">
                  <select
                    aria-label="Processing profile"
                    value={profile}
                    onChange={(event) => setProfile(event.target.value)}
                    disabled={busy || active}
                  >
                    <option value="lite">Lite profile</option>
                    <option value="balanced">Balanced profile</option>
                    <option value="performance">Performance profile</option>
                  </select>
                  <button
                    aria-pressed={radar}
                    onClick={() => {
                      setFourViews(false);
                      setRadar(!radar);
                    }}
                  >
                    Radar guide
                  </button>
                  <button
                    aria-pressed={showTracks}
                    onClick={() => setShowTracks(!showTracks)}
                  >
                    Show tracked vehicles
                  </button>
                </div>
                {showTracks && (
                  <Panel
                    title={
                      actor
                        ? `Track #${actor.id} · ${actor.label}`
                        : "Active tracks"
                    }
                    icon={<Crosshair size={17} />}
                  >
                    <div className="track-list">
                      {actors.map((item) => (
                        <button
                          key={item.id}
                          aria-pressed={selected === item.id}
                          onClick={() =>
                            setSelected(selected === item.id ? null : item.id)
                          }
                        >
                          {item.label} #{item.id}
                        </button>
                      ))}
                      {actor && (
                        <span>
                          {Math.round(actor.confidence * 100)}% detection
                          confidence · {actor.futures.length} forecast modes
                          {actor.relative_inverse_depth === null
                            ? ""
                            : ` · inverse depth ${actor.relative_inverse_depth.toFixed(2)}`}
                        </span>
                      )}
                      {!actors.length && <span>No active tracks</span>}
                    </div>
                  </Panel>
                )}
                <div className="lower">
                  <Panel
                    title={top ? "Road from above" : "3D road view"}
                    icon={<Box size={17} />}
                    extra={
                      <button
                        className="inline scene-view-toggle"
                        aria-label={
                          top ? "Switch to perspective" : "Switch to top view"
                        }
                        title={top ? "Perspective" : "Top view"}
                        onClick={() => setTop(!top)}
                      >
                        <Focus size={15} /> {top ? "3D view" : "Top view"}
                      </button>
                    }
                  >
                    <Spatial
                      actors={actors}
                      selected={actor?.id ?? null}
                      top={top}
                      onSelect={setSelected}
                    />
                    <footer>
                      <span>
                        Approximate positions · forward path assumes straight
                        travel
                      </span>
                    </footer>
                  </Panel>
                  <section className="panel">
                    <header className="panel-head">
                      <Activity size={17} />
                      <h2>Session metrics</h2>
                    </header>
                    <div className="metrics">
                      <div>
                        <span>Active tracks</span>
                        <strong>{frame ? actors.length : "—"}</strong>
                      </div>
                      <div>
                        <span>Processing rate</span>
                        <strong>
                          {frame ? `${frame.processing_fps.toFixed(1)}` : "—"}
                          <small> fps</small>
                        </strong>
                      </div>
                      <div>
                        <span>Frame latency</span>
                        <strong>
                          {frame ? Math.round(frame.inference_ms) : "—"}
                          <small> ms</small>
                        </strong>
                      </div>
                    </div>
                    <div className="risk">
                      <CircleDot size={15} />
                      <span>Synthetic model score</span>
                      <strong>
                        {frame?.risk
                          ? `${Math.round(frame.risk["2.4"] * 100)}% at 2.4 s`
                          : "Unavailable"}
                      </strong>
                    </div>
                    {frame?.forecast_model === "synthetic_smoke" && (
                      <div className="risk-note">
                        Synthetic smoke checkpoint · uncalibrated
                      </div>
                    )}
                  </section>
                </div>
              </details>
            </>
          )}
          {page === "sessions" && (
            <Panel title="Recent sessions" icon={<Clock3 size={17} />}>
              <div className="listing">
                {history.length ? (
                  history.map((item) => (
                    <div key={item.id}>
                      <span>
                        {item.mode === "live"
                          ? "Live camera"
                          : "Uploaded video"}{" "}
                        · {new Date(item.created * 1000).toLocaleString()}
                      </span>
                      <span className={`status ${item.status}`}>
                        <i />
                        {item.status}
                      </span>
                      <button onClick={() => void exportReport(item.id)}>
                        <ArrowDownToLine size={16} /> JSON
                      </button>
                      <button onClick={() => void exportReport(item.id, "csv")}>
                        Risk CSV
                      </button>
                      <button
                        onClick={() => void exportReport(item.id, "events")}
                      >
                        Events CSV
                      </button>
                      <button
                        onClick={() => void exportReport(item.id, "html")}
                      >
                        HTML
                      </button>
                    </div>
                  ))
                ) : (
                  <div>No analysis sessions yet.</div>
                )}
              </div>
            </Panel>
          )}
          {page === "models" && (
            <Panel title="Local models" icon={<Box size={17} />}>
              <div className="listing">
                {models ? (
                  <>
                    {Object.entries(models)
                      .filter(([name]) => name !== "selection")
                      .map(([name, value]) => (
                        <div key={name}>
                          <span>{name}</span>
                          <strong>{value.replaceAll("_", " ")}</strong>
                        </div>
                      ))}
                    <div>
                      <span>Forecast for new sessions</span>
                      <select
                        aria-label="Forecast for new sessions"
                        value={models.selection}
                        onChange={(event) =>
                          void selectForecast(
                            event.target.value as ModelStatus["selection"],
                          )
                        }
                      >
                        <option value="disabled">Disabled</option>
                        <option
                          value="synthetic_smoke"
                          disabled={models.forecast === "unavailable"}
                        >
                          Synthetic smoke
                        </option>
                      </select>
                    </div>
                  </>
                ) : (
                  <div>Reading model status…</div>
                )}
              </div>
            </Panel>
          )}
        </main>
      </div>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
