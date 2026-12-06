export type Point = [number, number];
export type Actor = {
  id: number;
  label: string;
  box: [number, number, number, number];
  confidence: number;
  position: Point;
  history: Point[];
  trajectory_history: Point[];
  futures: Point[][];
  mode_probabilities: number[];
  mode_entropy: number | null;
  relative_inverse_depth: number | null;
  learned_overlap?: { score: number; flagged: boolean } | null;
  assessment: {
    direction: string;
    closing: string;
    gap_m: [number, number] | null;
    overlap: "possible" | "not_seen" | "unclear";
    reason: string;
    motion_vector: Point | null;
  };
};
export type Observation = {
  type: "track_entered" | "possible_overlap";
  track_id: number;
  label: string;
  timestamp: number;
  frame_id: number;
};
export type Status =
  "created" | "running" | "paused" | "complete" | "stopped" | "failed";
export type Frame = {
  type: "frame";
  session_id: string;
  frame_id: number;
  timestamp: number;
  image: string;
  resolution: [number, number];
  objects: Actor[];
  road: Point[][];
  optical_flow: number | null;
  flow_vectors: [number, number, number, number][];
  semantic_mask: string | null;
  depth_map: string | null;
  semantic_age_frames: number | null;
  depth_age_frames: number | null;
  events: Observation[];
  risk: Record<string, number> | null;
  learned_overlap_available?: boolean;
  inference_ms: number;
  processing_fps: number;
  dropped_frames: number;
  segmentation_available: boolean;
  depth_available: boolean;
  forecast_model: "synthetic_smoke" | "unavailable";
};
export type WarningReview = {
  warning: Observation;
  frame: Frame;
  lead_up: Frame | null;
  context_start: Frame | null;
};
export type Session = {
  id: string;
  mode: "upload" | "live";
  profile: string;
  status: Status;
  created: number;
  error: string | null;
};
export type Video = { id: string; name: string; duration: number };
export type Message =
  | Frame
  | { type: "status"; status: Status; error?: string }
  | { type: "heartbeat" };
export type ModelStatus = {
  detector: string;
  segmentation: string;
  depth: string;
  forecast: string;
  calibration: string;
  selection: "synthetic_smoke" | "disabled";
};
