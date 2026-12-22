export type BranchKey = "supervised" | "isolation_forest" | "autoencoder" | "temporal";
export type ConnectionState = "idle" | "connecting" | "open" | "reconnecting" | "closed";
export type CameraMode = "orbit" | "follow" | "fpv" | "top";
export type QualityPreference = "auto" | "high" | "balanced" | "performance";
export type QualityTier = "high" | "balanced" | "performance";

export type TelemetryRow = {
  t_s: number;
  x_m: number;
  y_m: number;
  alt_m: number;
  vx_mps: number;
  vy_mps: number;
  vz_mps: number;
  heading_deg: number;
  roll_deg: number;
  pitch_deg: number;
  airspeed_mps: number;
  gyro_z_dps: number;
  accel_x_mps2: number;
  accel_y_mps2: number;
  accel_z_mps2: number;
  baro_alt_m: number;
  gps_sats: number;
  gps_hdop: number;
  motor_1: number;
  motor_2: number;
  motor_3: number;
  motor_4: number;
  battery_pct: number;
  battery_v: number;
  wp_index: number;
  wp_x_m: number;
  wp_y_m: number;
  wp_alt_m: number;
};

export interface ModelInfo {
  id: string;
  name: string;
  file?: string | null;
  format: string;
  window_ticks: number;
  window_stride: number;
  classes: string[];
  branches: Record<BranchKey, boolean>;
  thresholds: Record<string, number | null>;
  normal_feature_stats_available: boolean;
  metadata: Record<string, unknown>;
}

export interface FeatureImportanceEntry {
  feature: string;
  mean: number;
  std?: number;
}

export interface ModelDetail extends ModelInfo {
  provenance: {
    trained_by?: string | null;
    training_pipeline?: string | null;
    sha256?: string | null;
    version?: string | null;
    preprocessing?: Record<string, string> | null;
    limitations?: string[] | null;
  };
  feature_importance: FeatureImportanceEntry[];
  training_summary: {
    seed?: number;
    data?: Record<string, number>;
    binary?: Record<string, unknown> | null;
    macro_f1?: number | null;
    accuracy?: number | null;
    unsupervised?: Record<string, { name?: string; f1?: number; recall?: number; roc_auc?: number; false_positive_rate?: number }>;
  } | null;
  score_definitions: Record<string, string>;
}

export interface MetaPayload {
  version: string;
  mission_kinds: string[];
  anomaly_kinds: string[];
  alt_shapes: string[];
  alt_source: string;
  default_seed: number;
  normal_label: string;
  source_modes: Record<string, string>;
  score_definitions: Record<string, string>;
  live_telemetry_available: boolean;
  live_telemetry_note: string;
  telemetry_buffer_limits?: { max_telemetry_history: number; max_predictions: number };
}

export interface RecordingEntry {
  id: string;
  name: string;
  source: "dataset" | "upload" | "independent" | string;
  source_label: string;
  mission_kind: string | null;
  split?: string | null;
  ticks: number;
  duration_s: number;
  truth: Truth | null;
  truth_known: boolean;
  truth_origin: string | null;
  truth_injected: boolean;
  has_physical_truth: boolean;
}

export interface TruthAnchor {
  tick: number;
  t_s: number;
  x_m: number;
  y_m: number;
  alt_m: number;
  coordinate_source: string;
  measured_gps_position?: { x_m: number; y_m: number; alt_m: number } | null;
}

export interface Truth {
  kind: string | null;
  start_s: number | null;
  end_s: number | null;
  origin: string;
  engine?: string | null;
  injected: boolean;
  anchor?: TruthAnchor;
  truth_known?: boolean;
}

export interface GpsQuality {
  satellites: number;
  hdop: number;
  note: string;
}

export interface SensorConsistency {
  gps_baro_altitude_difference_m: number;
  gps_imu_accel_residual_mps2: number | null;
  compass_gyro_residual_dps: number | null;
  dt_s: number | null;
  note: string;
}

export interface SimulatorTruthError {
  available: boolean;
  gps_horizontal_error_m: number;
  gps_vertical_error_m: number;
  note: string;
}

export interface NavigationMetrics {
  spatial_deviation_m: number;
  spatial_deviation_source: string;
  cross_track_error_m: number | null;
  nearest_plan_distance_m: number | null;
  along_track_distance_m?: number | null;
  plan_available: boolean;
  distance_to_active_waypoint_m: number;
  altitude_error_m: number;
  altitude_error_definition: string;
  heading_error_deg: number;
  heading_error_definition: string;
  bearing_to_waypoint_deg: number;
  ground_speed_mps: number;
  airspeed_mps: number;
  airspeed_ground_diff_mps: number;
  vertical_speed_mps: number;
  wp_index: number;
  gps_quality: GpsQuality;
  sensor_consistency: SensorConsistency;
  simulator_truth: SimulatorTruthError | null;
}

export interface TelemetryEntry {
  tick: number;
  t_s: number;
  row: TelemetryRow;
  sim_truth_position: { x_m: number; y_m: number; alt_m: number } | null;
  navigation: NavigationMetrics;
}

export interface SupervisedDetectorPayload {
  name: string;
  label: string;
  anomaly_score: number;
  confidence: number;
  threshold: number;
  detected: boolean;
  probabilities: Record<string, number>;
}

export interface UnsupervisedDetectorPayload {
  name: string;
  anomaly_score: number;
  threshold: number;
  score_threshold_ratio: number | null;
  detected: boolean;
}

export interface DetectorMap {
  supervised: SupervisedDetectorPayload;
  isolation_forest: UnsupervisedDetectorPayload;
  autoencoder?: UnsupervisedDetectorPayload;
  temporal?: UnsupervisedDetectorPayload;
  [key: string]: SupervisedDetectorPayload | UnsupervisedDetectorPayload | undefined;
}

export interface Severity {
  level: "none" | "low" | "medium" | "high" | string;
  base_level?: string;
  persistence_windows?: number;
  persistence_bumped?: boolean;
  basis: string;
}

export interface AffectedSignal {
  feature: string;
  signal: string;
  description: string;
  unit: string;
  value: number;
  baseline_available: boolean;
  normal_mean: number | null;
  normal_std: number | null;
  normal_p01: number | null;
  normal_p05: number | null;
  normal_p95: number | null;
  normal_p99: number | null;
  z_score: number | null;
  status: string;
  outside_normal_p99_p01: boolean | null;
}

export interface ClassUncertainty {
  available: boolean;
  entropy_nats: number | null;
  normalized_entropy: number | null;
  note: string;
}

export interface Explanation {
  label: string;
  baseline_available: boolean;
  baseline_scope: string;
  baseline_normal_windows: number | null;
  affected_signals: AffectedSignal[];
  feature_deviations: AffectedSignal[];
  observed: {
    window_start_s: number;
    window_end_s: number;
    position: { x_m: number; y_m: number; alt_m: number };
    route_spatial_deviation_m: number;
    route_deviation_source: string;
    cross_track_error_m: number | null;
    distance_to_active_waypoint_m: number;
    altitude_error_m: number;
    heading_error_deg: number;
    ground_speed_mps: number;
    airspeed_mps: number;
    airspeed_ground_diff_mps: number;
    gps_satellites: number;
    gps_hdop: number;
    gps_imu_residual_mean_mps2: number;
    gps_baro_residual_max_m: number;
    compass_gyro_residual_max_dps: number;
    course_heading_diff_max_deg: number;
    motor_spread_max_normalized: number;
    motor_min_p10_normalized: number;
    motor_saturation_fraction: number;
    max_waypoint_index_jump_steps: number;
    max_waypoint_distance_jump_m: number;
    peak_horizontal_accel_mps2: number;
    plan_available: boolean;
  };
  predicted: {
    label: string;
    expected_behavior: string;
    confidence: number | null;
    confidence_meaning: string;
    anomaly_score: number | null;
    anomaly_score_meaning: string;
    class_probabilities: Record<string, number> | null;
    class_uncertainty: ClassUncertainty;
  };
  severity: Severity;
  notes: string[];
}

export interface Anchor {
  tick: number;
  t_s: number;
  x_m: number;
  y_m: number;
  alt_m: number;
  coordinate_source: string;
  sim_truth_position?: { x_m: number; y_m: number; alt_m: number } | null;
}

export interface PredictionEvent {
  tick: number;
  window_start_s: number;
  window_end_s: number;
  label: string;
  anomaly_prob: number;
  confidence: number;
  detected: boolean;
  isolation_forest_anomaly: boolean;
  autoencoder_anomaly?: boolean;
  temporal_anomaly?: boolean;
  detectors: DetectorMap;
  event_index: number;
  explanation: Explanation;
  severity: Severity;
  anchor: Anchor;
  window_ticks: number;
}

export interface AnomalySpan {
  label: string;
  start_s: number;
  end_s: number;
  windows: number;
  first_detected_s: number;
  ongoing: boolean;
  max_anomaly_prob?: number;
  mean_anomaly_prob?: number;
  max_score?: number;
  mean_score?: number;
  threshold?: number | null;
  severity?: Severity;
  max_score_ratio?: number | null;
  mean_score_ratio?: number | null;
  anchor: Anchor;
  model?: string;
}

export interface EventMetrics {
  available: boolean;
  reason: string | null;
  truth_events: number | null;
  detected_spans: number;
  matched_events: number | null;
  event_precision: number | null;
  event_recall: number | null;
  event_f1: number | null;
  category_accuracy: number | null;
  false_positive_spans: number | null;
  missed_events: number | null;
  detection_latencies_s: number[];
  mean_detection_latency_s: number | null;
  median_detection_latency_s: number | null;
  matches?: Array<Record<string, unknown>>;
  unmatched_spans?: Array<Record<string, unknown>>;
  unmatched_truths?: Array<Record<string, unknown>>;
  definitions?: Record<string, unknown>;
}

export interface Summary {
  status: string;
  session_id: string;
  source: string;
  source_mode: string;
  model_id: string;
  ticks: number;
  duration_s: number;
  telemetry_history_retained: number;
  scored_windows: number;
  detected_windows: number;
  detected_spans: number;
  model_window_detections: Record<string, number>;
  model_span_counts: Record<string, number>;
  model_metrics: Record<string, EventMetrics>;
  event_metrics: EventMetrics | null;
  truth_known: boolean;
  truth_injected: boolean;
  truth: Truth | null;
  retained_predictions: number;
  score_definitions: Record<string, string>;
  limitations: string[];
}

export interface SessionSnapshot {
  session_id: string;
  title: string;
  source: "simulation" | "independent" | "recording" | string;
  source_mode: string;
  source_description: string;
  source_mode_note: string;
  metadata: Record<string, unknown>;
  config: Record<string, unknown>;
  model: ModelInfo;
  plan_waypoints: number[][];
  has_physical_truth: boolean;
  truth: Truth | null;
  truth_known: boolean;
  status: string;
  paused: boolean;
  speed: number;
  threshold: number;
  tick: number;
  tick_count: number;
  t_s: number;
  duration_s: number;
  generation: number;
  last_seq: number;
  telemetry_history: TelemetryEntry[];
  predictions: PredictionEvent[];
  current_telemetry: TelemetryEntry | null;
  navigation: NavigationMetrics | null;
  spans: AnomalySpan[];
  model_spans: Record<string, AnomalySpan[]>;
  model_metrics: Record<string, EventMetrics>;
  event_metrics: EventMetrics | null;
  summary: Summary | null;
  last_error: string | null;
  score_definitions: Record<string, string>;
  telemetry_buffer_limits?: { max_telemetry_history: number; max_predictions: number };
}

export interface SnapshotMessage {
  type: "snapshot" | "session_reset";
  seq: number;
  generation: number;
  session_id: string;
  data: SessionSnapshot;
}
export interface TelemetryMessage {
  type: "telemetry";
  seq: number;
  generation: number;
  session_id: string;
  data: TelemetryEntry;
}
export interface PredictionMessage {
  type: "prediction";
  seq: number;
  generation: number;
  session_id: string;
  data: {
    prediction: PredictionEvent;
    spans: AnomalySpan[];
    model_spans: Record<string, AnomalySpan[]>;
    model_metrics: Record<string, EventMetrics>;
    event_metrics: EventMetrics | null;
  };
}
export interface ControlMessage {
  type: "control";
  seq: number;
  generation: number;
  session_id: string;
  data: {
    status: string;
    paused: boolean;
    speed: number;
    threshold: number;
    tick: number;
    tick_count: number;
    generation: number;
    summary_available: boolean;
  };
}
export interface MissionCompleteMessage {
  type: "mission_complete";
  seq: number;
  generation: number;
  session_id: string;
  data: {
    summary: Summary;
    spans: AnomalySpan[];
    model_spans: Record<string, AnomalySpan[]>;
    model_metrics: Record<string, EventMetrics>;
    event_metrics: EventMetrics | null;
    truth: Truth | null;
    truth_known: boolean;
  };
}
export interface ErrorMessage {
  type: "error";
  seq: number;
  generation: number;
  session_id: string;
  data: { code: string; message: string };
}
export interface PongMessage {
  type: "pong";
}
export type WsMessage =
  | SnapshotMessage
  | TelemetryMessage
  | PredictionMessage
  | ControlMessage
  | MissionCompleteMessage
  | ErrorMessage
  | PongMessage;

export interface SessionCreatePayload {
  source: "simulation" | "independent" | "recording";
  mission_kind?: string | null;
  anomaly_kind?: string | null;
  seed?: number;
  shape?: string | null;
  recording_id?: string | null;
  model_id?: string | null;
  speed?: number;
  threshold?: number;
  autoplay?: boolean;
}

export type ControlAction = "pause" | "resume" | "restart" | "seek" | "speed" | "stop";

export interface ValidationResponse {
  available: boolean;
  reason: string | null;
  file?: string;
  validation?: {
    format: string;
    config: Record<string, unknown>;
    multiseed?: {
      seeds: number[];
      summary: {
        supervised: Record<string, { mean: number; std: number; n: number; values: number[] }>;
        unsupervised: Record<string, Record<string, { mean: number; std: number }>>;
        per_class_f1: Record<string, { mean: number; std: number }>;
      };
    };
    family_holdout?: {
      records: Array<Record<string, unknown>>;
      summary: unknown;
    };
    cross_source?: {
      training_source: string;
      test_source: string;
      unseen_shapes: string[];
      alternate: { missions: number; windows: number; metrics: Record<string, unknown> };
    };
  };
}
