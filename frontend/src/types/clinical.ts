export type ModelType = "multitask_fpn" | "baseline";
export type PreprocessMode = "raw" | "ben_graham" | "clahe";
export type EyeLaterality = "OD" | "OS";
export type WorkspaceTab = "screening" | "report" | "research" | "about";
export type ResearchTab = "preprocessing" | "comparison";
export type ThemeMode = "dark" | "light";
export type HeatmapPalette = "jet" | "inferno" | "lesion_mask";

export interface QualityAssessment {
  status: "optimal" | "acceptable" | "warning" | "invalid";
  is_valid: boolean;
  width: number;
  height: number;
  brightness_mean: number;
  contrast_std: number;
  red_green_ratio: number;
  dark_margin_pct: number;
  message: string;
}

export interface ClinicalDirective {
  stage_title: string;
  risk_level: string;
  clinical_findings: string;
  action_recommendation: string;
  follow_up_window: string;
  urgency_tier: "routine" | "monitor" | "moderate" | "urgent" | "immediate";
}

export interface QuantificationResult {
  involvement_percentage: number;
  peak_quadrant: string;
  quadrant_scores: Record<string, number>;
  threshold: number;
  eye_laterality: EyeLaterality;
}

export interface AnalysisImages {
  standardized_disc: string;
  highres_cropped: string;
  severity_cam_gray: string;
  triage_cam_gray: string;
  severity_overlay: string;
  triage_overlay: string;
  severity_heatmap: string;
  triage_heatmap: string;
}

export interface AnalysisResult {
  model_type: ModelType;
  model_label: string;
  preprocess_mode: PreprocessMode;
  preprocess_label: string;
  eye_laterality: EyeLaterality;
  is_native_triage_head: boolean;
  triage_disclosure: string | null;

  predicted_severity: number;
  severity_name: string;
  severity_confidence: number;
  severity_probabilities: Record<string, number>;

  predicted_triage: number;
  triage_name: string;
  triage_confidence: number;
  triage_probabilities: Record<string, number>;
  effective_referable: boolean;
  head_agreement:
    | "aligned"
    | "safety_escalated_by_severity"
    | "triage_flagged_above_severity";

  quantification: QuantificationResult;
  clinical_directive: ClinicalDirective;
  quality: QualityAssessment;
  images: AnalysisImages;
  inference_ms: number;
  device: string;
  source_name: string;
  timestamp: string;
}

export interface AblationComparisonResponse {
  source_name: string;
  preprocess_mode: PreprocessMode;
  eye_laterality: EyeLaterality;
  baseline: AnalysisResult;
  proposed: AnalysisResult;
  comparison: {
    severity_stage_delta: number;
    severity_agreed: boolean;
    triage_agreed: boolean;
    lesion_area_delta_pct: number;
    confidence_delta_pct: number;
  };
}

export interface PreprocessingPreviewResponse {
  source_name: string;
  quality: QualityAssessment;
  cropped_width: number;
  cropped_height: number;
  previews: Record<PreprocessMode, string>;
}

export interface SampleCaseInfo {
  id: string;
  filename: string;
  title: string;
  subtitle: string;
  clinical_note: string;
  image_url: string;
}

export interface SystemStatus {
  device: string;
  device_label: string;
  pytorch_version: string;
  loaded_models: string[];
  warmup: {
    state: "idle" | "warming" | "ready" | "error";
    message: string;
    error: string | null;
  };
  checkpoints: {
    multitask_fpn: boolean;
    baseline: boolean;
  };
  project_info: {
    title: string;
    institution: string;
    department: string;
    term: string;
    team: Record<string, { name: string; registration_no?: string; designation?: string; role?: string }>;
  };
}

export interface BenchmarkRow {
  model: string;
  paradigm: string;
  fpn: boolean;
  multitask: boolean;
  accuracy: number | null;
  qwk: number | null;
  macro_f1: number | null;
  severe_recall: number | null;
  status?: string;
}

export interface BenchmarksPayload {
  training_execution: Record<string, unknown>;
  proposed_metrics: Record<string, number | string>;
  baseline_metrics: Record<string, number | string>;
  ablation_highlights: Record<string, string>;
  comparison_table: BenchmarkRow[];
  figures: { id: string; title: string; url: string }[];
}

export interface ActiveScanSource {
  kind: "sample" | "file";
  sampleId?: string;
  file?: File;
  previewUrl: string;
  name: string;
}

export interface ReportMetadata {
  patientId: string;
  patientName: string;
  clinicianName: string;
  clinicianNotes: string;
  studyDate: string;
}
