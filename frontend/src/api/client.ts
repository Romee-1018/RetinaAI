import type {
  AblationComparisonResponse,
  ActiveScanSource,
  AnalysisResult,
  BenchmarksPayload,
  EyeLaterality,
  ModelType,
  PreprocessMode,
  PreprocessingPreviewResponse,
  ReportMetadata,
  SampleCaseInfo,
  SystemStatus,
} from "../types/clinical";

async function handleJsonResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const payload = await res.json();
      if (payload && typeof payload.detail === "string") {
        detail = payload.detail;
      }
    } catch {
      // keep default detail
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

function appendSourceToFormData(form: FormData, source: ActiveScanSource): void {
  if (source.kind === "file" && source.file) {
    form.append("file", source.file);
  } else if (source.kind === "sample" && source.sampleId) {
    form.append("sample_id", source.sampleId);
  } else {
    throw new Error("No fundus image source selected.");
  }
}

export async function fetchSystemStatus(): Promise<SystemStatus> {
  const res = await fetch("/api/system/status");
  return handleJsonResponse<SystemStatus>(res);
}

export async function fetchSampleCases(): Promise<SampleCaseInfo[]> {
  const res = await fetch("/api/samples");
  const data = await handleJsonResponse<{ samples: SampleCaseInfo[] }>(res);
  return data.samples;
}

export async function fetchBenchmarks(): Promise<BenchmarksPayload> {
  const res = await fetch("/api/benchmarks");
  return handleJsonResponse<BenchmarksPayload>(res);
}

export async function fetchPreprocessingPreviews(
  source: ActiveScanSource,
): Promise<PreprocessingPreviewResponse> {
  const form = new FormData();
  appendSourceToFormData(form, source);
  const res = await fetch("/api/preprocess-preview", {
    method: "POST",
    body: form,
  });
  return handleJsonResponse<PreprocessingPreviewResponse>(res);
}

export async function runClinicalAnalysis(params: {
  source: ActiveScanSource;
  modelType: ModelType;
  preprocessMode: PreprocessMode;
  eyeLaterality: EyeLaterality;
  lesionThreshold: number;
}): Promise<AnalysisResult> {
  const form = new FormData();
  appendSourceToFormData(form, params.source);
  form.append("model_type", params.modelType);
  form.append("preprocess_mode", params.preprocessMode);
  form.append("eye_laterality", params.eyeLaterality);
  form.append("lesion_threshold", String(params.lesionThreshold));

  const res = await fetch("/api/analyze", {
    method: "POST",
    body: form,
  });
  return handleJsonResponse<AnalysisResult>(res);
}

export async function runAblationComparison(params: {
  source: ActiveScanSource;
  preprocessMode: PreprocessMode;
  eyeLaterality: EyeLaterality;
  lesionThreshold: number;
}): Promise<AblationComparisonResponse> {
  const form = new FormData();
  appendSourceToFormData(form, params.source);
  form.append("preprocess_mode", params.preprocessMode);
  form.append("eye_laterality", params.eyeLaterality);
  form.append("lesion_threshold", String(params.lesionThreshold));

  const res = await fetch("/api/ablation", {
    method: "POST",
    body: form,
  });
  return handleJsonResponse<AblationComparisonResponse>(res);
}

export async function downloadDocxReport(
  analysis: AnalysisResult,
  meta: ReportMetadata,
): Promise<Blob> {
  const res = await fetch("/api/report/docx", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      analysis,
      patient_id: meta.patientId || "ANON-DR-001",
      patient_name: meta.patientName || "De-identified Screening Patient",
      clinician_name: meta.clinicianName || "Attending Ophthalmologist",
      clinician_notes: meta.clinicianNotes || "",
      study_date: meta.studyDate || analysis.timestamp,
    }),
  });
  if (!res.ok) {
    throw new Error(`Failed to generate DOCX report (${res.status})`);
  }
  return await res.blob();
}
