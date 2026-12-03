"""
web_app/schemas.py
=============================================================================
Typed Pydantic API schemas for the Diabetic Retinopathy Clinical Workstation.
=============================================================================
"""

from typing import Dict, List, Optional, Literal
from pydantic import BaseModel, Field


class QualityAssessment(BaseModel):
    status: Literal["optimal", "acceptable", "warning", "invalid"]
    is_valid: bool
    width: int
    height: int
    brightness_mean: float
    contrast_std: float
    red_green_ratio: float
    dark_margin_pct: float
    message: str


class ClinicalDirective(BaseModel):
    stage_title: str
    risk_level: str
    clinical_findings: str
    action_recommendation: str
    follow_up_window: str
    urgency_tier: Literal["routine", "monitor", "moderate", "urgent", "immediate"]


class QuantificationResult(BaseModel):
    involvement_percentage: float
    peak_quadrant: str
    quadrant_scores: Dict[str, float]
    threshold: float
    eye_laterality: str


class AnalysisImages(BaseModel):
    standardized_disc: str
    highres_cropped: str
    severity_cam_gray: str
    triage_cam_gray: str
    severity_overlay: str
    triage_overlay: str
    severity_heatmap: str
    triage_heatmap: str


class AnalysisResult(BaseModel):
    model_type: Literal["multitask_fpn", "baseline"]
    model_label: str
    preprocess_mode: Literal["raw", "ben_graham", "clahe"]
    preprocess_label: str
    eye_laterality: Literal["OD", "OS"]
    is_native_triage_head: bool
    triage_disclosure: Optional[str] = None

    predicted_severity: int
    severity_name: str
    severity_confidence: float
    severity_probabilities: Dict[str, float]

    predicted_triage: int
    triage_name: str
    triage_confidence: float
    triage_probabilities: Dict[str, float]
    effective_referable: bool
    head_agreement: Literal["aligned", "safety_escalated_by_severity", "triage_flagged_above_severity"]

    quantification: QuantificationResult
    clinical_directive: ClinicalDirective
    quality: QualityAssessment
    images: AnalysisImages
    inference_ms: float
    device: str
    source_name: str
    timestamp: str


class AblationComparisonResponse(BaseModel):
    source_name: str
    preprocess_mode: Literal["raw", "ben_graham", "clahe"]
    eye_laterality: Literal["OD", "OS"]
    baseline: AnalysisResult
    proposed: AnalysisResult
    comparison: Dict[str, object]


class PreprocessingPreviewResponse(BaseModel):
    source_name: str
    quality: QualityAssessment
    cropped_width: int
    cropped_height: int
    previews: Dict[str, str]


class SampleCaseInfo(BaseModel):
    id: str
    filename: str
    title: str
    subtitle: str
    clinical_note: str
    image_url: str


class DocxReportRequest(BaseModel):
    analysis: AnalysisResult
    patient_id: str = Field(default="ANON-DR-001", max_length=64)
    patient_name: str = Field(default="De-identified Screening Patient", max_length=100)
    clinician_name: str = Field(default="Attending Ophthalmologist", max_length=100)
    clinician_notes: str = Field(default="", max_length=1500)
    study_date: Optional[str] = None
