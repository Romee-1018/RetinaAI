import { useState } from "react";
import { ArrowLeft, Download, FileText, Loader2, Printer } from "lucide-react";
import { downloadDocxReport } from "../api/client";
import type { AnalysisResult, ReportMetadata } from "../types/clinical";

interface ClinicalReportViewProps {
  analysis: AnalysisResult | null;
  metadata: ReportMetadata;
  onMetadataChange: (next: ReportMetadata) => void;
  onBackToWorkstation: () => void;
}

export function ClinicalReportView({
  analysis,
  metadata,
  onMetadataChange,
  onBackToWorkstation,
}: ClinicalReportViewProps) {
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  if (!analysis) {
    return (
      <div className="clinical-panel rounded-2xl p-10 text-center space-y-4 max-w-lg mx-auto">
        <div className="w-10 h-10 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] mx-auto flex items-center justify-center text-[var(--text-secondary)]">
          <FileText size={16} strokeWidth={1.5} />
        </div>
        <div className="space-y-1">
          <h1 className="text-base font-medium text-[var(--text-primary)]">
            No screening report available
          </h1>
          <p className="text-[13px] text-[var(--text-secondary)]">
            Analyze a fundus image on the Screening page first. The report fills in from that result.
          </p>
        </div>
        <button
          type="button"
          onClick={onBackToWorkstation}
          className="h-9 px-4 rounded-lg inline-flex items-center gap-2 text-[13px] font-medium bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)] transition-colors duration-150 cursor-pointer"
        >
          <ArrowLeft size={16} strokeWidth={1.5} />
          <span>Go to Screening</span>
        </button>
      </div>
    );
  }

  const handleExportDocx = async () => {
    setExporting(true);
    setExportError(null);
    try {
      const blob = await downloadDocxReport(analysis, metadata);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const safeId = (metadata.patientId || "ANON").replace(/[^a-zA-Z0-9_-]/g, "_");
      a.href = url;
      a.download = `DR_Screening_Report_${safeId}.docx`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "Failed to download Word report");
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[320px_minmax(0,1fr)] gap-6 items-start">
      {/* Left Metadata & Export Controls */}
      <div className="no-print clinical-panel rounded-2xl p-5 space-y-4">
        <div className="space-y-1">
          <h2 className="text-sm font-medium text-[var(--text-primary)]">
            Report details and export
          </h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Check the patient details, add your remarks, then download or print the report
          </p>
        </div>

        <div className="space-y-3">
          <div className="space-y-1">
            <label htmlFor="report-patient-id" className="block text-xs font-medium text-[var(--text-secondary)]">
              Patient / study ID
            </label>
            <input
              id="report-patient-id"
              type="text"
              value={metadata.patientId}
              onChange={(e) => onMetadataChange({ ...metadata, patientId: e.target.value })}
              className="clinical-input w-full h-9 rounded-lg px-3 text-[13px] font-mono-num"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="report-patient-name" className="block text-xs font-medium text-[var(--text-secondary)]">
              Patient name
            </label>
            <input
              id="report-patient-name"
              type="text"
              value={metadata.patientName}
              onChange={(e) => onMetadataChange({ ...metadata, patientName: e.target.value })}
              className="clinical-input w-full h-9 rounded-lg px-3 text-[13px]"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="report-clinician" className="block text-xs font-medium text-[var(--text-secondary)]">
              Attending clinician
            </label>
            <input
              id="report-clinician"
              type="text"
              value={metadata.clinicianName}
              onChange={(e) => onMetadataChange({ ...metadata, clinicianName: e.target.value })}
              className="clinical-input w-full h-9 rounded-lg px-3 text-[13px]"
            />
          </div>

          <div className="space-y-1">
            <label htmlFor="report-notes" className="block text-xs font-medium text-[var(--text-secondary)]">
              Clinician remarks
            </label>
            <textarea
              id="report-notes"
              rows={4}
              placeholder="Fundus observations, IOP notes, or referral instructions"
              value={metadata.clinicianNotes}
              onChange={(e) => onMetadataChange({ ...metadata, clinicianNotes: e.target.value })}
              className="clinical-input w-full rounded-lg px-3 py-2 text-[13px] resize-y"
            />
          </div>
        </div>

        {exportError && (
          <div
            className="clinical-card rounded-lg p-3 text-xs"
            style={{ color: "var(--negative)" }}
          >
            {exportError}
          </div>
        )}

        <div className="space-y-2 pt-1">
          <button
            type="button"
            disabled={exporting}
            onClick={handleExportDocx}
            className="w-full h-10 px-4 rounded-lg inline-flex items-center justify-center gap-2 text-[13px] font-medium bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)] active:scale-[0.98] disabled:opacity-50 transition-[background-color,transform] duration-150 cursor-pointer"
          >
            {exporting ? (
              <>
                <Loader2 size={16} strokeWidth={1.5} className="animate-spin" />
                <span>Building report</span>
              </>
            ) : (
              <>
                <Download size={16} strokeWidth={1.5} />
                <span>Download Word report (.docx)</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={() => window.print()}
            className="w-full h-10 px-4 rounded-lg inline-flex items-center justify-center gap-2 text-[13px] font-medium bg-[var(--bg-elevated)] border border-[var(--border-strong)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] active:scale-[0.98] transition-[background-color,transform] duration-150 cursor-pointer"
          >
            <Printer size={16} strokeWidth={1.5} />
            <span>Print or save PDF</span>
          </button>
        </div>
      </div>

      {/* Right Printable Medical Screening Sheet */}
      <div className="print-surface clinical-panel rounded-2xl p-6 sm:p-8 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4 border-b border-[var(--border-subtle)] pb-5">
          <div className="space-y-1">
            <div className="text-xs font-medium text-[var(--accent-ink)]">
              AI-assisted screening report
            </div>
            <h1 className="text-xl font-medium text-[var(--text-primary)]">
              Diabetic retinopathy screening summary
            </h1>
            <p className="text-xs text-[var(--text-secondary)]">
              RetinaAI · Abasyn University Islamabad Campus
            </p>
          </div>
          <div className="text-xs text-[var(--text-secondary)] sm:text-right font-mono-num space-y-0.5 shrink-0">
            <div>Date: {metadata.studyDate || analysis.timestamp}</div>
            <div>Eye: {analysis.eye_laterality === "OD" ? "OD (Right)" : "OS (Left)"}</div>
            <div>Source: {analysis.source_name}</div>
          </div>
        </div>

        {/* Patient Metadata Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-[13px]">
          <div className="clinical-card rounded-xl p-4 space-y-1">
            <div className="text-xs text-[var(--text-muted)]">Patient ID</div>
            <div className="font-medium text-[var(--text-primary)] font-mono-num">
              {metadata.patientId || "ANON-DR-001"}
            </div>
          </div>
          <div className="clinical-card rounded-xl p-4 space-y-1">
            <div className="text-xs text-[var(--text-muted)]">Patient name</div>
            <div className="font-medium text-[var(--text-primary)]">
              {metadata.patientName || "Not recorded (anonymous)"}
            </div>
          </div>
          <div className="clinical-card rounded-xl p-4 space-y-1">
            <div className="text-xs text-[var(--text-muted)]">Attending clinician</div>
            <div className="font-medium text-[var(--text-primary)]">
              {metadata.clinicianName || "Not recorded"}
            </div>
          </div>
        </div>

        {/* Diagnostic Summary Box */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="clinical-card rounded-xl p-4 space-y-1">
            <div className="text-xs text-[var(--text-muted)]">Clinical triage</div>
            <div
              className="text-base font-medium"
              style={{
                color: analysis.effective_referable ? "var(--negative)" : "var(--positive)",
              }}
            >
              {analysis.effective_referable
                ? "Referable DR · Referral required"
                : "Non-referable · Routine monitoring"}
            </div>
            <div className="text-xs text-[var(--text-secondary)] font-mono-num">
              Confidence {(analysis.triage_confidence * 100).toFixed(1)}%
            </div>
          </div>

          <div className="clinical-card rounded-xl p-4 space-y-1">
            <div className="text-xs text-[var(--text-muted)]">ICDR severity stage</div>
            <div className="text-base font-medium text-[var(--text-primary)]">
              {analysis.clinical_directive.stage_title}
            </div>
            <div className="text-xs text-[var(--text-secondary)] font-mono-num">
              Confidence {(analysis.severity_confidence * 100).toFixed(1)}% · Follow-up{" "}
              {analysis.clinical_directive.follow_up_window}
            </div>
          </div>
        </div>

        {/* 3-Panel Imaging Strip */}
        <div className="space-y-3">
          <h2 className="text-xs font-medium text-[var(--text-secondary)]">
            Retinal imaging &amp; Grad-CAM saliency
          </h2>
          <div className="grid grid-cols-3 gap-4">
            {[
              { title: "Standardized disc", src: analysis.images.standardized_disc },
              { title: "Severity Grad-CAM (P2)", src: analysis.images.severity_overlay },
              { title: "Triage Grad-CAM (P4)", src: analysis.images.triage_overlay },
            ].map((item) => (
              <div key={item.title} className="space-y-2">
                <div className="text-xs text-[var(--text-secondary)]">{item.title}</div>
                <img
                  src={item.src}
                  alt={item.title}
                  className="w-full rounded-lg aspect-square object-cover border border-[var(--border-subtle)] bg-black"
                />
              </div>
            ))}
          </div>
        </div>

        {/* Quantitative Breakdown */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-[13px]">
          <div className="clinical-card rounded-xl p-4 space-y-3">
            <div className="font-medium text-[var(--text-primary)]">
              Anatomical quadrant burden ({analysis.quantification.involvement_percentage.toFixed(1)}% disc area)
            </div>
            <div className="space-y-2 text-xs">
              {Object.entries(analysis.quantification.quadrant_scores).map(([q, s]) => (
                <div key={q} className="flex justify-between text-[var(--text-secondary)]">
                  <span>{q}</span>
                  <span className="font-mono-num text-[var(--text-primary)]">
                    {(s * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="clinical-card rounded-xl p-4 space-y-3">
            <div className="font-medium text-[var(--text-primary)]">
              5-stage probability distribution
            </div>
            <div className="space-y-2 text-xs">
              {Object.entries(analysis.severity_probabilities).map(([st, p]) => (
                <div key={st} className="flex justify-between text-[var(--text-secondary)]">
                  <span>{st}</span>
                  <span className="font-mono-num text-[var(--text-primary)]">
                    {(p * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Findings & Action */}
        <div className="clinical-card rounded-xl p-4 space-y-2 text-[13px]">
          <div>
            <span className="font-medium text-[var(--text-primary)]">Clinical findings: </span>
            <span className="text-[var(--text-secondary)]">
              {analysis.clinical_directive.clinical_findings}
            </span>
          </div>
          <div>
            <span className="font-medium text-[var(--text-primary)]">Recommended action: </span>
            <span className="text-[var(--text-secondary)]">
              {analysis.clinical_directive.action_recommendation}
            </span>
          </div>
          {metadata.clinicianNotes.trim() && (
            <div>
              <span className="font-medium text-[var(--text-primary)]">Clinician remarks: </span>
              <span className="text-[var(--text-secondary)]">{metadata.clinicianNotes}</span>
            </div>
          )}
        </div>

        <p className="text-xs text-[var(--text-muted)] border-t border-[var(--border-subtle)] pt-4 leading-relaxed">
          This report was generated by RetinaAI, a final year project prototype (Roman Uddin and Urooj Mueed, supervised by Dr. Sadaf Tanvir, Abasyn University Islamabad Campus). It is decision support only and has not been clinically approved. A qualified ophthalmologist must confirm the grade and the referral decision.
        </p>
      </div>
    </div>
  );
}
