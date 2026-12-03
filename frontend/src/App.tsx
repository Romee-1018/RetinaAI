import { useCallback, useEffect, useState } from "react";
import {
  fetchSampleCases,
  fetchSystemStatus,
  runClinicalAnalysis,
} from "./api/client";
import { BenchmarksView } from "./components/BenchmarksView";
import { ClinicalReportView } from "./components/ClinicalReportView";
import { HeaderBar } from "./components/HeaderBar";
import { PreprocessingLabView } from "./components/PreprocessingLabView";
import { WorkstationView } from "./components/WorkstationView";
import type {
  ActiveScanSource,
  AnalysisResult,
  EyeLaterality,
  ModelType,
  PreprocessMode,
  ReportMetadata,
  SampleCaseInfo,
  SystemStatus,
  ThemeMode,
  WorkspaceTab,
} from "./types/clinical";

export function App() {
  const [theme, setTheme] = useState<ThemeMode>("dark");
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("workstation");
  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [samples, setSamples] = useState<SampleCaseInfo[]>([]);

  const [activeSource, setActiveSource] = useState<ActiveScanSource | null>(null);
  const [modelType, setModelType] = useState<ModelType>("multitask_fpn");
  const [preprocessMode, setPreprocessMode] = useState<PreprocessMode>("raw");
  const [eyeLaterality, setEyeLaterality] = useState<EyeLaterality>("OD");
  const [lesionThreshold, setLesionThreshold] = useState<number>(0.45);

  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [reportMetadata, setReportMetadata] = useState<ReportMetadata>({
    patientId: "AUIC-DR-2026-01",
    patientName: "De-identified Screening Patient",
    clinicianName: "Attending Ophthalmologist",
    clinicianNotes: "",
    studyDate: "",
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    fetchSampleCases()
      .then((list) => setSamples(list))
      .catch(() => {});

    let timer: number | undefined;
    const pollStatus = () => {
      fetchSystemStatus()
        .then((status) => {
          setSystemStatus(status);
          if (status.warmup.state === "warming" || status.warmup.state === "idle") {
            timer = window.setTimeout(pollStatus, 1800);
          }
        })
        .catch(() => {});
    };
    pollStatus();

    return () => {
      if (timer) window.clearTimeout(timer);
    };
  }, []);

  const executeAnalysis = useCallback(
    async (
      sourceOverride?: ActiveScanSource,
      preprocessOverride?: PreprocessMode,
    ) => {
      const src = sourceOverride ?? activeSource;
      if (!src) return;
      const pmode = preprocessOverride ?? preprocessMode;

      setIsAnalyzing(true);
      setError(null);
      try {
        const res = await runClinicalAnalysis({
          source: src,
          modelType,
          preprocessMode: pmode,
          eyeLaterality,
          lesionThreshold,
        });
        setAnalysis(res);
        setReportMetadata((prev) => ({
          ...prev,
          studyDate: res.timestamp,
        }));
        fetchSystemStatus().then(setSystemStatus).catch(() => {});
      } catch (err) {
        setAnalysis(null);
        setError(err instanceof Error ? err.message : "Failed to complete screening.");
      } finally {
        setIsAnalyzing(false);
      }
    },
    [activeSource, modelType, preprocessMode, eyeLaterality, lesionThreshold],
  );

  const handleSelectSource = (source: ActiveScanSource, autoAnalyze = false) => {
    setActiveSource(source);
    setError(null);
    if (autoAnalyze) {
      void executeAnalysis(source);
    }
  };

  const handleReset = () => {
    setActiveSource(null);
    setAnalysis(null);
    setError(null);
  };

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <HeaderBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
        systemStatus={systemStatus}
        lastLatencyMs={analysis?.inference_ms ?? null}
      />

      <main className="flex-1 max-w-[1520px] w-full mx-auto px-4 sm:px-6 py-6">
        {activeTab === "workstation" && (
          <WorkstationView
            activeSource={activeSource}
            onSelectSource={handleSelectSource}
            samples={samples}
            modelType={modelType}
            onModelTypeChange={setModelType}
            preprocessMode={preprocessMode}
            onPreprocessModeChange={setPreprocessMode}
            eyeLaterality={eyeLaterality}
            onEyeLateralityChange={setEyeLaterality}
            lesionThreshold={lesionThreshold}
            onLesionThresholdChange={setLesionThreshold}
            analysis={analysis}
            isAnalyzing={isAnalyzing}
            error={error}
            onAnalyze={() => void executeAnalysis()}
            onReset={handleReset}
            onOpenReport={() => setActiveTab("report")}
          />
        )}

        {activeTab === "preprocessing" && (
          <PreprocessingLabView
            activeSource={activeSource}
            samples={samples}
            onSelectSource={(src) => handleSelectSource(src, false)}
            onRunWithMode={(mode) => {
              setPreprocessMode(mode);
              setActiveTab("workstation");
              if (activeSource) {
                void executeAnalysis(activeSource, mode);
              }
            }}
          />
        )}

        {activeTab === "benchmarks" && (
          <BenchmarksView
            activeSource={activeSource}
            preprocessMode={preprocessMode}
            eyeLaterality={eyeLaterality}
            lesionThreshold={lesionThreshold}
          />
        )}

        {activeTab === "report" && (
          <ClinicalReportView
            analysis={analysis}
            metadata={reportMetadata}
            onMetadataChange={setReportMetadata}
            onBackToWorkstation={() => setActiveTab("workstation")}
          />
        )}
      </main>
    </div>
  );
}

export default App;
