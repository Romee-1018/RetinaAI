import { useCallback, useEffect, useState } from "react";
import {
  fetchSampleCases,
  fetchSystemStatus,
  runClinicalAnalysis,
} from "./api/client";
import { AboutView } from "./components/AboutView";
import { BenchmarksView } from "./components/BenchmarksView";
import { ClinicalReportView } from "./components/ClinicalReportView";
import { HeaderBar } from "./components/HeaderBar";
import { PreprocessingLabView } from "./components/PreprocessingLabView";
import { ResearchView } from "./components/ResearchView";
import { ScreeningView } from "./components/ScreeningView";
import type {
  ActiveScanSource,
  AnalysisResult,
  EyeLaterality,
  ModelType,
  PreprocessMode,
  ReportMetadata,
  ResearchTab,
  SampleCaseInfo,
  SystemStatus,
  ThemeMode,
  WorkspaceTab,
} from "./types/clinical";

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    try {
      return localStorage.getItem("retinaai-theme") === "dark" ? "dark" : "light";
    } catch {
      return "light";
    }
  });
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("screening");
  const [researchTab, setResearchTab] = useState<ResearchTab>("comparison");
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
    patientId: "DR-2026-0001",
    patientName: "",
    clinicianName: "",
    clinicianNotes: "",
    studyDate: "",
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("retinaai-theme", theme);
    } catch {
      // storage unavailable; theme still applies for this session
    }
  }, [theme]);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [activeTab]);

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
        hasResult={analysis !== null}
      />

      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">
        {activeTab === "screening" && (
          <ScreeningView
            activeSource={activeSource}
            onSelectSource={handleSelectSource}
            samples={samples}
            metadata={reportMetadata}
            onMetadataChange={setReportMetadata}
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

        {activeTab === "report" && (
          <ClinicalReportView
            analysis={analysis}
            metadata={reportMetadata}
            onMetadataChange={setReportMetadata}
            onBackToWorkstation={() => setActiveTab("screening")}
          />
        )}

        {activeTab === "research" && (
          <ResearchView
            tab={researchTab}
            onTabChange={setResearchTab}
            comparison={
              <BenchmarksView
                activeSource={activeSource}
                preprocessMode={preprocessMode}
                eyeLaterality={eyeLaterality}
                lesionThreshold={lesionThreshold}
              />
            }
            preprocessing={
              <PreprocessingLabView
                activeSource={activeSource}
                samples={samples}
                onSelectSource={(src) => handleSelectSource(src, false)}
                onRunWithMode={(mode) => {
                  setPreprocessMode(mode);
                  setActiveTab("screening");
                  if (activeSource) {
                    void executeAnalysis(activeSource, mode);
                  }
                }}
              />
            }
          />
        )}

        {activeTab === "about" && <AboutView systemStatus={systemStatus} />}
      </main>

      <footer className="no-print border-t border-[var(--border-subtle)] py-4 text-center text-xs text-[var(--text-muted)]">
        RetinaAI · Final Year Project, Department of Computing, Abasyn University Islamabad Campus · For decision
        support only, not for diagnosis
      </footer>
    </div>
  );
}

export default App;
