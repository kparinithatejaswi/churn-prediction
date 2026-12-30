import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity, ArrowRight, BarChart3,
  BrainCircuit, Check, ChevronDown, ChevronLeft, ChevronRight, CircleHelp,
  CloudUpload, Database, Download, FileBarChart, FileSpreadsheet,
  Filter, Info, Layers3, LayoutDashboard, Lightbulb, LoaderCircle, Menu,
  MessageSquareText, Pencil, RefreshCw, Search,
  ShieldAlert, Sparkles, Target, Trash2, Upload, UserCheck, UserMinus, UserPlus, Users, X,
} from "lucide-react";
import api, { getErrorMessage } from "./services/api";

const navigation = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  { to: "/customers", label: "Customer Dataset", icon: Users },
  { to: "/predictions", label: "Churn Prediction", icon: Target },
  { to: "/risk", label: "Risk Classification", icon: ShieldAlert },
  { to: "/models", label: "ANN Performance", icon: BrainCircuit },
  { to: "/explainability", label: "Explainable AI (SHAP)", icon: Activity },
  { to: "/retention", label: "Retention Strategies", icon: Lightbulb },
  { to: "/dataset", label: "Dataset Management", icon: Database },
];
const knownPaths = new Set(["/", "/overview", "/analytics", "/customers", "/predictions", "/risk", "/models", "/explainability", "/segments", "/retention", "/dataset", "/upload", "/reports", "/settings"]);

const money = (value) => new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 2 }).format(Number(value) || 0);
const percent = (value) => value == null || !Number.isFinite(Number(value)) ? "—" : `${Math.round(Number(value) > 1 ? Number(value) : Number(value) * 100)}%`;
const displayName = (customer) => customer.name || customer.customer_name || customer.customer_id || "Customer";
const riskOf = (customer) => String(customer.risk_level || customer.risk || "unavailable").toLowerCase();
const riskClass = (risk) => risk.includes("high") ? "high" : risk.includes("medium") || risk.includes("moderate") ? "medium" : risk.includes("unavailable") ? "unavailable" : "low";

function RiskPill({ risk }) {
  const level = riskClass(risk);
  return <span className={`risk-pill ${level}`}><i />{level === "unavailable" ? "unscored" : `${level} risk`}</span>;
}

function App() {
  const [path, setPath] = useState(() => knownPaths.has(window.location.pathname) ? window.location.pathname : "/");
  const [dashboard, setDashboard] = useState(null);
  const [health, setHealth] = useState(null);
  const [customers, setCustomers] = useState([]);
  const [customersTotal, setCustomersTotal] = useState(0);
  const [customerPage, setCustomerPage] = useState(1);
  const [predictionRefresh, setPredictionRefresh] = useState(0);
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [churnStatusFilter, setChurnStatusFilter] = useState("all");
  const [models, setModels] = useState(null);
  const [explainability, setExplainability] = useState(null);
  const [riskThresholds, setRiskThresholds] = useState({ low_max: 0.4, high_min: 0.7 });
  const [datasets, setDatasets] = useState([]);
  const [datasetPreview, setDatasetPreview] = useState(null);
  const [recommendationData, setRecommendationData] = useState({ available: false, recommendations: [], customers: [], summary: {} });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [riskFilter, setRiskFilter] = useState("all");
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState(null);
  const [notice, setNotice] = useState("");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [activeCustomer, setActiveCustomer] = useState(null);
  const [customerEditor, setCustomerEditor] = useState(null);
  const [savingCustomer, setSavingCustomer] = useState(false);
  const [customerSaveError, setCustomerSaveError] = useState("");
  const [trainingAnn, setTrainingAnn] = useState(false);
  const [batchPrediction, setBatchPrediction] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const fileInput = useRef(null);
  const pendingUploadFile = useRef(null);
  const customerPageSize = 20;
  const page = path === "/" ? "overview" : path.slice(1);
  const title = {
    overview: "Dashboard", analytics: "Customer Dataset", predictions: "Churn Prediction", customers: "Customer Dataset",
    risk: "Risk Classification", models: "ANN Performance", explainability: "Explainable AI (SHAP)", segments: "Customer Dataset", retention: "Retention Strategies",
    dataset: "Dataset Management", upload: "Dataset Management", reports: "Dataset Management", settings: "Dataset Management",
  }[page] || "Overview";

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [summary, healthResponse, modelResponse, explainResponse, recommendationResponse, thresholdResponse, datasetsResponse] = await Promise.all([
        api.get("/dashboard"),
        api.get("/health"),
        api.get("/models"),
        api.get("/explainability"),
        api.get("/recommendations"),
        api.get("/risk-thresholds"),
        api.get("/datasets"),
      ]);
      setDashboard(summary.data);
      setHealth(healthResponse.data);
      setModels(modelResponse.data);
      setExplainability(explainResponse.data);
      setRiskThresholds(thresholdResponse.data);
      setDatasets(datasetsResponse.data.datasets || []);
      const recommendationResponseData = recommendationResponse.data;
      setRecommendationData(Array.isArray(recommendationResponseData) ? {
        available: true,
        recommendations: recommendationResponseData,
        customers: [],
        summary: {},
      } : {
        available: recommendationResponseData.available ?? true,
        message: recommendationResponseData.message || "",
        recommendations: recommendationResponseData.recommendations || recommendationResponseData.strategies || [],
        customers: recommendationResponseData.customers || [],
        summary: recommendationResponseData.summary || {},
      });
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchCustomers = useCallback(async () => {
    try {
      const response = await api.get("/predictions", {
        params: {
          page: customerPage,
          page_size: customerPageSize,
          risk: riskFilter === "all" ? undefined : riskFilter,
          search: debouncedSearch || undefined,
          churn_status: churnStatusFilter,
          sort_by: "customer_id",
          order: "asc",
        },
      });
      const result = response.data;
      const pageCustomers = Array.isArray(result) ? result : result.customers || result.predictions || [];
      setCustomers(pageCustomers);
      setCustomersTotal(result.total ?? pageCustomers.length);
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    }
  }, [customerPage, customerPageSize, debouncedSearch, predictionRefresh, riskFilter, churnStatusFilter]);

  useEffect(() => { fetchData(); }, [fetchData]);
  useEffect(() => { fetchCustomers(); }, [fetchCustomers]);
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setCustomerPage(1);
      setDebouncedSearch(search.trim());
    }, 250);
    return () => window.clearTimeout(timer);
  }, [search]);
  useEffect(() => {
    const handlePop = () => setPath(knownPaths.has(window.location.pathname) ? window.location.pathname : "/");
    window.addEventListener("popstate", handlePop);
    return () => window.removeEventListener("popstate", handlePop);
  }, []);
  useEffect(() => {
    if (!notice) return undefined;
    const timer = window.setTimeout(() => setNotice(""), 3800);
    return () => window.clearTimeout(timer);
  }, [notice]);

  function navigate(to) {
    window.history.pushState({}, "", to);
    setPath(to);
    setMobileOpen(false);
  }

  async function importFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Choose a CSV file to import.");
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      setError("This file is larger than the 5 MB upload limit.");
      return;
    }
    pendingUploadFile.current = file;
    setUploading(true);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", file);
      const response = await api.post("/datasets/preview", formData, { headers: { "Content-Type": "multipart/form-data" } });
      setDatasetPreview({ ...response.data, fileName: file.name });
      setUploadResult(null);
      setNotice(`${response.data.row_count} rows passed validation. Review the preview before importing.`);
      navigate("/dataset");
    } catch (requestError) {
      pendingUploadFile.current = null;
      setDatasetPreview(null);
      setError(getErrorMessage(requestError));
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  async function confirmImport() {
    if (!pendingUploadFile.current || !datasetPreview) return;
    const formData = new FormData();
    formData.append("file", pendingUploadFile.current);
    setUploading(true);
    setError("");
    try {
      const response = await api.post("/upload", formData, { headers: { "Content-Type": "multipart/form-data" } });
      setUploadResult(response.data);
      setDatasetPreview(null);
      pendingUploadFile.current = null;
      setNotice(response.data.message || "Your customer data has been imported.");
      await fetchData();
      setCustomerPage(1);
      setRiskFilter("all");
      setSearch("");
      setDebouncedSearch("");
      setPredictionRefresh((previous) => previous + 1);
      navigate("/dataset");
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    } finally {
      setUploading(false);
    }
  }

  function cancelPreview() {
    pendingUploadFile.current = null;
    setDatasetPreview(null);
  }

  async function activateDataset(datasetId) {
    const target = datasets.find((dataset) => dataset.dataset_id === datasetId);
    if (target?.active) return;
    const label = target?.name || datasetId;
    if (!window.confirm(`Switch to "${label}"? Your current dataset will be saved separately and can be reactivated later.`)) return;
    setError("");
    try {
      const response = await api.post("/datasets/activate", { dataset_id: datasetId, confirm_replace: true });
      setNotice(`${label} activated (${response.data.customer_count.toLocaleString()} customers).`);
      setCustomerPage(1);
      setPredictionRefresh((previous) => previous + 1);
      await Promise.all([fetchData(), fetchCustomers()]);
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    }
  }

  async function downloadSample(datasetId) {
    try {
      const response = await api.get(`/datasets/samples/${encodeURIComponent(datasetId)}/download`, { responseType: "blob" });
      const url = URL.createObjectURL(response.data);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${datasetId}.csv`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setNotice("Synthetic sample CSV downloaded.");
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    }
  }

  async function saveRiskThresholds(values) {
    try {
      const response = await api.put("/risk-thresholds", values);
      setRiskThresholds(response.data);
      setPredictionRefresh((previous) => previous + 1);
      await Promise.all([fetchData(), fetchCustomers()]);
      setNotice("Risk thresholds updated.");
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    }
  }

  async function exportCustomers() {
    try {
      const response = await api.get("/export", { responseType: "blob" });
      const url = URL.createObjectURL(response.data);
      const link = document.createElement("a");
      link.href = url;
      link.download = "churn_predictions.csv";
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setNotice("Customer prediction export downloaded.");
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    }
  }

  async function saveCustomer(values) {
    setSavingCustomer(true);
    setError("");
    setCustomerSaveError("");
    try {
      if (customerEditor.mode === "edit") {
        await api.put(`/customers/${encodeURIComponent(customerEditor.customer.customer_id)}`, values);
      } else {
        await api.post("/customers", values);
      }
      setCustomerEditor(null);
      setNotice(customerEditor.mode === "edit" ? "Customer record updated." : "Customer record added.");
      setCustomerPage(1);
      setPredictionRefresh((previous) => previous + 1);
      await Promise.all([fetchData(), fetchCustomers()]);
    } catch (requestError) {
      setCustomerSaveError(getErrorMessage(requestError));
    } finally {
      setSavingCustomer(false);
    }
  }

  async function predictCustomer(customerId, values) {
    setCustomerSaveError("");
    try {
      const { customer_id: _customerId, churn_label: _churnLabel, churned: _churned, ...features } = values;
      const response = await api.post(`/customers/${encodeURIComponent(customerId)}/predict`, features);
      return response.data;
    } catch (requestError) {
      setCustomerSaveError(getErrorMessage(requestError));
      return null;
    }
  }

  async function trainAnn(config) {
    setTrainingAnn(true);
    setError("");
    try {
      const response = await api.post("/models/train", config);
      setModels(response.data);
      setNotice(response.data.trained ? "ANN trained and saved successfully." : response.data.unavailable_reason);
      setPredictionRefresh((previous) => previous + 1);
      await Promise.all([fetchData(), fetchCustomers()]);
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    } finally {
      setTrainingAnn(false);
    }
  }

  async function scoreBatch(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Choose a CSV file to score.");
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      setError("This file is larger than the 5 MB upload limit.");
      return;
    }
    const formData = new FormData();
    formData.append("file", file);
    setBatchLoading(true);
    setError("");
    setBatchPrediction(null);
    try {
      const response = await api.post("/predictions/batch", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setBatchPrediction(response.data);
      setNotice(`${response.data.count.toLocaleString()} customer rows scored with the ANN.`);
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    } finally {
      setBatchLoading(false);
    }
  }

  function exportBatchPredictions() {
    if (!batchPrediction?.predictions?.length) return;
    const fields = ["customer_id", "name", "churn_probability", "risk"];
    const quote = (value) => `"${String(value ?? "").replaceAll("\"", "\"\"")}"`;
    const csv = [
      fields.join(","),
      ...batchPrediction.predictions.map((row) => fields.map((field) => quote(row[field])).join(",")),
    ].join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "ann_batch_predictions.csv";
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setNotice("Batch prediction CSV downloaded.");
  }

  async function deleteCustomer(customer) {
    const id = customer.customer_id;
    if (!window.confirm(`Delete customer ${id}? This cannot be undone.`)) return;
    setError("");
    try {
      await api.delete(`/customers/${encodeURIComponent(id)}`);
      setNotice(`Customer ${id} was deleted.`);
      setPredictionRefresh((previous) => previous + 1);
      await Promise.all([fetchData(), fetchCustomers()]);
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    }
  }

  function retryAll() {
    setError("");
    fetchData();
    fetchCustomers();
  }

  const summary = dashboard?.summary || dashboard?.metrics || dashboard || {};
  const totalCustomers = summary.total_customers ?? summary.customers ?? customers.length;
  const highRisk = summary.high_risk_customers ?? 0;
  const churnRate = summary.labeled_customers ? summary.churn_rate : null;
  const nav = (
    <aside className={`sidebar ${mobileOpen ? "open" : ""}`}>
      <button className="brand" onClick={() => navigate("/")} aria-label="Go to overview">
        <span className="brand-mark"><Activity size={17} strokeWidth={2.6} /></span>
        <span className="brand-name">Churn<span className="brand-period">Lab</span></span>
      </button>
      <div className="workspace-switch"><span className="workspace-avatar">E</span><span className="workspace-copy"><strong>E-commerce churn</strong><small>Customer analytics</small></span></div>
      <nav className="nav-groups" aria-label="Main navigation">
        {navigation.map(({ to, label, icon: Icon }) => <button key={to} aria-label={label} className={`nav-item ${path === to || (to === "/" && path === "/overview") ? "active" : ""}`} onClick={() => navigate(to)}><Icon size={17} /><span>{label}</span></button>)}
      </nav>
      <div className="sidebar-bottom">
        <div className="profile"><div className="profile-avatar">ED</div><div className="profile-copy"><strong>Demo workspace</strong><small>Local project</small></div></div>
      </div>
    </aside>
  );

  return (
    <div className="app-shell">
      {mobileOpen && <button className="mobile-backdrop" onClick={() => setMobileOpen(false)} aria-label="Close navigation" />}
      {nav}
      <main className="main-area">
        <header className="topbar">
          <button className="icon-button mobile-menu" onClick={() => setMobileOpen(true)} aria-label="Open navigation"><Menu size={19} /></button>
          <div className="breadcrumbs"><span>Workspace</span><ChevronRight size={14} /><strong>{title}</strong></div>
          <span className={`connection-pill ${health?.status === "ok" ? "connected" : "disconnected"}`}><i />{health?.status === "ok" ? "API connected" : "API status unknown"}</span>
        </header>
        <div className="page-content">
          {error && <div className="error-banner" role="alert"><ShieldAlert size={18} /><span>{error}</span><button onClick={retryAll}>Try again</button><button className="dismiss" onClick={() => setError("")} aria-label="Dismiss error"><X size={15} /></button></div>}
          {notice && <div className="success-banner" role="status"><Check size={17} />{notice}<button className="dismiss" onClick={() => setNotice("")} aria-label="Dismiss message"><X size={15} /></button></div>}
          {loading && !dashboard ? <div className="loading-state"><LoaderCircle className="spin" size={26} /><span>Getting your workspace ready…</span></div> : error && !dashboard && page !== "upload" ? <EmptyState title="Connect your prediction API" body="Start the backend service, then retry to load your customer workspace." action="Retry connection" onClick={retryAll} /> : (
            <>
              {(page === "overview" || page === "predictions") && <>
                {page === "overview" ? <OverviewPage dashboard={dashboard} explainability={explainability} totalCustomers={totalCustomers} highRisk={highRisk} churnRate={churnRate} modelAvailable={models?.trained} onNavigate={navigate} onUpload={() => fileInput.current?.click()} /> :
                  <CustomerPage title={title} customers={customers} total={customersTotal} page={customerPage} pageSize={customerPageSize} setPage={setCustomerPage} search={search} setSearch={setSearch} riskFilter={riskFilter} setRiskFilter={(risk) => { setRiskFilter(risk); setCustomerPage(1); }} onCustomer={(customer) => { setCustomerSaveError(""); setCustomerEditor({ mode: "edit", customer, predictionMode: true }); }} onExport={exportCustomers} onUpload={() => fileInput.current?.click()} riskThresholds={riskThresholds} onSaveThresholds={saveRiskThresholds} modelAvailable={models?.trained} onTrainNavigate={() => navigate("/models")} onBatchPredict={scoreBatch} batchPrediction={batchPrediction} batchLoading={batchLoading} onBatchExport={exportBatchPredictions} />}
              </>}
              {page === "risk" && <RiskClassificationPage dashboard={dashboard} customers={customers} total={customersTotal} page={customerPage} pageSize={customerPageSize} setPage={setCustomerPage} search={search} setSearch={setSearch} riskFilter={riskFilter} setRiskFilter={(risk) => { setRiskFilter(risk); setCustomerPage(1); }} modelAvailable={models?.trained} onCustomer={setActiveCustomer} />}
              {page === "customers" && <CustomerManagementPage customers={customers} total={customersTotal} page={customerPage} pageSize={customerPageSize} setPage={setCustomerPage} search={search} setSearch={setSearch} riskFilter={riskFilter} setRiskFilter={(risk) => { setRiskFilter(risk); setCustomerPage(1); }} churnStatus={churnStatusFilter} setChurnStatus={(status) => { setChurnStatusFilter(status); setCustomerPage(1); }} onCustomer={setActiveCustomer} onExport={exportCustomers} onAdd={() => { setCustomerSaveError(""); setCustomerEditor({ mode: "add", customer: null }); }} onEdit={(customer) => { setCustomerSaveError(""); setCustomerEditor({ mode: "edit", customer }); }} onDelete={deleteCustomer} />}
              {page === "analytics" && <AnalyticsPage dashboard={dashboard} onNavigate={navigate} />}
              {page === "models" && <ModelsPage models={models} training={trainingAnn} onTrain={trainAnn} />}
              {page === "explainability" && <ExplainabilityPage data={explainability} />}
              {page === "segments" && <SegmentationPage />}
              {page === "retention" && <RetentionPage data={recommendationData} onCustomer={setActiveCustomer} onRiskCustomers={(risk = "high") => { setRiskFilter(risk); setCustomerPage(1); navigate("/predictions"); }} />}
              {(page === "upload" || page === "dataset") && <UploadPage health={health} dashboard={dashboard} uploadResult={uploadResult} uploading={uploading} datasetPreview={datasetPreview} datasets={datasets} onFile={importFile} onCancelPreview={cancelPreview} onImport={confirmImport} onActivateDataset={activateDataset} onDownloadSample={downloadSample} onManage={() => navigate("/customers")} onExport={exportCustomers} />}
              {page === "reports" && <ReportsPage dashboard={dashboard} models={models} recommendationData={recommendationData} onExport={exportCustomers} onNavigate={navigate} />}
              {page === "settings" && <SettingsPage health={health} apiUrl={import.meta.env.VITE_API_URL || "http://127.0.0.1:8001/api"} onRefresh={retryAll} onUpload={() => navigate("/dataset")} />}
            </>
          )}
        </div>
      </main>
      <input ref={fileInput} className="visually-hidden" type="file" accept=".csv,text/csv" onChange={(event) => importFile(event.target.files?.[0])} />
      {activeCustomer && <CustomerModal customer={activeCustomer} onClose={() => setActiveCustomer(null)} />}
      {customerEditor && <CustomerFormModal mode={customerEditor.mode} predictionMode={customerEditor.predictionMode} customer={customerEditor.customer} busy={savingCustomer} error={customerSaveError} onClose={() => setCustomerEditor(null)} onSave={saveCustomer} onPredict={predictCustomer} />}
    </div>
  );
}

function PageHeading({ eyebrow, title, description, actions }) {
  return <div className="page-heading"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{actions && <div className="heading-actions">{actions}</div>}</div>;
}

function MetricCard({ label, value, detail, icon: Icon, tone = "blue" }) {
  return <article className="metric-card"><div className="metric-top"><span>{label}</span><span className={`metric-icon ${tone}`}><Icon size={17} /></span></div><div className="metric-value">{value}</div><div className="metric-foot">{detail || "Current dataset"}</div></article>;
}

function OverviewPage({ dashboard, explainability, totalCustomers, highRisk, churnRate, modelAvailable, onNavigate, onUpload }) {
  const summary = dashboard?.summary || dashboard?.metrics || dashboard || {};
  const featureSignals = explainability?.features || explainability?.feature_importance || [];
  const signals = featureSignals.slice(0, 5);
  const riskSegments = dashboard?.risk_distribution || [];
  const churned = Number(summary.churned_customers || 0);
  const active = Number(summary.active_customers || 0);
  const labeled = Number(summary.labeled_customers || 0);
  return <>
    <PageHeading eyebrow={new Date().toLocaleDateString("en-US", { weekday: "long", month: "long", day: "numeric", year: "numeric" }).toUpperCase()} title="Churn dashboard" description="A quick summary of customer outcomes and current predicted risk." actions={<><button className="button secondary" onClick={onUpload}><CloudUpload size={16} />Import dataset</button><button className="button primary" onClick={() => onNavigate("/predictions")}><Target size={16} />Run a prediction</button></>} />
    <div className="metric-grid">
      <MetricCard label="Total customers" value={Number(totalCustomers).toLocaleString()} detail="Records in the current dataset" icon={Users} tone="blue" />
      <MetricCard label="Active customers" value={labeled ? active.toLocaleString() : "—"} detail={labeled ? "Observed labels only" : "No labeled outcomes"} icon={UserCheck} tone="teal" />
      <MetricCard label="Churned customers" value={labeled ? churned.toLocaleString() : "—"} detail={labeled ? "Observed labels only" : "No labeled outcomes"} icon={UserMinus} tone="rose" />
      <MetricCard label="High-risk customers" value={modelAvailable ? Number(highRisk).toLocaleString() : "—"} detail={modelAvailable ? "Current ANN risk category" : "Train the ANN to score customers"} icon={ShieldAlert} tone="amber" />
      <MetricCard label="Overall churn rate" value={churnRate == null ? "—" : percent(churnRate)} detail={labeled ? `From ${labeled.toLocaleString()} labeled customers` : "Requires observed churn labels"} icon={Activity} tone="blue" />
    </div>
    <div className="dashboard-charts">
      <section className="panel dashboard-chart"><div className="panel-header"><div><h2>Predicted risk distribution</h2><p>Customers grouped by current risk score</p></div></div><DistributionBars items={riskSegments} label={(item) => item.name || item.risk} value={(item) => item.count} format={(value) => Number(value).toLocaleString()} /></section>
      <section className="panel dashboard-chart"><div className="panel-header"><div><h2>Observed customer outcomes</h2><p>Only records with a supplied churn label</p></div><span className="quiet-tag">{labeled.toLocaleString()} labeled</span></div>{labeled ? <><div className="outcome-bar" role="img" aria-label={`${active} active and ${churned} churned among ${labeled} labeled customers`}><span style={{ width: `${active / labeled * 100}%` }} /><span style={{ width: `${churned / labeled * 100}%` }} /></div><div className="segment-legend"><div><i className="legend-dot active-dot" /><span>Active</span><strong>{active.toLocaleString()}</strong><small>{percent(active / labeled)}</small></div><div><i className="legend-dot churned-dot" /><span>Churned</span><strong>{churned.toLocaleString()}</strong><small>{percent(churned / labeled)}</small></div></div></> : <EmptyState title="No labeled outcomes" body="Import records with observed churn labels to compare active and churned customers." />}</section>
      <section className="panel dashboard-chart"><div className="panel-header"><div><h2>Important customer signals</h2><p>{explainability?.available ? "Global permutation SHAP importance" : "SHAP becomes available after ANN training"}</p></div><button className="text-button" onClick={() => onNavigate("/explainability")}>View details <ArrowRight size={14} /></button></div>{signals.length ? <div className="dashboard-signal-list">{signals.map((feature) => { const name = feature.label || feature.feature || feature.name || "Feature"; const score = Number(feature.importance ?? feature.value ?? 0); return <div key={name}><span>{name.replaceAll("_", " ")}</span><strong>{percent(score)}</strong><div><i style={{ width: `${Math.min(100, score * (score <= 1 ? 100 : 1))}%` }} /></div></div>; })}</div> : <EmptyState title="Feature importance unavailable" body="Train the ANN on labeled examples to generate model-based SHAP explanations." />}</section>
    </div>
  </>;
}

function CustomerPage({ title, customers, total, page, pageSize, setPage, search, setSearch, riskFilter, setRiskFilter, onCustomer, onExport, onUpload, riskThresholds, onSaveThresholds, modelAvailable, onTrainNavigate, onBatchPredict, batchPrediction, batchLoading, onBatchExport }) {
  const firstResult = total ? (page - 1) * pageSize + 1 : 0;
  const lastResult = Math.min(page * pageSize, total);
  return <>
    <PageHeading eyebrow="CHURN PREDICTION" title={title} description="Select a customer for an ANN score and use batch scoring to evaluate a CSV without adding it to the saved dataset." actions={<button className="button secondary" onClick={onExport}><Download size={16} />Export predictions</button>} />
    {!modelAvailable && <div className="fallback-notice"><Info size={17} /><span><strong>ANN predictions are unavailable.</strong> No scores or risk bands are inferred until the model has sufficient labeled examples.</span><button className="text-button" onClick={onTrainNavigate}>Configure and train ANN <ArrowRight size={14} /></button></div>}
    <BatchPredictionPanel available={modelAvailable} loading={batchLoading} result={batchPrediction} onScore={onBatchPredict} onExport={onBatchExport} />
    <RiskThresholdEditor thresholds={riskThresholds} onSave={onSaveThresholds} />
    <section className="panel table-panel"><div className="table-toolbar"><div className="search-field"><Search size={16} /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search customers…" aria-label="Search customers" /></div><div className="toolbar-right"><label className="filter-select"><Filter size={15} /><select value={riskFilter} onChange={(event) => setRiskFilter(event.target.value)} aria-label="Filter by risk"><option value="all">All risk levels</option><option value="high">High risk</option><option value="medium">Medium risk</option><option value="low">Low risk</option><option value="unavailable">Unscored</option></select><ChevronDown size={13} /></label></div></div>
      {customers.length ? <CustomerTable customers={customers} onCustomer={onCustomer} /> : <EmptyState title="No customers found" body={search || riskFilter !== "all" ? "Try adjusting your search or risk filter." : "Import a CSV with customer data to generate predictions."} action={search || riskFilter !== "all" ? "" : "Import customer data"} onClick={onUpload} />}
      <div className="table-footer"><span>Showing <strong>{firstResult}–{lastResult}</strong> of <strong>{total}</strong> customers</span><div><button className="pagination-button" disabled={page <= 1} onClick={() => setPage(page - 1)} aria-label="Previous page"><ChevronLeft size={15} /></button><button className="pagination-button selected" aria-current="page">{page}</button><button className="pagination-button" disabled={lastResult >= total} onClick={() => setPage(page + 1)} aria-label="Next page"><ChevronRight size={15} /></button></div></div>
    </section>
  </>;
}

function BatchPredictionPanel({ available, loading, result, onScore, onExport }) {
  const [file, setFile] = useState(null);
  const fileInput = useRef(null);
  return <section className="panel batch-panel">
    <div className="panel-header"><div><h2>Batch prediction</h2><p>Score a CSV with the trained ANN. This operation does not import or modify customer records.</p></div><FileSpreadsheet size={17} /></div>
    <div className="batch-controls"><input ref={fileInput} className="visually-hidden" type="file" accept=".csv,text/csv" onChange={(event) => { setFile(event.target.files?.[0] || null); event.target.value = ""; }} /><button className="button secondary" disabled={loading} onClick={() => fileInput.current?.click()}><Upload size={15} />{file?.name || "Choose CSV"}</button><button className="button primary" disabled={!available || !file || loading} onClick={() => onScore(file)}>{loading ? <LoaderCircle className="spin" size={15} /> : <Target size={15} />}{loading ? "Scoring…" : "Score batch"}</button>{result && <button className="button secondary" onClick={onExport}><Download size={15} />Download results</button>}</div>
    {!available && <p className="batch-note">Train the ANN before batch scoring is enabled.</p>}
    {result && <><div className="batch-summary"><strong>{Number(result.count).toLocaleString()} records scored</strong><span>High risk: {result.risk_distribution?.high ?? 0}</span><span>Medium risk: {result.risk_distribution?.medium ?? 0}</span><span>Low risk: {result.risk_distribution?.low ?? 0}</span></div><div className="table-scroll"><table className="customer-table"><thead><tr><th>Customer ID</th><th>Churn probability</th><th>Risk category</th></tr></thead><tbody>{result.predictions.slice(0, 20).map((customer) => <tr key={customer.customer_id}><td>{customer.customer_id}</td><td>{percent(customer.churn_probability)}</td><td><RiskPill risk={customer.risk} /></td></tr>)}</tbody></table></div>{result.count > 20 && <p className="batch-note">Showing the first 20 rows; download the CSV to review all scores.</p>}</>}
  </section>;
}

function RiskClassificationPage({ dashboard, customers, total, page, pageSize, setPage, search, setSearch, riskFilter, setRiskFilter, modelAvailable, onCustomer }) {
  const counts = dashboard?.risk_counts || {};
  const levels = [
    { level: "high", label: "High risk", color: "high" },
    { level: "medium", label: "Medium risk", color: "medium" },
    { level: "low", label: "Low risk", color: "low" },
    { level: "unavailable", label: "Unscored", color: "unavailable" },
  ];
  const firstResult = total ? (page - 1) * pageSize + 1 : 0;
  const lastResult = Math.min(page * pageSize, total);
  return <>
    <PageHeading eyebrow="RISK MANAGEMENT" title="Risk classification" description="Review customers grouped by ANN churn probability. Risk bands use the configured thresholds." />
    {!modelAvailable && <div className="fallback-notice"><Info size={17} /><span><strong>Risk classification is unavailable until ANN training completes.</strong> All current customers are unscored.</span></div>}
    <div className="risk-category-grid">{levels.map(({ level, label, color }) => <button key={level} className={`risk-category-card ${color} ${riskFilter === level ? "selected" : ""}`} onClick={() => { setRiskFilter(riskFilter === level ? "all" : level); setPage(1); }}><span>{label}</span><strong>{Number(counts[level] || 0).toLocaleString()}</strong><small>{level === "unavailable" ? "Not scored by ANN" : "Current dataset"}</small></button>)}</div>
    <section className="panel table-panel"><div className="table-toolbar"><div className="search-field"><Search size={16} /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search customers…" aria-label="Search risk-classified customers" /></div><label className="filter-select"><Filter size={15} /><select value={riskFilter} onChange={(event) => { setRiskFilter(event.target.value); setPage(1); }} aria-label="Filter risk group"><option value="all">All classifications</option><option value="high">High risk</option><option value="medium">Medium risk</option><option value="low">Low risk</option><option value="unavailable">Unscored</option></select><ChevronDown size={13} /></label></div>
      {customers.length ? <CustomerTable customers={customers} onCustomer={onCustomer} /> : <EmptyState title="No customers in this group" body="Choose another risk category or change the search." />}
      <div className="table-footer"><span>Showing <strong>{firstResult}–{lastResult}</strong> of <strong>{total}</strong> customers</span><div><button className="pagination-button" disabled={page <= 1} onClick={() => setPage(page - 1)} aria-label="Previous page"><ChevronLeft size={15} /></button><button className="pagination-button selected" aria-current="page">{page}</button><button className="pagination-button" disabled={lastResult >= total} onClick={() => setPage(page + 1)} aria-label="Next page"><ChevronRight size={15} /></button></div></div>
    </section>
  </>;
}

function RiskThresholdEditor({ thresholds, onSave }) {
  const [lowMax, setLowMax] = useState(String(Math.round(Number(thresholds.low_max) * 100)));
  const [highMin, setHighMin] = useState(String(Math.round(Number(thresholds.high_min) * 100)));
  const [error, setError] = useState("");
  useEffect(() => {
    setLowMax(String(Math.round(Number(thresholds.low_max) * 100)));
    setHighMin(String(Math.round(Number(thresholds.high_min) * 100)));
  }, [thresholds]);
  function submit(event) {
    event.preventDefault();
    const low = Number(lowMax);
    const high = Number(highMin);
    if (!Number.isFinite(low) || !Number.isFinite(high) || low < 0 || high > 100 || low >= high) {
      setError("Enter thresholds from 0–100 with the low-risk maximum below the high-risk minimum.");
      return;
    }
    setError("");
    onSave({ low_max: low / 100, high_min: high / 100 });
  }
  return <form className="panel risk-threshold-panel" onSubmit={submit}>
    <div><strong>Risk category thresholds</strong><small>These bands classify model probabilities; they do not change the model.</small></div>
    <label>Low risk below (%)<input type="number" min="0" max="99" value={lowMax} onChange={(event) => setLowMax(event.target.value)} /></label>
    <label>High risk from (%)<input type="number" min="1" max="100" value={highMin} onChange={(event) => setHighMin(event.target.value)} /></label>
    <button className="button secondary" type="submit">Save thresholds</button>
    {error && <span className="threshold-error" role="alert">{error}</span>}
  </form>;
}

function CustomerManagementPage({ customers, total, page, pageSize, setPage, search, setSearch, riskFilter, setRiskFilter, churnStatus, setChurnStatus, onCustomer, onExport, onAdd, onEdit, onDelete }) {
  const firstResult = total ? (page - 1) * pageSize + 1 : 0;
  const lastResult = Math.min(page * pageSize, total);
  return <>
    <PageHeading eyebrow="CUSTOMER DATASET" title="Customer dataset" description="Search customer records, filter by risk or observed outcome, and manage customer features." actions={<><button className="button secondary" onClick={onExport}><Download size={16} />Export CSV</button><button className="button primary" onClick={onAdd}><UserPlus size={16} />Add customer</button></>} />
    <section className="panel table-panel"><div className="table-toolbar"><div className="search-field"><Search size={16} /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search customer records…" aria-label="Search customer records" /></div></div>
      <div className="dataset-filters dataset-filters-simple">
        <label><span>Risk</span><select value={riskFilter} onChange={(event) => setRiskFilter(event.target.value)}><option value="all">All risk levels</option><option value="high">High</option><option value="medium">Medium</option><option value="low">Low</option><option value="unavailable">Unscored</option></select></label>
        <label><span>Churn outcome</span><select value={churnStatus} onChange={(event) => setChurnStatus(event.target.value)}><option value="all">All outcomes</option><option value="churned">Churned</option><option value="active">Active</option><option value="unlabeled">Unlabeled</option></select></label>
      </div>
      {customers.length ? <CustomerTable customers={customers} onCustomer={onCustomer} onEdit={onEdit} onDelete={onDelete} /> : <EmptyState title="No customer records found" body={search || riskFilter !== "all" ? "Try changing the search or risk filter." : "Add a customer or import a CSV dataset to get started."} action="Add customer" onClick={onAdd} />}
      <div className="table-footer"><span>Showing <strong>{firstResult}–{lastResult}</strong> of <strong>{total}</strong> customers</span><div><button className="pagination-button" disabled={page <= 1} onClick={() => setPage(page - 1)} aria-label="Previous page"><ChevronLeft size={15} /></button><button className="pagination-button selected" aria-current="page">{page}</button><button className="pagination-button" disabled={lastResult >= total} onClick={() => setPage(page + 1)} aria-label="Next page"><ChevronRight size={15} /></button></div></div>
    </section>
  </>;
}

function CustomerTable({ customers, onCustomer, onEdit, onDelete }) {
  return <div className="table-scroll"><table className="customer-table"><thead><tr><th>Customer</th><th>Monthly spend</th><th>Total orders</th><th>Last purchase</th><th>Churn probability</th><th>Risk</th><th /></tr></thead><tbody>{customers.map((customer, index) => {
    const id = customer.customer_id || customer.id || `customer-${index}`;
    const prob = customer.churn_probability ?? customer.churn_risk ?? customer.probability;
    return <tr key={id} onClick={() => onCustomer(customer)}><td><div className="customer-cell"><div className={`customer-avatar avatar-${index % 5}`}>{displayName(customer).split(/\s+/).map((part) => part[0]).slice(0, 2).join("").toUpperCase()}</div><div><strong>{displayName(customer)}</strong><small>{id}</small></div></div></td><td>{customer.monthly_spend != null ? money(customer.monthly_spend) : "—"}</td><td>{customer.total_orders ?? "—"}</td><td>{customer.days_since_last_purchase != null ? `${customer.days_since_last_purchase} days` : "—"}</td><td className="probability-cell">{prob !== undefined ? percent(prob) : "—"}</td><td><RiskPill risk={riskOf(customer)} /></td><td className="table-row-actions"><button className="row-arrow" onClick={(event) => { event.stopPropagation(); onCustomer(customer); }} aria-label={`Open ${displayName(customer)}`}><ArrowRight size={16} /></button>{onEdit && <button className="row-arrow" onClick={(event) => { event.stopPropagation(); onEdit(customer); }} aria-label={`Edit ${displayName(customer)}`}><Pencil size={15} /></button>}{onDelete && <button className="row-arrow delete-row" onClick={(event) => { event.stopPropagation(); onDelete(customer); }} aria-label={`Delete ${displayName(customer)}`}><Trash2 size={15} /></button>}</td></tr>;
  })}</tbody></table></div>;
}

function AnalyticsPage({ dashboard, onNavigate }) {
  const analytics = dashboard?.analytics || {};
  const subscription = dashboard?.subscription_distribution || [];
  const regions = analytics.churn_by_region || [];
  const subscriptions = analytics.churn_by_subscription || [];
  const total = Number(dashboard?.total_customers || 0);
  const labeled = Number(dashboard?.labeled_customers || 0);
  const topSubscription = [...subscription].sort((a, b) => Number(b.count || 0) - Number(a.count || 0))[0];
  return <>
    <PageHeading eyebrow="CUSTOMER BEHAVIOR" title="Customer analytics" description="Explore the customer and churn aggregates available from the current dataset." actions={<button className="button primary" onClick={() => onNavigate("/predictions")}><Users size={16} />Browse customers</button>} />
    <div className="metric-grid analytics-metrics">
      <MetricCard label="Customers in dataset" value={total.toLocaleString()} detail="All stored customer records" icon={Users} tone="violet" />
      <MetricCard label="Labeled outcomes" value={labeled.toLocaleString()} detail="Records usable for churn evaluation" icon={Check} tone="teal" />
      <MetricCard label="Average monthly spend" value={dashboard?.average_monthly_spend == null ? "—" : money(dashboard.average_monthly_spend)} detail="Average across stored records" icon={Database} tone="blue" />
      <MetricCard label="Average tenure" value={dashboard?.average_tenure_months == null ? "—" : `${dashboard.average_tenure_months} months`} detail="Average across stored records" icon={Activity} tone="purple" />
    </div>
    <div className="analytics-grid">
      <section className="panel analytics-panel"><div className="panel-header"><div><h2>Customer segments</h2><p>Customer counts by subscription type</p></div><Layers3 size={17} /></div><DistributionBars items={subscription} label={(item) => item.subscription_type || item.name || "Unspecified"} value={(item) => item.count} format={(value) => Number(value).toLocaleString()} /></section>
      <section className="panel analytics-panel"><div className="panel-header"><div><h2>Churn by subscription</h2><p>Observed churn among explicitly labeled records</p></div><Activity size={17} /></div><GroupChurn items={subscriptions} /></section>
      <section className="panel analytics-panel"><div className="panel-header"><div><h2>Regional churn patterns</h2><p>Observed outcomes, not predictions</p></div><BarChart3 size={17} /></div><GroupChurn items={regions} /></section>
      <section className="panel analytics-panel limitation-panel"><div className="panel-header"><div><h2>Purchase & engagement analysis</h2><p>Fields available in this API response</p></div><CircleHelp size={17} /></div><div className="availability-list"><div><span>Average order frequency</span><strong>Not aggregated</strong></div><div><span>Average transaction value</span><strong>Not provided</strong></div><div><span>Recency distribution</span><strong>Not aggregated</strong></div><div><span>Customer activity history</span><strong>No event timeline</strong></div></div><p className="disclaimer"><Info size={14} />These analyses are omitted until the API exposes trustworthy aggregates.</p></section>
    </div>
    {topSubscription && <div className="insight-strip"><div className="insight-icon"><Layers3 size={18} /></div><div><strong>Largest subscription segment</strong><p>{topSubscription.subscription_type}: {Number(topSubscription.count).toLocaleString()} of {total.toLocaleString()} customers.</p></div><button onClick={() => onNavigate("/predictions")}>Explore customers <ArrowRight size={14} /></button></div>}
  </>;
}

function SegmentationPage() {
  const [clusterCount, setClusterCount] = useState(4);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retryToken, setRetryToken] = useState(0);
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    api.get("/segments", { params: { clusters: clusterCount } }).then((response) => {
      if (active) setData(response.data);
    }).catch((requestError) => {
      if (active) setError(getErrorMessage(requestError));
    }).finally(() => {
      if (active) setLoading(false);
    });
    return () => { active = false; };
  }, [clusterCount, retryToken]);
  const clusters = data?.clusters || [];
  const counts = clusters.map((cluster) => Number(cluster.customer_count || 0));
  const maxCount = Math.max(...counts, 1);
  const assigned = data?.customers || [];
  const selectedClusterSizes = new Map(clusters.map((cluster) => [cluster.cluster_id, cluster.customer_count]));
  return <>
    <PageHeading eyebrow="CUSTOMER SEGMENTATION" title="Behavioral segments" description="Explore K-Means groups calculated from the current customer behavior fields." actions={<label className="cluster-count-select"><span>Number of clusters</span><select value={clusterCount} onChange={(event) => setClusterCount(Number(event.target.value))}><option value={2}>2 groups</option><option value={3}>3 groups</option><option value={4}>4 groups</option><option value={5}>5 groups</option><option value={6}>6 groups</option><option value={8}>8 groups</option></select></label>} />
    <div className="fallback-notice"><Info size={17} /><span><strong>Clusters are mathematical groupings, not pre-defined personas.</strong> Names like “loyal” or “at risk” are not assigned automatically. The fields below are cluster averages; churn rates use labeled outcomes only.</span></div>
    {error && <div className="error-banner" role="alert"><ShieldAlert size={17} /><span>{error}</span><button onClick={() => setRetryToken((token) => token + 1)}>Retry</button></div>}
    {loading ? <div className="loading-state"><LoaderCircle className="spin" size={24} /><span>Calculating customer clusters…</span></div> : clusters.length > 0 && <>
      <div className="metric-grid analytics-metrics">
        <MetricCard label="Customers segmented" value={Number(data.customer_count || 0).toLocaleString()} detail="Records used for clustering" icon={Users} tone="violet" />
        <MetricCard label="Clusters calculated" value={Number(data.cluster_count || clusters.length)} detail="Requested K-Means groups" icon={Layers3} tone="blue" />
        <MetricCard label="Segmentation method" value="K-Means" detail={`${data.feature_fields?.length || 0} behavior fields`} icon={BrainCircuit} tone="teal" />
      </div>
      <div className="analytics-grid">
        <section className="panel analytics-panel"><div className="panel-header"><div><h2>Cluster sizes</h2><p>Customer counts assigned by K-Means</p></div><Users size={17} /></div><div className="distribution-list">{clusters.map((cluster) => <div className="distribution-row" key={cluster.cluster_id}><div><span>Cluster {cluster.cluster_id + 1}</span><strong>{Number(cluster.customer_count).toLocaleString()}</strong></div><div className="distribution-track"><i style={{ width: `${Number(cluster.customer_count) / maxCount * 100}%` }} /></div></div>)}</div></section>
        <section className="panel analytics-panel"><div className="panel-header"><div><h2>Behavior profile by cluster</h2><p>Mean numeric input values returned by the API</p></div><BarChart3 size={17} /></div><div className="table-scroll"><table className="cluster-table"><thead><tr><th>Cluster</th><th>Avg. monthly spend</th><th>Avg. orders</th><th>Avg. recency</th><th>Observed churn</th></tr></thead><tbody>{clusters.map((cluster) => <tr key={cluster.cluster_id}><td>Cluster {cluster.cluster_id + 1}<small>{cluster.customer_count} customers</small></td><td>{money(cluster.centroid?.monthly_spend || 0)}</td><td>{Number(cluster.centroid?.total_orders || 0).toFixed(1)}</td><td>{Number(cluster.centroid?.days_since_last_purchase || 0).toFixed(1)} days</td><td>{cluster.churn_rate == null ? "—" : `${percent(cluster.churn_rate)} (${cluster.labeled_customers} labeled)`}</td></tr>)}</tbody></table></div></section>
      </div>
      <section className="panel cluster-assignments"><div className="panel-header"><div><h2>Customer cluster assignments</h2><p>Showing customer IDs only; segment labels remain unsupervised and descriptive names are intentionally omitted.</p></div><span className="quiet-tag">{assigned.length.toLocaleString()} assigned</span></div><div className="cluster-chip-list">{clusters.map((cluster) => {
        const members = assigned.filter((customer) => customer.cluster_id === cluster.cluster_id);
        return <details className="cluster-members" key={cluster.cluster_id}><summary><span>Cluster {cluster.cluster_id + 1}</span><strong>{selectedClusterSizes.get(cluster.cluster_id) || members.length} customers</strong></summary><div>{members.slice(0, 15).map((customer) => <span key={customer.customer_id}>{customer.customer_id}</span>)}{members.length > 15 && <small>{members.length - 15} more assigned</small>}</div></details>;
      })}</div></section>
    </>}
    {!loading && !error && !clusters.length && <EmptyState title="No customer segments available" body="The backend needs enough customer rows to calculate the requested K-Means groups." />}
  </>;
}

function DistributionBars({ items, label, value, format = (amount) => String(amount) }) {
  if (!items.length) return <EmptyState title="No segment data" body="The dashboard API did not return any segments for this dataset." />;
  const max = Math.max(...items.map((item) => Number(value(item) || 0)), 1);
  return <div className="distribution-list">{items.map((item, index) => {
    const amount = Number(value(item) || 0);
    return <div className="distribution-row" key={`${label(item)}-${index}`}><div><span>{label(item)}</span><strong>{format(amount)}</strong></div><div className="distribution-track"><i style={{ width: `${amount / max * 100}%` }} /></div></div>;
  })}</div>;
}

function GroupChurn({ items }) {
  const available = items.filter((item) => item.churn_rate != null && item.labeled_customers > 0);
  if (!available.length) return <EmptyState title="Churn labels not available" body="Add labeled outcomes to compare observed churn across customer groups." />;
  return <div className="distribution-list">{available.map((item) => <div className="distribution-row" key={item.name}><div><span>{item.name}</span><strong>{percent(item.churn_rate)}</strong></div><div className="distribution-track"><i style={{ width: percent(item.churn_rate) }} /></div><small>{item.churned} churned of {item.labeled_customers} labeled</small></div>)}</div>;
}

function ModelsPage({ models, training, onTrain }) {
  const ann = models?.models?.find((model) => model.type === "ann");
  const config = models?.training?.training_config || {};
  const availableFeatures = models?.available_feature_fields || [];
  const [testPercent, setTestPercent] = useState(25);
  const [maxEpochs, setMaxEpochs] = useState(200);
  const [patience, setPatience] = useState(15);
  const [featureFields, setFeatureFields] = useState([]);
  const [formError, setFormError] = useState("");
  useEffect(() => {
    setTestPercent(Math.round(Number(config.test_size ?? 0.25) * 100));
    setMaxEpochs(Number(config.max_epochs ?? 200));
    setPatience(Number(config.patience ?? 15));
    setFeatureFields(models?.training?.feature_fields || config.feature_fields || availableFeatures);
  }, [config.test_size, config.max_epochs, config.patience, config.feature_fields, models?.training?.feature_fields, availableFeatures]);
  function submit(event) {
    event.preventDefault();
    if (featureFields.length < 3) {
      setFormError("Select at least three input features.");
      return;
    }
    setFormError("");
    onTrain({
      test_size: Number(testPercent) / 100,
      max_epochs: Number(maxEpochs),
      patience: Number(patience),
      feature_fields: featureFields,
    });
  }
  function toggleFeature(field) {
    setFeatureFields((current) => current.includes(field)
      ? current.filter((value) => value !== field)
      : [...current, field]);
  }
  const history = models?.training_history || [];
  const evaluation = models?.evaluation || {};
  const confusion = ann?.confusion_matrix;
  return <>
    <PageHeading eyebrow="NEURAL NETWORK" title="ANN performance" description="Train and evaluate the single ANN used for customer and batch churn predictions." actions={<span className={`live-tag ${models?.trained ? "" : "fallback-tag"}`}><i />{models?.trained ? "ANN ready" : "ANN not trained"}</span>} />
    {!models?.trained && <div className="fallback-notice"><Info size={17} /><span><strong>No ANN prediction is active.</strong> {models?.unavailable_reason || "Provide labeled examples from both churn classes and train the network."}</span></div>}
    <form className="panel ann-config-panel" onSubmit={submit}>
      <div className="panel-header"><div><h2>Training configuration</h2><p>Target is the observed churn label. Metrics use a separate held-out test split.</p></div><span className="quiet-tag">Target: churned</span></div>
      <div className="ann-config-grid">
        <label>Test split (%)<input type="number" min="11" max="40" value={testPercent} onChange={(event) => setTestPercent(event.target.value)} /></label>
        <label>Maximum epochs<input type="number" min="20" max="500" value={maxEpochs} onChange={(event) => setMaxEpochs(event.target.value)} /></label>
        <label>Early-stop patience<input type="number" min="2" max="50" value={patience} onChange={(event) => setPatience(event.target.value)} /></label>
        <div className="ann-target-field"><span>Prediction target</span><strong>churned (binary label)</strong><small>CSV label aliases are normalized to this field.</small></div>
      </div>
      <div className="feature-selection"><div><strong>Input features</strong><small>Choose at least three supported customer behavior fields.</small></div><div className="feature-field-grid">{availableFeatures.map((field) => <label key={field}><input type="checkbox" checked={featureFields.includes(field)} onChange={() => toggleFeature(field)} />{field.replaceAll("_", " ")}</label>)}</div></div>
      {formError && <p className="threshold-error" role="alert">{formError}</p>}
      <div className="ann-form-footer"><span>{featureFields.length} of {availableFeatures.length} features selected</span><button className="button primary" type="submit" disabled={training}>{training ? <LoaderCircle className="spin" size={15} /> : <BrainCircuit size={15} />}{training ? "Training ANN…" : "Train ANN"}</button></div>
    </form>
    {models?.trained && <div className="metric-grid ann-metrics">
      {[["Accuracy", ann?.accuracy], ["Precision", ann?.precision], ["Recall", ann?.recall], ["F1 score", ann?.f1_score], ["ROC-AUC", ann?.roc_auc]].map(([label, value]) => <MetricCard key={label} label={label} value={percent(value)} detail="Held-out test set" icon={BrainCircuit} tone="blue" />)}
    </div>}
    <section className="panel model-table-panel"><div className="panel-header"><div><h2>ANN evaluation</h2><p>{evaluation.note || "Performance metrics will be shown after successful training."}</p></div><span className="quiet-tag">{ann?.evaluated_samples ?? evaluation.test_count ?? 0} test rows</span></div>
      {models?.trained && ann ? <div className="ann-evaluation-grid"><div className="availability-list"><div><span>Architecture</span><strong>32 → 16 → 1 (ReLU / Sigmoid)</strong></div><div><span>Training / validation / test rows</span><strong>{evaluation.train_count} / {evaluation.validation_count} / {evaluation.test_count}</strong></div><div><span>Best validation epoch</span><strong>{models.training?.best_epoch ?? "—"}</strong></div><div><span>Training time</span><strong>{ann.training_time_ms?.toFixed(1) ?? "—"} ms</strong></div><div><span>Prediction time</span><strong>{ann.prediction_time_ms?.toFixed(2) ?? "—"} ms</strong></div><div><span>Test log loss</span><strong>{ann.log_loss ?? "—"}</strong></div></div>
        {confusion && <div className="ann-confusion"><strong>Confusion matrix</strong><div><span>True negative<strong>{confusion.true_negative}</strong></span><span>False positive<strong>{confusion.false_positive}</strong></span><span>False negative<strong>{confusion.false_negative}</strong></span><span>True positive<strong>{confusion.true_positive}</strong></span></div></div>}
      </div> : <EmptyState title="ANN evaluation unavailable" body={models?.unavailable_reason || "Train with labeled customers from both churn classes to compute honest evaluation metrics."} />}
    </section>
    {models?.trained && history.length > 0 && <LossHistoryChart history={history} bestEpoch={models.training?.best_epoch} />}
    {models?.trained && ann?.roc_curve && <RocCurvePanel model={ann} />}
    <p className="disclaimer"><Info size={14} />Only this ANN is used for predictions. Accuracy and threshold-based risk categories are dataset-dependent; they are not guarantees of future churn.</p>
  </>;
}

function LossHistoryChart({ history, bestEpoch }) {
  const maximum = Math.max(...history.flatMap((item) => [item.training_loss, item.validation_loss]), 0.001);
  const line = (field) => history.map((item, index) => {
    const x = history.length === 1 ? 20 : 20 + index / (history.length - 1) * 500;
    const y = 145 - Number(item[field]) / maximum * 125;
    return `${index === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
  }).join(" ");
  return <section className="panel loss-panel"><div className="panel-header"><div><h2>Training and validation loss</h2><p>Measured after each epoch; early stopping selects the best validation checkpoint.</p></div><span className="quiet-tag">Best epoch {bestEpoch}</span></div><svg viewBox="0 0 540 180" role="img" aria-label="ANN training and validation loss by epoch"><line x1="20" y1="145" x2="520" y2="145" className="roc-axis" /><line x1="20" y1="20" x2="20" y2="145" className="roc-axis" /><path d={line("training_loss")} className="loss-line training-loss" /><path d={line("validation_loss")} className="loss-line validation-loss" /><text x="20" y="168">Epoch 1</text><text x="466" y="168">Epoch {history[history.length - 1]?.epoch}</text></svg><div className="loss-legend"><span><i className="training-loss-dot" />Training loss</span><span><i className="validation-loss-dot" />Validation loss</span></div></section>;
}

function RocCurvePanel({ model }) {
  const curve = model.roc_curve;
  const points = curve.false_positive_rate.map((falsePositive, index) => {
    const x = 30 + Number(falsePositive) * 260;
    const y = 175 - Number(curve.true_positive_rate[index]) * 150;
    return `${index === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
  }).join(" ");
  return <section className="panel roc-panel"><div className="panel-header"><div><h2>ROC curve · {model.name}</h2><p>Measured on the held-out labeled rows</p></div><span className="quiet-tag">AUC {percent(model.roc_auc)}</span></div><svg viewBox="0 0 320 210" role="img" aria-label={`${model.name} ROC curve with AUC ${percent(model.roc_auc)}`}><line x1="30" y1="175" x2="290" y2="25" className="roc-baseline" /><line x1="30" y1="25" x2="30" y2="175" className="roc-axis" /><line x1="30" y1="175" x2="290" y2="175" className="roc-axis" /><path d={points} className="roc-line" /><text x="135" y="202">False positive rate</text><text x="7" y="22">True positive</text></svg></section>;
}

function ExplainabilityPage({ data }) {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState(null);
  const [asking, setAsking] = useState(false);
  const [askError, setAskError] = useState("");
  const features = data?.features || data?.feature_importance || data?.top_features || [];
  const isShap = Boolean(data?.available && String(data?.method || "").toLowerCase().includes("shap"));
  const methodLabel = isShap ? "Permutation SHAP values" : "Unavailable until ANN training";
  async function ask(event) {
    event.preventDefault();
    setAsking(true);
    setAskError("");
    try {
      const response = await api.post("/explainability/ask", { question });
      setAnswer(response.data);
    } catch (requestError) {
      setAskError(getErrorMessage(requestError));
    } finally {
      setAsking(false);
    }
  }
  return <>
    <PageHeading eyebrow="MODEL TRANSPARENCY" title="Explainable AI (SHAP)" description="Inspect signed feature contributions from the selected model and ask questions grounded in this local dataset." actions={<span className="quiet-tag">{methodLabel}</span>} />
    {!isShap && <div className="fallback-notice"><Info size={17} /><span><strong>SHAP explanations are unavailable.</strong> Train the ANN with labeled examples from both churn classes. No substitute or synthetic feature values are displayed.</span></div>}
    <div className="explain-intro"><div className="explain-icon"><Sparkles size={20} /></div><div><strong>{methodLabel}</strong><p>{isShap ? "Global values are averaged over a deterministic sample of customers. Individual contributions are signed and sum approximately to the difference from the expected model score." : "Model-based feature attribution will appear after ANN training succeeds."}</p></div></div>
    <section className="panel feature-panel"><div className="panel-header"><div><h2>Global feature importance</h2><p>{data?.disclaimer || "Review model signals as associations, not causes."}</p></div><span className="quiet-tag">{features.length} available fields</span></div>
      {features.length ? <div className="feature-list">{features.map((feature, index) => {
        const name = feature.feature || feature.name || feature.feature_name || `Feature ${index + 1}`;
        const raw = Number(feature.importance ?? feature.value ?? feature.score ?? 0);
        const top = Math.max(...features.map((item) => Number(item.importance ?? item.value ?? item.score ?? 0)), 0.0001);
        const meanEffect = Number(feature.mean_shap_value || 0);
        return <div className="feature-row" key={name}><span className="feature-rank">{String(index + 1).padStart(2, "0")}</span><span className="feature-name">{feature.label || name.replaceAll("_", " ")}</span><div className="feature-track"><i style={{ width: `${Math.max(3, raw / top * 100)}%` }} /></div><strong>{raw <= 1 ? `${(raw * 100).toFixed(1)}%` : raw.toFixed(1)}</strong><span className="feature-direction">{isShap ? `${feature.direction} · mean effect ${meanEffect >= 0 ? "+" : ""}${(meanEffect * 100).toFixed(1)} pp` : "Unavailable"}</span></div>;
      })}</div> : <EmptyState title="No feature signals yet" body="Feature importance will appear once a model has been trained with customer data." />}
    </section>
    <section className="panel explain-qa"><div className="panel-header"><div><h2>Ask about churn</h2><p>Answers are generated locally from ANN predictions, model attributions, and risk thresholds—not from an external AI service.</p></div><CircleHelp size={17} /></div><form onSubmit={ask}><input value={question} onChange={(event) => setQuestion(event.target.value)} minLength={3} maxLength={500} placeholder="Example: Why is CUST-0001 at risk?" aria-label="Ask a question about churn" required /><button className="button primary" disabled={!isShap || asking || question.trim().length < 3}>{asking ? <LoaderCircle className="spin" size={15} /> : <MessageSquareText size={15} />}{asking ? "Checking…" : "Ask"}</button></form>{askError && <p className="threshold-error" role="alert">{askError}</p>}{answer && <div className="qa-answer"><strong>Grounded answer</strong><p>{answer.answer}</p><small>Sources: {(answer.sources || []).join(" · ")}</small></div>}</section>
    <div className="privacy-note"><ShieldAlert size={17} /><span><strong>A note on interpretation</strong> SHAP contributions describe how this model uses available fields; they are not causal effects. Use predictions to guide supportive outreach, not as the only factor in a customer decision.</span></div>
  </>;
}

function RetentionPage({ data, onCustomer, onRiskCustomers }) {
  const strategies = data?.recommendations || [];
  const customerActions = data?.customers || [];
  const summary = data?.summary || {};
  const available = data?.available !== false;
  return <>
    <PageHeading eyebrow="RETENTION MANAGEMENT" title="Retention strategies" description="Review the retention actions and customer-specific signals returned by your API." actions={<button className="button secondary" onClick={() => window.print()}><Download size={16} />Print report</button>} />
    {!available && <div className="fallback-notice"><Info size={17} /><span><strong>Retention ranking is unavailable.</strong> {data?.message || "Train the ANN before prioritizing customers by churn risk."}</span></div>}
    <div className="retention-banner"><div className="retention-spark"><Lightbulb size={21} /></div><div><span>ANN-BASED RETENTION SUMMARY</span><h2>{available ? `${Number(summary.customers_needing_attention || 0).toLocaleString()} customers need attention` : "Train the ANN to rank risk"}</h2><p>{available ? "Prioritize outreach using the current ANN risk estimates and the customer’s recent behavior." : "No churn-risk ranking or customer prioritization is shown without a trained model."}</p></div><div className="retention-stat"><strong>{available ? customerActions.length.toLocaleString() : "—"}</strong><span>customer profiles</span></div></div>
    <div className="section-title"><div><h2>Retention actions</h2><p>Strategies currently returned by the recommendation API</p></div></div>
    {strategies.length ? <div className="recommendation-grid">{strategies.map((item, index) => {
      const tone = item.risk === "high" ? "rose" : item.risk === "medium" ? "amber" : "teal";
      const Icon = [MessageSquareText, Sparkles, Lightbulb][index % 3];
      return <article className="panel recommendation-card" key={item.title || item.action || index}><div className="recommendation-top"><span className={`recommendation-icon ${tone}`}><Icon size={18} /></span><span className="recommendation-impact">{item.customer_count ?? 0} customers</span></div><h3>{item.title || item.action || "Retention action"}</h3><p>{item.action || item.description || "No action details were provided by the API."}</p><button className="text-button" onClick={() => onRiskCustomers(item.risk || "high")}>Review {item.risk || "at-risk"} segment <ArrowRight size={14} /></button></article>;
    })}</div> : <EmptyState title="No retention actions available" body="The recommendation endpoint did not return any actions for this dataset." />}
    <div className="section-title"><div><h2>Customers with suggested follow-ups</h2><p>Customer-specific actions and reasons returned by the API</p></div><button className="text-button" onClick={() => onRiskCustomers("high")}>Open predictions <ArrowRight size={14} /></button></div>
    {customerActions.length ? <section className="panel retention-customer-list">{customerActions.slice(0, 20).map((customer) => <RetentionCustomerRow key={customer.customer_id} customer={customer} onCustomer={onCustomer} />)}</section> : <div className="panel"><EmptyState title="No customer-specific suggestions" body="Customer-level retention actions will appear here when the recommendation API provides them." /></div>}
    <div className="responsible-use"><ShieldAlert size={18} /><div><strong>Keep outreach respectful</strong><p>Recommendations are rule-based suggestions, not guarantees. Use your team’s judgment, personalize contact, and respect customer preferences.</p></div></div>
  </>;
}

function RetentionCustomerRow({ customer, onCustomer }) {
  const [actions, setActions] = useState(customer.actions || []);
  const [error, setError] = useState("");
  const [savingAction, setSavingAction] = useState("");
  useEffect(() => {
    let active = true;
    api.get(`/customers/${encodeURIComponent(customer.customer_id)}/recommendation-status`).then((response) => {
      if (active) setActions(response.data.statuses || []);
    }).catch((requestError) => {
      if (active) setError(getErrorMessage(requestError));
    });
    return () => { active = false; };
  }, [customer.customer_id]);
  async function changeStatus(action, status) {
    setSavingAction(action);
    setError("");
    try {
      const response = await api.put(`/customers/${encodeURIComponent(customer.customer_id)}/recommendation-status`, { action, status });
      setActions((current) => current.map((item) => item.action === action ? { ...item, status: response.data.status } : item));
    } catch (requestError) {
      setError(getErrorMessage(requestError));
    } finally {
      setSavingAction("");
    }
  }
  return <article className="retention-customer-row">
    <div className="retention-customer-main"><div className="customer-avatar">{displayName(customer).split(/\s+/).map((part) => part[0]).slice(0, 2).join("").toUpperCase()}</div><div><strong>{displayName(customer)}</strong><small>{customer.customer_id}{customer.priority_rank ? ` · Priority #${customer.priority_rank}` : ""}</small></div></div>
    <RiskPill risk={customer.risk} />
    <div className="retention-actions">{actions.map((action) => <span key={action.action} title={action.reason}>{action.action}<small>{action.reason}</small><label className="retention-status-control"><span>Action status</span><select value={action.status || "pending"} disabled={savingAction === action.action} onChange={(event) => changeStatus(action.action, event.target.value)} aria-label={`Status for ${action.action} - ${customer.customer_id}`}><option value="pending">Pending</option><option value="in_progress">In progress</option><option value="completed">Completed</option><option value="dismissed">Dismissed</option></select></label></span>)}</div>
    <button className="row-arrow" onClick={() => onCustomer(customer)} aria-label={`View ${displayName(customer)}`}><ArrowRight size={16} /></button>
    {error && <p className="retention-status-error" role="alert">{error}</p>}
  </article>;
}

function UploadPage({ health, dashboard, uploadResult, uploading, datasetPreview, datasets, onFile, onCancelPreview, onImport, onActivateDataset, onDownloadSample, onManage, onExport }) {
  const [dragging, setDragging] = useState(false);
  const [preview, setPreview] = useState([]);
  const [previewError, setPreviewError] = useState("");
  const [previewRetry, setPreviewRetry] = useState(0);
  useEffect(() => {
    let active = true;
    setPreviewError("");
    api.get("/predictions", { params: { page: 1, page_size: 5, sort_by: "customer_id", order: "asc" } }).then((response) => {
      if (!active) return;
      const rows = response.data.customers || response.data.predictions || [];
      setPreview(rows);
    }).catch((requestError) => {
      if (active) setPreviewError(getErrorMessage(requestError));
    });
    return () => { active = false; };
  }, [uploadResult, previewRetry]);
  const labeled = Number(dashboard?.labeled_customers || 0);
  const records = Number(uploadResult?.customer_count ?? health?.customer_count ?? 0);
  const activeDataset = datasets.find((dataset) => dataset.active);
  return <>
    <PageHeading eyebrow="DATA WORKSPACE" title="Dataset management" description="Select an isolated dataset, validate CSV files before importing, and download the current customer predictions." actions={<><button className="button secondary" onClick={onExport}><Download size={16} />Download CSV</button><button className="button primary" onClick={onManage}><Users size={16} />Customer dataset</button></>} />
    <div className="dataset-summary-grid"><article className="panel dataset-stat"><Database size={17} /><span>Stored customer records</span><strong>{records.toLocaleString()}</strong></article><article className="panel dataset-stat"><Check size={17} /><span>Observed churn labels</span><strong>{labeled.toLocaleString()}</strong></article><article className="panel dataset-stat"><BrainCircuit size={17} /><span>Last import processed</span><strong>{uploadResult ? Number(uploadResult.imported_count || 0).toLocaleString() : "—"}</strong></article></div>
    <section className="panel dataset-catalog"><div className="panel-header"><div><h2>Dataset workspace</h2><p>Each dataset is saved separately. Switching saves the current records and activates only the selected dataset.</p></div><span className="quiet-tag">{activeDataset?.name || "Loading…"}</span></div><div className="sample-dataset-grid">{datasets.map((dataset) => <article className={`sample-dataset-card ${dataset.active ? "active-dataset-card" : ""}`} key={dataset.dataset_id}><div><strong>{dataset.name}</strong><small>{dataset.source === "sample" ? "Synthetic, labeled sample" : "Saved local dataset"}</small></div><span className="quiet-tag">{Number(dataset.record_count || 0).toLocaleString()} rows</span><div className="sample-dataset-actions">{dataset.source === "sample" && <button className="button secondary" onClick={() => onDownloadSample(dataset.dataset_id)}><Download size={14} />Download CSV</button>}{dataset.active ? <span className="model-current">Active</span> : <button className="button primary" onClick={() => onActivateDataset(dataset.dataset_id)}>Use dataset</button>}</div></article>)}</div></section>
    {uploadResult && <div className="upload-result"><Check size={18} /><div><strong>Import complete</strong><p>{uploadResult.message || `${uploadResult.imported_count} customer rows were processed.`} Existing customer IDs are updated; new IDs are added.</p></div></div>}
    <section className={`panel upload-panel ${dragging ? "dragging" : ""} ${uploading ? "is-uploading" : ""}`} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false); }} onDrop={(event) => { event.preventDefault(); setDragging(false); onFile(event.dataTransfer.files[0]); }}>
      <div className="upload-icon"><CloudUpload size={24} /></div><h2>{uploading ? "Validating your dataset…" : "Drop your customer CSV here"}</h2><p>{uploading ? "Checking columns, numeric ranges, churn labels, and duplicate IDs." : "CSV file · Up to 5 MB · Import is committed only after validation and preview"}</p><label className={`button primary upload-button ${uploading ? "disabled" : ""}`}>{uploading ? <LoaderCircle className="spin" size={16} /> : <FileSpreadsheet size={16} />}{uploading ? "Validating…" : "Browse CSV files"}<input type="file" accept=".csv,text/csv" disabled={uploading} onChange={(event) => { onFile(event.target.files?.[0]); event.target.value = ""; }} /></label>{uploading && <div className="upload-progress" role="progressbar" aria-label="Validating customer dataset"><i /></div>}
    </section>
    {datasetPreview && <section className="panel dataset-preview"><div className="panel-header"><div><h2>Validated upload preview · {datasetPreview.fileName}</h2><p>{Number(datasetPreview.row_count).toLocaleString()} rows · review quality details before import.</p></div><div className="heading-actions"><button className="button secondary" onClick={onCancelPreview}>Cancel preview</button><button className="button primary" disabled={uploading} onClick={onImport}><Check size={15} />Import validated CSV</button></div></div><div className="dataset-quality-list"><span><Check size={15} />{Number(datasetPreview.quality?.labeled_count || 0).toLocaleString()} labeled</span><span><Info size={15} />{Number(datasetPreview.quality?.unlabeled_count || 0).toLocaleString()} unlabeled</span><span><Database size={15} />{(datasetPreview.columns || []).length} recognized columns</span></div>{datasetPreview.quality?.warnings?.map((warning) => <p className="privacy-note inline" key={warning}><Info size={15} />{warning}</p>)}{Object.keys(datasetPreview.quality?.missing_values || {}).some((field) => datasetPreview.quality.missing_values[field] > 0) && <p className="privacy-note inline"><Info size={15} />Blank values found: {Object.entries(datasetPreview.quality.missing_values).filter(([, count]) => count > 0).map(([field, count]) => `${field} (${count})`).join(", ")}</p>}{datasetPreview.quality?.missing_optional_fields?.length > 0 && <p className="privacy-note inline"><Info size={15} />Optional features not included: {datasetPreview.quality.missing_optional_fields.join(", ")}</p>}<div className="table-scroll"><table className="customer-table"><thead><tr><th>Customer ID</th><th>Monthly spend (INR)</th><th>Orders</th><th>Recency</th><th>Churn label</th></tr></thead><tbody>{(datasetPreview.preview || []).map((customer) => <tr key={customer.customer_id}><td>{customer.customer_id}</td><td>{money(customer.monthly_spend)}</td><td>{customer.total_orders}</td><td>{customer.days_since_last_purchase} days</td><td>{customer.churn_label_present ? (customer.churned ? "Churned" : "Active") : "Unlabeled"}</td></tr>)}</tbody></table></div></section>}
    <section className="panel field-guide"><div className="panel-header"><div><h2>CSV checks</h2><p>The API validates input before writing any customer records.</p></div></div><div className="dataset-quality-list"><span><Check size={15} />At least three supported behavioral predictors</span><span><Check size={15} />Numeric ranges, rates, and churn labels validated</span><span><Check size={15} />Duplicate customer IDs rejected</span><span><Check size={15} />UTF-8 CSV, up to 5 MB and 10,000 rows</span></div><p className="privacy-note inline"><ShieldAlert size={16} />Validated rows are upserted into the currently active dataset; other saved datasets remain separate. Unlabeled rows are not treated as active.</p></section>
    <section className="panel dataset-preview"><div className="panel-header"><div><h2>Dataset preview</h2><p>First five customer records returned by the existing predictions API.</p></div><button className="text-button" onClick={() => setPreviewRetry((value) => value + 1)}><RefreshCw size={14} />Refresh</button></div>{previewError ? <div className="error-banner" role="alert"><ShieldAlert size={16} /><span>{previewError}</span></div> : preview.length ? <div className="table-scroll"><table className="customer-table"><thead><tr><th>Customer ID</th><th>Monthly spend</th><th>Orders</th><th>Last purchase</th><th>Churn risk</th><th>Risk level</th></tr></thead><tbody>{preview.map((customer) => <tr key={customer.customer_id}><td>{customer.customer_id}</td><td>{money(customer.monthly_spend)}</td><td>{customer.total_orders}</td><td>{customer.days_since_last_purchase} days</td><td>{percent(customer.churn_probability)}</td><td><RiskPill risk={customer.risk_level || customer.risk} /></td></tr>)}</tbody></table></div> : <EmptyState title="No customer rows to preview" body="Import customer data or add records to the customer dataset." />}</section>
  </>;
}

function ReportsPage({ dashboard, models, recommendationData, onExport, onNavigate }) {
  const riskSegments = dashboard?.risk_distribution || [];
  const evaluation = models?.evaluation || {};
  const strategies = recommendationData?.recommendations || [];
  return <>
    <PageHeading eyebrow="REPORTING" title="Reports & exports" description="Review current dataset summaries and export the records and predictions provided by the API." actions={<><button className="button secondary" onClick={() => window.print()}><FileBarChart size={16} />Print summary</button><button className="button primary" onClick={onExport}><Download size={16} />Export customer CSV</button></>} />
    <div className="metric-grid analytics-metrics">
      <MetricCard label="Total customer records" value={Number(dashboard?.total_customers || 0).toLocaleString()} detail="Current API dataset" icon={Users} tone="violet" />
      <MetricCard label="Labeled churn outcomes" value={Number(dashboard?.labeled_customers || 0).toLocaleString()} detail="Evaluation sample population" icon={Check} tone="teal" />
      <MetricCard label="High-risk customers" value={models?.trained ? Number(dashboard?.high_risk_customers || 0).toLocaleString() : "—"} detail={models?.trained ? "Current ANN risk scoring" : "Train the ANN to score customers"} icon={ShieldAlert} tone="amber" />
      <MetricCard label="Retention actions" value={recommendationData?.available === false ? "—" : strategies.length.toLocaleString()} detail={recommendationData?.available === false ? "ANN risk ranking unavailable" : "Recommendations returned by API"} icon={Lightbulb} tone="blue" />
    </div>
    <div className="analytics-grid">
      <section className="panel analytics-panel"><div className="panel-header"><div><h2>Risk distribution</h2><p>Current model prediction categories</p></div><Target size={17} /></div><DistributionBars items={riskSegments} label={(item) => item.name || item.risk} value={(item) => item.count} format={(value) => Number(value).toLocaleString()} /></section>
      <section className="panel analytics-panel"><div className="panel-header"><div><h2>ANN evaluation</h2><p>Held-out neural network performance when available</p></div><BrainCircuit size={17} /></div><div className="availability-list"><div><span>Training status</span><strong>{models?.status || "Unavailable"}</strong></div><div><span>Labeled sample count</span><strong>{evaluation.sample_count == null ? "—" : Number(evaluation.sample_count).toLocaleString()}</strong></div><div><span>Train / validation / test rows</span><strong>{evaluation.train_count == null || evaluation.validation_count == null || evaluation.test_count == null ? "—" : `${evaluation.train_count} / ${evaluation.validation_count} / ${evaluation.test_count}`}</strong></div></div><p className="disclaimer">{evaluation.note || models?.unavailable_reason || "Evaluation details are not currently available."}</p><button className="text-button" onClick={() => onNavigate("/models")}>Open ANN performance <ArrowRight size={14} /></button></section>
      <section className="panel analytics-panel"><div className="panel-header"><div><h2>Retention summary</h2><p>Actions currently returned by the recommendation service</p></div><Lightbulb size={17} /></div>{strategies.length ? <div className="availability-list">{strategies.map((strategy) => <div key={strategy.title}><span>{strategy.title}</span><strong>{Number(strategy.customer_count || 0).toLocaleString()} customers</strong></div>)}</div> : <EmptyState title="No retention data" body="The recommendation endpoint did not return actions." />}<button className="text-button" onClick={() => onNavigate("/retention")}>Open retention strategies <ArrowRight size={14} /></button></section>
      <section className="panel analytics-panel"><div className="panel-header"><div><h2>Export contents</h2><p>Download an API-generated CSV file</p></div><Download size={17} /></div><p className="report-copy">The export includes customer fields, churn labels where present, predicted probability, and risk category.</p><button className="button secondary" onClick={onExport}><Download size={15} />Download CSV</button></section>
    </div>
  </>;
}

function SettingsPage({ health, apiUrl, onRefresh, onUpload }) {
  return <>
    <PageHeading eyebrow="WORKSPACE CONFIGURATION" title="Settings" description="Review the current local API connection and manage the dataset connected to this workspace." />
    <section className="panel settings-panel"><div className="settings-title"><div className="settings-icon"><Activity size={18} /></div><div><h2>API connection</h2><p>Frontend connection settings and current health response</p></div><span className={`connection-pill ${health?.status === "ok" ? "connected" : "disconnected"}`}><i />{health?.status === "ok" ? "Connected" : "Not confirmed"}</span></div><div className="settings-rows"><div><span>API base URL</span><code>{apiUrl}</code></div><div><span>Service</span><strong>{health?.service || "Waiting for health response"}</strong></div><div><span>Customer records</span><strong>{health?.customer_count == null ? "—" : Number(health.customer_count).toLocaleString()}</strong></div><div><span>Data store</span><strong>SQLite (backend-managed)</strong></div></div><div className="settings-actions"><button className="button secondary" onClick={onRefresh}><RefreshCw size={15} />Refresh connection</button><button className="button primary" onClick={onUpload}><Upload size={15} />Manage dataset</button></div></section>
    <div className="privacy-note"><ShieldAlert size={17} /><span><strong>Local demo workspace</strong>Authentication, user accounts, alert preferences, and multi-workspace settings are not implemented by the current API.</span></div>
  </>;
}

function CustomerModal({ customer, onClose }) {
  const [details, setDetails] = useState(customer);
  const [loading, setLoading] = useState(false);
  const [detailError, setDetailError] = useState("");
  useEffect(() => {
    const id = customer.customer_id || customer.id;
    if (!id) return;
    let active = true;
    setLoading(true);
    setDetailError("");
    api.get(`/customers/${encodeURIComponent(id)}`).then((response) => {
      if (active) setDetails(response.data);
    }).catch((error) => {
      if (active) setDetailError(getErrorMessage(error));
    }).finally(() => {
      if (active) setLoading(false);
    });
    return () => { active = false; };
  }, [customer]);
  useEffect(() => {
    const handleKey = (event) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [onClose]);
  const fields = Object.entries(details).filter(([key, value]) => !["name", "email", "customer_id", "id", "risk", "risk_level", "churn_probability", "explanation", "explanation_method", "recommendations"].includes(key) && value !== null && typeof value !== "object");
  return <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}><section className="customer-modal" role="dialog" aria-modal="true" aria-labelledby="modal-title"><div className="modal-header"><div className="customer-avatar avatar-0">{displayName(details).split(/\s+/).map((part) => part[0]).slice(0, 2).join("").toUpperCase()}</div><button className="icon-button" onClick={onClose} aria-label="Close details"><X size={18} /></button></div><h2 id="modal-title">{displayName(details)}</h2><p className="modal-email">Customer ID · {details.customer_id || details.id || "—"}</p><div className="modal-risk"><span>Predicted churn risk</span><RiskPill risk={riskOf(details)} /><strong>{details.churn_probability != null ? percent(details.churn_probability) : "—"}</strong></div><div className="modal-status"><span>Prediction status</span><strong>{details.churn_label_present ? (details.churned ? "Observed churn label" : "Observed active label") : details.churn_probability != null ? "ANN score available; no outcome label" : "ANN prediction unavailable"}</strong></div>{detailError && <div className="error-banner" role="alert"><ShieldAlert size={16} /><span>{detailError}</span></div>}{loading ? <div className="loading-state compact-loading"><LoaderCircle className="spin" size={18} /><span>Loading customer details…</span></div> : <div className="modal-fields">{fields.map(([key, value]) => <div key={key}><span>{key.replaceAll("_", " ")}</span><strong>{typeof value === "number" && (key.includes("spend") || key.includes("value") || key.includes("revenue")) ? money(value) : String(value)}</strong></div>)}</div>}{details.explanation?.length > 0 && <section className="individual-explanation"><h3>Individual model explanation</h3><span>ANN permutation SHAP · signed effects in churn probability</span>{details.explanation.slice(0, 6).map((factor) => <div key={factor.feature}><strong>{factor.label}{factor.contribution != null ? ` · ${factor.contribution > 0 ? "+" : ""}${(factor.contribution * 100).toFixed(1)} pp` : ""}</strong><p>{factor.reason}</p></div>)}</section>}<button className="button primary modal-close" onClick={onClose}>Close details</button></section></div>;
}

function CustomerFormModal({ mode, predictionMode = false, customer, busy, error, onClose, onSave, onPredict }) {
  const [prediction, setPrediction] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [values, setValues] = useState(() => ({
    customer_id: customer?.customer_id || "",
    name: customer?.name || "",
    age: customer?.age ?? 30,
    gender: customer?.gender || "Unknown",
    region: customer?.region || "",
    tenure_months: customer?.tenure_months ?? 1,
    monthly_spend: customer?.monthly_spend ?? 0,
    total_orders: customer?.total_orders ?? 0,
    days_since_last_purchase: customer?.days_since_last_purchase ?? 0,
    support_tickets: customer?.support_tickets ?? 0,
    payment_method: customer?.payment_method || "Unknown",
    subscription_type: customer?.subscription_type || "Basic",
    average_order_value: customer?.average_order_value ?? 0,
    purchase_frequency: customer?.purchase_frequency ?? 0,
    cart_abandonment_rate: customer?.cart_abandonment_rate ?? 0,
    return_rate: customer?.return_rate ?? 0,
    website_visits_30d: customer?.website_visits_30d ?? 0,
    email_open_rate: customer?.email_open_rate ?? 0,
    loyalty_points: customer?.loyalty_points ?? 0,
    satisfaction_score: customer?.satisfaction_score ?? 3,
    discount_usage_rate: customer?.discount_usage_rate ?? 0,
    churn_label: customer?.churn_label_present ? String(Number(customer.churned)) : "",
  }));
  const setField = (event) => {
    setValues((current) => ({ ...current, [event.target.name]: event.target.value }));
    setPrediction(null);
  };
  const makePayload = (includeId = true) => {
    const payload = {
      ...values,
      age: Number(values.age),
      tenure_months: Number(values.tenure_months),
      monthly_spend: Number(values.monthly_spend),
      total_orders: Number(values.total_orders),
      days_since_last_purchase: Number(values.days_since_last_purchase),
      support_tickets: Number(values.support_tickets),
      average_order_value: Number(values.average_order_value),
      purchase_frequency: Number(values.purchase_frequency),
      cart_abandonment_rate: Number(values.cart_abandonment_rate),
      return_rate: Number(values.return_rate),
      website_visits_30d: Number(values.website_visits_30d),
      email_open_rate: Number(values.email_open_rate),
      loyalty_points: Number(values.loyalty_points),
      satisfaction_score: Number(values.satisfaction_score),
      discount_usage_rate: Number(values.discount_usage_rate),
    };
    if (values.churn_label !== "") payload.churned = Number(values.churn_label);
    delete payload.churn_label;
    if (!includeId || mode === "edit") delete payload.customer_id;
    return payload;
  };
  const submit = (event) => {
    event.preventDefault();
    onSave(makePayload());
  };
  const runPrediction = async () => {
    if (mode !== "edit") return;
    const customerId = values.customer_id || customer?.customer_id;
    if (!customerId) return;
    setPredicting(true);
    setPrediction(null);
    try {
      setPrediction(await onPredict(customerId, makePayload(false)));
    } finally {
      setPredicting(false);
    }
  };
  const fields = [
    { name: "customer_id", label: "Customer ID", type: "text", required: true, disabled: mode === "edit" },
    { name: "name", label: "Customer name", type: "text", required: true },
    { name: "age", label: "Age", type: "number", min: 1, max: 120, required: true },
    { name: "gender", label: "Gender", type: "text" },
    { name: "region", label: "Location / region", type: "text", required: true },
    { name: "subscription_type", label: "Membership type", type: "text", required: true },
    { name: "tenure_months", label: "Tenure (months)", type: "number", min: 0, required: true },
    { name: "monthly_spend", label: "Monthly spend", type: "number", min: 0, step: "0.01", required: true },
    { name: "total_orders", label: "Total purchases / orders", type: "number", min: 0, required: true },
    { name: "days_since_last_purchase", label: "Days since last purchase", type: "number", min: 0, required: true },
    { name: "support_tickets", label: "Support interactions", type: "number", min: 0, required: true },
    { name: "average_order_value", label: "Average order value (INR)", type: "number", min: 0, step: "0.01" },
    { name: "purchase_frequency", label: "Purchases per month", type: "number", min: 0, step: "0.01" },
    { name: "cart_abandonment_rate", label: "Cart abandonment rate (0–1)", type: "number", min: 0, max: 1, step: "0.01" },
    { name: "return_rate", label: "Product return rate (0–1)", type: "number", min: 0, max: 1, step: "0.01" },
    { name: "website_visits_30d", label: "Website visits (30 days)", type: "number", min: 0, step: "1" },
    { name: "email_open_rate", label: "Email open rate (0–1)", type: "number", min: 0, max: 1, step: "0.01" },
    { name: "loyalty_points", label: "Loyalty points", type: "number", min: 0, step: "1" },
    { name: "satisfaction_score", label: "Satisfaction score (0–5)", type: "number", min: 0, max: 5, step: "0.1" },
    { name: "discount_usage_rate", label: "Discount usage rate (0–1)", type: "number", min: 0, max: 1, step: "0.01" },
    { name: "payment_method", label: "Payment method", type: "text" },
  ];
  useEffect(() => {
    const handleKey = (event) => { if (event.key === "Escape" && !busy && !predicting) onClose(); };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [busy, onClose, predicting]);
  return <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget && !busy && !predicting) onClose(); }}>
    <section className="customer-modal customer-editor-modal" role="dialog" aria-modal="true" aria-labelledby="customer-editor-title">
      <div className="modal-header">
        <div><div className="eyebrow">{predictionMode ? "CHURN PREDICTION" : "CUSTOMER DATASET"}</div><h2 id="customer-editor-title">{predictionMode ? `Predict churn · ${displayName(customer)}` : mode === "edit" ? "Edit customer" : "Add customer"}</h2></div>
        <button className="icon-button" onClick={onClose} disabled={busy || predicting} aria-label="Close customer form"><X size={18} /></button>
      </div>
      <p className="editor-description">{predictionMode ? "Adjust customer behavior and engagement features, then run a temporary prediction. Changes will not be saved." : "Enter customer profile, purchase, engagement, and churn outcome fields."}</p>
      {error && <div className="error-banner" role="alert"><ShieldAlert size={16} /><span>{error}</span></div>}
      <form onSubmit={submit}>
        <div className="customer-form-grid">
          {fields.map((field) => <label className="customer-form-field" key={field.name}>
            <span>{field.label}</span>
            <input name={field.name} type={field.type} min={field.min} max={field.max} step={field.step} value={values[field.name]} required={field.required} disabled={field.disabled || busy || predicting} onChange={setField} />
          </label>)}
          <label className="customer-form-field"><span>Observed churn label</span><select name="churn_label" value={values.churn_label} disabled={busy || predicting} onChange={setField}><option value="">Not provided</option><option value="0">Active (0)</option><option value="1">Churned (1)</option></select></label>
        </div>
        <p className="editor-footnote">Rates use decimal values from 0 to 1. Leaving the outcome label blank keeps it unobserved, not active.</p>
        {mode === "add" && <p className="editor-footnote">Create a new customer before running a what-if prediction for that record.</p>}
        {prediction && <div className="prediction-preview"><span>Churn probability</span><strong>{percent(prediction.churn_probability)}</strong><RiskPill risk={prediction.risk_level || prediction.risk} /><strong className="prediction-outcome">{riskClass(prediction.risk_level || prediction.risk)} churn risk</strong><small>Based on {prediction.prediction_method?.replaceAll("_", " ") || "current model"} · Customer data was not changed.</small>{prediction.explanation?.length > 0 && <div className="prediction-recommendations"><strong>{prediction.explanation_method === "permutation_shapley_values" ? "Largest model explanation effects · permutation SHAP" : "Heuristic risk notes · not SHAP"}</strong>{prediction.explanation.slice(0, 5).map((factor) => <p key={factor.feature}><b>{factor.label}{factor.contribution != null ? ` · ${factor.contribution > 0 ? "+" : ""}${(factor.contribution * 100).toFixed(1)} pp` : ""}</b><span>{factor.reason}</span></p>)}</div>}{prediction.recommendations?.length > 0 && <div className="prediction-recommendations"><strong>Suggested next steps</strong>{prediction.recommendations.map((item) => <p key={item.action}><b>{item.action}</b>{item.reason && <span>{item.reason}</span>}</p>)}</div>}</div>}
        <div className="editor-actions">
          <button type="button" className="button secondary" onClick={onClose} disabled={busy || predicting}>Cancel</button>
          {mode === "edit" && !predictionMode && <button type="button" className="button secondary" onClick={runPrediction} disabled={busy || predicting}>{predicting ? <><LoaderCircle className="spin" size={15} />Predicting…</> : <><Target size={15} />Preview prediction</>}</button>}
          {predictionMode ? <button type="button" className="button primary" onClick={runPrediction} disabled={busy || predicting}>{predicting ? <><LoaderCircle className="spin" size={15} />Predicting…</> : <><Target size={15} />Predict Churn</>}</button> : <button type="submit" className="button primary" disabled={busy || predicting}>{busy ? <><LoaderCircle className="spin" size={15} />Saving…</> : <><Check size={15} />{mode === "edit" ? "Save changes" : "Create customer"}</>}</button>}
        </div>
      </form>
    </section>
  </div>;
}

function EmptyState({ title, body, action, onClick }) {
  return <div className="empty-state"><div><Database size={20} /></div><strong>{title}</strong><p>{body}</p>{action && <button className="button secondary" onClick={onClick}><CloudUpload size={15} />{action}</button>}</div>;
}

export default App;
