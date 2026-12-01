import { useEffect, useMemo, useState } from "react";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

const initialForm = {
  brand: "dell",
  condition: "Used",
  gpu: "intel",
  os: "windows",
  storage_type: "ssd",
  cpu_family: "Core i5",
  cpu_generation: "8",
  cpu_speed_ghz: "1.6",
  ram_gb: "8",
  ssd_gb: "256",
  hdd_gb: "",
  screen_inch: "14",
  resolution_width: "1920",
  touchscreen: false,
  backlit_keyboard: true,
  num_features: "4",
};

const fieldGroups = [
  {
    title: "About the laptop",
    fields: [
      { key: "brand", label: "Brand", type: "select" },
      { key: "condition", label: "Condition", type: "select" },
      { key: "gpu", label: "Graphics", type: "select" },
      { key: "os", label: "Operating system", type: "select" },
    ],
  },
  {
    title: "Performance",
    fields: [
      { key: "cpu_family", label: "Processor family", type: "select" },
      { key: "cpu_generation", label: "CPU generation", suffix: "gen", min: 1, max: 30 },
      { key: "cpu_speed_ghz", label: "Processor speed", suffix: "GHz", min: 0.1, max: 10, step: 0.1 },
      { key: "ram_gb", label: "Memory (RAM)", suffix: "GB", min: 1, max: 128 },
    ],
  },
  {
    title: "Storage & display",
    fields: [
      { key: "storage_type", label: "Storage type", type: "select" },
      { key: "ssd_gb", label: "SSD capacity", suffix: "GB", min: 1, max: 100000, optional: true },
      { key: "hdd_gb", label: "Hard drive capacity", suffix: "GB", min: 1, max: 100000, optional: true },
      { key: "screen_inch", label: "Screen size", suffix: "in", min: 7, max: 20, step: 0.1 },
      { key: "resolution_width", label: "Display width", suffix: "px", min: 320, max: 10000 },
    ],
  },
];

function Icon({ name, size = 20 }) {
  const paths = {
    arrow: <><path d="M5 12h14" /><path d="m13 6 6 6-6 6" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    laptop: <><rect x="4" y="4" width="16" height="13" rx="2" /><path d="M2 21h20" /><path d="m8 21 1-4m6 0 1 4" /></>,
    spark: <><path d="m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-2-5.8L4 11l6-2.2L12 3Z" /><path d="m19 14 1 2.5 2.5 1-2.5 1L19 21l-1-2.5-2.5-1 2.5-1L19 14Z" /></>,
    shield: <><path d="M12 22s8-4 8-11V5l-8-3-8 3v6c0 7 8 11 8 11Z" /><path d="m9 12 2 2 4-4" /></>,
    refresh: <><path d="M20 7v5h-5" /><path d="M4 17v-5h5" /><path d="M5.6 9a7 7 0 0 1 11.6-2L20 12M4 12l2.8 5a7 7 0 0 0 11.6-2" /></>,
  };
  return (
    <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
      {paths[name]}
    </svg>
  );
}

function Field({ field, value, options, onChange }) {
  const title = field.optional ? `${field.label} (optional)` : field.label;
  return (
    <label className="field">
      <span className="field-label">{title}</span>
      <span className={`input-wrap ${field.suffix ? "has-suffix" : ""}`}>
        {field.type === "select" ? (
          <select value={value} onChange={(event) => onChange(field.key, event.target.value)}>
            {(options[field.key] || []).map((option) => (
              <option key={option} value={option}>{option}</option>
            ))}
          </select>
        ) : (
          <input
            type="number"
            value={value}
            min={field.min}
            max={field.max}
            step={field.step || 1}
            placeholder={field.optional ? "Not specified" : ""}
            required={!field.optional}
            onChange={(event) => onChange(field.key, event.target.value)}
          />
        )}
        {field.suffix && <span className="input-suffix">{field.suffix}</span>}
      </span>
    </label>
  );
}

export default function App() {
  const [form, setForm] = useState(initialForm);
  const [health, setHealth] = useState({ checking: true, ready: false, error: null, training_rows: 0 });
  const [options, setOptions] = useState({});
  const [result, setResult] = useState(null);
  const [requestError, setRequestError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    let active = true;
    let timer;
    const check = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/api/health`);
        const data = await response.json();
        if (!active) return;
        setHealth({ checking: false, ...data });
        if (data.ready) {
          const optionResponse = await fetch(`${API_BASE_URL}/api/options`);
          const optionData = await optionResponse.json();
          if (!optionResponse.ok) throw new Error(optionData.error || "Could not load laptop options.");
          if (active) setOptions(optionData.options);
        } else if (!data.error) {
          timer = window.setTimeout(check, 1200);
        }
      } catch (error) {
        if (!active) return;
        setHealth({ checking: false, ready: false, error: error.message, training_rows: 0 });
      }
    };
    check();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, []);

  const readinessMessage = useMemo(() => {
    if (health.checking) return "Connecting to estimator";
    if (health.ready) return `Model ready · trained on ${health.training_rows.toLocaleString()} listings`;
    if (health.error) return "Estimator unavailable";
    return "Preparing the price model";
  }, [health]);

  function updateField(key, value) {
    setForm((current) => ({ ...current, [key]: value }));
    setResult(null);
    setRequestError("");
  }

  async function estimate(event) {
    event.preventDefault();
    setSubmitting(true);
    setRequestError("");
    setResult(null);
    const payload = {
      ...form,
      cpu_generation: form.cpu_generation || null,
      cpu_speed_ghz: form.cpu_speed_ghz || null,
      ram_gb: form.ram_gb || null,
      ssd_gb: form.ssd_gb || null,
      hdd_gb: form.hdd_gb || null,
      screen_inch: form.screen_inch || null,
      resolution_width: form.resolution_width || null,
      num_features: form.num_features || null,
    };
    try {
      const response = await fetch(`${API_BASE_URL}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Price estimate failed.");
      setResult(data);
    } catch (error) {
      setRequestError(error.message);
    } finally {
      setSubmitting(false);
    }
  }

  function reset() {
    setForm(initialForm);
    setResult(null);
    setRequestError("");
  }

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand-lockup" href="#" aria-label="Yusd home">
          <span className="brand-mark"><Icon name="laptop" size={19} /></span>
          <span>Yusd</span>
        </a>
        <div className={`model-status ${health.ready ? "is-ready" : health.error ? "has-error" : ""}`}>
          <span className="status-dot" />
          {readinessMessage}
        </div>
      </header>

      <section className="intro">
        <div className="eyebrow"><span className="eyebrow-line" /> A smarter way to shop refurbished</div>
        <h1>What’s your laptop<br /><span>really worth?</span></h1>
        <p>Tell us what’s under the hood. Our model compares it with thousands of real marketplace listings to estimate a fair price.</p>
        <div className="intro-proof">
          <span><Icon name="shield" size={16} /> Data-backed estimate</span>
          <i />
          <span><Icon name="spark" size={16} /> Built on real listings</span>
        </div>
      </section>

      <div className="workspace">
        <form className="estimator-card" onSubmit={estimate}>
          <div className="card-heading">
            <div>
              <div className="step-label">YOUR DEVICE</div>
              <h2>Tell us about your laptop</h2>
            </div>
            <button type="button" className="reset-button" onClick={reset}><Icon name="refresh" size={15} /> Reset</button>
          </div>

          {fieldGroups.map((group, index) => (
            <section className="field-group" key={group.title}>
              <div className="group-heading"><span className="group-index">0{index + 1}</span><h3>{group.title}</h3></div>
              <div className="field-grid">
                {group.fields.map((field) => (
                  <Field key={field.key} field={field} value={form[field.key]} options={options} onChange={updateField} />
                ))}
              </div>
            </section>
          ))}

          <section className="field-group extras-group">
            <div className="group-heading"><span className="group-index">04</span><h3>Finishing touches</h3></div>
            <div className="toggle-row">
              <label className="toggle-label">
                <span><strong>Touchscreen</strong><small>Supports touch input</small></span>
                <input type="checkbox" checked={form.touchscreen} onChange={(event) => updateField("touchscreen", event.target.checked)} />
                <span className="toggle-control" />
              </label>
              <label className="toggle-label">
                <span><strong>Backlit keyboard</strong><small>Keys light up in low light</small></span>
                <input type="checkbox" checked={form.backlit_keyboard} onChange={(event) => updateField("backlit_keyboard", event.target.checked)} />
                <span className="toggle-control" />
              </label>
            </div>
            <div className="feature-count">
              <label className="field">
                <span className="field-label">Number of listed features</span>
                <span className="input-wrap has-suffix"><input type="number" min="0" max="100" value={form.num_features} onChange={(event) => updateField("num_features", event.target.value)} /><span className="input-suffix">items</span></span>
              </label>
              <span className="field-hint">Approximate count from the original listing</span>
            </div>
          </section>

          {requestError && <div className="error-message" role="alert">{requestError}</div>}
          {health.error && <div className="error-message" role="alert">Could not reach the estimator API. Start it with <code>python app.py</code> locally, or configure <code>VITE_API_BASE_URL</code> for a hosted API.</div>}
          <button className="estimate-button" type="submit" disabled={!health.ready || submitting}>
            {submitting ? <><span className="button-spinner" /> Calculating estimate</> : <>Estimate my laptop <Icon name="arrow" size={18} /></>}
          </button>
          <p className="fine-print">Free estimate · No account needed · Your specs stay on this device</p>
        </form>

        <aside className={`result-card ${result ? "has-result" : ""}`}>
          <div className="result-topline"><span>YOUR ESTIMATE</span><span className="live-tag"><i /> MODEL-POWERED</span></div>
          {result ? (
            <>
              <div className="result-label">Estimated market value</div>
              <div className="price-value">${Math.round(result.estimated_price).toLocaleString("en-US")}<span> USD</span></div>
              <div className="price-range">Based on specifications like yours</div>
              <div className="result-divider" />
              <div className="result-detail"><span>Compared against</span><strong>{result.training_rows.toLocaleString()} listings</strong></div>
              <div className="result-note"><Icon name="spark" size={17} /><span>This is an estimate, not a guaranteed sale price. Actual prices vary by seller, battery health, and cosmetic condition.</span></div>
            </>
          ) : (
            <div className="empty-result">
              <div className="laptop-illustration"><Icon name="laptop" size={37} /></div>
              <div className="result-label">Your price appears here</div>
              <p>Fill in the details and we’ll find a data-backed estimate for your device.</p>
              <div className="result-divider" />
              <div className="result-detail"><span>Estimation method</span><strong>Random Forest ML</strong></div>
              <div className="result-detail"><span>Training data</span><strong>{health.ready ? `${health.training_rows.toLocaleString()} listings` : "Preparing…"}</strong></div>
              <div className="result-note"><Icon name="spark" size={17} /><span>More detail means a more useful estimate. Unknown specs can be left blank.</span></div>
            </div>
          )}
        </aside>
      </div>

      <footer className="page-footer">
        <span>Yusd <b>·</b> Used laptop price estimator</span>
        <span>Estimates use historical eBay listing data and may differ from final sale prices.</span>
      </footer>
    </main>
  );
}
