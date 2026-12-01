import { useEffect, useMemo, useState } from "react";
import { decodeModel, estimatePrice } from "./model.js";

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
  const [modelState, setModelState] = useState({ loading: true, error: "", model: null });
  const [result, setResult] = useState(null);
  const [requestError, setRequestError] = useState("");

  useEffect(() => {
    let active = true;
    fetch(`${import.meta.env.BASE_URL}model.json`)
      .then((response) => {
        if (!response.ok) throw new Error("Could not load the price model.");
        return response.json();
      })
      .then(decodeModel)
      .then((model) => {
        if (active) setModelState({ loading: false, error: "", model });
      })
      .catch((error) => {
        if (active) setModelState({ loading: false, error: error.message, model: null });
      });
    return () => {
      active = false;
    };
  }, []);

  const readinessMessage = useMemo(() => {
    if (modelState.loading) return "Loading price model";
    if (modelState.model) return `Model ready · trained on ${modelState.model.training_rows.toLocaleString()} listings`;
    return "Price model unavailable";
  }, [modelState]);

  function updateField(key, value) {
    setForm((current) => ({ ...current, [key]: value }));
    setResult(null);
    setRequestError("");
  }

  function estimate(event) {
    event.preventDefault();
    setRequestError("");
    setResult(null);
    if (!modelState.model) return;
    try {
      setResult({
        estimated_price: estimatePrice(modelState.model, form),
        training_rows: modelState.model.training_rows,
      });
    } catch (error) {
      setRequestError(error.message);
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
        <div className={`model-status ${modelState.model ? "is-ready" : modelState.error ? "has-error" : ""}`}>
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
                  <Field key={field.key} field={field} value={form[field.key]} options={modelState.model?.options || {}} onChange={updateField} />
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
          {modelState.error && <div className="error-message" role="alert">Could not load the built-in price model. {modelState.error}</div>}
          <button className="estimate-button" type="submit" disabled={!modelState.model}>
            Estimate my laptop <Icon name="arrow" size={18} />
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
              <div className="result-detail"><span>Training data</span><strong>{modelState.model ? `${modelState.model.training_rows.toLocaleString()} listings` : "Loading…"}</strong></div>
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
