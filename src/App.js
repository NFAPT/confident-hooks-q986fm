import { useState, useCallback } from "react";

// ── Modelo Logistic Regression (treinado em Python, parâmetros exportados) ──
const FEATURES = [
  "fixed acidity",
  "volatile acidity",
  "citric acid",
  "residual sugar",
  "chlorides",
  "free sulfur dioxide",
  "total sulfur dioxide",
  "density",
  "pH",
  "sulphates",
  "alcohol",
];
const FEAT_LABELS = {
  "fixed acidity": "Acidez Fixa (g/dm³)",
  "volatile acidity": "Acidez Volátil (g/dm³)",
  "citric acid": "Ácido Cítrico (g/dm³)",
  "residual sugar": "Açúcar Residual (g/dm³)",
  chlorides: "Cloretos (g/dm³)",
  "free sulfur dioxide": "SO₂ Livre (mg/dm³)",
  "total sulfur dioxide": "SO₂ Total (mg/dm³)",
  density: "Densidade (g/cm³)",
  pH: "pH",
  sulphates: "Sulfatos (g/dm³)",
  alcohol: "Teor Alcoólico (%)",
};
const FEAT_IMPACT = {
  alcohol: "positive",
  sulphates: "positive",
  "citric acid": "positive",
  "fixed acidity": "positive",
  "residual sugar": "positive",
  "free sulfur dioxide": "positive",
  "volatile acidity": "negative",
  "total sulfur dioxide": "negative",
  chlorides: "negative",
  density: "negative",
  pH: "negative",
};
const MEAN = [
  8.333278, 0.528132, 0.271568, 2.539616, 0.087614, 15.919099, 46.272727,
  0.996769, 3.312252, 0.659399, 10.439144,
];
const STD = [
  1.740908, 0.177197, 0.192966, 1.394415, 0.04671, 10.625227, 31.883798,
  0.001896, 0.1544, 0.167961, 1.077637,
];
const COEF = [
  0.364452, -0.472314, -0.08062, 0.300793, -0.293595, 0.240091, -0.780912,
  -0.267754, -0.182274, 0.611734, 1.122408,
];
const INTERCEPT = -1.078539;
const FEAT_IMP = [
  0.0625, 0.101, 0.0858, 0.0522, 0.0654, 0.0425, 0.0778, 0.0774, 0.0566, 0.127,
  0.2517,
];

const FEAT_META = {
  "fixed acidity": { min: 4.6, max: 15.9, step: 0.1, avg: 8.32 },
  "volatile acidity": { min: 0.12, max: 1.58, step: 0.01, avg: 0.528 },
  "citric acid": { min: 0.0, max: 1.0, step: 0.01, avg: 0.271 },
  "residual sugar": { min: 0.9, max: 15.5, step: 0.1, avg: 2.54 },
  chlorides: { min: 0.012, max: 0.611, step: 0.001, avg: 0.0876 },
  "free sulfur dioxide": { min: 1.0, max: 72.0, step: 1, avg: 15.9 },
  "total sulfur dioxide": { min: 6.0, max: 289.0, step: 1, avg: 46.3 },
  density: { min: 0.99, max: 1.004, step: 0.0001, avg: 0.9967 },
  pH: { min: 2.74, max: 4.01, step: 0.01, avg: 3.311 },
  sulphates: { min: 0.33, max: 2.0, step: 0.01, avg: 0.658 },
  alcohol: { min: 8.4, max: 14.9, step: 0.1, avg: 10.44 },
};
const GOOD_AVG = {
  "fixed acidity": 8.85,
  "volatile acidity": 0.41,
  "citric acid": 0.38,
  "residual sugar": 2.71,
  chlorides: 0.08,
  "free sulfur dioxide": 13.98,
  "total sulfur dioxide": 34.89,
  density: 1.0,
  pH: 3.29,
  sulphates: 0.74,
  alcohol: 11.52,
};
const BAD_AVG = {
  "fixed acidity": 8.24,
  "volatile acidity": 0.55,
  "citric acid": 0.25,
  "residual sugar": 2.51,
  chlorides: 0.09,
  "free sulfur dioxide": 16.17,
  "total sulfur dioxide": 48.29,
  density: 1.0,
  pH: 3.31,
  sulphates: 0.64,
  alcohol: 10.25,
};

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

function predict(vals) {
  let z = INTERCEPT;
  FEATURES.forEach((f, i) => {
    const scaled = (vals[f] - MEAN[i]) / STD[i];
    z += COEF[i] * scaled;
  });
  const prob = sigmoid(z);
  return { prob, label: prob >= 0.5 ? 1 : 0 };
}

function getContributions(vals) {
  return FEATURES.map((f, i) => {
    const scaled = (vals[f] - MEAN[i]) / STD[i];
    const contrib = COEF[i] * scaled;
    return { feature: f, contrib, importance: FEAT_IMP[i] };
  }).sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));
}

const C = {
  berry: "#6D2E46",
  mid: "#8C4A5E",
  rose: "#A26769",
  cream: "#F7F0E8",
  lightrose: "#EDD5CC",
  accent: "#C17B8A",
  green: "#2D7A52",
  red: "#B0313F",
  gold: "#C89B3C",
  grey: "#64748B",
};

export default function WinePredictor() {
  const [vals, setVals] = useState(() => {
    const init = {};
    FEATURES.forEach((f) => {
      init[f] = parseFloat(FEAT_META[f].avg.toFixed(4));
    });
    return init;
  });
  const [tab, setTab] = useState("predictor");

  const setPreset = (preset) => {
    const src = preset === "good" ? GOOD_AVG : BAD_AVG;
    const next = {};
    FEATURES.forEach((f) => {
      next[f] = parseFloat(src[f]);
    });
    setVals(next);
  };

  const result = predict(vals);
  const contribs = getContributions(vals);
  const probPct = (result.prob * 100).toFixed(1);
  const isBom = result.label === 1;

  return (
    <div
      style={{
        fontFamily: "Calibri, sans-serif",
        background: C.cream,
        minHeight: "100vh",
        color: "#2C1A22",
      }}
    >
      {/* Header */}
      <div
        style={{
          background: C.berry,
          padding: "18px 28px",
          display: "flex",
          alignItems: "center",
          gap: 14,
        }}
      >
        <span style={{ fontSize: 32 }}>🍷</span>
        <div>
          <div
            style={{
              color: "#F7F0E8",
              fontSize: 22,
              fontWeight: "bold",
              fontFamily: "Georgia, serif",
            }}
          >
            Vinho Verde Tinto — Quality Predictor
          </div>
          <div style={{ color: C.lightrose, fontSize: 12 }}>
            Vinho Verde Tinto · Região do Minho, PT · Logistic Regression · 1
            199 obs. treino · ROC-AUC 0.877
          </div>
        </div>
        <div style={{ marginLeft: "auto", display: "flex", gap: 8 }}>
          {["predictor", "modelo", "sobre"].map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              style={{
                padding: "7px 16px",
                borderRadius: 20,
                border: "none",
                cursor: "pointer",
                fontSize: 12,
                fontWeight: "bold",
                background: tab === t ? C.accent : "transparent",
                color: tab === t ? "#fff" : C.lightrose,
                transition: "all 0.2s",
              }}
            >
              {t.charAt(0).toUpperCase() + t.slice(1)}
            </button>
          ))}
        </div>
      </div>

      {tab === "predictor" && (
        <div style={{ display: "flex", gap: 0, height: "calc(100vh - 80px)" }}>
          {/* Left: Sliders */}
          <div
            style={{
              width: 420,
              overflowY: "auto",
              padding: "16px 20px",
              borderRight: `2px solid ${C.lightrose}`,
              background: "#fff",
            }}
          >
            {/* Presets */}
            <div style={{ display: "flex", gap: 8, marginBottom: 16 }}>
              <button
                onClick={() => setPreset("good")}
                style={{
                  flex: 1,
                  padding: "8px 0",
                  background: C.green,
                  color: "#fff",
                  border: "none",
                  borderRadius: 8,
                  cursor: "pointer",
                  fontSize: 12,
                  fontWeight: "bold",
                }}
              >
                🏆 Vinho Bom Típico
              </button>
              <button
                onClick={() => setPreset("bad")}
                style={{
                  flex: 1,
                  padding: "8px 0",
                  background: C.rose,
                  color: "#fff",
                  border: "none",
                  borderRadius: 8,
                  cursor: "pointer",
                  fontSize: 12,
                  fontWeight: "bold",
                }}
              >
                📉 Vinho Comum Típico
              </button>
            </div>

            <div
              style={{
                fontSize: 11,
                color: C.grey,
                marginBottom: 12,
                fontStyle: "italic",
              }}
            >
              Ajusta as características do vinho e vê a previsão em tempo real
            </div>

            {FEATURES.map((f, i) => {
              const meta = FEAT_META[f];
              const impact = FEAT_IMPACT[f];
              const impColor = impact === "positive" ? C.green : C.red;
              const imp = FEAT_IMP[i];
              return (
                <div key={f} style={{ marginBottom: 14 }}>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      marginBottom: 3,
                    }}
                  >
                    <label
                      style={{
                        fontSize: 12,
                        fontWeight: "bold",
                        color: "#2C1A22",
                      }}
                    >
                      {FEAT_LABELS[f]}
                      <span
                        style={{
                          marginLeft: 6,
                          fontSize: 10,
                          color: impColor,
                          fontWeight: "normal",
                        }}
                      >
                        {impact === "positive"
                          ? "↑ favorável"
                          : "↓ desfavorável"}
                      </span>
                    </label>
                    <span
                      style={{
                        fontSize: 13,
                        fontWeight: "bold",
                        color: C.berry,
                        minWidth: 52,
                        textAlign: "right",
                      }}
                    >
                      {vals[f].toFixed(
                        meta.step < 0.01 ? 4 : meta.step < 0.1 ? 3 : 1
                      )}
                    </span>
                  </div>
                  {/* importance bar */}
                  <div
                    style={{
                      height: 3,
                      background: "#eee",
                      borderRadius: 2,
                      marginBottom: 4,
                    }}
                  >
                    <div
                      style={{
                        height: 3,
                        width: `${imp * 300}%`,
                        background: impColor,
                        borderRadius: 2,
                        maxWidth: "100%",
                      }}
                    />
                  </div>
                  <input
                    type="range"
                    min={meta.min}
                    max={meta.max}
                    step={meta.step}
                    value={vals[f]}
                    onChange={(e) =>
                      setVals((prev) => ({
                        ...prev,
                        [f]: parseFloat(e.target.value),
                      }))
                    }
                    style={{
                      width: "100%",
                      accentColor: C.berry,
                      cursor: "pointer",
                    }}
                  />
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: 9,
                      color: C.grey,
                    }}
                  >
                    <span>{meta.min}</span>
                    <span>avg {meta.avg}</span>
                    <span>{meta.max}</span>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Right: Result */}
          <div style={{ flex: 1, padding: "24px 28px", overflowY: "auto" }}>
            {/* Big result */}
            <div
              style={{
                background: isBom ? `${C.green}18` : `${C.red}18`,
                border: `2px solid ${isBom ? C.green : C.red}`,
                borderRadius: 16,
                padding: "24px 28px",
                marginBottom: 20,
                display: "flex",
                alignItems: "center",
                gap: 20,
              }}
            >
              <div style={{ fontSize: 56 }}>{isBom ? "🏆" : "📊"}</div>
              <div style={{ flex: 1 }}>
                <div
                  style={{
                    fontSize: 28,
                    fontWeight: "bold",
                    color: isBom ? C.green : C.red,
                    fontFamily: "Georgia, serif",
                  }}
                >
                  {isBom ? "Vinho BOM" : "Vinho Comum"}
                </div>
                <div style={{ fontSize: 14, color: C.grey, marginTop: 4 }}>
                  Probabilidade de ser "bom" (quality ≥ 7):
                </div>
                {/* Probability bar */}
                <div
                  style={{
                    height: 22,
                    background: "#e5e7eb",
                    borderRadius: 11,
                    overflow: "hidden",
                    marginTop: 8,
                    position: "relative",
                  }}
                >
                  <div
                    style={{
                      height: "100%",
                      width: `${result.prob * 100}%`,
                      background: `linear-gradient(90deg, ${C.mid}, ${
                        isBom ? C.green : C.red
                      })`,
                      borderRadius: 11,
                      transition: "width 0.3s",
                    }}
                  />
                  <div
                    style={{
                      position: "absolute",
                      top: 0,
                      left: 0,
                      right: 0,
                      bottom: 0,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                    }}
                  >
                    <span
                      style={{
                        fontSize: 12,
                        fontWeight: "bold",
                        color: "#fff",
                        textShadow: "0 1px 3px rgba(0,0,0,0.5)",
                      }}
                    >
                      {probPct}%
                    </span>
                  </div>
                </div>
                <div style={{ fontSize: 11, color: C.grey, marginTop: 6 }}>
                  Limiar de decisão: 50% · Modelo: Regressão Logística com
                  class_weight='balanced'
                </div>
              </div>
            </div>

            {/* Contributions */}
            <div
              style={{
                background: "#fff",
                borderRadius: 12,
                padding: "18px 20px",
                border: `1px solid ${C.lightrose}`,
              }}
            >
              <div
                style={{
                  fontSize: 15,
                  fontWeight: "bold",
                  color: C.berry,
                  marginBottom: 12,
                }}
              >
                📊 Contribuição de cada variável para esta previsão
              </div>
              {contribs.map(({ feature, contrib, importance }) => {
                const maxContrib = 1.2;
                const barW = Math.min(
                  (Math.abs(contrib) / maxContrib) * 100,
                  100
                );
                const pos = contrib > 0;
                return (
                  <div key={feature} style={{ marginBottom: 9 }}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        marginBottom: 3,
                        alignItems: "center",
                      }}
                    >
                      <span style={{ fontSize: 12, fontWeight: "bold" }}>
                        {FEAT_LABELS[feature]}
                      </span>
                      <span
                        style={{
                          fontSize: 11,
                          color: pos ? C.green : C.red,
                          fontWeight: "bold",
                        }}
                      >
                        {pos ? "+" : ""}
                        {contrib.toFixed(3)}
                      </span>
                    </div>
                    <div
                      style={{
                        height: 10,
                        background: "#f3f4f6",
                        borderRadius: 5,
                        overflow: "hidden",
                        display: "flex",
                      }}
                    >
                      {pos ? (
                        <>
                          <div style={{ width: "50%" }} />
                          <div
                            style={{
                              width: `${barW / 2}%`,
                              background: C.green,
                              borderRadius: "0 5px 5px 0",
                            }}
                          />
                        </>
                      ) : (
                        <>
                          <div style={{ width: `${50 - barW / 2}%` }} />
                          <div
                            style={{
                              width: `${barW / 2}%`,
                              background: C.red,
                              borderRadius: "5px 0 0 5px",
                            }}
                          />
                          <div style={{ width: "50%" }} />
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
              <div
                style={{
                  display: "flex",
                  gap: 16,
                  marginTop: 10,
                  fontSize: 11,
                  color: C.grey,
                }}
              >
                <span>← Contribui para "Comum" (negativo)</span>
                <span style={{ marginLeft: "auto" }}>
                  Contribui para "Bom" (positivo) →
                </span>
              </div>
            </div>
          </div>
        </div>
      )}

      {tab === "modelo" && (
        <div style={{ padding: "24px 32px", maxWidth: 860, margin: "0 auto" }}>
          <h2 style={{ color: C.berry, fontFamily: "Georgia, serif" }}>
            Resultados dos 3 Modelos Treinados
          </h2>

          {/* Metrics table */}
          <div
            style={{
              background: "#fff",
              borderRadius: 12,
              overflow: "hidden",
              border: `1px solid ${C.lightrose}`,
              marginBottom: 24,
            }}
          >
            <table style={{ width: "100%", borderCollapse: "collapse" }}>
              <thead>
                <tr style={{ background: C.berry }}>
                  {[
                    "Métrica",
                    "Logistic Regression",
                    "Random Forest ★",
                    "Gradient Boosting",
                  ].map((h) => (
                    <th
                      key={h}
                      style={{
                        padding: "12px 16px",
                        color: "#fff",
                        textAlign: "center",
                        fontSize: 13,
                      }}
                    >
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[
                  ["Accuracy", "0.790", "0.940", "0.925"],
                  ["Precision", "0.368", "0.917", "0.773"],
                  ["Recall", "0.778", "0.611", "0.630"],
                  ["F1-Score", "0.500", "0.733", "0.694"],
                  ["ROC-AUC", "0.872", "0.947", "0.903"],
                  ["CV ROC-AUC", "0.877±0.022", "0.917±0.022", "0.906±0.020"],
                ].map(([m, ...vals], ri) => (
                  <tr
                    key={m}
                    style={{ background: ri % 2 ? "#faf5f7" : "#fff" }}
                  >
                    <td
                      style={{
                        padding: "10px 16px",
                        fontWeight: "bold",
                        color: C.berry,
                        fontSize: 13,
                      }}
                    >
                      {m}
                    </td>
                    {vals.map((v, vi) => (
                      <td
                        key={vi}
                        style={{
                          padding: "10px 16px",
                          textAlign: "center",
                          fontSize: 13,
                          background: vi === 1 ? `${C.berry}18` : undefined,
                          fontWeight: vi === 1 ? "bold" : undefined,
                          color: vi === 1 ? C.berry : "#2C1A22",
                        }}
                      >
                        {v}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Feature importance */}
          <h3 style={{ color: C.berry, fontFamily: "Georgia, serif" }}>
            Feature Importance — Consenso entre Modelos
          </h3>
          <div
            style={{
              background: "#fff",
              borderRadius: 12,
              padding: 20,
              border: `1px solid ${C.lightrose}`,
            }}
          >
            {FEATURES.map((f, i) => {
              const imp = FEAT_IMP[i];
              const coef = COEF[i];
              const pos = coef > 0;
              return (
                <div key={f} style={{ marginBottom: 12 }}>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      marginBottom: 4,
                    }}
                  >
                    <span style={{ fontSize: 13, fontWeight: "bold" }}>
                      {FEAT_LABELS[f]}
                    </span>
                    <span style={{ fontSize: 12, color: C.grey }}>
                      RF imp: {imp.toFixed(3)} · LR coef:
                      <span
                        style={{
                          color: pos ? C.green : C.red,
                          fontWeight: "bold",
                        }}
                      >
                        {" "}
                        {pos ? "+" : ""}
                        {coef.toFixed(3)}
                      </span>
                    </span>
                  </div>
                  <div
                    style={{
                      height: 14,
                      background: "#f3f4f6",
                      borderRadius: 7,
                      overflow: "hidden",
                    }}
                  >
                    <div
                      style={{
                        height: "100%",
                        width: `${imp * 400}%`,
                        background: pos ? C.green : C.red,
                        borderRadius: 7,
                        maxWidth: "100%",
                        display: "flex",
                        alignItems: "center",
                        paddingLeft: 6,
                      }}
                    >
                      <span
                        style={{
                          fontSize: 9,
                          color: "#fff",
                          fontWeight: "bold",
                        }}
                      >
                        {(imp * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {tab === "sobre" && (
        <div style={{ padding: "24px 32px", maxWidth: 760, margin: "0 auto" }}>
          <h2 style={{ color: C.berry, fontFamily: "Georgia, serif" }}>
            Sobre o Projeto
          </h2>

          {/* Dataset identity callout */}
          <div
            style={{
              background: `${C.berry}14`,
              border: `2px solid ${C.berry}`,
              borderRadius: 12,
              padding: "16px 20px",
              marginBottom: 20,
              display: "flex",
              gap: 14,
              alignItems: "flex-start",
            }}
          >
            <span style={{ fontSize: 32 }}>🍷</span>
            <div>
              <div
                style={{
                  fontWeight: "bold",
                  color: C.berry,
                  fontSize: 15,
                  marginBottom: 4,
                }}
              >
                Vinho Verde Tinto — Região do Minho, Portugal
              </div>
              <div style={{ fontSize: 13, color: "#2C1A22", lineHeight: 1.65 }}>
                Este dataset refere-se exclusivamente a{" "}
                <strong>vinhos tintos da denominação Vinho Verde</strong>,
                produzidos na região noroeste de Portugal (Minho). O Vinho Verde
                Tinto é um estilo particular: menor teor alcoólico que vinhos
                tintos convencionais, ligeira efervescência natural e perfil de
                acidez elevado. Os resultados deste modelo{" "}
                <strong>não são generalizáveis</strong> a vinhos de outras
                regiões, castas ou estilos.
              </div>
            </div>
          </div>

          {[
            {
              title: "Objetivo",
              icon: "🎯",
              text: "Construir um modelo de classificação binária que preveja se um vinho tinto Vinho Verde é 'bom' (quality ≥ 7) com base nas suas características físico-químicas medidas em laboratório.",
            },
            {
              title: "Dataset",
              icon: "🗄️",
              text: "P. Cortez et al., 2009 — UCI ML Repository · 1 599 registos de amostras de Vinho Verde Tinto · 11 features físico-químicas · sem missing values · todas variáveis numéricas contínuas. Qualidade avaliada por painel de enólogos certificados (mediana de pelo menos 3 avaliações, escala 0–10).",
            },
            {
              title: "Desbalanceamento de classes",
              icon: "⚖️",
              text: "Apenas 13.6% dos vinhos obtiveram quality ≥ 7 (217 em 1 599). A maioria concentra-se em quality 5 e 6 (81%). Este desequilíbrio foi mitigado com class_weight='balanced' e é a principal razão pela qual accuracy isolada é uma métrica enganosa neste problema.",
            },
            {
              title: "Modelo neste predictor",
              icon: "🤖",
              text: "Este predictor usa Regressão Logística com parâmetros exportados diretamente do modelo treinado em Python (sklearn). O Random Forest tem melhor ROC-AUC (0.947 vs 0.872), mas não é facilmente portável para JavaScript sem uma biblioteca adicional.",
            },
            {
              title: "Modelo recomendado para produção",
              icon: "🏭",
              text: "Random Forest (ROC-AUC=0.947, CV=0.917±0.022) é o modelo recomendado. Para integração real num processo de controlo de qualidade, servir via API Python (Flask/FastAPI) com o modelo serializado em pickle/joblib.",
            },
          ].map(({ title, icon, text }) => (
            <div
              key={title}
              style={{
                background: "#fff",
                borderRadius: 10,
                padding: "16px 20px",
                marginBottom: 12,
                border: `1px solid ${C.lightrose}`,
              }}
            >
              <div
                style={{
                  fontWeight: "bold",
                  color: C.berry,
                  marginBottom: 6,
                  fontSize: 14,
                }}
              >
                {icon} {title}
              </div>
              <div style={{ color: "#2C1A22", fontSize: 13, lineHeight: 1.65 }}>
                {text}
              </div>
            </div>
          ))}

          {/* Limitations */}
          <div
            style={{
              background: "#fff",
              borderRadius: 10,
              padding: "16px 20px",
              marginBottom: 12,
              border: `1px solid #f5c518`,
            }}
          >
            <div
              style={{
                fontWeight: "bold",
                color: "#b45309",
                marginBottom: 10,
                fontSize: 14,
              }}
            >
              ⚠️ Limitações dos Dados
            </div>
            {[
              {
                t: "Escopo geográfico restrito",
                d: "Apenas Vinho Verde Tinto do Minho — não aplicável a Alentejo, Douro, Dão ou qualquer outra região/denominação.",
              },
              {
                t: "Escassez de exemplos positivos",
                d: "217 amostras de vinhos 'bons' é insuficiente para um modelo robusto. Qualquer padrão raro nessa classe pode não estar representado.",
              },
              {
                t: "Janela temporal desconhecida",
                d: "O dataset não indica as safras das amostras. Variações climáticas entre anos (que afectam acidez, álcool e açúcar residual) não são controladas.",
              },
              {
                t: "Ausência de variáveis relevantes",
                d: "Casta, produtor, técnica de vinificação, estágio em madeira e preço — variáveis com impacto real na qualidade — estão ausentes do dataset.",
              },
              {
                t: "Variável target discreta e comprimida",
                d: "Na prática, nenhuma amostra obteve quality < 3 ou > 8. A escala real usada pelos provadores foi de 3 a 8, não 0 a 10.",
              },
            ].map(({ t, d }) => (
              <div
                key={t}
                style={{
                  marginBottom: 10,
                  paddingLeft: 12,
                  borderLeft: "3px solid #f5c518",
                }}
              >
                <div
                  style={{
                    fontWeight: "bold",
                    fontSize: 12,
                    color: "#78350f",
                    marginBottom: 2,
                  }}
                >
                  {t}
                </div>
                <div
                  style={{ fontSize: 12, color: "#2C1A22", lineHeight: 1.6 }}
                >
                  {d}
                </div>
              </div>
            ))}
          </div>

          {/* Bias sources */}
          <div
            style={{
              background: "#fff",
              borderRadius: 10,
              padding: "16px 20px",
              marginBottom: 16,
              border: `1px solid ${C.rose}`,
            }}
          >
            <div
              style={{
                fontWeight: "bold",
                color: C.red,
                marginBottom: 10,
                fontSize: 14,
              }}
            >
              ⚖️ Potenciais Fontes de Viés
            </div>
            {[
              {
                t: "Limiar de binarização arbitrário",
                d: "A escolha de quality ≥ 7 como fronteira 'bom/não bom' é uma decisão editorial. Com limiar ≥ 6, a classe positiva seria 46% — resultados e modelo seriam substancialmente diferentes.",
              },
              {
                t: "Subjectividade dos provadores",
                d: "As notas de qualidade são medianas de avaliações humanas. Enólogos diferentes têm preferências distintas (acidez, taninos, frutado) e a variabilidade inter-avaliador não está quantificada no dataset.",
              },
              {
                t: "Viés de selecção das amostras",
                d: "Não é claro como as 1 599 amostras foram seleccionadas. Se sobrerrepresentam vinhos de produtores específicos ou de certas épocas do ano, o modelo pode não generalizar para a produção global da região.",
              },
              {
                t: "Confundimento álcool–qualidade",
                d: "Álcool é a feature mais importante, mas vinhos com maior teor alcoólico tendem a ser de melhor ano ou de produtores mais cuidadosos — o álcool pode ser um proxy de outras variáveis não observadas.",
              },
              {
                t: "Ausência de teste externo",
                d: "O modelo foi validado apenas em dados da mesma distribuição (80/20 do mesmo dataset). Sem validação em amostras de novos produtores ou safras diferentes, a generalização é incerta.",
              },
            ].map(({ t, d }) => (
              <div
                key={t}
                style={{
                  marginBottom: 10,
                  paddingLeft: 12,
                  borderLeft: `3px solid ${C.rose}`,
                }}
              >
                <div
                  style={{
                    fontWeight: "bold",
                    fontSize: 12,
                    color: C.red,
                    marginBottom: 2,
                  }}
                >
                  {t}
                </div>
                <div
                  style={{ fontSize: 12, color: "#2C1A22", lineHeight: 1.6 }}
                >
                  {d}
                </div>
              </div>
            ))}
          </div>

          <div
            style={{
              background: `${C.berry}12`,
              border: `1px solid ${C.berry}`,
              borderRadius: 10,
              padding: "14px 18px",
            }}
          >
            <div
              style={{
                fontWeight: "bold",
                color: C.berry,
                marginBottom: 4,
                fontSize: 13,
              }}
            >
              📚 Workshop Data Analytics with AI — EDIT
            </div>
            <div style={{ fontSize: 12, color: C.grey }}>
              Trabalho Final · Modelação Preditiva — Classificação Binária ·
              Dataset: Vinho Verde Tinto (Cortez et al., 2009)
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
