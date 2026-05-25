from __future__ import annotations

from datetime import datetime
from io import BytesIO
import json
from pathlib import Path

import joblib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
import streamlit as st


LAB_MODEL_PATH = Path("models/liver_model.pkl")
LAB_METRICS_PATH = Path("reports/metrics.json")
LIFESTYLE_MODEL_PATH = Path("models/lifestyle_liver_model.pkl")
LIFESTYLE_METRICS_PATH = Path("reports/lifestyle_metrics.json")
HISTORY_PATH = Path("reports/prediction_history.csv")

LAB_REFERENCES = {
    "total_bilirubin": {
        "label": "Total Bilirubin",
        "range": "0.1-1.2 mg/dL",
        "low": 0.1,
        "high": 1.2,
        "plain": "Waste product cleared by the liver. High values may suggest reduced clearance or bile-flow problems.",
    },
    "direct_bilirubin": {
        "label": "Direct Bilirubin",
        "range": "Usually <0.3 mg/dL",
        "low": 0.0,
        "high": 0.3,
        "plain": "A bilirubin fraction that can rise with bile duct or liver processing issues.",
    },
    "alkaline_phosphotase": {
        "label": "Alkaline Phosphatase",
        "range": "40-129 U/L",
        "low": 40,
        "high": 129,
        "plain": "An enzyme that may rise with bile duct, liver, or bone-related conditions.",
    },
    "alamine_aminotransferase": {
        "label": "ALT / SGPT",
        "range": "7-55 U/L",
        "low": 7,
        "high": 55,
        "plain": "A liver enzyme that can rise when liver cells are irritated or damaged.",
    },
    "aspartate_aminotransferase": {
        "label": "AST / SGOT",
        "range": "8-48 U/L",
        "low": 8,
        "high": 48,
        "plain": "An enzyme found in liver and other tissues. High values need clinical interpretation.",
    },
    "total_proteins": {
        "label": "Total Proteins",
        "range": "6.3-7.9 g/dL",
        "low": 6.3,
        "high": 7.9,
        "plain": "Measures albumin and globulin proteins in blood.",
    },
    "albumin": {
        "label": "Albumin",
        "range": "3.5-5.0 g/dL",
        "low": 3.5,
        "high": 5.0,
        "plain": "A protein made by the liver. Low values can reflect liver, kidney, nutrition, or inflammation issues.",
    },
    "albumin_globulin_ratio": {
        "label": "Albumin/Globulin Ratio",
        "range": "About 1.0-2.2",
        "low": 1.0,
        "high": 2.2,
        "plain": "Compares albumin with globulin proteins. Low values may need follow-up.",
    },
}

MEDICAL_SOURCES = [
    "Typical adult liver-panel ranges are summarized from Mayo Clinic and MedlinePlus. Ranges vary by lab, sex, age, and clinical context.",
    "ALT and AST can rise with liver-cell injury, but AST may also rise from muscle or other tissue injury.",
    "Irregular liver-function results do not automatically mean liver disease; a clinician should interpret them with symptoms, history, medicines, imaging, and repeat tests.",
]


st.set_page_config(
    page_title="Liver Disease Detection",
    page_icon="LD",
    layout="wide",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --sun: #ffd166;
            --orange: #f97316;
            --coral: #ef4444;
            --mint: #10b981;
            --teal: #0f766e;
            --ink: #1f2937;
            --muted: #64748b;
            --paper: #fffaf0;
            --line: rgba(31, 41, 55, 0.12);
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 0%, rgba(255, 209, 102, 0.32), transparent 34%),
                linear-gradient(135deg, #fff7d6 0%, #fff1d2 28%, #fef3c7 48%, #e7f8ed 78%, #f8fafc 100%);
            color: var(--ink);
        }

        .block-container {
            max-width: 1480px;
            padding-top: 1.8rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3 {
            letter-spacing: 0;
            color: var(--ink);
        }

        [data-testid="stHeader"] {
            background: transparent;
            display: none;
        }

        #MainMenu,
        footer,
        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {
            visibility: hidden;
            height: 0;
            position: fixed;
        }

        [data-testid="stTabs"] button {
            border-radius: 8px 8px 0 0;
            color: var(--ink);
            font-weight: 700;
        }

        [data-testid="stTabs"] button[aria-selected="true"] {
            background: linear-gradient(90deg, rgba(255, 209, 102, 0.55), rgba(249, 115, 22, 0.22));
            border-bottom: 3px solid var(--orange);
        }

        div[data-testid="stButton"] > button {
            border-radius: 8px;
            border: 1px solid rgba(249, 115, 22, 0.35);
            background: linear-gradient(90deg, #f97316, #facc15);
            color: #172033;
            font-weight: 800;
            box-shadow: 0 10px 24px rgba(249, 115, 22, 0.22);
            transition: transform 160ms ease, box-shadow 160ms ease;
        }

        div[data-testid="stButton"] > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 14px 30px rgba(249, 115, 22, 0.28);
        }

        [data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.85rem;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.08);
        }

        [data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.07);
        }

        .hero-wrap {
            position: relative;
            overflow: hidden;
            border: 1px solid rgba(249, 115, 22, 0.22);
            border-radius: 8px;
            padding: 2rem;
            margin-bottom: 1.4rem;
            background:
                linear-gradient(120deg, rgba(255, 255, 255, 0.88), rgba(255, 248, 225, 0.78)),
                linear-gradient(90deg, #ffd166, #f97316, #10b981, #ffd166);
            background-size: 100% 100%, 300% 300%;
            box-shadow: 0 18px 48px rgba(31, 41, 55, 0.12);
            animation: gradientFlow 9s ease infinite;
        }

        .hero-wrap::before {
            content: "";
            position: absolute;
            inset: 0;
            background:
                repeating-linear-gradient(
                    100deg,
                    rgba(255, 255, 255, 0.0) 0,
                    rgba(255, 255, 255, 0.0) 34px,
                    rgba(255, 255, 255, 0.28) 35px,
                    rgba(255, 255, 255, 0.28) 37px
                );
            transform: translateX(-55%);
            animation: scanLines 5.5s ease-in-out infinite;
            pointer-events: none;
        }

        .hero-content {
            position: relative;
            z-index: 1;
            max-width: 850px;
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            border-radius: 8px;
            padding: 0.28rem 0.65rem;
            background: rgba(16, 185, 129, 0.13);
            color: #065f46;
            border: 1px solid rgba(16, 185, 129, 0.22);
            font-size: 0.86rem;
            font-weight: 800;
            margin-bottom: 0.8rem;
        }

        .hero-title {
            margin: 0;
            color: var(--ink);
            font-size: 2.65rem;
            line-height: 1.06;
            font-weight: 900;
        }

        .hero-subtitle {
            margin: 0.8rem 0 0;
            max-width: 760px;
            color: #334155;
            font-size: 1.05rem;
            line-height: 1.6;
        }

        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1.25rem;
        }

        .hero-pill {
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
            border: 1px solid rgba(15, 118, 110, 0.18);
            background: rgba(255, 255, 255, 0.66);
            color: #0f172a;
            font-weight: 750;
        }

        .pulse-strip {
            position: relative;
            height: 8px;
            width: min(520px, 100%);
            margin-top: 1.35rem;
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.72);
            overflow: hidden;
        }

        .pulse-strip::after {
            content: "";
            position: absolute;
            inset: 0;
            width: 42%;
            border-radius: 8px;
            background: linear-gradient(90deg, #10b981, #ffd166, #f97316);
            animation: pulseMove 2.7s ease-in-out infinite;
        }

        .soft-panel {
            border-radius: 8px;
            padding: 1rem;
            border: 1px solid rgba(31, 41, 55, 0.10);
            background: rgba(255, 255, 255, 0.70);
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.06);
        }

        .note-banner {
            border-radius: 8px;
            border-left: 6px solid var(--orange);
            padding: 0.85rem 1rem;
            background: rgba(255, 251, 235, 0.82);
            color: #3f2f17;
            margin: 0.8rem 0 1rem;
        }

        .result-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.8rem 0 1rem;
        }

        .result-box {
            min-height: 96px;
            border-radius: 8px;
            border: 1px solid rgba(31, 41, 55, 0.12);
            background: rgba(255, 255, 255, 0.76);
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.08);
            padding: 0.85rem;
        }

        .result-label {
            color: #64748b;
            font-size: 0.84rem;
            font-weight: 800;
            margin-bottom: 0.4rem;
        }

        .result-value {
            color: #1f2937;
            font-size: 1.15rem;
            line-height: 1.25;
            font-weight: 900;
            overflow-wrap: anywhere;
        }

        @media (max-width: 760px) {
            .result-grid {
                grid-template-columns: 1fr;
            }
        }

        @keyframes gradientFlow {
            0% { background-position: 0 0, 0% 50%; }
            50% { background-position: 0 0, 100% 50%; }
            100% { background-position: 0 0, 0% 50%; }
        }

        @keyframes scanLines {
            0%, 100% { transform: translateX(-62%); opacity: 0.45; }
            50% { transform: translateX(42%); opacity: 0.9; }
        }

        @keyframes pulseMove {
            0% { transform: translateX(-115%); }
            50% { transform: translateX(95%); }
            100% { transform: translateX(250%); }
        }

        @media (max-width: 760px) {
            .hero-wrap {
                padding: 1.25rem;
            }

            .hero-title {
                font-size: 2rem;
            }

            .hero-subtitle {
                font-size: 1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_hero() -> None:
    st.markdown(
        """
        <section class="hero-wrap">
          <div class="hero-content">
            <div class="eyebrow">ML screening support</div>
            <h1 class="hero-title">Liver Disease Detection</h1>
            <p class="hero-subtitle">
              Check screening risk from lab reports or lifestyle factors, then review a simple explanation
              alongside technical details for clinical discussion.
            </p>
            <div class="hero-pills">
              <span class="hero-pill">Lab values</span>
              <span class="hero-pill">Lifestyle risk</span>
              <span class="hero-pill">Model confidence</span>
              <span class="hero-pill">Doctor details</span>
            </div>
            <div class="pulse-strip"></div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model_bundle(path: str) -> dict:
    return joblib.load(path)


def load_metrics(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def prediction_message(prediction: int, probability: float) -> None:
    if prediction == 1:
        st.error(f"High screening risk: {probability:.1%}")
    else:
        st.success(f"Lower screening risk: {probability:.1%}")


def risk_band(probability: float) -> tuple[str, str]:
    if probability >= 0.75:
        return "High", "The model strongly leans toward liver disease risk."
    if probability >= 0.5:
        return "Moderate", "The model leans toward liver disease risk, but confirmation is needed."
    if probability >= 0.25:
        return "Borderline", "The model is not strongly confident. Review inputs and clinical context."
    return "Low", "The model leans toward lower liver disease risk."


def value_status(value: float, low: float, high: float) -> str:
    if value < low:
        return "Low"
    if value > high:
        return "High"
    return "Typical"


def patient_summary(prediction: int, probability: float) -> None:
    band, explanation = risk_band(probability)
    prediction_text = "High liver disease screening risk" if prediction == 1 else "Lower liver disease screening risk"

    st.subheader("Easy Result")
    st.markdown(
        f"""
        <div class="result-grid">
          <div class="result-box">
            <div class="result-label">Result</div>
            <div class="result-value">{prediction_text}</div>
          </div>
          <div class="result-box">
            <div class="result-label">Risk probability</div>
            <div class="result-value">{probability:.1%}</div>
          </div>
          <div class="result-box">
            <div class="result-label">Risk band</div>
            <div class="result-value">{band}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(explanation)
    if prediction == 1:
        st.warning(
            "Useful next step: discuss these results with a doctor and consider confirmatory liver function tests, "
            "history review, hepatitis screening, imaging, or repeat testing if clinically needed."
        )
    else:
        st.info(
            "Useful next step: keep routine checkups and healthy habits. If symptoms or abnormal reports exist, "
            "a doctor should still review them."
        )


def lab_interpretation_table(patient: pd.DataFrame) -> pd.DataFrame:
    row = patient.iloc[0]
    rows = []
    for key, ref in LAB_REFERENCES.items():
        value = float(row[key])
        rows.append(
            {
                "Test": ref["label"],
                "Your value": round(value, 3),
                "Typical adult reference": ref["range"],
                "Status": value_status(value, ref["low"], ref["high"]),
                "Simple meaning": ref["plain"],
            }
        )
    return pd.DataFrame(rows)


def lifestyle_interpretation_table(patient: pd.DataFrame) -> pd.DataFrame:
    row = patient.iloc[0]
    bmi = float(row["bmi"])
    if bmi < 18.5:
        bmi_status = "Underweight"
    elif bmi < 25:
        bmi_status = "Healthy range"
    elif bmi < 30:
        bmi_status = "Overweight"
    else:
        bmi_status = "Obesity range"

    return pd.DataFrame(
        [
            {
                "Factor": "BMI",
                "Your value": round(bmi, 2),
                "Interpretation": bmi_status,
                "Why it matters": "Higher BMI can be associated with fatty liver and metabolic risk.",
            },
            {
                "Factor": "Alcohol consumption",
                "Your value": round(float(row["alcohol_consumption"]), 2),
                "Interpretation": "Dataset scale",
                "Why it matters": "Alcohol exposure can increase liver stress depending on dose and duration.",
            },
            {
                "Factor": "Smoking",
                "Your value": "Yes" if int(row["smoking"]) == 1 else "No",
                "Interpretation": "Risk factor present" if int(row["smoking"]) == 1 else "Risk factor absent",
                "Why it matters": "Smoking can worsen overall cardiometabolic and inflammatory risk.",
            },
            {
                "Factor": "Genetic risk",
                "Your value": int(row["genetic_risk"]),
                "Interpretation": {0: "Low", 1: "Medium", 2: "High"}.get(int(row["genetic_risk"]), "Unknown"),
                "Why it matters": "Family/genetic risk can increase vulnerability in some liver conditions.",
            },
            {
                "Factor": "Physical activity",
                "Your value": round(float(row["physical_activity"]), 2),
                "Interpretation": "Dataset scale",
                "Why it matters": "Regular activity supports metabolic health and weight control.",
            },
            {
                "Factor": "Diabetes",
                "Your value": "Yes" if int(row["diabetes"]) == 1 else "No",
                "Interpretation": "Risk factor present" if int(row["diabetes"]) == 1 else "Risk factor absent",
                "Why it matters": "Diabetes is linked with fatty liver and metabolic liver disease risk.",
            },
            {
                "Factor": "Hypertension",
                "Your value": "Yes" if int(row["hypertension"]) == 1 else "No",
                "Interpretation": "Risk factor present" if int(row["hypertension"]) == 1 else "Risk factor absent",
                "Why it matters": "Hypertension often clusters with metabolic risk factors.",
            },
            {
                "Factor": "Liver function test score",
                "Your value": round(float(row["liver_function_test"]), 2),
                "Interpretation": "Dataset scale",
                "Why it matters": "Higher or abnormal test scores may influence the model risk estimate.",
            },
        ]
    )


def lab_clinical_calculations(patient: pd.DataFrame) -> pd.DataFrame:
    row = patient.iloc[0]
    alt = float(row["alamine_aminotransferase"])
    ast = float(row["aspartate_aminotransferase"])
    alp = float(row["alkaline_phosphotase"])
    total_bili = float(row["total_bilirubin"])
    direct_bili = float(row["direct_bilirubin"])
    total_proteins = float(row["total_proteins"])
    albumin = float(row["albumin"])

    ast_alt_ratio = ast / alt if alt else None
    direct_total_ratio = direct_bili / total_bili if total_bili else None
    globulin = total_proteins - albumin
    r_factor = (alt / 55) / (alp / 129) if alp else None

    if r_factor is None:
        pattern = "Not available"
    elif r_factor >= 5:
        pattern = "Hepatocellular pattern suggested"
    elif r_factor <= 2:
        pattern = "Cholestatic pattern suggested"
    else:
        pattern = "Mixed pattern suggested"

    return pd.DataFrame(
        [
            {
                "Clinical detail": "AST/ALT ratio",
                "Value": "NA" if ast_alt_ratio is None else round(ast_alt_ratio, 3),
                "Doctor note": "Can help contextualize enzyme pattern; not diagnostic alone.",
            },
            {
                "Clinical detail": "Direct/Total bilirubin ratio",
                "Value": "NA" if direct_total_ratio is None else round(direct_total_ratio, 3),
                "Doctor note": "Higher conjugated fraction may suggest cholestatic or hepatobiliary processing issues.",
            },
            {
                "Clinical detail": "Estimated globulin",
                "Value": round(globulin, 3),
                "Doctor note": "Calculated as total protein minus albumin.",
            },
            {
                "Clinical detail": "R factor",
                "Value": "NA" if r_factor is None else round(r_factor, 3),
                "Doctor note": pattern,
            },
        ]
    )


def result_label(prediction: int) -> str:
    return "High liver disease screening risk" if prediction == 1 else "Lower liver disease screening risk"


def abnormal_lab_values(patient: pd.DataFrame) -> pd.DataFrame:
    table = lab_interpretation_table(patient)
    return table[table["Status"] != "Typical"].reset_index(drop=True)


def lifestyle_risk_flags(patient: pd.DataFrame) -> pd.DataFrame:
    row = patient.iloc[0]
    flags = []
    bmi = float(row["bmi"])
    if bmi >= 25:
        flags.append(("BMI", round(bmi, 2), "Above healthy range"))
    if int(row["smoking"]) == 1:
        flags.append(("Smoking", "Yes", "Risk factor present"))
    if int(row["genetic_risk"]) >= 1:
        flags.append(("Genetic risk", int(row["genetic_risk"]), "Medium/high encoded risk"))
    if float(row["physical_activity"]) < 3:
        flags.append(("Physical activity", round(float(row["physical_activity"]), 2), "Low activity on dataset scale"))
    if int(row["diabetes"]) == 1:
        flags.append(("Diabetes", "Yes", "Risk factor present"))
    if int(row["hypertension"]) == 1:
        flags.append(("Hypertension", "Yes", "Risk factor present"))

    return pd.DataFrame(flags, columns=["Item", "Value", "Note"])


def append_prediction_history(
    module: str,
    patient: pd.DataFrame,
    prediction: int,
    probability: float,
    model_name: str,
    flags: pd.DataFrame,
) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    band, _ = risk_band(probability)

    flags_str = ""
    if isinstance(flags, pd.DataFrame) and not flags.empty:
        # Flags come from two different sources:
        # - Lab abnormal values: multiple columns (Test, Your value, Status, etc.)
        # - Lifestyle flags: 3 columns (Item, Value, Note)
        if {"Item", "Value", "Note"}.issubset(flags.columns):
            flags_str = "; ".join(
                f"{item}: {value} ({note})"
                for item, value, note in flags[["Item", "Value", "Note"]].astype(str).itertuples(index=False, name=None)
            )
        elif {"Test", "Status"}.issubset(flags.columns):
            cols = [c for c in ["Test", "Status", "Your value", "Typical adult reference"] if c in flags.columns]
            parts = []
            for row in flags[cols].astype(str).itertuples(index=False, name=None):
                if len(row) >= 2:
                    test = row[0]
                    status = row[1]
                    extra = ", ".join(row[2:]) if len(row) > 2 else ""
                    parts.append(f"{test}: {status}" + (f" ({extra})" if extra else ""))
                else:
                    parts.append(" | ".join(row))
            flags_str = "; ".join(parts)
        else:
            parts = []
            for _, r in flags.astype(str).iterrows():
                parts.append(", ".join(f"{k}={v}" for k, v in r.to_dict().items()))
            flags_str = "; ".join(parts)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "module": module,
        "model": model_name,
        "result": result_label(prediction),
        "probability": round(probability, 4),
        "risk_band": band,
        "flags": flags_str,
    }
    row.update(patient.iloc[0].to_dict())

    new_row = pd.DataFrame([row])
    if HISTORY_PATH.exists():
        history = pd.read_csv(HISTORY_PATH)
        history = pd.concat([history, new_row], ignore_index=True)
    else:
        history = new_row
    history.to_csv(HISTORY_PATH, index=False)


def load_prediction_history() -> pd.DataFrame:
    if not HISTORY_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(HISTORY_PATH)


def pdf_table_data(title: str, df: pd.DataFrame) -> list:
    rows = [[title]]
    if df.empty:
        rows.append(["None"])
        return rows
    rows.append([str(column) for column in df.columns])
    for _, row in df.iterrows():
        rows.append([str(value) for value in row.tolist()])
    return rows


def add_table(story: list, title: str, df: pd.DataFrame) -> None:
    raw_data = pdf_table_data(title, df)
    styles = getSampleStyleSheet()
    column_count = max(len(row) for row in raw_data)
    raw_data = [row + [""] * (column_count - len(row)) for row in raw_data]
    data = [
        [Paragraph(str(cell), styles["BodyText"]) for cell in row]
        for row in raw_data
    ]
    col_widths = [540 / column_count] * column_count
    table = Table(data, colWidths=col_widths, repeatRows=2 if len(data) > 2 else 0)
    table.setStyle(
        TableStyle(
            [
                ("SPAN", (0, 0), (-1, 0)),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f97316")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#fff7ed")),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1f2937")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 10))


def generate_patient_report_pdf(
    module: str,
    patient: pd.DataFrame,
    prediction: int,
    probability: float,
    model_name: str,
    flags: pd.DataFrame,
    doctor_notes: pd.DataFrame,
) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=28, leftMargin=28, topMargin=28, bottomMargin=28)
    styles = getSampleStyleSheet()
    band, explanation = risk_band(probability)

    story = [
        Paragraph("Liver Disease Screening Report", styles["Title"]),
        Spacer(1, 8),
        Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]),
        Paragraph("This report is educational screening support only and is not a medical diagnosis.", styles["Normal"]),
        Spacer(1, 12),
    ]

    summary = pd.DataFrame(
        [
            ["Module", module],
            ["Result", result_label(prediction)],
            ["Risk probability", f"{probability:.1%}"],
            ["Risk band", band],
            ["Model used", model_name],
            ["Meaning", explanation],
        ],
        columns=["Field", "Value"],
    )
    add_table(story, "Prediction Summary", summary)
    patient_inputs = patient.T.reset_index()
    patient_inputs.columns = ["Input", "Value"]
    add_table(story, "Patient Inputs", patient_inputs)
    add_table(story, "Abnormal Values / Risk Flags", flags)
    add_table(story, "Doctor Notes", doctor_notes)

    story.append(Paragraph("Recommended Use", styles["Heading2"]))
    story.append(
        Paragraph(
            "Use this report for discussion with a qualified medical professional. Clinical decisions require symptoms, "
            "history, physical examination, repeat tests, imaging, and professional judgment.",
            styles["Normal"],
        )
    )

    doc.build(story)
    return buffer.getvalue()


def show_history_tracker() -> None:
    st.subheader("Risk History Tracker")
    history = load_prediction_history()

    if history.empty:
        st.info("No saved predictions yet. Make a prediction to start tracking history.")
        return

    history["timestamp"] = pd.to_datetime(history["timestamp"], errors="coerce")
    st.write("Previous saved reports")
    st.dataframe(history.sort_values("timestamp", ascending=False), width="stretch", hide_index=True)

    st.download_button(
        "Download history CSV",
        data=history.to_csv(index=False).encode("utf-8"),
        file_name="liver_prediction_history.csv",
        mime="text/csv",
    )

    lab_history = history[history["module"] == "Lab Test Prediction"].copy()
    trend_columns = [
        "total_bilirubin",
        "alamine_aminotransferase",
        "aspartate_aminotransferase",
        "albumin",
    ]
    available_trends = [column for column in trend_columns if column in lab_history.columns]

    if len(lab_history) >= 2 and available_trends:
        st.write("Lab value trend over time")
        lab_history = lab_history.sort_values("timestamp")
        trend_df = lab_history.set_index("timestamp")[available_trends].apply(pd.to_numeric, errors="coerce")
        st.line_chart(trend_df)
    else:
        st.info("Add at least two lab-test predictions to see bilirubin, ALT, AST, and albumin trends.")


def doctor_model_details(bundle: dict, metrics: dict, model_input: pd.DataFrame, probability: float) -> None:
    with st.expander("Doctor / technical details"):
        st.write(f"Model: **{bundle['best_model_name']}**")
        st.write(f"Decision threshold: **0.50**")
        st.write(f"Predicted liver-risk probability: **{probability:.4f}**")
        st.write("Model input used for this prediction:")
        st.dataframe(model_input, width="stretch")

        if metrics and bundle["best_model_name"] in metrics:
            test = metrics[bundle["best_model_name"]]["test_metrics"]
            st.write("Held-out test performance for the selected model:")
            st.json(
                {
                    "accuracy": test["accuracy"],
                    "precision": test["precision"],
                    "recall": test["recall"],
                    "f1": test["f1"],
                    "roc_auc": test["roc_auc"],
                    "confusion_matrix": test["confusion_matrix"],
                }
            )


def show_metrics(metrics: dict) -> None:
    if not metrics:
        st.info("Metrics file not found yet. Train this model to generate metrics.")
        return

    rows = []
    for model_name, values in metrics.items():
        test = values["test_metrics"]
        rows.append(
            {
                "Model": model_name,
                "Accuracy": test["accuracy"],
                "Precision": test["precision"],
                "Recall": test["recall"],
                "F1": test["f1"],
                "ROC-AUC": test["roc_auc"],
            }
        )

    metric_df = pd.DataFrame(rows).sort_values("F1", ascending=False)
    st.dataframe(metric_df, width="stretch", hide_index=True)

    best = metric_df.iloc[0]
    st.write(f"Best model by test F1-score: **{best['Model']}**")


def lab_prediction_tab() -> None:
    if not LAB_MODEL_PATH.exists():
        st.warning("Lab-test model not found. Run `python src/download_data.py` and `python src/train_model.py` first.")
        return

    bundle = load_model_bundle(str(LAB_MODEL_PATH))
    model = bundle["model"]
    metrics = load_metrics(LAB_METRICS_PATH)

    left, right = st.columns([2, 3])

    with left:
        st.subheader("Patient Lab Values")

        age = st.number_input("Age", min_value=1, max_value=100, value=45, step=1, key="lab_age")
        gender = st.selectbox("Gender", ["Male", "Female"], key="lab_gender")
        total_bilirubin = st.number_input("Total Bilirubin", min_value=0.0, value=1.0, step=0.1)
        direct_bilirubin = st.number_input("Direct Bilirubin", min_value=0.0, value=0.3, step=0.1)
        alkaline_phosphotase = st.number_input("Alkaline Phosphotase", min_value=0.0, value=200.0, step=1.0)
        alamine_aminotransferase = st.number_input("Alamine Aminotransferase", min_value=0.0, value=35.0, step=1.0)
        aspartate_aminotransferase = st.number_input("Aspartate Aminotransferase", min_value=0.0, value=40.0, step=1.0)
        total_proteins = st.number_input("Total Proteins", min_value=0.0, value=6.5, step=0.1)
        albumin = st.number_input("Albumin", min_value=0.0, value=3.5, step=0.1)
        albumin_globulin_ratio = st.number_input("Albumin and Globulin Ratio", min_value=0.0, value=1.0, step=0.1)

    patient = pd.DataFrame(
        [
            {
                "age": age,
                "gender": gender,
                "total_bilirubin": total_bilirubin,
                "direct_bilirubin": direct_bilirubin,
                "alkaline_phosphotase": alkaline_phosphotase,
                "alamine_aminotransferase": alamine_aminotransferase,
                "aspartate_aminotransferase": aspartate_aminotransferase,
                "total_proteins": total_proteins,
                "albumin": albumin,
                "albumin_globulin_ratio": albumin_globulin_ratio,
            }
        ]
    )

    with right:
        st.subheader("Prediction")

        if st.button("Predict From Lab Values", type="primary"):
            prediction = int(model.predict(patient)[0])
            probability = float(model.predict_proba(patient)[0][1])
            flags = abnormal_lab_values(patient)
            doctor_notes = lab_clinical_calculations(patient)
            append_prediction_history(
                "Lab Test Prediction",
                patient,
                prediction,
                probability,
                bundle["best_model_name"],
                flags,
            )
            pdf_bytes = generate_patient_report_pdf(
                "Lab Test Prediction",
                patient,
                prediction,
                probability,
                bundle["best_model_name"],
                flags,
                doctor_notes,
            )

            prediction_message(prediction, probability)
            patient_summary(prediction, probability)

            st.download_button(
                "Download patient PDF report",
                data=pdf_bytes,
                file_name=f"lab_liver_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
            )

            st.subheader("Lab Result Explanation")
            st.dataframe(lab_interpretation_table(patient), width="stretch", hide_index=True)

            with st.expander("Calculated medical details"):
                st.dataframe(doctor_notes, width="stretch", hide_index=True)
                st.write("These calculations are supportive clinical context only and are not a diagnosis.")

            doctor_model_details(bundle, metrics, patient, probability)

            with st.expander("Reference notes used in this app"):
                for note in MEDICAL_SOURCES:
                    st.write(f"- {note}")

        st.subheader("Lab Model Performance")
        show_metrics(metrics)


def lifestyle_prediction_tab() -> None:
    if not LIFESTYLE_MODEL_PATH.exists():
        st.warning("Lifestyle model not found. Run `python src/train_lifestyle_model.py` first.")
        return

    bundle = load_model_bundle(str(LIFESTYLE_MODEL_PATH))
    model = bundle["model"]
    metrics = load_metrics(LIFESTYLE_METRICS_PATH)

    left, right = st.columns([2, 3])

    with left:
        st.subheader("Lifestyle and Risk Factors")

        age = st.number_input("Age", min_value=20, max_value=80, value=45, step=1, key="life_age")
        gender_label = st.selectbox(
            "Gender code",
            ["0", "1"],
            help="The supplied dataset stores gender as numeric codes 0 and 1.",
        )
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=27.5, step=0.1)
        alcohol_consumption = st.number_input(
            "Alcohol Consumption",
            min_value=0.0,
            max_value=30.0,
            value=8.0,
            step=0.1,
            help="Use the same numeric scale as the supplied dataset.",
        )
        smoking = st.selectbox("Smoking", ["No", "Yes"])
        genetic_risk = st.selectbox("Genetic Risk", [0, 1, 2], help="0 = low, 1 = medium, 2 = high in this dataset.")
        physical_activity = st.number_input("Physical Activity", min_value=0.0, max_value=15.0, value=5.0, step=0.1)
        diabetes = st.selectbox("Diabetes", ["No", "Yes"])
        hypertension = st.selectbox("Hypertension", ["No", "Yes"])
        liver_function_test = st.number_input("Liver Function Test Score", min_value=0.0, max_value=150.0, value=60.0, step=0.1)

    patient = pd.DataFrame(
        [
            {
                "age": age,
                "gender": int(gender_label),
                "bmi": bmi,
                "alcohol_consumption": alcohol_consumption,
                "smoking": 1 if smoking == "Yes" else 0,
                "genetic_risk": genetic_risk,
                "physical_activity": physical_activity,
                "diabetes": 1 if diabetes == "Yes" else 0,
                "hypertension": 1 if hypertension == "Yes" else 0,
                "liver_function_test": liver_function_test,
            }
        ]
    )

    with right:
        st.subheader("Prediction")

        if st.button("Predict From Lifestyle Risk", type="primary"):
            prediction = int(model.predict(patient)[0])
            probability = float(model.predict_proba(patient)[0][1])
            flags = lifestyle_risk_flags(patient)
            doctor_notes = lifestyle_interpretation_table(patient)
            append_prediction_history(
                "Lifestyle Risk Prediction",
                patient,
                prediction,
                probability,
                bundle["best_model_name"],
                flags,
            )
            pdf_bytes = generate_patient_report_pdf(
                "Lifestyle Risk Prediction",
                patient,
                prediction,
                probability,
                bundle["best_model_name"],
                flags,
                doctor_notes,
            )

            prediction_message(prediction, probability)
            patient_summary(prediction, probability)

            st.download_button(
                "Download patient PDF report",
                data=pdf_bytes,
                file_name=f"lifestyle_liver_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
            )

            st.subheader("Lifestyle Result Explanation")
            st.dataframe(doctor_notes, width="stretch", hide_index=True)

            with st.expander("Doctor / risk-factor notes"):
                st.write(
                    "This model uses lifestyle and risk-factor variables from the supplied dataset. "
                    "It is separate from the ILPD lab-test model because the feature sets are different."
                )
                st.write("Binary indicators: smoking, diabetes, and hypertension use 1 for yes and 0 for no.")
                st.write("Genetic risk is encoded as 0, 1, or 2 in the supplied dataset.")

            doctor_model_details(bundle, metrics, patient, probability)

        st.subheader("Lifestyle Model Performance")
        show_metrics(metrics)


inject_styles()
show_hero()
st.markdown(
    """
    <div class="note-banner">
      Educational screening support only. Results are not a diagnosis and should be reviewed with a qualified medical professional.
    </div>
    """,
    unsafe_allow_html=True,
)

lab_tab, lifestyle_tab, history_tab = st.tabs(["Lab Test Prediction", "Lifestyle Risk Prediction", "Risk History"])

with lab_tab:
    lab_prediction_tab()

with lifestyle_tab:
    lifestyle_prediction_tab()

with history_tab:
    show_history_tracker()

st.divider()
st.write(
    "This app is a screening-support demo. The lab-test and lifestyle-risk models are trained separately "
    "because their datasets use different medical features. Clinical decisions require qualified medical review."
)
