import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORTS_DIR = BASE_DIR / "reports"


def generate_december_chart():
    dec_df = pd.read_csv(DATA_DIR / "december-chart-inputs.csv")
    dec_df["date_dt"] = pd.to_datetime(dec_df["date"])

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(dec_df["date_dt"], dec_df["predicted_rate"], marker="o", markersize=4, color="navy", linewidth=1.8)
    ax.set_title("December 2025 Predicted Freight Rate: Lexington -> Fort Wayne (Dry Van, 360 mi, 32,000 lbs)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Predicted Rate ($)")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    chart_path = OUTPUT_DIR / "december_predictions_chart.png"
    fig.savefig(chart_path, dpi=140)
    plt.close(fig)
    return chart_path, dec_df


def add_image_if_exists(story, path: Path, width=6.4 * inch, height=3.6 * inch):
    if path.exists():
        story.append(Image(str(path), width=width, height=height, kind="proportional"))
        story.append(Spacer(1, 0.15 * inch))


def build_pdf(chart_path: Path, dec_df: pd.DataFrame):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = REPORTS_DIR / "Spotter_ML_Assessment_Report.pdf"

    comp_df = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")
    metrics = json.loads((OUTPUT_DIR / "validation_metrics.json").read_text(encoding="utf-8"))

    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, topMargin=0.65 * inch, bottomMargin=0.65 * inch)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=15, spaceAfter=8, textColor=colors.HexColor("#1B365D"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#2C5282"))
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=6)

    story = []
    story.append(Paragraph("Spotter Freight Rate Prediction Challenge", styles["Title"]))
    story.append(Paragraph("Machine Learning Engineer Assessment — Final Technical Report", h2))
    story.append(Spacer(1, 0.15 * inch))

    # Executive Summary
    story.append(Paragraph("1. Executive Summary", h1))
    ov = metrics["overall_validation_metrics"]
    story.append(Paragraph(
        f"This report presents an end-to-end machine learning solution for predicting freight <b>posted_rate</b>. "
        f"Using a strict chronological split (January–August 2025 training, September–October 2025 validation), "
        f"the selected <b>{metrics['best_model']}</b> model ({metrics['target_transform']} target) achieved "
        f"<b>RMSE = ${ov['RMSE']:,.2f}</b>, <b>MAE = ${ov['MAE']:,.2f}</b>, <b>R² = {ov['R2']:.4f}</b>, and "
        f"<b>RMSLE = {ov['RMSLE']:.4f}</b>. Final predictions were generated for all 12,000 rows in "
        f"validation.csv and all 31 dates in december-chart-inputs.csv.", body
    ))

    # Problem Statement & Datasets
    story.append(Paragraph("2. Problem Statement & Dataset Description", h1))
    story.append(Paragraph(
        "The objective is to predict spot freight <b>posted_rate</b> ($) from shipment attributes, lane geography, "
        "and market signals. Four datasets were provided: <b>train-test.csv</b> (48,000 rows, Jan–Oct 2025), "
        "<b>validation.csv</b> (12,000 rows, Nov–Dec 2025), <b>validation-predictions-template.csv</b> (12,000 IDs), "
        "and <b>december-chart-inputs.csv</b> (31 daily rows for Lexington -> Fort Wayne, Dry Van, 360 mi, 32,000 lbs).", body
    ))

    # EDA & Data Quality
    story.append(Paragraph("3. EDA Findings & Data-Quality Issues", h1))
    story.append(Paragraph(
        "• <b>Target Distribution:</b> posted_rate ranges from $57.22 to $25,533.00 (mean $2,373.98, median $2,030.76, skew 1.90).<br/>"
        "• <b>Primary Driver:</b> distance correlates strongly with posted_rate (Pearson +0.9085, Spearman +0.9760).<br/>"
        "• <b>Negative Weights:</b> 292 rows in train-test.csv and 145 rows in validation.csv had negative weight values (converted to NaN and median-imputed).<br/>"
        "• <b>Missing Values:</b> weight (0.62% train, 1.38% val) and market_index (0.78% train, 2.08% val).<br/>"
        "• <b>Distance Anomalies:</b> 12 train rows and 11 validation rows have reported distance &gt; 2.5x haversine distance.<br/>"
        "• <b>Unseen Cities:</b> 8 cities in validation.csv (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) never appear in train-test.csv.", body
    ))
    add_image_if_exists(story, OUTPUT_DIR / "visualizations" / "01_target_distribution.png", width=6.2 * inch, height=2.6 * inch)
    add_image_if_exists(story, OUTPUT_DIR / "visualizations" / "03_distance_vs_rate.png", width=5.8 * inch, height=3.2 * inch)

    # Preprocessing & Feature Engineering
    story.append(Paragraph("4. Preprocessing & Feature Engineering", h1))
    story.append(Paragraph(
        "All preprocessing was fit strictly on training data to prevent leakage. Negative weights were set to NaN; "
        "missing numeric values were median-imputed; categoricals (pickup, delivery, equipment, lane) were encoded "
        "with OrdinalEncoder(unknown_value=-1) so unseen cities map safely to -1 while geo coordinates carry spatial signal. "
        "Engineered features include <b>haversine_distance</b>, <b>lat_diff</b>, <b>lon_diff</b>, "
        "<b>distance_to_haversine_ratio</b>, <b>log_distance</b>, <b>weight_per_mile</b>, <b>is_heavy_load</b>, "
        "<b>lane</b>, and cyclical calendar encodings (<b>month_sin/cos</b>, <b>dow_sin/cos</b>). "
        "<b>load_id</b> was excluded from all features.", body
    ))

    # Model Comparison
    story.append(Paragraph("5. Chronological Validation & Model Comparison", h1))
    story.append(Paragraph(
        "Models were trained on Jan–Aug 2025 and evaluated on Sep–Oct 2025. RMSE was prioritized over MAE because "
        "large freight rate errors carry disproportionate financial impact. The gap between MAE ($130.67) and RMSE ($639.42) "
        "is driven by right-skewed high-rate outliers (up to $25,533) on long-haul lanes.", body
    ))

    table_data = [comp_df.columns.tolist()] + comp_df.values.tolist()
    t = Table(table_data, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#E6F4EA")),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.15 * inch))

    story.append(PageBreak())
    story.append(Paragraph("6. Feature Importance & Residual Analysis", h1))
    add_image_if_exists(story, OUTPUT_DIR / "feature_importance.png", width=5.8 * inch, height=3.4 * inch)
    add_image_if_exists(story, OUTPUT_DIR / "actual_vs_predicted.png", width=5.2 * inch, height=3.8 * inch)
    add_image_if_exists(story, OUTPUT_DIR / "residual_analysis.png", width=6.2 * inch, height=2.6 * inch)

    # December Predictions
    story.append(Paragraph("7. December Chart Predictions", h1))
    story.append(Paragraph(
        f"Because december-chart-inputs.csv contains only 6 input features (pickup, delivery, distance, equipment, weight, date), "
        f"a dedicated RandomForest pipeline was trained on that exact feature subset using all labeled training data. "
        f"Predicted rates for the 31 December 2025 dates range from ${dec_df['predicted_rate'].min():.2f} to "
        f"${dec_df['predicted_rate'].max():.2f} (median ${dec_df['predicted_rate'].median():.2f}).", body
    ))
    add_image_if_exists(story, chart_path, width=6.2 * inch, height=2.8 * inch)

    # Limitations & Conclusion
    story.append(Paragraph("8. Limitations & Conclusion", h1))
    story.append(Paragraph(
        "• <b>Unseen Cities:</b> 8 cities in validation.csv are unseen in training; spatial coordinates mitigate this, but city-specific effects are unavailable.<br/>"
        "• <b>Market Shift:</b> market_index shifted downward in Nov–Dec (mean 0.927 vs 1.083 in Jan–Oct).<br/>"
        "• <b>Conclusion:</b> The RandomForest pipeline provides accurate, leak-free, and reproducible freight rate predictions.", body
    ))

    # Risk Assessment
    story.append(Paragraph("9. Final Risk Assessment & Technical Audit", h1))
    story.append(Paragraph(
        "• <b>Validation Ground Truth:</b> validation.csv (Nov–Dec 2025) contains no posted_rate column. All reported accuracy metrics "
        "(RMSE $639.42, MAE $130.67, R² 0.8244) are measured strictly on the Sep–Oct 2025 chronological holdout; Nov–Dec accuracy is not verified.<br/>"
        "• <b>Unseen-City Behaviour:</b> In validation.csv, 1,447 loads involve the 8 unseen cities (mean predicted rate $2,442.80, $2.237/mi) "
        "vs. 10,553 known-city loads (mean $2,373.46, $2.196/mi). OrdinalEncoder(unknown_value=-1) and SimpleImputer(median) are applied "
        "consistently in both training and prediction, while lat/lon coordinates preserve spatial generalization.<br/>"
        "• <b>December 6-Feature Pipeline:</b> Trained strictly on the 6 base features (pickup, delivery, distance, equipment, weight, date) "
        "and their 12 derived non-geo/non-market features (18 total), using no lat/lon, market_index, quote_signal, or validation targets.<br/>"
        "• <b>Market-Index Shift:</b> validation.csv market_index (mean 0.9269, max 1.0990) is lower than train-test.csv (mean 1.0834, max 1.4678). "
        "In Sep–Oct 2025, model errors are lowest in the &lt;0.85 (MAE $96.92, RMSE $443.75) and 0.85–0.95 (MAE $86.55, RMSE $483.67) ranges.", body
    ))

    doc.build(story)
    print(f"Saved PDF report to: {pdf_path}")


def main():
    chart_path, dec_df = generate_december_chart()
    print(f"Saved December chart to: {chart_path}")
    build_pdf(chart_path, dec_df)


if __name__ == "__main__":
    main()
