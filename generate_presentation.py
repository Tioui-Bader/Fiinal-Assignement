from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.dml.color import RGBColor
import pandas as pd
import matplotlib.pyplot as plt
import os
import textwrap

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
PPTX = ROOT / 'SpaceX_Capstone_Presentation.pptx'
REPO_URL = 'https://github.com/Tioui-Bader/Fiinal-Assignement.git'

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Theme colors
NAVY = RGBColor(0x0F, 0x2C, 0x4F)
BLUE = RGBColor(0x1F, 0x77, 0xB4)
TEAL = RGBColor(0x17, 0x9C, 0x9C)
GRAY = RGBColor(0x4A, 0x4A, 0x4A)
LIGHT = RGBColor(0xF7, 0xF9, 0xFC)
RED = RGBColor(0xC4, 0x3F, 0x3F)
GREEN = RGBColor(0x2E, 0x8B, 0x57)


def add_title(slide, title, subtitle=None):
    title_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.3), Inches(12.0), Inches(0.7))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(11)
        p2.font.color.rgb = GRAY
        p2.alignment = PP_ALIGN.RIGHT


def add_footer(slide, note=''):
    box = slide.shapes.add_textbox(Inches(0.6), Inches(7.0), Inches(12.0), Inches(0.25))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = note or f'IBM Applied Data Science Capstone Project | GitHub: {REPO_URL}'
    p.font.size = Pt(9)
    p.font.color.rgb = GRAY
    p.alignment = PP_ALIGN.CENTER


def add_bullets(slide, items, left=0.8, top=1.35, width=5.4, height=4.8, font_size=19):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.size = Pt(font_size)
        p.font.color.rgb = GRAY
        p.bullet = True
        p.space_after = Pt(8)


def add_textblock(slide, text, left, top, width, height, size=18, color=GRAY, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.alignment = align
    return box


def add_image(slide, image_path, left, top, width, height):
    slide.shapes.add_picture(str(image_path), Inches(left), Inches(top), width=Inches(width), height=Inches(height))


def add_table(slide, records, left, top, width, height):
    rows = len(records) + 1
    cols = len(records[0]) if records else 1
    table = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height)).table
    table.columns[0].width = Inches(width * 0.28)
    for i in range(1, cols):
        table.columns[i].width = Inches((width * 0.72) / (cols - 1))
    headers = list(records[0].keys()) if records else []
    for i, h in enumerate(headers):
        table.cell(0, i).text = h
        for cell in table.cell(0, i).text_frame.paragraphs[0].runs:
            cell.font.bold = True
    for r_idx, row in enumerate(records, start=1):
        for c_idx, key in enumerate(headers):
            table.cell(r_idx, c_idx).text = str(row[key])
    return table

# Slide 1: Title
slide = prs.slides.add_slide(prs.slide_layouts[6])
background = slide.background.fill
background.solid()
background.fore_color.rgb = RGBColor(0xF7, 0xF9, 0xFC)
add_title(slide, 'SpaceX Falcon 9 Landing Prediction', 'IBM Applied Data Science Capstone Project')
add_textblock(slide, 'A complete data-science workflow from collection to predictive analysis', 0.8, 1.4, 7.5, 1.0, size=24, color=BLUE, bold=True)
add_textblock(slide, 'Student: Tioui Bader\nCapstone focus: first-stage landing success of Falcon 9 launches\nRepository: ' + REPO_URL, 0.8, 2.2, 6.8, 1.2, size=18, color=GRAY)
# add simple hero chart
df = pd.read_csv(DATA / 'spacex_clean.csv')
fig, ax = plt.subplots(figsize=(5.2, 3.4))
counts = df['landing_success'].dropna().value_counts().sort_index()
labels = ['Unsuccessful', 'Successful']
values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
ax.bar(labels, values, color=[RED, GREEN])
ax.set_title('Observed landing outcomes')
ax.set_ylabel('Number of launches')
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
fig.tight_layout()
fig_path = FIG / 'title_chart.png'
fig.savefig(fig_path, dpi=180, bbox_inches='tight')
plt.close(fig)
add_image(slide, fig_path, 7.8, 1.2, 4.7, 4.3)
add_footer(slide)

# Slide 2: Executive Summary
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Executive Summary', 'Key findings from the capstone workflow')
add_bullets(slide, [
    'Built a complete end-to-end workflow for SpaceX Falcon 9 launch analysis using public/raw data, cleaning, visualization, SQL, mapping, and predictive modeling.',
    'The cleaned dataset includes 262 observations with known landing outcome, with 257 successful landings and only 5 unsuccessful landings.',
    'The predictive analysis shows that Logistic Regression, KNN, and SVM are effectively tied on accuracy and F1, while the dataset is highly imbalanced and Balanced Accuracy remains near 0.50.',
    'The project demonstrates that launch-site, payload, and temporal factors are important for analysis, but the model cannot be treated as a robust classifier without more unsuccessful examples.'
], left=0.8, top=1.4, width=7.4, height=4.8, font_size=18)
add_image(slide, FIG / 'success_distribution.png', 8.5, 1.2, 4.0, 3.2)
add_footer(slide)

# Slide 3: Problem and Objective
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Introduction and Problem Statement', 'Why this project matters')
add_bullets(slide, [
    'SpaceX reusability is a major economic advantage, and successful first-stage landing is central to that strategy.',
    'The project investigates whether historical launch characteristics can reveal patterns behind landing outcomes.',
    'The target variable is landing_success, with successful first-stage landings coded as 1 and unsuccessful landings as 0.',
    'The analysis uses features such as flight number, payload mass, payload count, year, month, launch site, and orbit.'
], left=0.8, top=1.4, width=6.3, height=4.8, font_size=19)
# simple insight box
add_textblock(slide, 'Business value\n\nUnderstanding the drivers of landing success can support engineering decisions, mission planning, and launch-risk assessment.', 7.6, 1.4, 4.7, 2.5, size=18, color=BLUE, bold=True)
# add a small summary table
summary = [
    {'Metric': 'Known outcomes', 'Value': '262'},
    {'Metric': 'Successful', 'Value': '257'},
    {'Metric': 'Unsuccessful', 'Value': '5'},
]
add_table(slide, summary, 7.6, 4.2, 4.7, 1.5)
add_footer(slide)

# Slide 4: Data Collection
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Data Collection Methodology', 'Building the analysis dataset')
add_bullets(slide, [
    'Launch data was collected from the SpaceX public API and complemented by the repository’s local raw files.',
    'The raw data pipeline preserved launch identifiers, dates, launch outcome, payload information, and launchpad metadata.',
    'The collection stage produced a structured source file that became the input for cleaning and analysis.',
    'The repository contains the raw dataset in the data folder, supporting reproducibility of the workflow.'
], left=0.8, top=1.4, width=6.0, height=4.3, font_size=18)
# small data source callout
add_textblock(slide, 'Source used:\nSpaceX API / local raw files\n\nOutcome: a repeatable base dataset for downstream analysis', 7.2, 1.4, 4.8, 1.7, size=18, color=TEAL, bold=True)
# include a mini table of raw features
features = [
    {'Field': 'flight_number', 'Role': 'Identifier'},
    {'Field': 'date_utc', 'Role': 'Time basis'},
    {'Field': 'launch_success', 'Role': 'Launch outcome'},
    {'Field': 'payload_ids', 'Role': 'Payload context'},
]
add_table(slide, features, 7.2, 3.4, 4.8, 2.1)
add_footer(slide)

# Slide 5: Web Scraping Methodology
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Web Scraping Methodology', 'Extracting structured launch information')
add_bullets(slide, [
    'The scraping workflow used requests and BeautifulSoup to retrieve tabular launch content from a public source.',
    'HTML tables were parsed into pandas DataFrames and standardized for later integration with the API-derived data.',
    'This stage was important because not all launch metadata is available in a single structured source.',
    'The approach increases robustness by combining multiple data sources rather than relying on one format alone.'
], left=0.8, top=1.4, width=5.9, height=4.4, font_size=18)
add_textblock(slide, 'Why this matters\n\nWeb scraping provided a fallback path for raw launch information and helped create a richer feature set for analysis.', 6.95, 1.4, 4.9, 1.7, size=18, color=BLUE, bold=True)
# add small image placeholder from existing repo? Use chart instead
add_image(slide, FIG / 'launches_by_year.png', 7.0, 3.3, 4.7, 2.8)
add_footer(slide)

# Slide 6: Data Wrangling Methodology
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Data Wrangling Methodology', 'Preparing a usable modeling dataset')
add_bullets(slide, [
    'The wrangling pipeline normalized date columns, derived year and month, and mapped launch-site and orbit fields into consistent feature names.',
    'Payload count and payload mass were parsed from the raw payload fields and stored as numeric or count features.',
    'Landing success was derived from the booster-core information where available, and rows without a usable date were removed.',
    'The cleaned dataset was exported as data/spacex_clean.csv for visualization and modeling.'
], left=0.8, top=1.4, width=6.0, height=4.4, font_size=18)
add_textblock(slide, 'Resulting features\nflight_number, payload_mass, payload_count, year, month, launch_site, orbit, landing_success', 7.3, 1.4, 4.8, 1.6, size=18, color=TEAL, bold=True)
add_image(slide, FIG / 'success_distribution.png', 7.4, 3.2, 4.6, 2.8)
add_footer(slide)

# Slide 7: EDA methodology
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'EDA and Data Visualization Methodology', 'Exploratory analysis workflow')
add_bullets(slide, [
    'Exploratory analysis was performed with pandas and matplotlib to inspect launch frequency, value distributions, and the relationship between launch characteristics and outcomes.',
    'The visualization workflow produced charts for yearly launch activity and the distribution of landing outcomes.',
    'These plots provided a first layer of insight before moving to SQL and predictive modeling.',
    'The main goal was to identify patterns that could be translated into meaningful features for the classifier.'
], left=0.8, top=1.4, width=6.0, height=4.4, font_size=18)
add_textblock(slide, 'Key outputs\n• Launches by year\n• Landing success distribution\n• Launch-site and orbit frequency summaries', 7.3, 1.4, 4.7, 1.7, size=18, color=BLUE, bold=True)
add_image(slide, FIG / 'launches_by_year.png', 7.35, 3.3, 4.6, 2.8)
add_footer(slide)

# Slide 8: EDA visualization results
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'EDA Visualization Results', 'Actual charts from the repository')
add_image(slide, FIG / 'launches_by_year.png', 0.8, 1.3, 5.9, 3.6)
add_image(slide, FIG / 'success_distribution.png', 6.95, 1.3, 5.4, 3.6)
add_textblock(slide, 'Interpretation\nThe launch activity is concentrated in recent years, and the landing outcome distribution is strongly skewed toward successful outcomes. This imbalance is essential for interpreting the model results.', 0.8, 5.25, 12.0, 1.1, size=16, color=GRAY)
add_footer(slide)

# Slide 9: EDA with SQL methodology/results
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'EDA with SQL', 'Methodology and actual results')
add_bullets(slide, [
    'The SQL workflow loaded the cleaned dataset into a SQLite database and queried launch counts by year and landing outcome.',
    'The analysis confirms that the dataset is dominated by successful landings, which is a key limitation for supervised classification.',
    'The SQL outputs are stored in the data folder as csv exports generated by the project scripts.'
], left=0.8, top=1.35, width=6.1, height=3.5, font_size=18)
# actual results summary from sql outputs
sql_summary = [
    {'Query': 'Total launches', 'Result': '277 rows in source dataset'},
    {'Query': 'Known landing outcomes', 'Result': '262'},
    {'Query': 'Successful', 'Result': '257'},
    {'Query': 'Unsuccessful', 'Result': '5'},
]
add_table(slide, sql_summary, 7.35, 1.35, 4.95, 2.0)
add_textblock(slide, 'SQL takeaway\nThe class distribution is highly imbalanced. This affects evaluation metrics and means that accuracy and F1 can appear excellent even when the model struggles with the minority class.', 0.8, 5.0, 12.0, 1.0, size=16, color=GRAY)
add_footer(slide)

# Slide 10: Folium map
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Folium Interactive Map', 'Launch-site geography and mission context')
add_image(slide, FIG / 'folium_map_screenshot.png', 0.8, 1.3, 7.2, 4.9)
add_textblock(slide, 'Interpretation\nThe folium map highlights the geographic concentration of SpaceX launch sites and helps contextualize the analysis by showing where launch activity occurs. The map is a supporting visual for understanding launch-site-related patterns.', 8.2, 1.7, 4.3, 3.0, size=17, color=GRAY)
add_footer(slide)

# Slide 11: Dash methodology/results
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Plotly Dash Dashboard', 'Interactive analytics results')
add_image(slide, FIG / 'dashboard_screenshot.png', 0.8, 1.3, 6.2, 4.6)
add_textblock(slide, 'Methodology\nA Dash application was implemented in the dashboard folder using Plotly graphs to expose launch success distribution and yearly launch activity interactively.\n\nResult\nThe dashboard provides a quick exploratory interface for stakeholders and supports the narrative of the capstone presentation.', 7.25, 1.6, 4.9, 3.2, size=17, color=GRAY)
add_footer(slide)

# Slide 12: Predictive methodology
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Predictive Analysis Methodology', 'Model building and evaluation')
add_bullets(slide, [
    'The target variable was landing_success, and the feature set included flight number, payload mass, payload count, year, month, launch site, and orbit.',
    'The data was split into training and test sets, and four classifiers were evaluated: Logistic Regression, Decision Tree, KNN, and SVM.',
    'A preprocessing pipeline handled numerical scaling and categorical encoding, and model performance was compared using accuracy, precision, recall, F1, balanced accuracy, and ROC-AUC.',
    'The training and test distributions were checked carefully because the class imbalance makes standard metrics potentially misleading.'
], left=0.8, top=1.35, width=6.1, height=4.7, font_size=18)
add_textblock(slide, 'Evaluation note\nThe dataset is highly imbalanced: 257 successful vs 5 unsuccessful landings. Accuracy and F1 are therefore not sufficient on their own, and Balanced Accuracy should be interpreted with caution.', 7.35, 1.4, 4.8, 2.4, size=17, color=RED, bold=True)
add_footer(slide)

# Slide 13: Model comparison
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Predictive Analysis Model Comparison', 'Cross-validated results')
comparison = [
    {'Model': 'Logistic Regression', 'Accuracy': '98.09%', 'Precision': '98.09%', 'Recall': '100.00%', 'F1': '99.04%', 'Balanced Acc.': '50.00%', 'ROC-AUC': '78.58%'},
    {'Model': 'Decision Tree', 'Accuracy': '95.81%', 'Precision': '98.05%', 'Recall': '97.67%', 'F1': '97.85%', 'Balanced Acc.': '48.83%', 'ROC-AUC': '48.83%'},
    {'Model': 'KNN', 'Accuracy': '98.09%', 'Precision': '98.09%', 'Recall': '100.00%', 'F1': '99.04%', 'Balanced Acc.': '50.00%', 'ROC-AUC': '56.30%'},
    {'Model': 'SVM', 'Accuracy': '98.09%', 'Precision': '98.09%', 'Recall': '100.00%', 'F1': '99.04%', 'Balanced Acc.': '50.00%', 'ROC-AUC': '43.92%'},
]
add_table(slide, comparison, 0.8, 1.4, 12.0, 2.6)
add_textblock(slide, 'Interpretation\nLogistic Regression, KNN, and SVM are effectively tied on accuracy and F1 in this small and imbalanced test setting. The best model selected by the procedure was Logistic Regression, but the evaluation should not be read as proof of strong separability between successful and unsuccessful landings.', 0.8, 4.35, 12.0, 1.3, size=17, color=GRAY)
add_footer(slide)

# Slide 14: Best model + confusion matrix
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Best Model and Confusion Matrix', 'Hold-out evaluation result')
add_textblock(slide, 'Selected model: Logistic Regression\n\nWhy it was selected: the evaluation procedure favored it, although Logistic Regression, KNN, and SVM are effectively tied on the reported metrics.\n\nHold-out confusion matrix: TN = 0, FP = 1, FN = 0, TP = 52', 0.8, 1.35, 5.8, 2.6, size=19, color=GRAY)
add_image(slide, FIG / 'best_model_confusion_matrix.png', 6.95, 1.35, 5.3, 4.3)
add_textblock(slide, 'Important limitation\nThe confusion matrix confirms that the model did not identify the single unsuccessful landing example in the hold-out set. Because the minority class is so rare, this is an expected weakness of the dataset and not a sign of a robust classifier.', 0.8, 4.2, 5.6, 1.8, size=15, color=RED, bold=True)
add_footer(slide)

# Slide 15: Conclusion
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_title(slide, 'Conclusion', 'What the project shows')
add_bullets(slide, [
    'The analysis shows that launch-site, payload, and time-related factors are meaningful for understanding Falcon 9 landing outcomes.',
    'The predictive-model results suggest that Logistic Regression is a reasonable baseline model, but the results are not strong evidence of a highly reliable classifier because of the severe class imbalance.',
    'The main limitation is the scarcity of unsuccessful landings: only 5 examples are available in the labeled dataset, which weakens the model’s ability to learn the minority class.',
    'A stronger model should be built after collecting more unsuccessful landing observations and expanding the dataset with additional historical launches.'
], left=0.8, top=1.35, width=11.2, height=4.7, font_size=19)
add_textblock(slide, 'Final recommendation\nGather more unsuccessful landing cases and re-train the model on a larger and more balanced dataset before drawing operational conclusions.', 0.8, 6.2, 11.2, 0.75, size=17, color=BLUE, bold=True)
add_footer(slide, f'IBM Applied Data Science Capstone Project | GitHub: {REPO_URL}')

prs.save(PPTX)
print(f'Created: {PPTX}')
PY