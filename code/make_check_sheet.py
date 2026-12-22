"""Make a blank check sheet: a fixed random 100 papers (seed 20261221) with the DeepSeek
extraction beside each abstract, and blank columns for a reader's verdicts.
Output: results/literature/check_sample.xlsx (and .csv with the same rows).
Run with: python -I -X utf8 code/make_check_sheet.py
"""
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[1]
LIT = ROOT / "results" / "literature"
SEED, N = 20261221, 100


def main():
    c = pd.read_csv(LIT / "census.csv", dtype=str)
    c = c[c.review_flag == "0"]
    ext = pd.DataFrame([json.loads(l) for l in open(LIT / "llm_extraction.jsonl", encoding="utf-8")], dtype=str)
    c = c.merge(ext, on=["dataset", "pmid"], how="inner")
    c = c.sample(frac=1, random_state=SEED).drop_duplicates("pmid")
    s = c.head(N).reset_index(drop=True)
    s.insert(0, "no", range(1, len(s) + 1))
    s["link"] = "https://pubmed.ncbi.nlm.nih.gov/" + s.pmid + "/"
    cols = ["no", "pmid", "link", "dataset", "year", "title", "abstract", "uses_dataset", "test_accuracy_pct",
            "evidence", "split_level", "external_test"]
    fill = ["right dataset (y/n)", "accuracy right (y/n)", "correct accuracy if wrong", "split level right (y/n)",
            "external test right (y/n)", "notes"]
    s = s[cols]
    for f in fill:
        s[f] = ""
    s.to_csv(LIT / "check_sample.csv", index=False, encoding="utf-8-sig")

    wb = Workbook()
    wb.properties.creator = wb.properties.lastModifiedBy = "Lokesh Reddy"
    ws = wb.active
    ws.title = "check"
    head = Font(name="Calibri", size=11, bold=True)
    body = Font(name="Calibri", size=11)
    blue = PatternFill("solid", fgColor="DDEBF7")
    ws.append(list(s.columns))
    for cell in ws[1]:
        cell.font, cell.fill = head, blue
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for row in s.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and pd.isna(v)) or v in ("None", "nan") else v for v in row])
    widths = {"A": 5, "B": 10, "C": 14, "D": 16, "E": 6, "F": 40, "G": 90, "H": 9, "I": 10, "J": 40, "K": 14, "L": 9,
              "M": 12, "N": 12, "O": 14, "P": 12, "Q": 12, "R": 30}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for r in ws.iter_rows(min_row=2):
        for cell in r:
            cell.font = body
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r[0].row].height = 150
    ws.freeze_panes = "C2"
    how = wb.create_sheet("how to check")
    for line in [
        "for each row, read the abstract (column G) and fill columns M to R",
        "right dataset: does the study really train or test on the dataset in column D? y or n",
        "accuracy right: is column I the main TEST accuracy for that dataset (not training, not another dataset)? y or n",
        "if n, put the right number in 'correct accuracy if wrong' (blank if the abstract gives none)",
        "split level right / external test right: do columns K and L match what the abstract says? y or n",
        "about 1 to 2 minutes per row",
    ]:
        how.append([line])
    how.column_dimensions["A"].width = 110
    for r in how.iter_rows():
        r[0].font = body
    wb.save(LIT / "check_sample.xlsx")
    print("rows", len(s), "->", LIT / "check_sample.xlsx")


if __name__ == "__main__":
    main()
