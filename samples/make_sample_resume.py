"""Build a fictional sample resume as a one-page PDF (no dependencies) plus a .txt copy.

usage: python samples/make_sample_resume.py samples
"""

import sys
import textwrap
from pathlib import Path

NAME_LINE = "Jordan Rivera | Data Engineer"
CONTACT = "San Jose, CA  ·  jordan.rivera@example.com  ·  (555) 010-0142  ·  Sample resume (fictional person)"

SECTIONS = [
    ("SUMMARY", [
        ("p", "Data analyst with 3+ years of experience building SQL and Python ETL scripts, data models, and "
              "dashboards in a healthcare analytics team. Moving into data engineering: I want to own reliable "
              "batch and streaming pipelines on the cloud."),
    ]),
    ("SKILLS", [
        ("kv", "Languages", "Python, SQL, Bash"),
        ("kv", "Data", "pandas, NumPy, PostgreSQL, ETL, data modeling, Tableau, Power BI, Microsoft Excel, statistics"),
        ("kv", "Cloud & tools", "AWS (Amazon S3, AWS Lambda), Docker, Git, Jupyter, REST APIs"),
    ]),
    ("EXPERIENCE", [
        ("role", "Data Analyst, Brightline Health Analytics  —  San Jose, CA", "06/2023 to Present"),
        ("b", "Built Python and SQL ETL scripts that load about 1M claims records a day into PostgreSQL, with data "
              "quality checks that cut reporting errors by 30%."),
        ("b", "Designed a dimensional data model and Tableau dashboards used weekly by 40 operations managers."),
        ("b", "Automated monthly reporting with AWS Lambda and Amazon S3, saving about 10 hours of manual work a week."),
        ("b", "Containerized analysis jobs with Docker and introduced Git-based code reviews for the team."),
        ("role", "Business Intelligence Intern, Orchard Retail Group  —  Fremont, CA", "2022 - 2023"),
        ("b", "Built Power BI dashboards and SQL queries for store sales; analyzed A/B tests for email campaigns."),
        ("b", "Maintained Microsoft Excel forecasting models and documented data definitions for the BI team."),
    ]),
    ("PROJECTS", [
        ("role", "NYC Taxi Trips Pipeline (course project)", "2025"),
        ("b", "End-to-end batch pipeline in Python and pandas loading public trip data into PostgreSQL, with a "
              "Jupyter analysis and a Tableau dashboard of demand by hour and borough."),
    ]),
    ("EDUCATION", [
        ("role", "M.S. Computer Engineering, San José State University", "Expected 2027"),
        ("role", "B.S. Statistics, University of California, Davis", "2022"),
    ]),
    ("CERTIFICATIONS", [
        ("p", "AWS Certified Cloud Practitioner (2024)"),
    ]),
]

# ---------------------------------------------------------------- minimal PDF writer
PAGE_W, PAGE_H, MARGIN = 612, 792, 54
WRAP_CHARS = 98  # ~Helvetica 10pt across 504pt


def _esc(text: str) -> bytes:
    raw = text.encode("cp1252")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


class Page:
    def __init__(self):
        self.ops, self.y = [], PAGE_H - MARGIN

    def text(self, s, x, size=10, bold=False, right=False):
        font = b"/F2" if bold else b"/F1"
        if right:  # approximate right alignment from Helvetica's average glyph width
            x = PAGE_W - MARGIN - len(s) * size * 0.5
        self.ops.append(b"BT " + font + b" %.1f Tf 1 0 0 1 %.1f %.1f Tm (" % (size, x, self.y) + _esc(s) + b") Tj ET")

    def rule(self):
        self.ops.append(b"0.75 0.79 0.84 RG 0.6 w %d %.1f m %d %.1f l S 0 0 0 RG" % (MARGIN, self.y, PAGE_W - MARGIN, self.y))

    def down(self, pts):
        self.y -= pts


def build_pdf(path: Path):
    pg = Page()
    pg.text(NAME_LINE, MARGIN, size=20, bold=True); pg.down(18)
    pg.text(CONTACT, MARGIN, size=9); pg.down(22)
    for heading, items in SECTIONS:
        pg.text(heading, MARGIN, size=11, bold=True); pg.down(5)
        pg.rule(); pg.down(14)
        for item in items:
            kind = item[0]
            if kind == "p":
                for line in textwrap.wrap(item[1], WRAP_CHARS):
                    pg.text(line, MARGIN); pg.down(13)
            elif kind == "kv":
                pg.text(item[1] + ":", MARGIN, bold=True)
                for i, line in enumerate(textwrap.wrap(item[2], WRAP_CHARS - 16)):
                    pg.text(line, MARGIN + 84); pg.down(13)
            elif kind == "role":
                pg.text(item[1], MARGIN, bold=True)
                pg.text(item[2], 0, size=9.5, right=True); pg.down(14)
            elif kind == "b":
                for i, line in enumerate(textwrap.wrap(item[1], WRAP_CHARS - 4)):
                    pg.text(("•  " if i == 0 else "    ") + line, MARGIN + 8); pg.down(13)
        pg.down(8)
    if pg.y < MARGIN:
        raise SystemExit(f"content overflows the page (y={pg.y:.0f})")

    stream = b"\n".join(pg.ops)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> "
        b"/Contents 4 0 R >>" % (PAGE_W, PAGE_H),
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        b"<< /Title (Sample resume - Jordan Rivera \\(fictional\\)) /Producer (SkillPath sample generator) >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info 7 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    path.write_bytes(bytes(out))


def build_txt(path: Path):
    lines = [NAME_LINE, CONTACT, ""]
    for heading, items in SECTIONS:
        lines.append(heading)
        for item in items:
            if item[0] == "p":
                lines += textwrap.wrap(item[1], 100)
            elif item[0] == "kv":
                lines.append(f"{item[1]}: {item[2]}")
            elif item[0] == "role":
                lines.append(f"{item[1]}    {item[2]}")
            else:
                lines.append("- " + item[1])
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    build_pdf(out_dir / "sample_resume_jordan_rivera.pdf")
    build_txt(out_dir / "sample_resume_jordan_rivera.txt")
    print("wrote", *sorted(p.name for p in out_dir.glob("sample_resume_jordan_rivera.*")))
