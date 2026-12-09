"""Fill the poster template with the generated modelling-table rows.
Usage: python -I build_poster.py template.tex rows.tex out.tex"""
import sys
from pathlib import Path

t, rows, out = (Path(a) for a in sys.argv[1:4])
Path(out).write_text(t.read_text().replace("%%MODEL_ROWS%%\n", rows.read_text()))
print("wrote", out)
