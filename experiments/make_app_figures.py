"""Light-theme copies of the measured figures for the web app (figures/dark/).
Re-uses make_figures.py with a dark palette; numbers are identical."""
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_figures.py")).read()
src = src[:src.index("# Summary table")]
for a, b in [('FIG = os.path.join(ROOT, "figures")', 'FIG = os.path.join(ROOT, "figures", "app")'),
             ('FIG = os.path.join(ROOT, "ppt2", "figures")', 'FIG = os.path.join(ROOT, "figures", "app")'),
             ('"#0B2A5B", "#1F4E9E", "#8FB3E8", "#6B7280"', '"#16181A", "#2F5D3A", "#C5D0BC", "#6E6B64"'),
             ('#C9D3E3', '#E2DED3'), ('facecolor="white"', 'facecolor="#FFFFFF"'),
             ('["#FFFFFF", BLUE]', '["#FFFFFF", BLUE]'), ('color="white" if', 'color="white" if'),
             ('"axes.spines.top": False', '"axes.spines.top": False, "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "legend.labelcolor": "#16181A", "text.color": "#16181A"')]:
    src = src.replace(a, b)
exec(compile(src, "make_figures_dark", "exec"))
print("app figures ->", FIG)
