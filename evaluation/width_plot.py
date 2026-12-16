"""Generate the shared-scale TikZ width ablation from audited validation rows."""
import csv
from pathlib import Path

SERIES = (
    ('equizipit',           'EquiZipIt!',                  'overviewViolet', 'densely dotted', '.9', 'circle', False),
    ('equizipit_fit',       'EquiZipIt! + fit',            'overviewViolet', 'solid',          '1.0','circle', True),
    ('equiv_align_avg',     'Equiv. alignment + avg.',     'widthBlue',      'solid',          '.72','square', True),
    ('zipit_project',       'ZipIt! + projection',         'widthClay',      'densely dashed', '.82','diamond',False),
    ('zipit_fit_project',   'ZipIt! + fit + projection',   'widthClay',      'solid',          '.82','diamond',True),
    ('ensemble',            'Unmerged pair',               'widthSlate',     'dash dot',       '.68','square', False),
)
PANELS = (
    ('cifar10', r'(a) CIFAR-10 $C_4$', 1.18, 6.78, range(20, 26), 25),
    ('pathmnist', r'(b) PathMNIST $D_4$', 7.64, 13.42, range(10, 18), 15),
)
Y0, Y1 = 1.29, 5.84


def y(value):
    return Y0 + (Y1 - Y0) * value / 100


def num(value):
    return f'{value:.3f}'


def coord(x, y_coord):
    return f'({num(x)},{num(y_coord)})'


def glyph(x, vertical, shape, color, filled):
    style = f'draw={color},fill={color if filled else "widthCanvas"},line width=.58pt'
    point = coord(x, vertical)
    if shape == 'circle':
        return rf'\draw[{style}] {point} circle (1.45pt);'
    r = .049 if shape == 'diamond' else .043
    corners = ([(x,vertical+r),(x+r,vertical),(x,vertical-r),(x-r,vertical)]
               if shape == 'diamond' else
               [(x-r,vertical-r),(x+r,vertical-r),(x+r,vertical+r),(x-r,vertical+r)])
    return rf'\draw[{style}] ' + ' -- '.join(coord(*corner) for corner in corners) + ' -- cycle;'


def build(summary, output):
    with summary.open(newline="") as file:
        index = {(row["dataset"], int(row["first_stage_fields"]), row["method"]): row
                 for row in csv.DictReader(file) if row["metric"] == "joint_accuracy"}
    lines = [r'''
\begin{figure}[htbp]
\centering
\begingroup
\definecolor{widthPaper}{HTML}{F7F4EC}
\definecolor{widthCanvas}{HTML}{FFFEFB}
\definecolor{widthInk}{HTML}{302B27}
\definecolor{widthRule}{HTML}{DDD5C7}
\definecolor{widthBlue}{HTML}{376784}
\definecolor{widthClay}{HTML}{9C5239}
\definecolor{widthSlate}{HTML}{526A36}
\resizebox{\linewidth}{!}{%
\begin{tikzpicture}[x=1cm,y=1cm,font=\fontsize{8}{9}\selectfont,text=widthInk,
    line cap=round,line join=round]
\draw[draw=widthInk,fill=widthPaper,rounded corners=5pt,line width=.55pt]
    (0,-.40) rectangle (13.94,6.70);
\node[rotate=90,font=\fontsize{8.5}{10}\selectfont] at (.40,3.55)
    {\textit{Joint validation accuracy (\%)}};
'''.strip()]
    for dataset, title, left, right, widths, chosen in PANELS:
        step = (right - left) / len(widths)
        center = {w: left + (i + .5) * step for i, w in enumerate(widths)}
        lines.append(rf'\fill[widthCanvas] {coord(left,Y0)} rectangle {coord(right,Y1)};')
        lines.append(rf'\fill[theoremlavenderlight] {coord(center[chosen]-.45*step,Y0)} rectangle {coord(center[chosen]+.45*step,Y1)};')
        for tick in range(0, 101, 20):
            lines.append(rf'\draw[widthRule,line width=.43pt] {coord(left,y(tick))} -- {coord(right,y(tick))};')
            if dataset == 'cifar10':
                lines.append(rf'\node[anchor=east,inner sep=0pt] at {coord(left-.115,y(tick))} {{{tick}}};')
        lines.append(rf'\draw[widthInk!65,line width=.54pt] {coord(left,Y0)} rectangle {coord(right,Y1)};')
        lines.append(rf'\node[font=\fontsize{{9.5}}{{11}}\selectfont\bfseries] at {coord((left+right)/2,6.28)} {{{title}}};')
        for width, x in center.items():
            label = rf'\textbf{{{width}}}' if width == chosen else str(width)
            lines.append(rf'\node at {coord(x,1.08)} {{{label}}};')
        # Separate overlapping whiskers without moving a point into another width.
        for method_id in (5, 2, 3, 4, 0, 1):
            method, _, color, stroke, weight, shape, filled = SERIES[method_id]
            plotted = []
            for width in widths:
                row = index[dataset, width, method]
                x = center[width] + (method_id-2.5)*.021
                avg, sd = (100 * float(row[key]) for key in ('mean', 'sample_sd'))
                low, high = map(y, (max(0,avg-sd), min(100,avg+sd)))
                lines.append(rf'\draw[{color}!70,line width=.48pt] '
                             f'{coord(x-.031,low)} -- {coord(x+.031,low)} '
                             f'{coord(x,low)} -- {coord(x,high)} '
                             f'{coord(x-.031,high)} -- {coord(x+.031,high)};')
                plotted.append((x,y(avg)))
            if len(plotted) > 1:
                lines.append(rf'\draw[{color},{stroke},line width={weight}pt] '
                             + ' -- '.join(coord(*point) for point in plotted) + ';')
            lines.extend(glyph(*point, shape, color, filled) for point in plotted)
    lines.append(r'\node[font=\fontsize{8.5}{10}\selectfont] at (7.2,.73) {Regular fields in the first stage};')
    for i, (_, label, color, stroke, weight, shape, filled) in enumerate(SERIES):
        x, vertical = (1.03,5.58,9.96)[i % 3], (.25,-.13)[i // 3]
        lines.append(rf'\draw[{color},{stroke},line width={weight}pt] {coord(x,vertical)} -- {coord(x+.57,vertical)};')
        lines.append(glyph(x+.285, vertical, shape, color, filled))
        lines.append(rf'\node[anchor=west,inner sep=0pt] at {coord(x+.68,vertical)} {{{label}}};')
    lines += [r'\end{tikzpicture}%', r'}', r'\endgroup',
              r'\caption{\textbf{Specialist width and joint accuracy.} Full-sharing validation results at one specialist width. Points and whiskers show the mean and sample standard deviation over source pairs. Violet bands mark the paper widths, which use five pairs. Other widths use three pairs.']
    lines.extend([r'}', r'\label{fig:planar-width-ablation}', r'\end{figure}', ''])
    output.write_text("\n".join(lines))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.summary, args.output)
