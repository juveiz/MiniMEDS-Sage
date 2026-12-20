# miniMEDS in SageMath: Project Report

LaTeX source of the report for the DM8113 specialization project
*miniMEDS in Python: A High-Level Reference Implementation of a Post-Quantum
GMW Signature Scheme from Isometry Hints* (Juan Velasco Izquierdo, IMADA, SDU;
supervisor: Ruben Niederhagen). The implementation described in the report
is in the parent folder (`miniMeds-Sage`).

## Structure

| Path | Content |
|------|---------|
| `main.tex` | Main file; includes front matter, chapters and appendix |
| `Setup/Statics.tex` | Title, subtitle, author, student number, date, department |
| `Setup/Preamble.tex`, `Setup/Settings.tex` | Packages, fonts, colours, page styles |
| `Frontmatter/` | Front page, copyright, abstract |
| `Chapters/` | `01_Introduction`, `02_ProblemDescription`, `03_Literature`, `04_Implementation`, `05_Evaluation` (includes *How to Test* and *Discussion*) |
| `Backmatter/` | Appendices and back page |
| `bibliography.bib` | References (biblatex/biber) |
| `Pictures/` | SDU logos and cover photo |

`Chapters/TemplateDemo/` contains the demo chapters of the original template
and is not part of the report.

## Compilation

The report is built with `xelatex` (and `biber` for the bibliography). The
recommended way is `latexmk`, which runs everything as many times as needed:

```
make          # latexmk -xelatex main.tex
make clean    # remove auxiliary files
make distclean
```

`.latexmkrc` sets the output name, so the result is
`miniMeds_python-Juan_Velasco.pdf`. Build files and the PDF are ignored by git
(`.gitignore`).

## Template acknowledgement

This report uses the SDU IMADA thesis template. The template was adapted for
SDU in 2024 by Marco Chiarandini from a [DTU template](https://latex.dtu.dk/),
whose maintainer was no longer reachable. It is distributed under the licence
in `LICENSE`.
