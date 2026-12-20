
# SDU IMADA Thesis Template

This is a possible template for a Master Thesis at IMADA, SDU. The template has
been adapted from a [DTU template](https://latex.dtu.dk/) for use at SDU. 

# How do I change the information in the template?

Setup/Statics.tex

# Compilation

The template uses `xelatex` to build mostly because of the advantage that
xelatex brings in handling fonts.
```
xelatex main.tex
```

The best way to compile is using `latexmk` (latex make), which ensures the whole
document is build at once without having to relaunch compilations:
```
latexmk -xelatex main.tex
```

If you wish to use the pdflatex compiler, sans-serif Helvetica can be used as a
replacement for Arial. In this way you will be able to use the microtype
package. You should make the changes proposed in `Set/Settings.tex`.
