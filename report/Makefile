.PHONY: all pdf watch clean distclean

all: pdf

pdf:
	latexmk -xelatex -interaction=nonstopmode main.tex

watch:
	latexmk -xelatex -pvc main.tex

clean:
	latexmk -c

distclean:
	latexmk -C
