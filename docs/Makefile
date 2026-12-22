# Build the spaGFM documentation.
#
#   make html       build the site into _build/html
#   make serve      build, then serve it at http://localhost:8000
#   make clean      remove build output and generated pages

SPHINXBUILD ?= sphinx-build
BUILDDIR    ?= _build

.PHONY: html serve clean

html:
	$(SPHINXBUILD) -b html . $(BUILDDIR)/html

serve: html
	python -m http.server 8000 --directory $(BUILDDIR)/html

clean:
	rm -rf $(BUILDDIR) api/generated tutorials/notebooks _static/img/model.png
