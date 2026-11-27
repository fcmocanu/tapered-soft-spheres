# Build the Fortran kernels as a Python extension (f2py) and, optionally, the original
# programs in legacy/ (for regression tests only).
PY      ?= python3
FOPT    ?= -O3
OMP     ?= -fopenmp
ROUTINES = times_count times_fill qvec_count qvec_fill remove_com fs_self msd_self

all: ext

ext: _dyncore.f90
	$(PY) -m numpy.f2py -c _dyncore.f90 -m _dyncore --f2cmap .f2py_f2cmap \
	    --opt="$(FOPT)" --f90flags="$(OMP)" -lgomp only: $(ROUTINES) :

legacy:
	mkdir -p legacy/build
	cd legacy/build && gfortran -O2 ../createtimes.f90 -o times && \
	    gfortran -O2 ../computefs.f90 -o isf && gfortran -O2 ../msd.f90 -o msd

clean:
	rm -rf _dyncore*.so legacy/build *.mod __pycache__
.PHONY: all ext legacy clean
