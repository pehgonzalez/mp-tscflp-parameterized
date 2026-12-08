# Few Depots Are Not Enough: The Parameterized Complexity of Two-Stage Capacitated Facility Location

This repository accompanies the paper of the same title by Rafael Schneider and Pedro Henrique González (Federal University of Rio de Janeiro), which has been submitted for publication. The results of the paper are mathematical and are established by the proofs in the manuscript, so the repository holds no code that checks proofs or reductions. It contains the implementation of the one algorithm that the paper runs, the forest dynamic program of Theorem 5 for the single-product two-stage problem with few depots and few factory and customer cost profiles, together with the instances, raw results and scripts behind every number of Section 6, the script that computes the structural counts of the benchmark of Mauri et al. (2021) quoted there, and the LaTeX sources of the manuscript.

## Contents

```
paper/      LaTeX sources of the manuscript (main.tex, sections/, tables/, figures/, references.bib),
            the Elsevier CAS class files needed to compile it, highlights.txt and the compiled main.pdf
code/       mp_forest_dp.cpp           forest dynamic program of Theorem 5 (C++20, single file)
            Makefile, CMakeLists.txt   build files
            mptlib.py                  PSC reader and writer, instance generators, enumeration with HiGHS LPs
            generate_instances.py      regenerates the instance files and checks their MD5
            run_timing.py              timing campaign of Table 4 (forest program and HiGHS reference)
            validate_tiny.py           comparison with exhaustive enumeration on 120 tiny instances
            edge_cases.py              comparison with three exact references on 1500 degenerate instances
            make_report.py             builds results/REPORT.md from the recorded data
            compute_profile_counts.py  structural counts of PSC instances (used for the Mauri et al. benchmark)
data/       instances/timing/          the 75 timed instances of Table 4, with MD5SUMS
            instances/tiny/            the 120 tiny validation instances, with MD5SUMS
            instances/edge/            the 1500 degenerate validation instances, with MD5SUMS
            results_forest.csv         forest program on the 75 timed instances, one row per instance
            results_highs.csv          HiGHS reference on the same instances
            validate_tiny.csv          tiny instances, forest program against two enumerations
            edge_cases.csv             degenerate instances, forest program against three references
            mauri/BENCHMARK_MANIFEST.md5   MD5 checksums of the 100 benchmark files of Mauri et al.
results/    REPORT.md                  every number of Section 6, computed from data/ by code/make_report.py
```

## Requirements

The recorded runs used the following software, as logged with the results.

* The forest program was compiled by g++ 13.3.0 with `-O2 -std=c++20` and the resulting binary has MD5 `103cd542e37b5b6c02f7c55ede406eaa`. The source includes `<bits/stdc++.h>`, so it needs GCC or a compiler that provides that header.
* The reference solver of the timing campaign was HiGHS 1.12.0 through its Python interface highspy 1.12.0.
* The validation scripts call HiGHS through `scipy.optimize.linprog` and `scipy.optimize.milp` and also need NumPy, and `make_report.py` needs pandas. The versions of Python, NumPy, SciPy and pandas of the recorded runs were not logged. The smoke test of this release ran with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5 and highspy 1.12.0.

The timed runs were made one at a time on a Linux machine with an Intel(R) Xeon(R) Processor @ 2.30GHz, 2 vCPU with 1 thread per core, and 7.8 GB of memory.

## Building

```
make -C code                 # writes code/build/mp_forest_dp
```

or, with CMake,

```
cmake -S code -B code/build && cmake --build code/build
```

Both builds use `-O2 -std=c++20` and, with g++ 13.3.0, reproduce the binary MD5 given above. The program reads one instance in PSC format and an optional time limit in seconds,

```
code/build/mp_forest_dp data/instances/timing/J2_r2_I20_K20_s1.psc 300
```

and prints one line `status,optimum,r_I,r_K,D,mode_vectors_run,max_nodes,seconds`. The status is `ok` or `timeout`, and the optimum is `inf` for an infeasible instance. A negative unit cost in the file marks an absent arc, which only the degenerate validation instances use. With the environment variable `MPDP_TRACE` set, the value of every mode vector is printed to standard error.

## Instances

All scripts locate the repository from their own path, so they can be run from any directory. The commands below are given from the repository root.

The PSC format is a list of whitespace-separated integers, namely the header `|I| |J| |K| |L|`, then `|K|` demands, `|I|` lines `b_i f_i`, the `|I| x |J|` unit costs `c`, `|J|` lines `p_j g_j` and the `|J| x |K|` unit costs `d`. All instances here have `|L| = 1`.

The 75 timed instances are produced by `gen_profiles(J, r, n_I, n_K, s)` in `code/mptlib.py`, which draws all data from one Python Mersenne Twister `random.Random(seed)` with

```
seed = 10^6 * |J| + 10^4 * r + 10 * s + 7 * |I| + 13 * |K|,
```

where `r = r_I = r_K` is the number of distinct factory cost rows and of distinct customer cost columns, `|I| = |K|`, and `s` in {1, 2, 3} indexes the three instances of a configuration. The configurations are `|I| = 60` with `|J|` in {2, 3, 4} and `r` in {2, 3, 4, 5}, `|I| = 20` with `|J|` in {2, 3, 4} and `r` in {2, 3, 4}, and `|J| = r = 3` with `|I|` in {40, 80, 160, 320}. Section 4 of `results/REPORT.md` lists the calls of the generator in order. The 120 tiny instances use `gen_tiny(t)` for `t = 0, ..., 119` in the same module, and the 1500 degenerate instances use 15 classes of 100 instances in `code/edge_cases.py`, instance `t` of class number `c` being drawn from `random.Random(90000 + 1000 c + t)`.

```
python3 code/generate_instances.py all                  # rewrites data/instances/ and checks every MD5
python3 code/generate_instances.py timing --out /tmp/x  # writes elsewhere and checks against data/instances/
```

Every file in `data/instances/` is reproduced byte for byte by the generator.

## Reproducing Section 6

The recorded data in `data/` give every number of Section 6 without running anything,

```
python3 code/make_report.py          # writes results/REPORT.md
```

which computes Table 4, the ratios quoted in the text, the range of the total demand, the peak memory of the program and the agreement counts.

To rerun the computations, build the program first and then use

```
python3 code/run_timing.py                       # all 75 timed instances, results in runs/
python3 code/run_timing.py --only J4_r5_I60_K60_s1
python3 code/validate_tiny.py                    # rewrites data/validate_tiny.csv
python3 code/edge_cases.py 100                   # rewrites data/edge_cases.csv and data/instances/edge/
```

`run_timing.py` writes `results_forest.csv` and `results_highs.csv` to `runs/`, so that the recorded files are kept, and it skips instances already present in its output. Its limits are 300 s for both methods and 1800 s for both in the cell `|J| = 4`, `r = 5`, whose three instances took between 1349 s and 1436 s in the recorded run. The recorded campaign took 5013 s of wall clock. `validate_tiny.py` and `edge_cases.py` accept the environment variables `TINY_OUT` and `EDGE_OUT` to write their CSV elsewhere. A report of new runs is obtained by placing the four CSV files under their recorded names in one folder and calling `make_report.py --data-dir` with that folder and `--out` with a new file. The HiGHS options are `threads = 1`, `presolve = off` and `mip_rel_gap = 0`, with all other options at their defaults.

Times depend on the machine, while the optima, the agreement counts and the instance files do not.

## The benchmark of Mauri et al.

Section 6 states that the 100 instances of the benchmark of Mauri et al. (2021) have `|L|` in {5, 10} products, between 100 and 200 depots, and `r_I = |I|` and `r_K = |K|` when the profiles are counted jointly over the products. These counts are produced by

```
python3 code/compute_profile_counts.py /path/to/benchmark/*.txt --csv mauri_profile_counts.csv
```

which reports `|I|`, `|J|`, `|K|`, `|L|`, `r_I` and `r_K` per file, among other counts. The benchmark files are third-party data and are not redistributed here. They must be obtained from the authors of

> G. R. Mauri, F. L. Biajoli, R. L. Rabello, A. A. Chaves, G. M. Ribeiro, L. A. N. Lorena. Hybrid metaheuristics to solve a multiproduct two-stage capacitated facility location problem. International Transactions in Operational Research 28(6):3069-3093, 2021. https://doi.org/10.1111/itor.12930

and a local copy can be checked against `data/mauri/BENCHMARK_MANIFEST.md5` with `md5sum -c BENCHMARK_MANIFEST.md5` run in the folder of the files.

## Compiling the paper

```
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The class files `cas-sc.cls` and `cas-common.sty`, the images in `paper/thumbnails/` and the style `elsarticle-num-names.bst` belong to the Elsevier article templates and are distributed under the LaTeX Project Public License, as stated in their headers.

## License

The code, data and manuscript sources of the authors are released under the MIT License, see `LICENSE`. The Elsevier template files keep their own license.

## Citation

Until the paper is published, please cite it as

> R. Schneider and P. H. González. Few Depots Are Not Enough: The Parameterized Complexity of Two-Stage Capacitated Facility Location. Manuscript submitted for publication, 2026.

`CITATION.cff` carries the same information in machine-readable form.
