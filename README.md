# EMDS-6 Microscopic Boundary Path Optimization

### Dynamic Programming, Dijkstra, and a Corridor-Constrained Hybrid

A reproducible research project investigating computational
efficiency, optimization cost, geometric feasibility, and
boundary fidelity in microscopic images.

## Executive technical summary

**Author:** Dr. Gülsüm Meço  
**Methods:** Dynamic programming, shortest-path graph search, Sobel-derived costs, corridor-constrained optimization and paired experimental evaluation.

The research compares three path-search algorithms on reference-guided microscopy tasks and evaluates the trade-offs among execution time, Python-tracked memory allocation, path cost and biological boundary fidelity. It includes a large-scale evaluation, a controlled runtime benchmark and an independent holdout. Results below distinguish common geometrically eligible cases from the full evaluation pool.

**Status:** Private research repository; manuscript and public-release packaging in progress. Reported metrics are retained from the documented experiments and are not claims of independent replication.

## 1. Research Problem

Finding a low-cost path between two points in a microscopic
image is a graph optimization problem.

A restricted search can reduce computational requirements,
but it may exclude lower-cost paths or produce deviations
from biologically annotated boundaries.

This project investigates the trade-off between:

- Computational efficiency
- Optimization cost
- Reference-boundary fidelity
- Geometric feasibility
- Memory requirements

## 2. Dataset

**EMDS-6: Environmental Microorganism Image Dataset**

- 840 microscopy images
- 840 corresponding reference masks
- 21 microorganism classes

Official dataset:
https://figshare.com/articles/dataset/EMDS6/17125025/1

Original dataset publication:
https://doi.org/10.3389/fmicb.2022.829027

The raw dataset is not included in this repository.

## 3. Optimization Methods

Three approaches are investigated.

### Dynamic Programming (DP)

A column-wise optimization method with three possible
transitions:

- Right-up
- Right
- Right-down

DP minimizes path cost within its restricted
directed acyclic graph.

### Dijkstra

An eight-connected graph search that calculates a
minimum-cost path within the specified region of interest
(ROI), using nonnegative transition weights.

### Corridor-Constrained Hybrid

1. Compute an initial path using DP.
2. Build a corridor around the DP path.
3. Run Dijkstra inside the restricted corridor.

The fixed corridor radius is 8 pixels.

The hybrid reduces the Dijkstra search domain, but
does not guarantee the unrestricted Dijkstra optimum.

## 4. Optimization Objective

A Gaussian-smoothed grayscale image is processed using
Sobel gradients.

A normalized gradient magnitude G is used to define:

    c(x, y) = 1 + 9 * (1 - G(x, y))

The path objective is:

    C(P) = sum_i [length(p_i-1, p_i) * c(p_i)]

Strong gradients receive lower pixel costs.

All three algorithms optimize the same cost formulation,
but over different feasible path sets.

A low optimization cost does not necessarily imply
high biological boundary fidelity.

## 5. Evaluation Protocol

The 840 images were partitioned into:

| Subset | Images |
|---|---:|
| Pilot | 10 |
| Development | 21 |
| Audited preliminary evaluation | 21 |
| Large-scale evaluation pool | 683 |
| Independent holdout | 105 |

The endpoint and ROI procedure uses reference annotations.

**Important:** This project is reference-guided boundary
path optimization, not fully automatic annotation-free
microscopic object segmentation.

## 6. Large-Scale Evaluation

In the 683-image evaluation pool:

- 602 images were geometrically feasible for all methods.
- 81 images violated the DP movement constraints.
- Dijkstra produced valid paths on all 683 images.

On the 602 commonly eligible images:

| Metric (median) | DP | Dijkstra | Hybrid |
|---|---:|---:|---:|
| Path cost | 497.248 | 441.912 | 460.482 |
| Mean boundary distance (px) | 3.121 | 2.701 | 3.169 |
| Path points within 2 px (%) | 45.349 | 52.508 | 47.611 |

The hybrid matched Dijkstra's optimization cost within
a tolerance of 0.001 in 414/602 images (68.8%).

## 7. Controlled Performance Benchmark

A stratified 63-image benchmark included three
ROI-size samples from each of the 21 classes.

| Algorithm | Median execution time (ms) |
|---|---:|
| DP | 42.12 |
| Dijkstra | 85.11 |
| Hybrid | 61.21 |

Relative to Dijkstra, the hybrid achieved:

- Median paired execution-time reduction: 16.08%
- 95% class-bootstrap CI: 4.12% to 27.57%
- Median paired Python-tracked peak allocation
  reduction: 66.00%
- 95% class-bootstrap CI: 59.08% to 71.35%

Timing used a warm-up followed by 20 repetitions
per algorithm per image. Memory allocation was
measured separately.

Image reading and cost-map construction were excluded
from the algorithm execution-time measurements.

Memory results refer to Python-tracked allocations
and must not be interpreted as total system RAM.

The hybrid was not universally faster. In the small
ROI stratum, its median paired time reduction was
-8.71%, indicating a slowdown.

## 8. Independent Holdout Evaluation

After freezing the algorithm configuration, 105 held-out
images were evaluated without parameter changes.

- Dijkstra: 105 successful paths
- DP: 96 successful paths
- Hybrid: 96 successful paths
- Geometrically ineligible for DP/Hybrid: 9 images

On the same 96 eligible images:

| Metric (median) | DP | Dijkstra | Hybrid |
|---|---:|---:|---:|
| Path cost | 445.945 | 432.916 | 440.295 |
| Mean boundary distance (px) | 4.402 | 4.549 | 4.680 |
| Path points within 2 px (%) | 33.746 | 33.679 | 33.740 |

Hybrid and Dijkstra matched in optimization cost
within tolerance in 61/96 images.

The mean hybrid-minus-Dijkstra boundary-distance
difference was -0.2468 px.

The class-level bootstrap 95% confidence interval
was [-0.7467, 0.1720] px.

These results do not establish superiority or
equivalence in biological boundary fidelity.

Three out of 96 images exhibited an additional
hybrid boundary error greater than 5 pixels.

## 9. Software Environment

The experiments were developed in Python 3.14.4
under Ubuntu/WSL.

Primary dependencies:

- NumPy
- Pandas
- SciPy
- OpenCV

Install using:

    python -m pip install -r requirements.txt

The evaluated optimization algorithms run on CPU.
No GPU acceleration is claimed in the reported benchmarks.

## 10. Project Structure

    src/
        boundary_algorithms.py
        70_prepare_gt_guided_pool.py
        71_large_scale_first_pass.py
        72_paired_large_scale_analysis.py
        73_select_benchmark_sample.py
        74_benchmark_63.py
        75_freeze_pre_holdout_protocol.py
        76_prepare_holdout_105.py
        77_final_holdout_evaluation.py
        78_analyze_final_holdout.py

Historical exploratory scripts are retained separately
from the core research workflow.

Selected final results and reproducibility documentation
will be added after repository packaging review.

## 11. Scientific Limitations

- The endpoint and ROI protocol uses reference masks.
- DP and Hybrid are not applicable to every geometry.
- Corridor restriction may exclude lower-cost paths.
- Strong gradients are not necessarily biological boundaries.
- The holdout set was used for final evaluation and
  must not be reused for post-hoc algorithm tuning.
- Runtime and allocation results are specific to the
  measured software and hardware environment.

## 12. Research Status

Algorithm development and the frozen independent
evaluation are complete.

Manuscript preparation and public repository
documentation are in progress.

## 13. Author

Gülsüm Meço

Research areas:
Microscopy, image analysis, graph optimization,
dynamic programming, and algorithmic evaluation.
