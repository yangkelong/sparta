Kokkos NR particle-list CSR regressions
=====================================

The compact path is selected automatically for nonreacting VSS/Kokkos with
one collision group and no ambipolar fix. QK, other reacting styles, multiple
collision groups and ambipolar retain rectangular lists. CSR offsets/counts
are rebuilt after movement; allocated capacity, not old list contents, is
reused across steps. Nearcp and subcell scratch capacity is also retained.

This standalone test follows the repository's tools/testing convention. It
does not rebuild SPARTA. Runtime inputs, logs and dumps go to --work-dir (or
a printed temporary directory), not into the source tree.

Run all 14 solver cases and direct C++ storage invariants on a Serial build:

  python3 tools/testing/kokkos_csr/regression.py \
    --binary /path/to/host/src/spa_plist_host \
    --baseline /path/to/archived/baseline-host \
    --structure-build /path/to/host \
    --work-dir /path/to/test-output

--baseline is optional. With a baseline, Serial statistics and complete
particle/grid/event dumps must match exactly, except the baseline's known
NR -> QK -> NR crash. The candidate must complete every selected case.

Run the solver integration cases on CUDA (the caller selects the device):

  CUDA_VISIBLE_DEVICES=2 python3 tools/testing/kokkos_csr/regression.py \
    --binary /path/to/spa_csr_gpu --gpu --work-dir /path/to/cuda-output

CUDA uses -k on g 1 -sf kk -pk kokkos gpu/aware no react/retry yes.
The runner does not require exact baseline CUDA trajectories: atomics and
RNG pairing can change particle ordering. Count conservation, finite values,
grid-count sums, custom markers, complete tally rows and successful runs are
still checked. --structure-build currently requires a Serial host CMake build.

The cases cover NR random/nearcp/subcell; reordering and custom properties;
QK fallback; NR -> QK -> NR; event-tally overflow/retry; the six grid consumers
grid, thermal/grid, eflux/grid, pflux/grid, sonine/grid and tvib/grid;
temp/rescale with and without ave; growing fixed-rate and subsonic emissions.

The direct driver checks counts/offsets/IDs, an empty local shape, one dense
cell with many empty cells, repeated-sort reuse, redistribution, N growth,
real adaptation increasing G, four kinds of custom attributes through reorder,
and CSR <-> rectangular storage transitions. The zero-local shape is injected
into a Serial instance; it does not replace actual empty-rank MPI testing.

These are correctness regressions, not physical CFD validation or a production
performance benchmark. Archived baseline binaries and generated results are
intentionally not part of the source tree.
