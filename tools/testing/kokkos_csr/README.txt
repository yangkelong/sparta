Kokkos NR and QK particle-list CSR regressions
============================================

The compact path is selected automatically for nonreacting VSS/Kokkos with
one collision group and no ambipolar fix. Single-group, nonambipolar QK with
NTC and remain=yes also uses CSR, with capacity N0[c]+nattempt[c] per cell.
QK falls back to rectangular lists for MCF or remain=no; these two settings
do not disable NR CSR. Other reacting styles, multiple collision groups and
ambipolar retain rectangular lists. CSR offsets/counts
are rebuilt after movement; allocated capacity, not old list contents, is
reused across steps. Nearcp and subcell scratch capacity is also retained.

This standalone test follows the repository's tools/testing convention. It
does not rebuild SPARTA. Runtime inputs, logs and dumps go to --work-dir (or
a printed temporary directory), not into the source tree.

Run all 16 solver cases and direct C++ storage invariants on a Serial build:

  python3 tools/testing/kokkos_csr/regression.py \
    --binary /path/to/host/src/spa_plist_host \
    --baseline /path/to/archived/baseline-host \
    --structure-build /path/to/host \
    --work-dir /path/to/test-output

--baseline is optional. With a baseline, Serial statistics and complete
particle/grid/event dumps must match exactly. For older pre-CSR baselines,
the runner permits their known NR -> QK -> NR crash; the f85af4a baseline
completes that case. The candidate must complete every selected case.

Run the solver integration cases on CUDA (the caller selects the device):

  CUDA_VISIBLE_DEVICES=2 python3 tools/testing/kokkos_csr/regression.py \
    --binary /path/to/spa_csr_gpu --gpu --work-dir /path/to/cuda-output

CUDA uses -k on g 1 -sf kk -pk kokkos gpu/aware no react/retry yes.
The runner does not require exact baseline CUDA trajectories: atomics and
RNG pairing can change particle ordering. Count conservation, finite values,
grid-count sums, custom markers, complete tally rows and successful runs are
still checked. --structure-build accepts a matching Serial or CUDA CMake build;
the driver is compiled with that build's compiler and flags.

The cases cover NR random/nearcp/subcell; reordering and custom properties;
QK random/nearcp/subcell; NR -> QK -> NR; NR/QK event-tally overflow/retry; the six grid consumers
grid, thermal/grid, eflux/grid, pflux/grid, sonine/grid and tvib/grid;
temp/rescale with and without ave; growing fixed-rate and subsonic emissions.

The direct driver checks counts/offsets/IDs, an empty local shape, one dense
cell with many empty cells, repeated-sort reuse, redistribution, N growth,
real adaptation increasing G, four kinds of custom attributes through reorder,
QK postcollision capacity and valid-list invariants, and CSR <-> rectangular
storage transitions via remain=no and MCF. The zero-local shape is injected
into a Serial instance; it does not replace actual empty-rank MPI testing.

These are correctness regressions, not physical CFD validation or a production
performance benchmark. Archived baseline binaries and generated results are
intentionally not part of the source tree.

QK newborn visibility and conservation
------------------------------------

  python3 tools/testing/kokkos_csr/qk_birth_regression.py \
    --binary /path/to/candidate --baseline /path/to/baseline \
    --work-dir /path/to/birth-tests

Add --gpu for CUDA (select CUDA_VISIBLE_DEVICES externally). The five cases
cover random/nearcp/subcell, event overflow/retry, and an equivalent network
with N2/N renamed Z2/Z. Particle and event dumps independently prove that a
newborn absent from the previous step's particle set is selected for another
collision during its birth step. The tests check all four custom vector/array
types (preserved originals and zero-initialized births), nuclei,
particle births against reaction rows, complete event counts, and total energy
including dissociation heat. Serial reference dumps must match exactly;
CUDA runs check invariants without requiring bitwise trajectories.

The reference receives react/extra=2 to avoid unrelated rectangular reaction
capacity retries, while the high-event case still grows event-tally storage.
gas/collision/tally records nonreacting collisions; its rows plus reaction
rows, rather than collision rows alone, must equal accepted collision counts.

  python3 tools/testing/kokkos_csr/qk_edge_regression.py \
    --binary /path/to/candidate --baseline /path/to/baseline \
    --work-dir /path/to/edge-tests

This adds random/nearcp/subcell without react/retry or event tallies (so no
automatic backup masks the no-backup path), remain=no and MCF fallback,
single-particle and zero-attempt cells, and controlled rejection of an attempt
capacity exceeding the supported integer range. Add --gpu for CUDA.

The generic QK capacity bound uses actual fixed nattempt, not an air-specific
molecular count or estimated reaction rate. Ordinary GPU collision/reaction
random pools are not generally restored by retries, so failed-pass replay is
not promised to be bitwise identical. These tests check physical/data/event
invariants for CUDA; Serial exact comparisons use identical fixtures and
adequate reference reaction capacity.
