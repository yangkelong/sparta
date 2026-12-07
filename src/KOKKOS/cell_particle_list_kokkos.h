/* ----------------------------------------------------------------------
   SPARTA - Stochastic PArallel Rarefied-gas Time-accurate Analyzer
   Shared access to rectangular and compact per-cell particle lists.
------------------------------------------------------------------------- */

#ifndef SPARTA_CELL_PARTICLE_LIST_KOKKOS_H
#define SPARTA_CELL_PARTICLE_LIST_KOKKOS_H

#include "kokkos_type.h"
#include <cstddef>

namespace SPARTA_NS {

// The grid owns the allocations. Consumers borrow this handle only while
// using the list, and refresh it after sorting or a capacity change.
struct CellParticleListKokkos {
  DAT::t_int_2d rectangular;
  Kokkos::View<std::size_t*,DeviceType> offsets;
  DAT::t_int_1d ids;

  KOKKOS_INLINE_FUNCTION
  bool is_csr() const { return offsets.extent(0) != 0; }
};

// Promote before Kokkos forms the linear offset, retaining 32-bit particle
// indices and cell-local slots in either representation.
KOKKOS_INLINE_FUNCTION
int &cell_particle(const ArrayTypes<DeviceType>::t_int_2d &plist,
                   std::size_t cell, int slot)
{
  return plist(cell,slot);
}

KOKKOS_INLINE_FUNCTION
int &cell_particle(const CellParticleListKokkos &plist,
                   std::size_t cell, int slot)
{
  if (plist.is_csr())
    return plist.ids(plist.offsets(cell) + static_cast<std::size_t>(slot));
  return cell_particle(plist.rectangular,cell,slot);
}

}

#endif
