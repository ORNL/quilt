#ifndef NOSLIP
#define NOSLIP

#include "FDM/Yarn.h"
#include "FDM/Staggered.h"
#include "FDM/Denim.h"
#include "FDM/Gossamer.h"
#include "FDM/Average1.h"
#include "IBM/Draugr.h"

template<int NX, int NY, int NZ>
class Noslip {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::StridedScalarFieldType StridedScalarFieldType;
    static const size_t NI = (NX  )*(NY  )*(NZ  );
  public:
    static void apply_ibc (StridedScalarFieldType F, 
                           StridedScalarFieldType U,
                           StridedScalarFieldType V,
                           StridedScalarFieldType W ) {
      ScalarFieldType FP("FP", NI);
      ScalarFieldType VP("VP", NI);

      // x-dir
      Staggered<NX,NY,NZ>::AverageXP(F,FP);
      Kokkos::deep_copy(VP, U);
      Draugr<NX,NY,NZ>::apply_ibc(VP,FP);
      Kokkos::deep_copy(U, VP);

      // y-dir
      Staggered<NX,NY,NZ>::AverageYP(F,FP);
      Kokkos::deep_copy(VP, V);
      Draugr<NX,NY,NZ>::apply_ibc(VP,FP);
      Kokkos::deep_copy(V, VP);

      // z-dir
      Staggered<NX,NY,NZ>::AverageZP(F,FP);
      Kokkos::deep_copy(VP, W);
      Draugr<NX,NY,NZ>::apply_ibc(VP,FP);
      Kokkos::deep_copy(W, VP);
    }
};

#endif
