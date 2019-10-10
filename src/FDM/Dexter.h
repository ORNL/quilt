#ifndef DEXTER_H
#define DEXTER_H

#include "FDM/Yarn.h"

template <int NX, int NY, int NZ>
class Dexter {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    static const size_t NI=NX*NY*NZ;

  public:
    // Stores TD = T | F_>=0
    // Use flip = true for F_<0
    static void mask_field ( ScalarFieldType F  , 
                             double isolevel    , 
                             ScalarFieldType T  , 
                             ScalarFieldType TD , 
                             bool flip=false    ) {
      if (flip) {
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) {
          TD(n) = F(n) <  isolevel ? T(n) : 0.0 ;
        } );
      } else {
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) {
          TD(n) = F(n) >= isolevel ? T(n) : 0.0 ;
        } );
      }
    }
};
#endif

