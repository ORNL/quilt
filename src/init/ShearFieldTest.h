#ifndef SHEARFIELDTEST_H
#define SHEARFIELDTEST_H

#include "FDM/Yarn.h"

    void ShearFieldTest(const int NX, const int NY, const int NZ, Yarn::ScalarFieldType F);
    void ShearFieldTestVelocity(const int NX, const int NY, const int NZ, Yarn::VectorFieldType Vel);

    struct ShearFieldTestVelocityUpdate {
      Yarn::VectorFieldType _V1 ;
      Yarn::VectorFieldType _V  ;
      double _t;
      ShearFieldTestVelocityUpdate(Yarn::VectorFieldType V1, Yarn::VectorFieldType V, double t) : _V1(V1), _V(V), _t(t) {}
      KOKKOS_INLINE_FUNCTION
      void operator() (const size_t n) const {
        const double PI=2*acos(0.0);
        const double period = 8.0;
        _V(n,0)=_V1(n,0)*cos(PI*_t/period);
        _V(n,1)=_V1(n,1)*cos(PI*_t/period);
      }
    };


#endif

