#ifndef TULLE_H
#define TULLE_H

#include <Kokkos_Core.hpp>

#include "Yarn.h"

template<int NX, int NY, int NZ>
class Tulle{
  private:
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;
  
  public:
    typedef Kokkos::View<double [NX][NY][NZ]> FieldVarType;
    typedef Kokkos::View<double ***, Kokkos::LayoutStride> StridedFieldVarType;

    //---------------------------------------
    struct weavefield{
      StridedFieldVarType a;
      Yarn::StridedScalarFieldType b;
      weavefield(StridedFieldVarType a_, Yarn::StridedScalarFieldType b_): a(a_), b(b_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        a(i,j,k)=b(n);
      }
    };
    //---------------------------------------
    struct unweavefield{
      StridedFieldVarType a;
      Yarn::StridedScalarFieldType b;
      unweavefield(StridedFieldVarType a_, Yarn::StridedScalarFieldType b_): a(a_), b(b_) {};
      KOKKOS_INLINE_FUNCTION
      void operator()(const size_type n) const {
        int k=n/NX/NY;
        int j=(n-k*NX*NY)/NX;
        int i=(n-k*NX*NY)%NX;
        b(n)=a(i,j,k);
      }
    };
};

#endif
