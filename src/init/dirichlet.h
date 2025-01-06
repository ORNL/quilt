#ifndef DIRICHLET_H
#define DIRICHLET_H

#include "FDM/Tulle.h"
#include "FDM/Inego.h"
#include "FDM/BCClass.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template<int NX, int NY, int NZ>
class dirichlet : public BC<NX,NY,NZ> {
  private:
    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

  public: 
    void x_lft(StridedFieldVarType f) {
      const double val = param.getfloat("xl_val");
      Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
        f(0,j,k)=val;
      } );
    }
    void x_rgt(StridedFieldVarType f) {
      const double val = param.getfloat("xr_val");
      Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
        f(1,j,k)=val;
      } );
    }
    void y_lft(StridedFieldVarType f) {
      const double val = param.getfloat("yl_val");
      Kokkos::parallel_for(NX*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,1 ,NZ>(n);
        f(i,0,k)=val;
      } );
    }
    void y_rgt(StridedFieldVarType f) {
      const double val = param.getfloat("yr_val");
      Kokkos::parallel_for(NX*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,1 ,NZ>(n);
        f(i,1,k)=val;
      } );
    }
    void z_lft(StridedFieldVarType f) {
      const double val = param.getfloat("zl_val");
      Kokkos::parallel_for(NX*NY, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,NY,1 >(n);
        f(i,j,0)=val;
      } );
    }
    void z_rgt(StridedFieldVarType f) {
      const double val = param.getfloat("zr_val");
      Kokkos::parallel_for(NX*NY, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,NY,1 >(n);
        f(i,j,1)=val;
      } );
    }
};

#endif
