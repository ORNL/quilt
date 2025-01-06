#ifndef NEUMANN_H
#define NEUMANN_H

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
class neumann : public BC<NX,NY,NZ> {
  private:
    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

  public: 
    void x_lft(StridedFieldVarType f) {
      const double flx = param.getfloat("xl_flx");
      const double h   = param.getfloat("delx"  );
      Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
        f(0,j,k)=f(1,j,k) - h*flx;
      } );
    }
    void x_rgt(StridedFieldVarType f) {
      const double flx = param.getfloat("xr_flx");
      const double h   = param.getfloat("delx"  );
      Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
        f(1,j,k)=f(0,j,k) + h*flx;
      } );
    }
    void y_lft(StridedFieldVarType f) {
      const double flx = param.getfloat("yl_flx");
      const double h   = param.getfloat("dely"  );
      Kokkos::parallel_for(NX*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,1 ,NZ>(n);
        f(i,0,k)=f(i,1,k) - h*flx;
      } );
    }
    void y_rgt(StridedFieldVarType f) {
      const double flx = param.getfloat("yr_flx");
      const double h   = param.getfloat("dely"  );
      Kokkos::parallel_for(NX*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,1 ,NZ>(n);
        f(i,1,k)=f(i,0,k) + h*flx;
      } );
    }
    void z_lft(StridedFieldVarType f) {
      const double flx = param.getfloat("zl_flx");
      const double h   = param.getfloat("delz"  );
      Kokkos::parallel_for(NX*NY, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,NY,1 >(n);
        f(i,j,0)=f(i,j,1) - h*flx;
      } );
    }
    void z_rgt(StridedFieldVarType f) {
      const double flx = param.getfloat("zr_flx");
      const double h   = param.getfloat("delz"  );
      Kokkos::parallel_for(NX*NY, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,NY,1 >(n);
        f(i,j,1)=f(i,j,0) + h*flx;
      } );
    }
};

#endif
