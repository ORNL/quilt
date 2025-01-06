#ifndef CONSTANTPRESSURE_H
#define CONSTANTPRESSURE_H

#include "FDM/Tulle.h"
#include "FDM/Inego.h"
#include "FDM/FlowBCClass.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template<int NX, int NY, int NZ>
class constant_pressure : public FlowBC<NX,NY,NZ> {
  private:
    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

  public: 
    void x_lft(StridedFieldVarType U,   
               StridedFieldVarType V,   
               StridedFieldVarType W,   
               StridedFieldVarType P ) {
      const double val = param.getfloat("pressure_value");
      const double delx= param.getfloat("delx");
      Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
        P(0,j,k)=val;
        U(0,j,k)=(P(1,j,k)-P(0,j,k))/delx;
        V(0,j,k)=0.0;
        W(0,j,k)=0.0;
      } );
    }
    void x_rgt(StridedFieldVarType U,   
               StridedFieldVarType V,   
               StridedFieldVarType W,   
               StridedFieldVarType P ) {
      const double val = param.getfloat("pressure_value");
      const double delx= param.getfloat("delx");
      Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
        P(1,j,k)=val;
        U(1,j,k)=U(0,j,k);
        //U(0,j,k)=(P(1,j,k)-P(0,j,k))/delx;
        V(1,j,k)=0.0;
        W(1,j,k)=0.0;
      } );
    }
    // Need to add Y and Z functions.
};

#endif
