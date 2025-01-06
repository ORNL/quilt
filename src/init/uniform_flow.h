#ifndef UNIFORMINFLOW_H
#define UNIFORMINFLOW_H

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
class uniform_flow : public FlowBC<NX,NY,NZ> {
  private:
    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

  public: 
    void x_lft(StridedFieldVarType U,   
               StridedFieldVarType V,   
               StridedFieldVarType W,   
               StridedFieldVarType P ) {
      const double val = param.getfloat("flow_velocity");
      const double delx= param.getfloat("delx");
      Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
        U(0,j,k)=val;
        V(0,j,k)=0.0;
        W(0,j,k)=0.0;
        P(0,j,k)=P(1,j,k)+delx*val; // Assuming rho=1
      } );
    }
    void x_rgt(StridedFieldVarType U,   
               StridedFieldVarType V,   
               StridedFieldVarType W,   
               StridedFieldVarType P ) {
      const double val = param.getfloat("flow_velocity");
      const double delx= param.getfloat("delx");
      Kokkos::parallel_for(NY*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<1 ,NY,NZ>(n);
        U(1,j,k)=val;
        V(1,j,k)=0.0;
        W(1,j,k)=0.0;
        P(1,j,k)=P(0,j,k)-delx*val; // Assuming rho=1
      } );
    }
    // Need to add Y and Z functions.
};

#endif
