#ifndef NOSLIPWALL_H
#define NOSLIPWALL_H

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
class no_slip_wall : public FlowBC<NX,NY,NZ> {
  private:
    typedef          Tulle<NX,NY,NZ> TulleIntrr;
    typedef typename TulleIntrr::StridedFieldVarType StridedFieldVarType; 

  public: 
    void y_lft(StridedFieldVarType U,   
               StridedFieldVarType V,   
               StridedFieldVarType W,   
               StridedFieldVarType P ) {
      Kokkos::parallel_for(NX*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,1 ,NZ>(n);
        P(i,0,k)=P(i,1,k);
        V(i,0,k)=0.0;
        U(i,0,k)=-U(i,1,k);
        W(i,0,k)=-W(i,1,k);
      } );
    }
    void y_rgt(StridedFieldVarType U,   
               StridedFieldVarType V,   
               StridedFieldVarType W,   
               StridedFieldVarType P ) {
      Kokkos::parallel_for(NX*NZ, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,1 ,NZ>(n);
        P(i,1,k)=P(i,0,k);
        V(i,0,k)=0.0;
        U(i,1,k)=-U(i,0,k);
        W(i,1,k)=-W(i,0,k);
      } );
    }
    // Need to add X and Z functions.
};

#endif
