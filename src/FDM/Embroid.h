#ifndef EMBROID_H
#define EMBROID_H

#include "FDM/CentDerv2.h"
#include "FDM/Upwind2.h"
#include "GlobalVariables.h"
#include "RunParams.h"
#include "FDM/Yarn.h"
#include "FDM/Inego.h"
#include "FDM/Ikat.h"
#include "FDM/Denim.h"
#include "FDM/Lendl.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

/* --------------------------------------------------------------- */
// Interpolate at grid points which have experienced
// change of material.
// At a newly emerged point, solve dT/dn=(T-TI)/F
// F is signed distance function. Note n points in the 
// direction of increasing F.
/* --------------------------------------------------------------- */

template<int NX, int NY, int NZ>
class Embroid {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    typedef Kokkos::View<bool *>  BoolYNFieldType;
    static const size_t NP=NX*NY*NZ;
    static const size_t NG=(NX+2)*(NY+2)*(NZ+2);

  public:
    // Uniform interface temperature
    static void correct_interface( 
                     ScalarFieldType F0, 
                     ScalarFieldType F , 
                     ScalarFieldType T ,
                     const double Tm = 0.0 ) {
      ScalarFieldType TI("TI", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
        TI(n)=Tm; 
      } );
      correct_interface(F0,F,T,TI);
    }

    // Non-uniform interface temperature
    static void correct_interface(
                     ScalarFieldType F0,
                     ScalarFieldType F , 
                     ScalarFieldType T , 
                     ScalarFieldType TI  ) {
      double delx = param.getfloat("delx");
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
        if(F0(n)*F(n)<0.0 || std::fabs(F(n))<delx*delx) T(n)=TI(n);
      } );
    }
};

#endif
