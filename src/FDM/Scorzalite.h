#ifndef SCORZALITE_H
#define SCORZALITE_H

#include "RunParams.h"
#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "FDM/Upwind1.h"

#if defined(__CUDACC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

// ############################################################################################# //
//                     SOR scheme for Poisson Equation given by;                           //
//                                      div.(k grad P) = f                                       //
// ############################################################################################# //

template <int NX, int NY, int NZ>
class Scorzalite {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    static const size_t NI=NX*NY*NZ;

  public:
    static void advance (ScalarFieldType P) {
      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");
      double scale[3]={1/delx,1/dely,1/delz};
      VectorFieldType dPP("dPP", NI, 3);
      VectorFieldType dPM("dPM", NI, 3);
      Denim<NX,NY,NZ,Upwind1P>::denimxyz(P,dPP,scale);
      Denim<NX,NY,NZ,Upwind1M>::denimxyz(P,dPM,scale);
      //dPP is 2nd order gradP at +1/2 points
      //dPM is 2nd order gradP at -1/2 points
      // Multiply gradP by k at half points (using Average1P) k=1 currently.
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) {
        const double w = 1.0;
        double f=0.0; //set source term if non-zero
        double rhs, ap;
        rhs = -f + (dPP(n,0)-dPM(n,0) )*(1.0/delx)
                 + (dPP(n,1)-dPM(n,1) )*(1.0/dely)
                 + (dPP(n,2)-dPM(n,2) )*(1.0/delz)
                 + P(n)*2.0*  ( 1.0/delx*1.0/delx
                              + 1.0/dely*1.0/dely
                              + 1.0/delz*1.0/delz );
        ap =            2.0*  ( 1.0/delx*1.0/delx
                              + 1.0/dely*1.0/dely
                              + 1.0/delz*1.0/delz );
        P(n)= P(n)*(1-w) + w*(rhs/ap);
      } ) ;
    }

};

#endif
