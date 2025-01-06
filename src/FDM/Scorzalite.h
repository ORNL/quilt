#ifndef SCORZALITE2_H
#define SCORZALITE2_H

#include "RunParams.h"
#include "FDM/Yarn.h"
#include "FDM/Staggered.h"
#include "FDM/Denim.h"
#include "FDM/Average1.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template<int NX, int NY, int NZ>
class Scorzalite {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    static const size_t NP=NX*NY*NZ;

  public:

    static void advance (ScalarFieldType P,
                         ScalarFieldType f,
                         VectorFieldType RP,
                         VectorFieldType RM ) {
      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      const double delz = param.getfloat("delz");
      const double scale[3] = {1./delx, 1./dely, 1./delz};
      VectorFieldType dPP("dPP", NP, 3);
      VectorFieldType dPM("dPM", NP, 3); 
      Denim<NX,NY,NZ,Upwind1P>::denimxyz(P, dPP, scale);
      Denim<NX,NY,NZ,Upwind1M>::denimxyz(P, dPM, scale);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        const double w = 0.9;
        double ap=0.0, rhs = 0.0;
        // coefficient
        if (NX>1) ap += ( (1.0/RP(n,0)) + 1.0/RM(n,0) )/delx/delx ;
        if (NY>1) ap += ( (1.0/RP(n,1)) + 1.0/RM(n,1) )/dely/dely ;
        if (NZ>1) ap += ( (1.0/RP(n,2)) + 1.0/RM(n,2) )/delz/delz ;
        // rhs
        if (NX>1) rhs+= ( (dPP(n,0)/RP(n,0))-(dPM(n,0)/RM(n,0)) )/delx ;
        if (NY>1) rhs+= ( (dPP(n,1)/RP(n,1))-(dPM(n,1)/RM(n,1)) )/dely ;
        if (NZ>1) rhs+= ( (dPP(n,2)/RP(n,2))-(dPM(n,2)/RM(n,2)) )/delz ;
        rhs+= -f(n) + ap*P(n) ;
        // advance
        P(n)= P(n)*(1-w) + w*(rhs/ap);
      } ) ; 
    }

    static void advance(ScalarFieldType P, double rhs=0.0) {
      ScalarFieldType f("f", NP);
      VectorFieldType RP("RP", NP, 3); 
      VectorFieldType RM("RM", NP, 3);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        f(n)=rhs;
        for (int p=0; p<3; p++) RP(n,p) = 1.0;
        for (int p=0; p<3; p++) RM(n,p) = 1.0;
      } );
      advance(P,f,RP,RM);
    }

    static void advance(ScalarFieldType P, ScalarFieldType f) {
      VectorFieldType RP("RP", NP, 3); 
      VectorFieldType RM("RM", NP, 3);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        for (int p=0; p<3; p++) RP(n,p) = 1.0;
        for (int p=0; p<3; p++) RM(n,p) = 1.0;
      } );
      advance(P,f,RP,RM);
    }

    static void advance(ScalarFieldType P,
                        ScalarFieldType f,
                        ScalarFieldType R ) {
      const double scale[3] = {1., 1., 1.};
      VectorFieldType RP("RP", NP, 3);
      VectorFieldType RM("RM", NP, 3); 
      Staggered<NX,NY,NZ>::AverageXYZP(R,RP);
      Staggered<NX,NY,NZ>::AverageXYZM(R,RM);
      advance(P,f,RP,RM);
    }
};

#endif
