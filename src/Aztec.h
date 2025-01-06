#ifndef AZTEC_H
#define AZTEC_H

#include "FDM/Yarn.h"
#include "FDM/Gossamer.h"
#include "RunParams.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template <int NX, int NY, int NZ>
class Aztec {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;

    KOKKOS_FUNCTION
    static double minmod_limiter(const double x, const double y){
      if(x*y<0.0) return 0.0;
      if(std::fabs(x)>std::fabs(y)) return y;
      return x;
    }

  public:
    static void calcRHS(ScalarFieldType F, VectorFieldType Vel, ScalarFieldType dFdt){
      const size_t NI=(NX  )*(NY  )*(NZ  );
      const size_t NG=(NX+2)*(NY+2)*(NZ+2);
      const size_t NH=(NX+4)*(NY+4)*(NZ+4);
      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");

      ScalarFieldType   H("H"  , NH);
      Gossamer<double, NX, NY, NZ, 2, 2, 2, 2, 2, 2>::fill_ghost(F, H);

      ScalarFieldType Dxp("Dxp", NG);
      ScalarFieldType Dxm("Dxm", NG);
      ScalarFieldType Dyp("Dyp", NG);
      ScalarFieldType Dym("Dym", NG);
      ScalarFieldType Dzp("Dzp", NG);
      ScalarFieldType Dzm("Dzm", NG);

      Kokkos::parallel_for( NG, KOKKOS_LAMBDA (const size_t n){
          size_t   i, j, k;
          TUP::tie(i, j, k)   =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(n            ) ;
          size_t          mxp =   Inego<NX+4, NY+4, NZ+4, -2, -2, -2>(i+1, j  , k  ) ;
          size_t          mx0 =   Inego<NX+4, NY+4, NZ+4, -2, -2, -2>(i  , j  , k  ) ;
          size_t          mxm =   Inego<NX+4, NY+4, NZ+4, -2, -2, -2>(i-1, j  , k  ) ;
          size_t          myp =   Inego<NX+4, NY+4, NZ+4, -2, -2, -2>(i  , j+1, k  ) ;
          size_t          my0 =   Inego<NX+4, NY+4, NZ+4, -2, -2, -2>(i  , j  , k  ) ;
          size_t          mym =   Inego<NX+4, NY+4, NZ+4, -2, -2, -2>(i  , j-1, k  ) ;
          size_t          mzp =   Inego<NX+4, NY+4, NZ+4, -2, -2, -2>(i  , j  , k+1) ;
          size_t          mz0 =   Inego<NX+4, NY+4, NZ+4, -2, -2, -2>(i  , j  , k  ) ;
          size_t          mzm =   Inego<NX+4, NY+4, NZ+4, -2, -2, -2>(i  , j  , k-1) ;
          Dxp(n) = (H(mxp) - H(mx0))/delx;
          Dxm(n) = (H(mx0) - H(mxm))/delx;
          Dyp(n) = (H(myp) - H(my0))/dely;
          Dym(n) = (H(my0) - H(mym))/dely;
          Dzp(n) = (H(mzp) - H(mz0))/delz;
          Dzm(n) = (H(mz0) - H(mzm))/delz;
      } );

      Kokkos::parallel_for( NI, KOKKOS_LAMBDA (const size_t n){
          size_t   i, j, k;
          TUP::tie(i, j, k)   =   Inego<NX  , NY  , NZ              >(n            ) ;
          size_t          mxp =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i+1, j  , k  ) ;
          size_t          mx0 =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k  ) ;
          size_t          mxm =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i-1, j  , k  ) ;
          size_t          myp =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j+1, k  ) ;
          size_t          my0 =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k  ) ;
          size_t          mym =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j-1, k  ) ;
          size_t          mzp =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k+1) ;
          size_t          mz0 =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k  ) ;
          size_t          mzm =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k-1) ;

          double Dxpxp = (Dxp(mxp) - Dxp(mx0))/delx;
          double Dxmxm = (Dxm(mx0) - Dxm(mxm))/delx;
          double Dxpxm = (Dxp(mx0) - Dxp(mxm))/delx;
          double Dypyp = (Dyp(myp) - Dyp(my0))/dely;
          double Dymym = (Dym(my0) - Dym(mym))/dely;
          double Dypym = (Dyp(my0) - Dyp(mym))/dely;
          double Dzpzp = (Dzp(mzp) - Dzp(mz0))/delz;
          double Dzmzm = (Dzm(mz0) - Dzm(mzm))/delz;
          double Dzpzm = (Dzp(mz0) - Dzp(mzm))/delz;

          double Fxm = Dxm(mx0) + 0.5*delx*minmod_limiter(Dxmxm,Dxpxm);
          double Fxp = Dxp(mx0) - 0.5*delx*minmod_limiter(Dxpxp,Dxpxm);
          double Fym = Dym(my0) + 0.5*dely*minmod_limiter(Dymym,Dypym);
          double Fyp = Dyp(my0) - 0.5*dely*minmod_limiter(Dypyp,Dypym);
          double Fzm = Dzm(mz0) + 0.5*delz*minmod_limiter(Dzmzm,Dzpzm);
          double Fzp = Dzp(mz0) - 0.5*delz*minmod_limiter(Dzpzp,Dzpzm);

          dFdt(n) =(-1)* (std::fmax(Vel(n,0),0.0)*Fxm + std::fmin(Vel(n,0),0.0)*Fxp \
                        + std::fmax(Vel(n,1),0.0)*Fym + std::fmin(Vel(n,1),0.0)*Fyp \
                        + std::fmax(Vel(n,2),0.0)*Fzm + std::fmin(Vel(n,2),0.0)*Fzp);

      } );
    };

    static ScalarFieldType Advect(ScalarFieldType DC, VectorFieldType V) {
        double dt=param.getfloat("timestepsize");

        size_t NP=NX*NY*NZ;
        ScalarFieldType K1("K1", NP);
        ScalarFieldType K2("K2", NP);
        ScalarFieldType K3("K3", NP);
        ScalarFieldType K4("K4", NP);
        ScalarFieldType DP("DP", NP);

        Aztec<NX,NY,NZ>::calcRHS(DC,V,K1);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
          DP(n) = DC(n)+0.5*dt*K1(n);
        } );
        Aztec<NX,NY,NZ>::calcRHS(DP,V,K2);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
          DP(n) = DC(n)+0.5*dt*K2(n);
        } );
        Aztec<NX,NY,NZ>::calcRHS(DP,V,K3);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
          DP(n) = DC(n)+1.0*dt*K3(n);
        } );
        Aztec<NX,NY,NZ>::calcRHS(DP,V,K4);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
          DP(n) = DC(n)+dt*(K1(n)+2.0*K2(n)+2.0*K3(n)+K4(n))/6.0;
        } );

        return DP;
    };

};

#endif
