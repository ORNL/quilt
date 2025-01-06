#ifndef HACKMANITE_H
#define HACKMANITE_H

#include "FDM/Yarn.h"
#include "FDM/Gossamer.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

// For the H-J equation $phi_t - c * |grad phi| = 0
// Computes the RHS, namely c * |grad phi|
template <int NX, int NY, int NZ>
class Hackmanite {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;

    KOKKOS_FUNCTION
    static double minmod_limiter(const double x, const double y){
      if(x*y<0.0) return 0.0;
      if(std::fabs(x)>std::fabs(y)) return y;
      return x;
    }

  public:
    static void calcRHS(ScalarFieldType F, ScalarFieldType dFdt){
      const size_t NI=(NX  )*(NY  )*(NZ  );
      ScalarFieldType   S("S"  , NI);
      Kokkos::parallel_for( NI, KOKKOS_LAMBDA (const size_t n) { S(n)=1.0; } );
      calcRHS(F, S, dFdt);
    }

    static void calcRHS(ScalarFieldType F, ScalarFieldType S, ScalarFieldType dFdt) {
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

          double Fxm_mx = std::fmax(Fxm, 0.0);
          double Fxp_mx = std::fmax(Fxp, 0.0);
          double Fym_mx = std::fmax(Fym, 0.0);
          double Fyp_mx = std::fmax(Fyp, 0.0);
          double Fzm_mx = std::fmax(Fzm, 0.0);
          double Fzp_mx = std::fmax(Fzp, 0.0);

          double Fxm_mn = std::fmin(Fxm, 0.0);
          double Fxp_mn = std::fmin(Fxp, 0.0);
          double Fym_mn = std::fmin(Fym, 0.0);
          double Fyp_mn = std::fmin(Fyp, 0.0);
          double Fzm_mn = std::fmin(Fzm, 0.0);
          double Fzp_mn = std::fmin(Fzp, 0.0);

          double Gp = sqrt(Fxm_mx*Fxm_mx+Fxp_mn*Fxp_mn+Fym_mx*Fym_mx+Fyp_mn*Fyp_mn+Fzm_mx*Fzm_mx+Fzp_mn*Fzp_mn);
          double Gm = sqrt(Fxp_mx*Fxp_mx+Fxm_mn*Fxm_mn+Fyp_mx*Fyp_mx+Fym_mn*Fym_mn+Fzp_mx*Fzp_mx+Fzm_mn*Fzm_mn);

          double c=S(n);
          dFdt(n)=std::fmax(c,0.0)*Gp+std::fmin(c,0.0)*Gm;
      } );
    };

};

#endif
