#ifndef HAEGHER_H
#define HAEGHER_H

#include "FDM/Yarn.h"
#include "FDM/Gossamer.h"
#include "RunParams.h"
#include "FDM/Ikat.h"
#include "FDM/ENO2.h"
#include "FDM/Upwind2.h"
#include "FDM/Upwind2.h"
#include "FDM/Denim.h"
#include "FDM/HOUC3.h"
#include "FDM/HOUC5.h"
#include "FDM/HOUC7.h"
#include "FDM/HOUC9.h"
#include "FDM/HOUC11.h"

#if defined(__CUDACC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template<int NX, int NY, int NZ, template<int, int, int> class HOUCM=HOUC5M, template<int, int, int> class HOUCP=HOUC5P>
class Haegher {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    typedef Denim<NX,NY,NZ,HOUCM> UCM;
    typedef Denim<NX,NY,NZ,HOUCP> UCP;
    static size_t constexpr NI = NX*NY*NZ;

  public:
    static void calcRHS(ScalarFieldType F, VectorFieldType Vel, ScalarFieldType dFdt){

      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");

      VectorFieldType dF_m ("dF_m", NI, 3);
      VectorFieldType dF_p ("dF_p", NI, 3);

      double scale[3]={1/delx,1/dely,1/delz};
      UCM::denimxyz(F,dF_m,scale); // HOUC - op
      UCP::denimxyz(F,dF_p,scale); // HOUC + op

      bool x_first = !param.getbool("periodic_x") && cartcomm.x.rank()==0                   ;
      bool x_last  = !param.getbool("periodic_x") && cartcomm.x.rank()==cartcomm.x.size()-1 ;
      bool y_first = !param.getbool("periodic_y") && cartcomm.y.rank()==0                   ;
      bool y_last  = !param.getbool("periodic_y") && cartcomm.y.rank()==cartcomm.y.size()-1 ;
      bool z_first = !param.getbool("periodic_z") && cartcomm.z.rank()==0                   ;
      bool z_last  = !param.getbool("periodic_z") && cartcomm.z.rank()==cartcomm.z.size()-1 ;

      Kokkos::parallel_for( NI, KOKKOS_LAMBDA (const size_t n){
      size_t i,j,k;
      TUP::tie(i,j,k)=Inego<NX,NY,NZ,0,0,0>(n);

        if (x_first && i==0   ) dF_m(n,0)=dF_p(n,0);
        if (x_last  && i==NX-1) dF_p(n,0)=dF_m(n,0);
        if (y_first && j==0   ) dF_m(n,1)=dF_p(n,1);
        if (y_last  && j==NY-1) dF_p(n,1)=dF_m(n,1);
        if (z_first && k==0   ) dF_m(n,2)=dF_p(n,2);
        if (z_last  && k==NZ-1) dF_p(n,2)=dF_m(n,2);

        dFdt(n) =(-1)* ( std::fmax(Vel(n,0),0.0)*dF_m(n,0) + std::fmin(Vel(n,0),0.0)*dF_p(n,0)
                       + std::fmax(Vel(n,1),0.0)*dF_m(n,1) + std::fmin(Vel(n,1),0.0)*dF_p(n,1)
                       + std::fmax(Vel(n,2),0.0)*dF_m(n,2) + std::fmin(Vel(n,2),0.0)*dF_p(n,2) );
      } );
    };

    static void calcRHS(ScalarFieldType F, ScalarFieldType Vel, ScalarFieldType dFdt){

      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");

      VectorFieldType dF_m ("dF_m", NI, 3);
      VectorFieldType dF_p ("dF_p", NI, 3);

      double scale[3]={1/delx,1/dely,1/delz};
      UCM::denimxyz(F,dF_m,scale); // HOUC - op
      UCP::denimxyz(F,dF_p,scale); // HOUC + op

      bool x_first = !param.getbool("periodic_x") && cartcomm.x.rank()==0                   ;
      bool x_last  = !param.getbool("periodic_x") && cartcomm.x.rank()==cartcomm.x.size()-1 ;
      bool y_first = !param.getbool("periodic_y") && cartcomm.y.rank()==0                   ;
      bool y_last  = !param.getbool("periodic_y") && cartcomm.y.rank()==cartcomm.y.size()-1 ;
      bool z_first = !param.getbool("periodic_z") && cartcomm.z.rank()==0                   ;
      bool z_last  = !param.getbool("periodic_z") && cartcomm.z.rank()==cartcomm.z.size()-1 ;

      Kokkos::parallel_for( NI, KOKKOS_LAMBDA (const size_t n){
      size_t i,j,k;
      TUP::tie(i,j,k)=Inego<NX,NY,NZ,0,0,0>(n);

        if (x_first && i==0   ) dF_m(n,0)=dF_p(n,0);
        if (x_last  && i==NX-1) dF_p(n,0)=dF_m(n,0);
        if (y_first && j==0   ) dF_m(n,1)=dF_p(n,1);
        if (y_last  && j==NY-1) dF_p(n,1)=dF_m(n,1);
        if (z_first && k==0   ) dF_m(n,2)=dF_p(n,2);
        if (z_last  && k==NZ-1) dF_p(n,2)=dF_m(n,2);

        double Fxm_mx = std::fmax(dF_m(n,0), 0.0);
        double Fxp_mx = std::fmax(dF_p(n,0), 0.0);
        double Fym_mx = std::fmax(dF_m(n,1), 0.0);
        double Fyp_mx = std::fmax(dF_p(n,1), 0.0);
        double Fzm_mx = std::fmax(dF_m(n,2), 0.0);
        double Fzp_mx = std::fmax(dF_p(n,2), 0.0);

        double Fxm_mn = std::fmin(dF_m(n,0), 0.0);
        double Fxp_mn = std::fmin(dF_p(n,0), 0.0);
        double Fym_mn = std::fmin(dF_m(n,1), 0.0);
        double Fyp_mn = std::fmin(dF_p(n,1), 0.0);
        double Fzm_mn = std::fmin(dF_m(n,2), 0.0);
        double Fzp_mn = std::fmin(dF_p(n,2), 0.0);

        double Gp = sqrt(Fxm_mx*Fxm_mx+Fxp_mn*Fxp_mn+Fym_mx*Fym_mx+Fyp_mn*Fyp_mn+Fzm_mx*Fzm_mx+Fzp_mn*Fzp_mn);
        double Gm = sqrt(Fxp_mx*Fxp_mx+Fxm_mn*Fxm_mn+Fyp_mx*Fyp_mx+Fym_mn*Fym_mn+Fzp_mx*Fzp_mx+Fzm_mn*Fzm_mn);

        dFdt(n)=std::fmax(Vel(n),0.0)*Gp+std::fmin(Vel(n),0.0)*Gm;

      } );
    }

    static ScalarFieldType RK4_Advect(ScalarFieldType DG, VectorFieldType V) {
      double dt=param.getfloat("timestepsize");
      size_t NP=NX*NY*NZ;
      ScalarFieldType K1("K1", NP);
      ScalarFieldType K2("K2", NP);
      ScalarFieldType K3("K3", NP);
      ScalarFieldType K4("K4", NP);
      ScalarFieldType DP("DP", NP);

      calcRHS(DG,V,K1);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA (const size_t& n) { 
        DP(n) = DG(n)+0.5*dt*K1(n);
      } );
      calcRHS(DP,V,K2);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
        DP(n) = DG(n)+0.5*dt*K2(n);
      } );
      calcRHS(DP,V,K3);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
        DP(n) = DG(n)+1.0*dt*K3(n);
      } );
      calcRHS(DP,V,K4);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
        DP(n) = DG(n)+dt*(K1(n)+2.0*K2(n)+2.0*K3(n)+K4(n))/6.0;
      } );

      return DP;
    };

    static ScalarFieldType RK4_Advect(ScalarFieldType DG, ScalarFieldType V) {
      double dt=param.getfloat("timestepsize");
      size_t NP=NX*NY*NZ;
      ScalarFieldType K1("K1", NP);
      ScalarFieldType K2("K2", NP);
      ScalarFieldType K3("K3", NP);
      ScalarFieldType K4("K4", NP);
      ScalarFieldType DP("DP", NP);

      calcRHS(DG,V,K1);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA (const size_t& n) { 
        DP(n) = DG(n)+0.5*dt*K1(n);
      } );
      calcRHS(DP,V,K2);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
        DP(n) = DG(n)+0.5*dt*K2(n);
      } );
      calcRHS(DP,V,K3);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
        DP(n) = DG(n)+1.0*dt*K3(n);
      } );
      calcRHS(DP,V,K4);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t& n) { 
        DP(n) = DG(n)+dt*(K1(n)+2.0*K2(n)+2.0*K3(n)+K4(n))/6.0;
      } );

      return DP;
    };

    static void Advect(ScalarFieldType FI, ScalarFieldType V, ScalarFieldType D) {
      size_t NP=NX*NY*NZ;
      double dt=param.getfloat("timestepsize");
      const double dmax = 1e12;
      ScalarFieldType K1("K1", NP);
      ScalarFieldType K2("K2", NP);
      ScalarFieldType K3("K3", NP);
      ScalarFieldType K4("K4", NP);

      calcRHS(FI,V,K1);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t n) { 
        D(n) = FI(n)+0.5*dt*K1(n);
      } );

      calcRHS(D,V,K2);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t n) { 
        D(n) = FI(n)+0.5*dt*K2(n);
      } );

      calcRHS(D,V,K3);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t n) { 
        D(n) = FI(n)+1.0*dt*K3(n);
      } );

      calcRHS(D,V,K4);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t n) { 
        D(n) = FI(n)+dt*(K1(n)+2.0*K2(n)+2.0*K3(n)+K4(n))/6.0;
      } );
    } ;

    static void Advect(ScalarFieldType FI, VectorFieldType V, ScalarFieldType D) {
      size_t NP=NX*NY*NZ;
      double dt=param.getfloat("timestepsize");
      const double dmax = 1e12;
      ScalarFieldType K1("K1", NP);
      ScalarFieldType K2("K2", NP);
      ScalarFieldType K3("K3", NP);
      ScalarFieldType K4("K4", NP);

      calcRHS(FI,V,K1);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t n) { 
        D(n) = FI(n)+0.5*dt*K1(n);
      } );

      calcRHS(D,V,K2);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t n) { 
        D(n) = FI(n)+0.5*dt*K2(n);
      } );

      calcRHS(D,V,K3);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t n) { 
        D(n) = FI(n)+1.0*dt*K3(n);
      } );

      calcRHS(D,V,K4);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA (const size_t n) { 
        D(n) = FI(n)+dt*(K1(n)+2.0*K2(n)+2.0*K3(n)+K4(n))/6.0;
      } );
    } ;
};
#endif
