#ifndef IKAT_H
#define IKAT_H

#include "FDM/Yarn.h"
#include "FDM/Gossamer.h"
#include "GlobalVariables.h"
#include "FDM/Denim.h"
#include "FDM/Upwind1.h"
#include "FDM/Hopsack.h"
#include "FDM/ENO2.h"
#include "FDM/Upwind2.h"


#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
  #include "std_algorithms/Kokkos_ModifyingOperations.hpp"
  namespace KE=Kokkos::Experimental;
#else
  #include <tuple>
  namespace TUP=std;
  namespace KE=std;
#endif

template<size_t NX, size_t NY, size_t NZ>
class Ikat {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    typedef Kokkos::View<bool *>  BoolYNFieldType;

  public:
    /* ---------------------------------------------------------------------- */
    static void mark_bounding_nodes(ScalarFieldType FI, double isolevel, BoolYNFieldType BI) {
      const size_t NI=(NX  )*(NY  )*(NZ  );
      const size_t NG=(NX+2)*(NY+2)*(NZ+2);
      ScalarFieldType FG("FG",NG);
      Gossamer<double, NX, NY, NZ, 1, 1, 1, 1, 1, 1>::fill_ghost(FI, FG);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) { BI(n)=false;
        int i,j,k;
        TUP::tie(i,j,k) =       Inego<NX  ,NY  ,NZ           >(n          );
        if(FI(n)<isolevel != FG(Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i-1,j  ,k  ))<isolevel) BI(n)=true  ;
        if(FI(n)<isolevel != FG(Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i+1,j  ,k  ))<isolevel) BI(n)=true  ;
        if(FI(n)<isolevel != FG(Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j-1,k  ))<isolevel) BI(n)=true  ;
        if(FI(n)<isolevel != FG(Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j+1,k  ))<isolevel) BI(n)=true  ;
        if(FI(n)<isolevel != FG(Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j  ,k-1))<isolevel) BI(n)=true  ;
        if(FI(n)<isolevel != FG(Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j  ,k+1))<isolevel) BI(n)=true  ;
      } );
    }

    /* ---------------------------------------------------------------------- */
    KOKKOS_INLINE_FUNCTION
    static double get_upwind_grad(double f, double gn, double gp) {
      double gm_mx=std::fmax(gn,0.0);
      double gm_mn=std::fmin(gn,0.0);
      double gp_mx=std::fmax(gp,0.0);
      double gp_mn=std::fmin(gp,0.0);
      double p=gm_mx*gm_mx>gp_mn*gp_mn?gm_mx:gp_mn;
      double m=gp_mx*gp_mx>gm_mn*gm_mn?gp_mx:gm_mn;
      return f>0.0?p:m;
    }

    template<template<int,int,int> class LftOp, template<int,int,int> class RgtOp>
    static void get_upwind_grad(ScalarFieldType FI, const double isolevel, VectorFieldType G) {
      const size_t NI=NX*NY*NZ;
      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");
      const double scale[3]={1/delx,1/dely,1/delz};
      VectorFieldType GP("GP",NI,3);
      VectorFieldType GN("GN",NI,3);
      Denim<NX,NY,NZ,LftOp>::denimxyz(FI,GN,scale);
      Denim<NX,NY,NZ,RgtOp>::denimxyz(FI,GP,scale);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA (const size_t& n) {
        for(int p=0; p<3; p++) G(n,p)=get_upwind_grad(FI(n)-isolevel,GN(n,p),GP(n,p));
      } );
    }

    /* ---------------------------------------------------------------------- */
    template<template<int,int,int> class LftOp, template<int,int,int> class RgtOp>
    static void initialize(ScalarFieldType FI, double isolevel, ScalarFieldType DI, bool high_order=false) {
      const size_t NI=(NX  )*(NY  )*(NZ  );
      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");
      double dinf=1e12*delx;
      BoolYNFieldType BI("BI", NI);
      mark_bounding_nodes(FI, isolevel, BI);
      VectorFieldType G("G",NI,3);
      get_upwind_grad<LftOp,RgtOp>(FI,isolevel,G);
      ScalarFieldType ddf("ddf",NI);
      Hopsack<NX,NY,NZ>::d2fdn2(FI,ddf);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA (const size_t& n) {
        DI(n)= FI(n)>=isolevel ? dinf : -dinf ;
        if(BI(n)) {
          double MG = sqrt(G(n,0)*G(n,0)+G(n,1)*G(n,1)+G(n,2)*G(n,2));
          // First order anchor
          DI(n) = (FI(n)-isolevel)/MG ;
          // Second order anchor
          if(high_order && std::fabs(ddf(n)*delx/MG/MG/MG)<0.1)
            DI(n)+= 0.5*DI(n)*DI(n)*ddf(n)/MG/MG/MG ;
        } 
      } );
    }

    /* ---------------------------------------------------------------------- */
    /* ---------------------------------------------------------------------- */
    KOKKOS_FUNCTION
    static TUP::tuple<double, double, double>
    get_coeffs(int m, const double dnb[3], const double del[3], const double ap) {
      double aa=0.0, bb=0.0, cc=-1.0/ap/ap;
      for(int i=0; i<m; i++)  {
        aa+= 1.0              /del[i]/del[i] ;
        bb+=-2.0       *dnb[i]/del[i]/del[i] ;
        cc+= 1.0*dnb[i]*dnb[i]/del[i]/del[i] ;
      }
      return TUP::make_tuple(aa,bb,cc);
    }

    template<template<int,int,int> class LftOp, template<int,int,int> class RgtOp>
    static void solve_eikonal(ScalarFieldType FI, double isolevel, ScalarFieldType DI, double dmax=0.0) {
      const size_t NI=(NX  )*(NY  )*(NZ  );
      const size_t NG=(NX+2)*(NY+2)*(NZ+2);
      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");
      const double scale[3]={1/delx,1/dely,1/delz};
      double dinf=1e12*delx;
      double dtol=1e-6*delx;
      if(dmax<=0.0) dmax=2.0*dinf;

      // Define upwind1 as monotone
      bool monotone = false;
      if(std::is_same<LftOp<NX, NY, NZ>, Upwind1M<NX, NY,NZ>>::value) monotone = true;

      // Mark bounding nodes
      BoolYNFieldType BI("BI", NI);
      mark_bounding_nodes(FI, isolevel, BI);

      // To be used for one sided derivatives
      VectorFieldType GP("GP",NI,3);
      VectorFieldType GN("GN",NI,3);

      // If not monotone, fill ghost using 
      // existing first order solution
      ScalarFieldType D1("D1", NG);
      if(!monotone)
        Gossamer<double, NX,NY,NZ, 1,1,1,1,1,1>::fill_ghost(DI,D1,true,dinf);
      int niter=0, nupdt=0;
      do {
        niter++;
        ScalarFieldType D2("D2", NI);
        // If monotone, update D1 at every iteration
        if(monotone)
          Gossamer<double, NX,NY,NZ, 1,1,1,1,1,1>::fill_ghost(DI,D1,true,dinf);

        // Get one sided derivatives
        Denim<NX,NY,NZ,LftOp>::denimxyz(DI,GN,scale);
        Denim<NX,NY,NZ,RgtOp>::denimxyz(DI,GP,scale);

        Kokkos::parallel_for(NI, KOKKOS_LAMBDA (const size_t& n) {
          D2(n)=DI(n);
          if(!BI(n)) {
            double del[3]={delx, dely, delz}, dnb[3];
            const double ap = LftOp<NX,NY,NZ>::ap;

            int i,j,k;
            TUP::tie(i,j,k) = Inego<NX  ,NY  ,NZ           >(n          );
            const int mxl   = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i-1,j  ,k  );
            const int mxr   = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i+1,j  ,k  );
            const int myl   = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j-1,k  );
            const int myr   = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j+1,k  );
            const int mzl   = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j  ,k-1);
            const int mzr   = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j  ,k+1);

            // get nearest neighbor
            if(std::fabs(D1(mxl))<std::fabs(D1(mxr))) dnb[0] = DI(n)-GN(n,0)*delx/ap ;
            else                                      dnb[0] = DI(n)+GP(n,0)*delx/ap ;
            if(std::fabs(D1(myl))<std::fabs(D1(myr))) dnb[1] = DI(n)-GN(n,1)*dely/ap ;
            else                                      dnb[1] = DI(n)+GP(n,1)*dely/ap ;
            if(std::fabs(D1(mzl))<std::fabs(D1(mzr))) dnb[2] = DI(n)-GN(n,2)*delz/ap ;
            else                                      dnb[2] = DI(n)+GP(n,2)*delz/ap ;

            // sort ascending
            if(std::fabs(dnb[0])>std::fabs(dnb[1])) {KE::swap(dnb[0], dnb[1]); KE::swap(del[0], del[1]);}
            if(std::fabs(dnb[0])>std::fabs(dnb[2])) {KE::swap(dnb[0], dnb[2]); KE::swap(del[0], del[2]);}
            if(std::fabs(dnb[1])>std::fabs(dnb[2])) {KE::swap(dnb[1], dnb[2]); KE::swap(del[1], del[2]);}

            // Form Eikonal equation
            double aa, bb, cc;
            double dt;
            TUP::tie(aa,bb,cc)=get_coeffs(3, dnb, del, ap);
            dt = bb*bb-4.0*aa*cc;
            if(std::fabs(dnb[2])>=std::fabs(DI(n)) || dt<0.0) {
              TUP::tie(aa,bb,cc)=get_coeffs(2, dnb, del, ap);
              dt = bb*bb-4.0*aa*cc;
              if(std::fabs(dnb[1])>=std::fabs(DI(n)) || dt<0.0) {
                TUP::tie(aa,bb,cc)=get_coeffs(1, dnb, del, ap);
                dt = bb*bb-4.0*aa*cc;
                if(std::fabs(dnb[0])>=std::fabs(DI(n)) || dt<0.0) {
                  aa=1.0; bb=-2.0*DI(n); cc=0.0;
                  dt = 0.0;
                }
              }
            }
            // Solve Eikonal
            D2(n) = DI(n)>isolevel ? (-bb+sqrt(dt))/2./aa : (-bb-sqrt(dt))/2./aa ;
          } 
        } );

        // Update
        double w=0.5; if(monotone) w=1.0;
        Kokkos::parallel_reduce(NI, KOKKOS_LAMBDA(const size_t& n, int &update) {
          // If monotone, dd is updated value.
          // dm for upw1 has to be two grid points wider
          // to accomodate one full upw2 stencil.
          double dd = monotone ? std::fabs(D2(n)) : std::fabs(DI(n)) ;
          double dm = monotone ? dmax : dmax - 2.0*delx ;
          // Count updates
          if(dd<dm) { // Check if within reinit_band
            if(std::fabs(D2(n)-DI(n))>=dtol) update++;
            DI(n)=DI(n)+w*(D2(n)-DI(n));
          }
        },nupdt);
        nupdt=boost::mpi::all_reduce(globalcomm, nupdt, std::plus<int>());
      } while(nupdt>0 && niter<2000);
      if(globalcomm.rank()==0) printf("Ikat distance computation took %4d iterations\n", niter);
    }

    /* ---------------------------------------------------------------------- */
    // Exists for backward compatability with old first order version
    static void compute_distance(ScalarFieldType FI, double isolevel, ScalarFieldType DI, double dmax=0.0) {
      initialize<ENO2M, ENO2P>(FI, isolevel, DI, false);
      solve_eikonal<Upwind1M, Upwind1P>(FI, isolevel, DI, dmax);
    }

    /* ---------------------------------------------------------------------- */
    static void compute_distance2(ScalarFieldType FI, double isolevel, ScalarFieldType DI, double dmax=0.0) {
      initialize<ENO2M, ENO2P>(FI, isolevel, DI, true);
      solve_eikonal<Upwind1M, Upwind1P>(FI, isolevel, DI, dmax);
      solve_eikonal<Upwind2M, Upwind2P>(FI, isolevel, DI, dmax);
    }

};
#endif
