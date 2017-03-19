#ifndef IKAT_H
#define IKAT_H

#include "FDM/Yarn.h"
#include "FDM/Gossamer.h"
#include "GlobalVariables.h"
#include "FDM/Denim.h"
#include "CentDerv2.h"

#if defined(__CUDACC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template<size_t NX, size_t NY, size_t NZ>
class Ikat {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    typedef Denim<NX,NY,NZ,CentDerv2> Deriv;

  public:
    /* ---------------------------------------------------------------------- */
    /* ---------------------------------------------------------------------- */
    /* ---------------------------------------------------------------------- */
    static void compute_distance(ScalarFieldType FI, double isolevel, ScalarFieldType DI, double dmax=0.0) {
      const size_t NI=(NX  )*(NY  )*(NZ  );
      const size_t NG=(NX+1)*(NY+1)*(NZ+1);
      const size_t NH=(NX+2)*(NY+2)*(NZ+2);
      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");
      double dinf=1e12*delx;
      double dtol=1e-3*delx;
      if(dmax<=0.0) dmax=dinf; //if dmax is not specified or negative, use something very large

      assert(FI.dimension_0()==NI);
      assert(DI.dimension_0()==NI);

      Yarn::ScalarFieldType FG("FG", NG);
      Gossamer<double, NX, NY, NZ, 0, 1, 0, 1, 0, 1>::fill_ghost(FI, FG);
      int MX=NX+1;
      int MY=NY+1;
      int MZ=NZ+1;
      if(cartcomm.x.rank()==cartcomm.x.size()-1 && 
            param.present("periodic_x") && !param.getbool("periodic_x")) MX=NX;
      if(cartcomm.y.rank()==cartcomm.y.size()-1 && 
            param.present("periodic_y") && !param.getbool("periodic_y")) MY=NY;
      if(cartcomm.z.rank()==cartcomm.z.size()-1 && 
            param.present("periodic_z") && !param.getbool("periodic_z")) MZ=NZ;

      Kokkos::View<bool *> BI("BI", NI);
      {
      Kokkos::View<bool *> BG("BG", NG);
      Kokkos::View<bool *> BH("BH", NH);

      Kokkos::parallel_for(NG, KOKKOS_LAMBDA(const size_t& n) { BG(n)=false; } );
      Kokkos::parallel_for(NG, KOKKOS_LAMBDA(const size_t& n) {
          int      i,j,k;
          TUP::tie(i,j,k) = Inego<NX+1,NY+1,NZ+1>(n);
          if( i<MX-1) {
            size_t n1     = Inego<NX+1,NY+1,NZ+1>(i+1, j  , k  );
            if( (FG(n)<isolevel) != (FG(n1)<isolevel) ) BG(n)=BG(n1)=true;
          }
          if( j<MY-1) {
            size_t n1     = Inego<NX+1,NY+1,NZ+1>(i  , j+1, k  );
            if( (FG(n)<isolevel) != (FG(n1)<isolevel) ) BG(n)=BG(n1)=true;
          }
          if( k<MZ-1) {
            size_t n1     = Inego<NX+1,NY+1,NZ+1>(i  , j  , k+1);
            if( (FG(n)<isolevel) != (FG(n1)<isolevel) ) BG(n)=BG(n1)=true;
          }
      } );

      Gossamer<bool, NX+1, NY+1, NZ+1, 1, 0, 1, 0, 1, 0>::fill_ghost(BG, BH, true, false);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA (const size_t& n){
          int      i, j, k;
          TUP::tie(i, j, k) =   Inego<NX  , NY  , NZ              >(n            ) ;
          size_t          m =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k  ) ;
                      BI(n) =BH(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k  ));
          if(i==0   ) BI(n)|=BH(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i-1, j  , k  ));
          if(i==NX-1) BI(n)|=BH(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i+1, j  , k  ));
          if(j==0   ) BI(n)|=BH(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j-1, k  ));
          if(j==NY-1) BI(n)|=BH(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j+1, k  ));
          if(k==0   ) BI(n)|=BH(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k-1));
          if(k==NZ-1) BI(n)|=BH(Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k+1));
      } );
      }

      {
      const double scale[3]={1.0/delx, 1.0/dely, 1.0/delz};
      VectorFieldType gradF("gradF", NI, 3);
      Deriv::denimxyz(FI, gradF, scale);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA (const size_t& n) {
        DI(n)=dinf;//rsa perhaps leave the original distance as it is?
        if(BI(n)) {
          double mag_grad=sqrt(gradF(n,0)*gradF(n,0)+gradF(n,1)*gradF(n,1)+gradF(n,2)*gradF(n,2));
          DI(n)=std::fabs((FI(n)-isolevel)/mag_grad);
          if(DI(n)>delx) DI(n)=delx; //rsa need a better initialization through Tricot ratio
        }
      } );
      }
      int niter=0, nupdt=0;
      do {
        niter++;
        ScalarFieldType DH("DH", NH);
        Gossamer<double, NX, NY, NZ, 1, 1, 1, 1, 1, 1>::fill_ghost(DI, DH, true, dinf);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA (const size_t& n) { if(!BI(n)) {
            int      i, j, k;
            TUP::tie(i, j, k) =   Inego<NX  , NY  , NZ              >(n            ) ;
            size_t        mxl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i-1, j  , k  ) ;
            size_t        mxr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i+1, j  , k  ) ;
            size_t        myl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j-1, k  ) ;
            size_t        myr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j+1, k  ) ;
            size_t        mzl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k-1) ;
            size_t        mzr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k+1) ;
            double dnb1, dnb2, dnb3;
            double del1, del2, del3;
            if(DH(mxl)<DH(mxr)) { dnb1=DH(mxl); } else { dnb1=DH(mxr); } del1=delx;
            if(DH(myl)<DH(myr)) { dnb2=DH(myl); } else { dnb2=DH(myr); } del2=dely;
            if(DH(mzl)<DH(mzr)) { dnb3=DH(mzl); } else { dnb3=DH(mzr); } del3=delz;
            if(dnb1>dnb2) {std::swap(dnb1, dnb2); std::swap(del1, del2);}
            if(dnb1>dnb3) {std::swap(dnb1, dnb3); std::swap(del1, del3);}
            if(dnb2>dnb3) {std::swap(dnb2, dnb3); std::swap(del2, del3);}
            double aa, bb, cc, dt, newd;
            aa=     1.0          /del1/del1+1.0          /del2/del2+1.0          /del3/del3;
            bb=    -2.0*dnb1     /del1/del1-2.0*dnb2     /del2/del2-2.0*dnb3     /del3/del3;
            cc=-1.0+1.0*dnb1*dnb1/del1/del1+1.0*dnb2*dnb2/del2/del2+1.0*dnb3*dnb3/del3/del3;
            dt=bb*bb-4.0*aa*cc;
            if(dt<0){
            aa=     1.0          /del1/del1+1.0          /del2/del2;
            bb=    -2.0*dnb1     /del1/del1-2.0*dnb2     /del2/del2;
            cc=-1.0+1.0*dnb1*dnb1/del1/del1+1.0*dnb2*dnb2/del2/del2;
            dt=bb*bb-4.0*aa*cc;
            }
            if(dt<0){
              newd=dnb1+del1;
            } else {
              newd=(-bb+sqrt(dt))/2.0/aa;
            }
            DI(n)=newd;
        } } );
        Kokkos::parallel_reduce(NI, KOKKOS_LAMBDA (const size_t& n, int& update) {
            int      i, j, k;
            TUP::tie(i, j, k) =   Inego<NX  , NY  , NZ              >(n      ) ;
            size_t          m =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i, j, k) ;
            if(DI(n)<DH(m)-dtol && !BI(n) ) {
              DH(m)=DI(n);
              if(DI(n)<=dmax) update++;
            };
        }, nupdt);
        nupdt=boost::mpi::all_reduce(globalcomm, nupdt, boost::mpi::maximum<int>());
        if(globalcomm.rank()==0) printf("Ikat distance computation iteration:%4d updates:%4d\n", niter, nupdt);
      } while(nupdt>0);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA (const size_t& n){ if(FI(n)<isolevel) DI(n)=-DI(n); } );
      return;
    }
};
#endif
