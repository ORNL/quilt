#ifndef SUEDE_H
#define SUEDE_H

#include "FDM/Yarn.h"
#include "FDM/Gossamer.h"
#include "GlobalVariables.h"
#include "FDM/Ikat.h"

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
class Suede {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    typedef Kokkos::View<bool *>  BoolYNFieldType;

  public:
    static void propagate(ScalarFieldType DI, ScalarFieldType S, double dmax=-1.0) {
      const size_t itermax=2000;
      const size_t NI=(NX  )*(NY  )*(NZ  );
      const size_t NG=(NX+2)*(NY+2)*(NZ+2);
      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");
      double dinf=1e12*delx;
      if(dmax<0.0) dmax=dinf;
      double dtol=1e-8;
      BoolYNFieldType BI("BI", NI);
      Ikat<NX,NY,NZ>::mark_bounding_nodes(DI, 0.0, BI);
      int niter=0, nupdt=0;
      ScalarFieldType DG("DG", NG);
      Gossamer<double,NX,NY,NZ,1,1,1,1,1,1>::fill_ghost(DI,DG,true,dinf);
      do {
        ScalarFieldType SG("SG", NG);
        Gossamer<double,NX,NY,NZ,1,1,1,1,1,1>::fill_ghost(S, SG);
        ScalarFieldType S2("S2", NI);
        niter++;
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA (const size_t& n) { if(!BI(n)) {
            int      i, j, k;
            TUP::tie(i, j, k) =   Inego<NX  , NY  , NZ              >(n            ) ;
            const size_t  mxl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i-1, j  , k  ) ;
            const size_t  mxr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i+1, j  , k  ) ;
            const size_t  myl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j-1, k  ) ;
            const size_t  myr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j+1, k  ) ;
            const size_t  mzl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k-1) ;
            const size_t  mzr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k+1) ;

            double dnb1, dnb2, dnb3;
            double snb1, snb2, snb3;
            double del1=delx, del2=dely, del3=delz;
            if(std::fabs(DG(mxl))<std::fabs(DG(mxr))) {dnb1=DG(mxl);snb1=SG(mxl);} else {dnb1=DG(mxr);snb1=SG(mxr);}
            if(std::fabs(DG(myl))<std::fabs(DG(myr))) {dnb2=DG(myl);snb2=SG(myl);} else {dnb2=DG(myr);snb2=SG(myr);}
            if(std::fabs(DG(mzl))<std::fabs(DG(mzr))) {dnb3=DG(mzl);snb3=SG(mzl);} else {dnb3=DG(mzr);snb3=SG(mzr);}

            // Arrange in ascending order
            if(std::fabs(dnb1)>std::fabs(dnb2)) {KE::swap(dnb1, dnb2);KE::swap(snb1, snb2);KE::swap(del1, del2);}
            if(std::fabs(dnb1)>std::fabs(dnb3)) {KE::swap(dnb1, dnb3);KE::swap(snb1, snb3);KE::swap(del1, del3);}
            if(std::fabs(dnb2)>std::fabs(dnb3)) {KE::swap(dnb2, dnb3);KE::swap(snb2, snb3);KE::swap(del2, del3);}

            const double di=DI(n);
            double aa, bb, news;
            aa=      (di-dnb1)/del1/del1 +      (di-dnb2)/del2/del2 +      (di-dnb3)/del3/del3 ;
            bb= snb1*(di-dnb1)/del1/del1 + snb2*(di-dnb2)/del2/del2 + snb3*(di-dnb3)/del3/del3 ;
            if(std::fabs(aa)<1e-12/delx || std::fabs(dnb3)>=std::fabs(di)){
            aa=      (di-dnb1)/del1/del1 +      (di-dnb2)/del2/del2 ;
            bb= snb1*(di-dnb1)/del1/del1 + snb2*(di-dnb2)/del2/del2 ;
            }
            if(std::fabs(aa)<1e-12/delx || std::fabs(dnb2)>=std::fabs(di)){
              if(std::fabs(dnb1)>=std::fabs(di)) { news=S(n); } else { news=snb1; }
            } else {
              news=bb/aa;
            }
            S2(n)=news;
        } } );
        Kokkos::parallel_reduce(NI, KOKKOS_LAMBDA(const size_t& n, int &update) { if(!BI(n)) {
         if(std::fabs(DI(n))<dmax && std::fabs(S2(n)-S(n))>dtol) { update++; S(n)=S2(n); }
        } } ,nupdt);
        nupdt=boost::mpi::all_reduce(globalcomm, nupdt, std::plus<int>());
      } while(nupdt>0 && niter<itermax);
      if(globalcomm.rank()==0 && niter>=itermax) { printf("Suede did not converge\n"); exit(EXIT_FAILURE); }
      if(globalcomm.rank()==0) printf("Suede took %d iterations\n", niter);
    }
};
#endif
