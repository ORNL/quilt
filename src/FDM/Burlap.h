#ifndef BURLAP_H
#define BURLAP_H

#include "FDM/Yarn.h"
#include "FDM/Gossamer.h"
#include "FDM/Ikat.h"

#if defined(__CUDACC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template<size_t NX, size_t NY, size_t NZ>
class Burlap {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    typedef Kokkos::View<bool *>  BoolYNFieldType;

  public:
    /* ---------------------------------------------------------------------- */
    static void diffuse(ScalarFieldType FI, double isolevel, BoolYNFieldType BI) {
      const size_t NI= NX   * NY   * NZ   ;
      const size_t NG=(NX+2)*(NY+2)*(NZ+2);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) { BI(n)=false; } );
      ScalarFieldType FG("FG", NG);
      Gossamer<double, NX, NY, NZ, 1, 1, 1, 1, 1, 1>::fill_ghost(FI, FG);

      int iter=0, nupdt;
      do {
        iter++;
        int update=0;
        BoolYNFieldType BG("BG", NG);
        Gossamer<bool, NX, NY, NZ, 1, 1, 1, 1, 1, 1>::fill_ghost(BI, BG, true, true);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) { if(!BI(n)) {
          int      i, j, k;
          TUP::tie(i, j, k) =   Inego<NX  , NY  , NZ              >(n            ) ;
          size_t        mg0 =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k  ) ;
          size_t        mxl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i-1, j  , k  ) ;
          size_t        mxr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i+1, j  , k  ) ;
          size_t        myl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j-1, k  ) ;
          size_t        myr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j+1, k  ) ;
          size_t        mzl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k-1) ;
          size_t        mzr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k+1) ;
          if ( !BI(n) && FG(mg0)*FG(mxl) >= 0.0 && BG(mxl) ) BI(n)=true;
          if ( !BI(n) && FG(mg0)*FG(mxr) >= 0.0 && BG(mxr) ) BI(n)=true;
          if ( !BI(n) && FG(mg0)*FG(myl) >= 0.0 && BG(myl) ) BI(n)=true;
          if ( !BI(n) && FG(mg0)*FG(myr) >= 0.0 && BG(myr) ) BI(n)=true;
          if ( !BI(n) && FG(mg0)*FG(mzl) >= 0.0 && BG(mzl) ) BI(n)=true;
          if ( !BI(n) && FG(mg0)*FG(mzr) >= 0.0 && BG(mzr) ) BI(n)=true;
        } } );

        Kokkos::parallel_reduce(NI, KOKKOS_LAMBDA(const size_t& n, int& update) {
          int      i, j, k;
          TUP::tie(i, j, k) =   Inego<NX  , NY  , NZ              >(n            ) ;
          size_t        ng  =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k  ) ;
          if(BI(n) && !BG(ng)) update++;
        }, nupdt);
        nupdt=boost::mpi::all_reduce(globalcomm, nupdt, std::plus<int>());
      } while(nupdt>0);
    }

    /* ---------------------------------------------------------------------- */
    static void diffuse_extracell(ScalarFieldType FI, double isolevel, BoolYNFieldType BI) {
      const size_t NI= NX   * NY   * NZ   ;
      const size_t NG=(NX+2)*(NY+2)*(NZ+2);
      BoolYNFieldType BB("BB",NI);
      BoolYNFieldType BD("BD",NI);
      BoolYNFieldType BG("BG",NG);
      Ikat<NX,NY,NZ>::mark_bounding_nodes(FI,isolevel,BB);
      diffuse(FI, isolevel, BD);
      Gossamer<bool,NX,NY,NZ,1,1,1,1,1,1>::fill_ghost(BD,BG);

      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) { BI(n)=BD(n); if(BB(n)) {
        int      i,j,k;
        TUP::tie(i,j,k)= Inego<NX  ,NY  ,NZ           >(n          ) ;
        int mxl        = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i-1,j  ,k  ) ;
        int mxr        = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i+1,j  ,k  ) ;
        int myl        = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j-1,k  ) ;
        int myr        = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j+1,k  ) ;
        int mzl        = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j  ,k-1) ;
        int mzr        = Inego<NX+2,NY+2,NZ+2,-1,-1,-1>(i  ,j  ,k+1) ;
        if(BG(mxl) || BG(mxr) || BG(myl) || BG(myr) || BG(mzl) || BG(mzr) ) BI(n)=true;
        } } );
    }
};
#endif
