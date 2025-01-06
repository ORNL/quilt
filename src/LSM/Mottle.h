#ifndef MOTTLE_H
#define MOTTLE_H

#include <assert.h>
#include <set>
#include <boost/serialization/set.hpp>
#include <Kokkos_UnorderedMap.hpp>
#include "FDM/Yarn.h"
#include "FDM/Gossamer.h"

using Kokkos::Experimental::min;
#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template<size_t NX, size_t NY, size_t NZ>
class Mottle {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Kokkos::View<size_t *>   IndexFieldType;

  public:
    typedef Kokkos::View<int    *>   ColorFieldType;

    /* ---------------------------------------------------------------------- */
    static void colorize(ScalarFieldType FI, ColorFieldType CI) {
      const size_t NI= NX   * NY   * NZ   ;
      const size_t NG=(NX+2)*(NY+2)*(NZ+2);
      ScalarFieldType FG("FG", NG);
      Gossamer<double, NX, NY, NZ, 1, 1, 1, 1, 1, 1>::fill_ghost(FI, FG);

      //Initialize index
      IndexFieldType II("II", NI);
      int myrank=globalcomm.rank();
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) {
        II(n)=myrank*NX*NY*NZ+n;
      } );

      int iter=0, nupdt;
      do {
        iter++;
        IndexFieldType IG("IG", NG);
        Gossamer<size_t, NX, NY, NZ, 1, 1, 1, 1, 1, 1>::fill_ghost(II, IG);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) {
          int      i, j, k;
          TUP::tie(i, j, k) =   Inego<NX  , NY  , NZ              >(n            ) ;
          size_t        mg0 =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k  ) ;
          size_t        mxl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i-1, j  , k  ) ;
          size_t        mxr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i+1, j  , k  ) ;
          size_t        myl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j-1, k  ) ;
          size_t        myr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j+1, k  ) ;
          size_t        mzl =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k-1) ;
          size_t        mzr =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k+1) ;
          if ( FG(mg0)*FG(mxl) > 0.0 ) II(n)=min(II(n),IG(mxl));
          if ( FG(mg0)*FG(mxr) > 0.0 ) II(n)=min(II(n),IG(mxr));
          if ( FG(mg0)*FG(myl) > 0.0 ) II(n)=min(II(n),IG(myl));
          if ( FG(mg0)*FG(myr) > 0.0 ) II(n)=min(II(n),IG(myr));
          if ( FG(mg0)*FG(mzl) > 0.0 ) II(n)=min(II(n),IG(mzl));
          if ( FG(mg0)*FG(mzr) > 0.0 ) II(n)=min(II(n),IG(mzr));
        } );

        Kokkos::parallel_reduce(NI, KOKKOS_LAMBDA(const size_t& n, int& update) {
          int      i, j, k;
          TUP::tie(i, j, k) =   Inego<NX  , NY  , NZ              >(n            ) ;
          size_t        ng  =   Inego<NX+2, NY+2, NZ+2, -1, -1, -1>(i  , j  , k  ) ;
          if(II(n) != IG(ng)) update++;
        }, nupdt);
        nupdt=boost::mpi::all_reduce(globalcomm, nupdt, std::plus<int>());
        if(globalcomm.rank()==0) printf("rsa iter %d nupdt %d\n", iter, nupdt);
      } while(nupdt>0);

      // Turn the solved index to a set and use the set index as the color
      using stlmap_type=std::set<size_t>;
      stlmap_type map;

      {
        using kokkosmap_type=Kokkos::UnorderedMap<size_t, void>;
        kokkosmap_type dmap(100'000);//up to 100,000 unique colors
        kokkosmap_type::HostMirror hmap;
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) {
          auto result=dmap.insert(II(n));
          assert(!result.failed());
        } );
        Kokkos::deep_copy(hmap, dmap);
        //Turn the Kokkos set to a STL set
        for(size_t n=0; n<hmap.capacity(); n++) if(hmap.valid_at(n)) map.insert(hmap.key_at(n));
        //I wish I knew how to gather to a set without needing a vector - Ramanan 09/14/2022
        std::vector<stlmap_type> mapg;
        gather(globalcomm, map, mapg, 0);
        if(globalcomm.rank()==0) for (auto m:mapg) map.merge(m);
        broadcast(globalcomm, map, 0);
      }
      if(globalcomm.rank()==0) printf("Mottle solved %zu distinct regions\n", map.size());

      { //Copy the global set back to Kokkos through host
        using kokkosmap_type=Kokkos::UnorderedMap<size_t, int>;
        kokkosmap_type dmap(map.size());
        kokkosmap_type::HostMirror hmap;
        for(auto m:map) hmap.insert(m, std::distance(map.begin(), map.find(m)));
        Kokkos::deep_copy(dmap, hmap);
        Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t& n) {
          auto pos=dmap.find(II(n));
          assert(dmap.valid_at(pos));
          CI(n)=dmap.value_at(pos);
        });
      }
    }
    /* ---------------------------------------------------------------------- */
};
#endif
