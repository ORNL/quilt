#ifndef GYPSUM_H
#define GYPSUM_H
#include "Hackmanite.h"
#include "FDM/Burlap.h"
#include "FDM/Suede.h"

template<int NX, int NY, int NZ>
class Gypsum {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
  public:
    /* ---------------------------------------------------------------------- */
    static void calcSpeed(ScalarFieldType D, ScalarFieldType S){
      const size_t NP=(NX  )*(NY  )*(NZ  );
      Kokkos::View<bool *> BB("BB", NP);
      Kokkos::View<bool *> BI("BI", NP);

      Ikat<NX, NY, NZ>::mark_bounding_nodes(D, 0.0, BB);
      Burlap<NX,NY,NZ>::diffuse_extracell  (D, 0.0, BI);

      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
        S(n)=0.0;
        if( BB(n) && BI(n) ) S(n)=1.0;
      } );
    Suede<NX,NY,NZ>::propagate(D, S);
    }

    /* ---------------------------------------------------------------------- */
    static void calcSpeed(ScalarFieldType D, ScalarFieldType P, ScalarFieldType dPdn, ScalarFieldType S){
      const size_t NP=(NX  )*(NY  )*(NZ  );
      Kokkos::View<bool *> BB("BB", NP);
      Kokkos::View<bool *> BI("BI", NP);
      ScalarFieldType Psrf("Psrf", NP);

      Ikat<NX, NY, NZ>::mark_bounding_nodes(D, 0.0, BB);
      Burlap<NX,NY,NZ>::diffuse_extracell  (D, 0.0, BI);
      Shayde<NX,NY,NZ>::get_surface_value(P,D,dPdn,Psrf);

      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
        S(n)=0.0;
        if( BB(n) && BI(n) ) S(n)=Psrf(n);
      } );
      Suede<NX,NY,NZ>::propagate(D, S);
    }
};

#endif

