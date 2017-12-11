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
    static void calcRHS(ScalarFieldType F, ScalarFieldType dFdt){
      const size_t NP=(NX  )*(NY  )*(NZ  );
      ScalarFieldType      D ("D" , NP);
      ScalarFieldType      S ("S" , NP);
      Kokkos::View<bool *> BB("BB", NP);
      Kokkos::View<bool *> BI("BI", NP);

      Ikat<NX, NY, NZ>::mark_bounding_nodes(F, 0.0, BB);
      Ikat<NX, NY, NZ>::compute_distance   (F, 0.0, D);
      Burlap<NX,NY,NZ>::diffuse_extracell  (F, 0.0, BI);

      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
        S(n)=-1.0;
        if(BB(n)) {
          if(BI(n)) S(n)=1.0; else S(n)=0.0;
        }
      } );
    Suede<NX,NY,NZ>::propagate(D, S);
    Hackmanite<NX,NY,NZ>::calcRHS(D, S, dFdt);
    }
};

#endif

