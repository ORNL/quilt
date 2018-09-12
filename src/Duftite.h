#ifndef DUFTITE_H
#define DUFTITE_H

#include "FDM/Yarn.h"
#include "FDM/Scorzalite.h"
#include "IBM/Ondine.h"
#include "IBM/Shayde.h"
#include "GlobalVariables.h"

template<int NX, int NY, int NZ>
class Duftite {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
  public:
    /* ---------------------------------------------------------------------- */
    static void solve(ScalarFieldType D, ScalarFieldType P) {
      const size_t NP=(NX  )*(NY  )*(NZ  );
      Yarn::ScalarFieldType dPdn ("f", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) { dPdn(n)=0.0; } );
      solve(D, P, dPdn);
    }

    /* ---------------------------------------------------------------------- */
    static void solve(ScalarFieldType D, ScalarFieldType P, ScalarFieldType dPdn) {
      const size_t NP=(NX  )*(NY  )*(NZ  );
      double Ko=0.05; //Flux is given by dP/dn=Ko*Po;
      if ( param.present("DuftiteKo") ) Ko=param.getfloat("DuftiteKo");
      Yarn::ScalarFieldType Pold ("P", NP);
      Kokkos::View<bool *> BB("BB", NP);
      Ikat<NX,NY,NZ>::mark_bounding_nodes(D, 0.0, BB);
      int rank=cartcomm.x.rank();
      int size=cartcomm.x.size();
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
          int      i, j, k;
          TUP::tie(i, j, k) =  Inego<NX, NY, NZ>(n);
          if(rank==0      && i==0   ) P(n)=1.0;
          if(rank==size-1 && i==NX-1) P(n)=1.0;
      } );

      ScalarFieldType Psrf("Psurface", NP);
      Shayde<NX,NY,NZ>::get_surface_value(P,D,dPdn,Psrf);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
          if(BB(n)) dPdn(n)=Ko*Psrf(n);
      } );
      Ondine<NX,NY,NZ>::apply_ibc(P,D,dPdn);

      int niter=0, nupdt=0;
      double dtol=1e-5;
      int maxiter=1000;
      if ( param.present("DuftiteMaxiter") ) maxiter=param.getint("DuftiteMaxiter");
      do {
        niter++;
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) { Pold(n) = P(n); } );
        Scorzalite<NX,NY,NZ>::advance(P);
        int rank=cartcomm.x.rank();
        int size=cartcomm.x.size();
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
            int      i, j, k;
            TUP::tie(i, j, k) =  Inego<NX, NY, NZ>(n);
            if(rank==0      && i==0   ) P(n)=1.0;
            if(rank==size-1 && i==NX-1) P(n)=1.0;
        } );
        ScalarFieldType Psrf("Psurface", NP);
        Shayde<NX,NY,NZ>::get_surface_value(P,D,dPdn,Psrf);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
            if(BB(n)) dPdn(n)=Ko*Psrf(n);
        } );
        Ondine<NX,NY,NZ>::apply_ibc(P,D,dPdn);
        Kokkos::parallel_reduce(NP, KOKKOS_LAMBDA (const size_t& n, int& update) {
            if(D(n)>0.0 && (std::fabs(P(n)-Pold(n)) > dtol) ) update++;
        }, nupdt);
        nupdt=boost::mpi::all_reduce(globalcomm, nupdt, std::plus<double>());
        //if(globalcomm.rank()==0 && niter%10==0) printf("nupdt %6d in %4d iteration\n", nupdt, niter);
      } while(nupdt>0 && niter<maxiter);
      if(globalcomm.rank()==0) printf("Duftite took %4d iterations\n", niter);
    }
};

#endif
