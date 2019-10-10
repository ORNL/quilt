#ifndef FERRITE_H
#define FERRITE_H 

#include <cfloat>
#include <Kokkos_Core.hpp>
#include "FDM/Yarn.h"
#include "RunParams.h"
#include "GlobalVariables.h"
#include "FDM/Flannel.h"
#include "FDM/Ikat.h"
#include "FDM/FlowFence.h"
#include "FDM/Scorzalite.h"
#include "IBM/Ondine.h"
#include "IBM/Noslip.h"

/* Incompressible flow solver using two-sptep correction method */

template<int NX, int NY, int NZ>
class Ferrite {
  private: 
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;
    typedef Yarn::ScalarFieldType      ScalarFieldType;
    typedef Yarn::VectorFieldType      VectorFieldType;
    typedef Yarn::TensorFieldType      TensorFieldType;
    typedef Yarn::StridedScalarFieldType      StridedScalarFieldType;
    static const size_type NP=NX*NY*NZ;
    static const bool printstats = true;

  public:
    /* ---------------------------------------------------------------- */
    // Predictor
    /* ---------------------------------------------------------------- */
    static void calcPredictor(ScalarFieldType F,
                              VectorFieldType Vel ) {
      Noslip<NX,NY,NZ>::apply_ibc(F,
        Kokkos::subview(Vel, Kokkos::ALL(), 0),
        Kokkos::subview(Vel, Kokkos::ALL(), 1),
        Kokkos::subview(Vel, Kokkos::ALL(), 2) );
      ScalarFieldType F0 = F ;
      Flannel<NX,NY,NZ>::calcPredictor(F0, F, Vel);
    }
    static void calcPredictor(ScalarFieldType F, 
                              StridedScalarFieldType U, 
                              StridedScalarFieldType V, 
                              StridedScalarFieldType W) {
      // Apply boundary condition on the immersed surface
      Noslip<NX,NY,NZ>::apply_ibc(F,U,V,W);
      ScalarFieldType F0 = F ;
      Flannel<NX,NY,NZ>::calcPredictor(F0,F,U,V,W);
    }
    /* ---------------------------------------------------------------- */

    /* ---------------------------------------------------------------- */
    // Corrector
    /* ---------------------------------------------------------------- */
    static void calcCorrector(ScalarFieldType F, 
                              StridedScalarFieldType U, 
                              StridedScalarFieldType V, 
                              StridedScalarFieldType W, 
                              ScalarFieldType P) {
      Flannel<NX,NY,NZ>::calcCorrector(F,U,V,W,P);
    }
    static void calcCorrector(ScalarFieldType F, VectorFieldType Vel,
                     ScalarFieldType P) {
      Flannel<NX,NY,NZ>::calcCorrector(F, Vel, P);
    }
    /* ---------------------------------------------------------------- */

    /* ---------------------------------------------------------------- */
    // PPE solve
    /* ---------------------------------------------------------------- */
    static void solvePPE( ScalarFieldType F  ,
                          VectorFieldType Vel,
                          ScalarFieldType P  ) {

      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      const double delz = param.getfloat("delz");
      const double scale[3] = {1./delx, 1./dely, 1./delz} ;

      // Compute velocity gradient at P nodes
      VectorFieldType GVel("gradV", NP, 3);
      Denim<NX,NY,NZ,Upwind1M>::denimx(
        Kokkos::subview( Vel, Kokkos::ALL(), 0),
        Kokkos::subview(GVel, Kokkos::ALL(), 0),
        scale[0]);
      Denim<NX,NY,NZ,Upwind1M>::denimy(
        Kokkos::subview( Vel, Kokkos::ALL(), 1),
        Kokkos::subview(GVel, Kokkos::ALL(), 1),
        scale[1]);
      Denim<NX,NY,NZ,Upwind1M>::denimz(
        Kokkos::subview( Vel, Kokkos::ALL(), 2),
        Kokkos::subview(GVel, Kokkos::ALL(), 2),
        scale[2]);

      // Calculate rhs of Pressure Poisson Equation
      ScalarFieldType f("f", NP);
      double dt = param.getfloat("timestepsize");
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        for (int p=0; p<3; p++) f(n)+= GVel(n,p)/dt ;
      } );
      FlowFence<NX,NY,NZ>::apply_bc(
        Kokkos::subview(Vel, Kokkos::ALL(), 0),
        Kokkos::subview(Vel, Kokkos::ALL(), 1),
        Kokkos::subview(Vel, Kokkos::ALL(), 2),
        P,
        "pressure");

      // Compute density at face nodes
      VectorFieldType RP("RP", NP, 3);
      VectorFieldType RM("RM", NP, 3);
      {
        VectorFieldType FP("FP", NP, 3);
        VectorFieldType FM("FM", NP, 3);
        Staggered<NX,NY,NZ>::AverageXYZP(F,FP);
        Staggered<NX,NY,NZ>::AverageXYZM(F,FM);
        for (int p=0; p<3; p++) {
            Mphase<NX,NY,NZ>::get_density(
              Kokkos::subview(FP, Kokkos::ALL(), p),
              Kokkos::subview(RP, Kokkos::ALL(), p) );
            Mphase<NX,NY,NZ>::get_density(
              Kokkos::subview(FM, Kokkos::ALL(), p),
              Kokkos::subview(RM, Kokkos::ALL(), p) );
        }
      }

      // Iterative solve for pressure
      const int maxiter=4000;
      int niter=0, nupdt=0;
      double tol = param.present("PPE_tol") ? 
                   param.getfloat("PPE_tol") : 
                   1e-3*delx ;
      do {
        niter++;

        // Apply boundary condition on the immersed surface
        Ondine<NX,NY,NZ>::apply_ibc(P,F);

        // Store current pressure values
        ScalarFieldType Po("Po", NP);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
          Po(n)=P(n); 
        } );

        // Solve PPE at each iteration
        Scorzalite<NX,NY,NZ>::advance(P,f,RP,RM);
        FlowFence<NX,NY,NZ>::apply_bc(Vel, P,"pressure");

        // Error check and update
        Kokkos::parallel_reduce(NX*NY*NZ, 
          KOKKOS_LAMBDA(const size_t n, int& update) {
            if(F(n)>0.0 && std::fabs(P(n)-Po(n))>tol) update++;
          }, Kokkos::Sum<int>(nupdt)
        );
        nupdt=boost::mpi::all_reduce(
         globalcomm, nupdt, std::plus<int>()
        );

      } while(nupdt>0 && niter<maxiter);
      if(niter%100==0 && printstats && globalcomm.rank()==0) printf("PPE took %6d iterations\n", niter);
    }

    static void solvePPE( ScalarFieldType F,
                          StridedScalarFieldType U,
                          StridedScalarFieldType V,
                          StridedScalarFieldType W, 
                          ScalarFieldType P  ) {
      VectorFieldType Vel ("Vel", NP, 3) ;
      Kokkos::subview(Vel, Kokkos::ALL(), 0) = U;
      Kokkos::subview(Vel, Kokkos::ALL(), 1) = V;
      Kokkos::subview(Vel, Kokkos::ALL(), 2) = W;
      
      solvePPE(F,Vel,P);
    }
    /* ---------------------------------------------------------------- */
};

#endif

