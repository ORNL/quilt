#ifndef FLANNEL_H
#define FLANNEL_H 

#include <cfloat>
#include <Kokkos_Core.hpp>
#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "RunParams.h"
#include "GlobalVariables.h"
#include "FDM/Staggered.h"
#include "FDM/Ikat.h"
#include "FDM/Upwind1.h"
#include "IBM/Draugr.h"
#include "IBM/Ondine.h"
#include "FDM/FlowFence.h"
#include "FDM/Scorzalite.h"
#include "FDM/MphaseProperties.h"
#include "FDM/Pearlite.h"
#include "FDM/Bauxite.h"
#include "FDM/Pyrite.h"
#include "FDM/Pisolite.h"

/* ------------------------------------------------------------ */
/*           Multipahse Incompressible Flow Solver              */
/* ------------------------------------------------------------ */
// - Level Set Function for interface tracking
// - Continuum Surface Force method for surface tension
// - Uses projection method to enforce continuity
// - Pressure Poisson Equation solved using SOR
// - Uses Staggered grid arrangement
/* ------------------------------------------------------------ */
// Solves momentum equation given by
// d(rho vec(u))/dt = -grad(P) + (-A + T + Fb)
// where
//   A = grad.(rho vec(u)vec(u))
//   T = grad.(mu ( grad(vec(u)) + Transpose(grad(vec(u))) ))
//   Fb= vec(Fext) + vec(g) + sigma*K*vec(n)*delta(phi)
// For B.C. see AssignFlowBC.h
/* ------------------------------------------------------------ */

template<int NX, int NY, int NZ>
class Flannel {
  private: 
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;
    typedef typename Yarn::ScalarFieldType             ScalarFieldType;
    typedef typename Yarn::VectorFieldType             VectorFieldType;
    typedef typename Yarn::TensorFieldType             TensorFieldType;
    typedef typename Yarn::StridedScalarFieldType      StridedScalarFieldType;
    static const size_type NP=NX*NY*NZ;
    static const bool printstats = true;

    typedef typename Kokkos::View<double**> StaggeredVectorType ;

  public:
    /* ----------------------------------------------------------------- */
    // Predictor
    // d(rho vec(u))/dt = (-A + T + Fb)
    /* ----------------------------------------------------------------- */
    static void calcPredictor( ScalarFieldType F, StaggeredVectorType Vel) {
      ScalarFieldType F0 ("F0", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        F0(n)=F(n);
      } );
      calcPredictor(F0,F,Vel);
    }

    static void calcPredictor( ScalarFieldType F0           ,
                               ScalarFieldType F            ,
                               StaggeredVectorType Vel   ) {

      // Populate rhs incrementally
      VectorFieldType rhs ("rhs" , NP, 3);
      Bauxite <NX,NY,NZ>::add_advection_term (F0, Vel, rhs);
      Pearlite<NX,NY,NZ>::add_shear_stress   (F0, Vel, rhs);
      Pyrite  <NX,NY,NZ>::add_body_force     (F0,      rhs);

      bool two_scale_porosity = param.present("two_scale_porosity") ?
                                param.getbool("two_scale_porosity") :
                                false ;

      if (two_scale_porosity) 
        Pisolite<NX,NY,NZ>::add_porosity_term(F0, Vel, rhs);

      // Interpolate F on velocity nodes
      const double scale[3] = {1.,1.,1.};
      VectorFieldType Ff0  ("Ff0"  , NP, 3);
      VectorFieldType Ffn  ("Ffn"  , NP, 3);
      Staggered<NX,NY,NZ>::P2F(F0, Ff0);
      Staggered<NX,NY,NZ>::P2F(F , Ffn);

      // Compute density on momentum nodes
      VectorFieldType rho0  ("rho0"  , NP, 3);
      VectorFieldType rhon  ("rhon"  , NP, 3);
      for (int p=0; p<3; p++) {
        Mphase<NX,NY,NZ>::get_density(
          Kokkos::subview(Ff0 , Kokkos::ALL(), p),
          Kokkos::subview(rho0, Kokkos::ALL(), p) );
        Mphase<NX,NY,NZ>::get_density(
          Kokkos::subview(Ffn , Kokkos::ALL(), p),
          Kokkos::subview(rhon, Kokkos::ALL(), p) );
      }

      // Compute intermediate velocity
      double dt = param.getfloat("timestepsize");
      double dd  = param.getfloat("delx") ;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        for (int p=0; p<3; p++) 
          Vel(n,p) = Vel(n,p)*rho0(n,p)/rhon(n,p) 
                   + dt*rhs(n,p)/rhon(n,p);
      } );
    }
    /* ----------------------------------------------------------------- */

    static void calcPredictor( ScalarFieldType F , 
                               StridedScalarFieldType U ,
                               StridedScalarFieldType V ,
                               StridedScalarFieldType W   ) {
      ScalarFieldType F0("F0", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
        F0(n)=F(n); 
      } );
      StaggeredVectorType Vel ("Vel", NP, 3) ;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        Vel(n,0) = U(n);
        Vel(n,1) = V(n);
        Vel(n,2) = W(n);
      } );
      calcPredictor(F0,F,Vel);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        U(n) = Vel(n,0);
        V(n) = Vel(n,1);
        W(n) = Vel(n,2);
      } );
    }

    static void calcPredictor( ScalarFieldType F0, 
                               ScalarFieldType F ,
                               StridedScalarFieldType U ,
                               StridedScalarFieldType V ,
                               StridedScalarFieldType W   ) {
      StaggeredVectorType Vel ("Vel", NP, 3) ;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        Vel(n,0) = U(n);
        Vel(n,1) = V(n);
        Vel(n,2) = W(n);
      } );
      calcPredictor(F0,F,Vel);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        U(n) = Vel(n,0);
        V(n) = Vel(n,1);
        W(n) = Vel(n,2);
      } );
    }

    // Polymorphic function for single phase flow
    static void calcPredictor( StridedScalarFieldType U,
                               StridedScalarFieldType V,
                               StridedScalarFieldType W  ) {
      ScalarFieldType F ("F" , NP);
      ScalarFieldType F0("F0", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
        F(n)=F0(n)=1e12; 
      } );
      StaggeredVectorType Vel ("Vel", NP, 3) ;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        Vel(n,0) = U(n);
        Vel(n,1) = V(n);
        Vel(n,2) = W(n);
      } );
      calcPredictor(F0,F,Vel);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        U(n) = Vel(n,0);
        V(n) = Vel(n,1);
        W(n) = Vel(n,2);
      } );
    }
    static void calcPredictor( StaggeredVectorType Vel) {
      ScalarFieldType F ("F" , NP);
      ScalarFieldType F0("F0", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
        F(n)=F0(n)=1e12; 
      } );
      calcPredictor(F0,F,Vel);
    }
    /* ----------------------------------------------------------------- */

    /* ----------------------------------------------------------------- */
    // Corrector
    // d(rho vec(u))/dt = -grad(P)
    /* ----------------------------------------------------------------- */
    static void calcCorrector( ScalarFieldType        F      , 
                               StaggeredVectorType Vel ,
                               ScalarFieldType P        ) {

      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      const double delz = param.getfloat("delz");
      const double scale[3] = {1./delx, 1./dely, 1./delz};

      // Compute pressure gradient on velocity nodes
      VectorFieldType dP("dP", NP, 3);
      Denim<NX,NY,NZ,Upwind1P>::denimxyz(P,dP,scale);

      // Interpolate F on velocity nodes
      VectorFieldType Ff  ("Ff"  , NP, 3);
      Staggered<NX,NY,NZ>::P2F(F,Ff);

      // Compute density on momentum node
      VectorFieldType rhof ("rhof", NP, 3);
      for (int p=0; p<3; p++)
        Mphase<NX,NY,NZ>::get_density(
          Kokkos::subview(Ff  , Kokkos::ALL(), p),
          Kokkos::subview(rhof, Kokkos::ALL(), p) );

      // Correct the velocities
      double dt = param.getfloat("timestepsize");
      double dd = delx;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        for (int p=0; p<3; p++) 
          Vel(n,p)-=dt*dP(n,p)/rhof(n,p);
      } );
    }

    static void calcCorrector( ScalarFieldType F , 
                               StridedScalarFieldType U ,
                               StridedScalarFieldType V ,
                               StridedScalarFieldType W ,
                               ScalarFieldType P   ) {
      StaggeredVectorType Vel ("Vel", NP, 3) ;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        Vel(n,0) = U(n);
        Vel(n,1) = V(n);
        Vel(n,2) = W(n);
      } );
      calcCorrector(F,Vel,P);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        U(n) = Vel(n,0);
        V(n) = Vel(n,1);
        W(n) = Vel(n,2);
      } );
    }

    // Polymorphic function for single phase flow
    static void calcCorrector( StridedScalarFieldType U,
                               StridedScalarFieldType V,
                               StridedScalarFieldType W,
                               ScalarFieldType P  ) {
      ScalarFieldType F("F", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
        F(n) = 1e12 ; 
      } );
      StaggeredVectorType Vel ("Vel", NP, 3) ;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        Vel(n,0) = U(n);
        Vel(n,1) = V(n);
        Vel(n,2) = W(n);
      } );
      calcCorrector(F,Vel,P);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        U(n) = Vel(n,0);
        V(n) = Vel(n,1);
        W(n) = Vel(n,2);
      } );
    }
    static void calcCorrector( StaggeredVectorType Vel,
                               ScalarFieldType P  ) {
      ScalarFieldType F("F", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
        F(n) = 1e12 ; 
      } );
      calcCorrector(F,Vel,P);
    }
    /* ----------------------------------------------------------------- */

    /* ----------------------------------------------------------------- */
    // Pressure Poisson Equation
    // grad.(grad(P)/rho) = grad.vec(u)
    /* ----------------------------------------------------------------- */
    static void solvePPE( ScalarFieldType F,
                          StridedScalarFieldType U,
                          StridedScalarFieldType V,
                          StridedScalarFieldType W, 
                          ScalarFieldType P  ) {
      StaggeredVectorType Vel ("Vel", NP, 3) ;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        Vel(n,0) = U(n);
        Vel(n,1) = V(n);
        Vel(n,2) = W(n);
      } );
      solvePPE(F,Vel,P);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        U(n) = Vel(n,0);
        V(n) = Vel(n,1);
        W(n) = Vel(n,2);
      } );
    }

    static void solvePPE( StridedScalarFieldType U,
                          StridedScalarFieldType V,
                          StridedScalarFieldType W,
                          ScalarFieldType P  ) {
      ScalarFieldType F("F", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
        F(n)=1e12; 
      } );
      solvePPE(F,U,V,W,P);
    }

    static void solvePPE( StaggeredVectorType Vel,
                          ScalarFieldType P  ) {
      ScalarFieldType F("F", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
        F(n)=1e12; 
      } );
      solvePPE(F,Vel,P);
    }
     
    static void solvePPE( ScalarFieldType F            ,
                          StaggeredVectorType Vel,
                          ScalarFieldType P              ) {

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
      const int maxiter=2000;
      int niter=0, nupdt=0;
      double tol = param.present ("PPE_tol") ? 
                   param.getfloat("PPE_tol") : 
                   1.0e-3*delx ;
      do {
        niter++;

        // Store current pressure values
        ScalarFieldType Po("Po", NP);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
          Po(n)=P(n); 
        } );

        // Solve PPE at each iteration
        //Scorzalite<NX,NY,NZ>::advance(P,f,rho);
        Scorzalite<NX,NY,NZ>::advance(P,f,RP,RM);
        FlowFence<NX,NY,NZ>::apply_bc(
          Kokkos::subview(Vel, Kokkos::ALL(), 0),
          Kokkos::subview(Vel, Kokkos::ALL(), 1),
          Kokkos::subview(Vel, Kokkos::ALL(), 2),
          P,
          "pressure");

        // Error check and update
        Kokkos::parallel_reduce(NX*NY*NZ, 
          KOKKOS_LAMBDA(const size_t n, int& update) {
            if(std::fabs(P(n)-Po(n))>tol) update++;
          }, Kokkos::Sum<int>(nupdt)
        );
        nupdt=boost::mpi::all_reduce(
          globalcomm, nupdt, std::plus<int>()
        );

      } while(nupdt>0 && niter<maxiter);
      if(niter%100==0 && printstats && globalcomm.rank()==0) printf("PPE took %6d iterations\n", niter);
    }
    /* ----------------------------------------------------------------- */
};

#endif

