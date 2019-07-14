#ifndef PYRITE_H
#define PYRITE_H 

#include <cfloat>
#include <Kokkos_Core.hpp>
#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "RunParams.h"
#include "GlobalVariables.h"
#include "FDM/Lendl.h"
#include "FDM/SmoothInterface.h"
#include "FDM/MphaseProperties.h"

/* Incompressible flow solver using two-sptep correction method */

template<int NX, int NY, int NZ>
class Pyrite {
  private: 
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;
    typedef Yarn::ScalarFieldType      ScalarFieldType;
    typedef Yarn::VectorFieldType      VectorFieldType;
    typedef Yarn::TensorFieldType      TensorFieldType;
    static const size_type NP=NX*NY*NZ;
    static const size_type NG=(NX+2)*(NY+2)*(NZ+2);

  public:
    // ---------------------------------------------------------------- //
    // Body force term 
    // (applied pressure gradient, surface tension, gravity)
    // ---------------------------------------------------------------- //
    static void add_body_force(ScalarFieldType F, VectorFieldType Fb) {

      double delx = param.getfloat("delx"),
             dely = param.getfloat("dely"),
             delz = param.getfloat("delz");
      double scale[3] = { 1./delx, 1./dely, 1./delz };
      double rho_N = param.present("rho_N") ? param.getfloat("rho_N") : 1.0;
      double rho_P = param.present("rho_P") ? param.getfloat("rho_P") : 1.0;
      // ----------------------------------------------------------------- //

      VectorFieldType    N   ("N"   , NP, 3);
      Denim<NX,NY,NZ,Upwind1P>::denimxyz(F,N,scale);
      ScalarFieldType    K   ("K"   , NP   );
      ScalarFieldType Ff ("Ff", NP);
      double GP, g; 
      double sigma = param.present ("surface_tension") ? 
                     param.getfloat("surface_tension") : 0.0 ;
      double dd = delx; // Representative grid space

      GP = param.present("dPdx") ? param.getfloat("dPdx") : 0.0 ;
      g  = param.present("gx"  ) ? param.getfloat("gx"  ) : 0.0 ;
      Staggered<NX,NY,NZ>::P2U(F,Ff);
      Lendl<NX,NY,NZ>::interface_curvature(Ff,K);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        double rho_f = rho_N + (rho_P-rho_N) *He(Ff(n), dd);
        Fb(n,0)+= -GP                                 // Applied pressure gradient
                 + sigma*K(n)*delta(Ff(n), dd)*N(n,0) // Surface tension
                 + g*rho_f ;                          // Gravity
      } );

      GP = param.present("dPdy") ? param.getfloat("dPdy") : 0.0 ;
      g  = param.present("gy"  ) ? param.getfloat("gy"  ) : 0.0 ;
      Staggered<NX,NY,NZ>::P2V(F,Ff);
      Lendl<NX,NY,NZ>::interface_curvature(Ff,K);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        double rho_f = rho_N + (rho_P-rho_N) *He(Ff(n), dd);
        Fb(n,1)+= -GP                                 // Applied pressure gradient
                 + sigma*K(n)*delta(Ff(n), dd)*N(n,1) // Surface tension
                 + g*rho_f ;                          // Gravity
      } );

      GP = param.present("dPdz") ? param.getfloat("dPdz") : 0.0 ;
      g  = param.present("gz"  ) ? param.getfloat("gz"  ) : 0.0 ;
      Staggered<NX,NY,NZ>::P2W(F,Ff);
      Lendl<NX,NY,NZ>::interface_curvature(Ff,K);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        double rho_f = rho_N + (rho_P-rho_N) *He(Ff(n), dd);
        Fb(n,2)+= -GP                                 // Applied pressure gradient
                 + sigma*K(n)*delta(Ff(n), dd)*N(n,2) // Surface tension
                 + g*rho_f ;                          // Gravity
      } );
    }
};

#endif

