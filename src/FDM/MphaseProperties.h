#ifndef MPHASEPROP
#define MPHASEPROP

#include "GlobalVariables.h"
#include "FDM/Yarn.h"
#include "FDM/SmoothInterface.h"

template<int NX, int NY, int NZ>
class Mphase {
  private: 
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;
    typedef Yarn::StridedScalarFieldType      StridedScalarFieldType;
    static const size_type NP=NX*NY*NZ;

  public:
    // ---------------------------------------------------------------- //
    // Get properties using level set function
    // ---------------------------------------------------------------- //
    static void get_density(StridedScalarFieldType F, StridedScalarFieldType R) {
      double dd  = param.getfloat("delx") ;
      double rho_N = param.present("rho_N") ? param.getfloat("rho_N") : 1.0;
      double rho_P = param.present("rho_P") ? param.getfloat("rho_P") : 1.0;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        R(n)=rho_N + (rho_P-rho_N)*He(F(n),dd) ;
      } );
    }

    static void get_viscosity(StridedScalarFieldType F, StridedScalarFieldType M) {
      double dd  = param.getfloat("delx") ;
      double mu_N = param.present("mu_N") ? param.getfloat("mu_N") : 0.0;
      double mu_P = param.present("mu_P") ? param.getfloat("mu_P") : 0.0;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        M(n)=mu_N + (mu_P-mu_N)*He(F(n),dd) ;
      } );
    }
    // ---------------------------------------------------------------- //
} ;


#endif
