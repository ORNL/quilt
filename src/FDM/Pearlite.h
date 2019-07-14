#ifndef PEARLITE_H
#define PEARLITE_H 

#include <cfloat>
#include <Kokkos_Core.hpp>
#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "RunParams.h"
#include "GlobalVariables.h"
#include "FDM/Staggered.h"

template<int NX, int NY, int NZ>
class Pearlite {
  private: 
    typedef Kokkos::DefaultExecutionSpace::size_type size_type;
    typedef Yarn::ScalarFieldType                     ScalarFieldType;
    typedef Yarn::VectorFieldType                     VectorFieldType;
    typedef Yarn::TensorFieldType                     TensorFieldType;
    typedef typename Yarn::StridedScalarFieldType     StridedScalarFieldType;
    static const size_type NP=NX*NY*NZ;
    static const size_type NG=(NX+1)*(NY+1)*(NZ+1);
    typedef typename Kokkos::View<double**> StaggeredVectorType ;

  public:
    /* --------------------------------------------------------------- */
    // Get shear stress
    // d/dx_q((mu/2)* (du_p/dx_q + du_q/dx_p)) = 
    // d/dx_q( (mu/2)*du_p/dx_q ) + d/dx_q( (mu/2)*du_q/dx_p )
    /* --------------------------------------------------------------- */
    static void add_shear_stress( ScalarFieldType F             ,
                                  StaggeredVectorType Vel ,
                                  VectorFieldType T               ) {

      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      const double delz = param.getfloat("delz");
      const double scale[3] = {1./delx, 1./dely, 1./delz};
      const double dd = delx; // Representative grid space

      // Compute strain rate tensor
      // du_j/dx_i
      TensorFieldType S("StrainRateTensor", NP, 3, 3);
      for (int p=0; p<3; p++) 
        Denim<NX,NY,NZ,Upwind1P>::denimxyz( 
          (StridedScalarFieldType) Kokkos::subview(Vel, Kokkos::ALL, p) ,
          (VectorFieldType) Kokkos::subview(S, Kokkos::ALL(), p, Kokkos::ALL()),
          scale);
      // Fill one ghost layer on the right for strain rate
      TensorFieldType SG("SG", NG, 3, 3);
      for (int p=0; p<3; p++) 
        for (int q=0; q<3; q++)  
          Gossamer<double, NX,NY,NZ, 1,0,1,0,1,0>::fill_ghost(
            Kokkos::subview(S , Kokkos::ALL(), p, q),
            Kokkos::subview(SG, Kokkos::ALL(), p, q) ) ;

      // Get F on corners required in the momentum stencil
      // See schematic in Staggered.h
      TensorFieldType Fm ("Fm", NP, 3, 3);
      Staggered<NX,NY,NZ>::P2M(F,Fm);
      // Fill ghost and compute viscosity
      TensorFieldType Fg("Fg", NG, 3, 3);
      TensorFieldType mug("mug", NG, 3, 3);
      for (int p=0; p<3; p++) {
        for (int q=0; q<3; q++) { 
          Gossamer<double, NX,NY,NZ, 0,1,0,1,0,1>::fill_ghost(
            Kokkos::subview(Fm, Kokkos::ALL(), p, q),
            Kokkos::subview(Fg, Kokkos::ALL(), p, q) ) ;
          Mphase<NX+1,NY+1,NZ+1>::get_viscosity(
            Kokkos::subview(Fg , Kokkos::ALL(), p, q),
            Kokkos::subview(mug, Kokkos::ALL(), p, q) );
        }
      }

      // Add stress term to rhs
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        int i,j,k;
        TUP::tie(i,j,k)=Inego<NX,NY,NZ>(n);
        // Following are local indices for grids with one
        // ghost layer on the left (used for momentum node)
        // and on the right (used for LSF on cell face).
        size_t ngl = Inego<NX+1,NY+1,NZ+1,-1,-1,-1>(i,j,k);
        size_t ngr = Inego<NX+1,NY+1,NZ+1, 0, 0, 0>(i,j,k);

        for (int p=0; p<3; p++) { 
          size_t mgl ; // lft neighbor of ngl
          size_t mgr ; // rgt neighbor of ngr

          // q=0
          mgl = Inego<NX+1,NY+1,NZ+1,-1,-1,-1>(i-1,j  ,k  );
          mgr = Inego<NX+1,NY+1,NZ+1, 0, 0, 0>(i+1,j  ,k  );
          T(n,p) += (  mug(mgr,p,0)*(SG(ngl, p,0)+SG(ngl, 0,p))
                     - mug(ngr,p,0)*(SG(mgl, p,0)+SG(mgl, 0,p)) )/delx ;

          // q=1
          mgl = Inego<NX+1,NY+1,NZ+1,-1,-1,-1>(i  ,j-1,k  );
          mgr = Inego<NX+1,NY+1,NZ+1, 0, 0, 0>(i  ,j+1,k  );
          T(n,p) += (  mug(mgr,p,1)*(SG(ngl, p,1)+SG(ngl, 1,p))
                     - mug(ngr,p,1)*(SG(mgl, p,1)+SG(mgl, 1,p)) )/dely ;

          // q=2
          mgl = Inego<NX+1,NY+1,NZ+1,-1,-1,-1>(i  ,j  ,k-1);
          mgr = Inego<NX+1,NY+1,NZ+1, 0, 0, 0>(i  ,j  ,k+1);
          T(n,p) += (  mug(mgr,p,2)*(SG(ngl, p,2)+SG(ngl, 2,p))
                     - mug(ngr,p,2)*(SG(mgl, p,2)+SG(mgl, 2,p)) )/delz ;

        }
      } );
    }

  // Get strain rate tensor from colocated velocity vector
  static void get_strain_rate( VectorFieldType Vel,
                                ScalarFieldType F,
                                TensorFieldType S ) {

    const double scale[3] = { 1./param.getfloat("delx"), 
                              1./param.getfloat("dely"), 
                              1./param.getfloat("delz") };

    for (int p=0; p<3; p++) {
      ScalarFieldType Vloc("temp", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) { 
        Vloc(n) = Vel(n,p); 
      } );
      Draugr<NX,NY,NZ>::apply_ibc(Vloc,F);
      Denim<NX,NY,NZ,CentDerv2>::denimxyz(
        Vloc, 
        Kokkos::subview(S, Kokkos::ALL(), p, Kokkos::ALL()), 
        scale) ;
    }
  }
};

#endif
