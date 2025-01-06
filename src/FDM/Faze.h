#ifndef FAZE_H
#define FAZE_H

#include "GlobalVariables.h"
#include "RunParams.h"
#include "FDM/Yarn.h"
#include "FDM/Inego.h"
#include "FDM/Ikat.h"
#include "FDM/Denim.h"
#include "FDM/Dexter.h"
#include "IBM/Draugr.h"
#include "IBM/Igrad.h"
#include "IBM/Ondine.h"
#include "FDM/Suede.h"
#include "FDM/Lendl.h"
#include "FDM/FazeProp.h"
#include "FDM/Embroid.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

template<int NX, int NY, int NZ>
class Faze {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    typedef Kokkos::View<bool *>  BoolYNFieldType;
    static const size_t NP=NX*NY*NZ;
    static const size_t NG=(NX+2)*(NY+2)*(NZ+2);

  public:
    /* ----------------------------------------------------------------------- */
    // Interface speed using Stefan condition: S=[k*dTdn]
    // [.] indicates jump across the front.
    /* ----------------------------------------------------------------------- */

    // Varying interface temperature
    static void get_interface_speed_at_bounding_nodes( 
             ScalarFieldType F , 
             ScalarFieldType T , 
             ScalarFieldType TI, 
             ScalarFieldType S                       ) {
      const double delx = param.getfloat("delx");
      ScalarFieldType GP("GP", NP);
      ScalarFieldType GN("GN", NP);

      Igrad<NX,NY,NZ>::get_interface_gradient(T,F,GP,TI,false);
      Igrad<NX,NY,NZ>::get_interface_gradient(T,F,GN,TI,true );

      Kokkos::View<bool *> BI("BI", NP);
      Ikat<NX,NY,NZ>::mark_bounding_nodes(F,0.0,BI);

      Kokkos::View<bool *> BB("BB", NP);

      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        BB(n) = BI(n) && F(n)>=0.0 ? true : false ;
      } );
      Suede<NX,NY,NZ>::propagate(F,GP,2.0*delx);

      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        BB(n) = BI(n) && F(n)< 0.0 ? true : false ;
      } );
      Suede<NX,NY,NZ>::propagate(F,GN,2.0*delx);

      double ks = FazeProp::ks();
      double kl = FazeProp::kl();
      double L  = FazeProp::L() ;

      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        S(n)=0.0;
        if(BI(n)) S(n)=(ks*GN(n)-kl*GP(n))/L;
      } );
    }

    static void get_interface_speed(
           ScalarFieldType F , 
           ScalarFieldType T , 
           ScalarFieldType TI, 
           ScalarFieldType S       ) {
      get_interface_speed_at_bounding_nodes(F,T,TI,S);
      double dmax=1e12 ;
      double delx=param.getfloat("delx");
      if(param.present("reinit_band_num_cells")) { 
         double rcells = param.getfloat("reinit_band_num_cells");
         dmax=(rcells-4.0)*delx ;
      }
      Suede<NX,NY,NZ>::propagate(F,S,dmax);
    }

    // Uniform interface temperature
    static void get_interface_speed_at_bounding_nodes (
          ScalarFieldType F , 
          ScalarFieldType T ,
          double Tm         , 
          ScalarFieldType S                           ) {
      ScalarFieldType TI("TI", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        TI(n)=Tm;
      } );
      get_interface_speed_at_bounding_nodes(F,T,TI,S);
    }

    static void get_interface_speed (
            ScalarFieldType F ,
            ScalarFieldType T ,
            double Tm         ,
            ScalarFieldType S       ) {
      ScalarFieldType TI("TI", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        TI(n)=Tm;
      } );
      get_interface_speed(F,T,TI,S);
    }
    /* ----------------------------------------------------------------------- */

    /* ----------------------------------------------------------------------- */
    // Computes interface temperature given by Gibbs-Thompson equation:
    // TI = Tm - sigma*K - mu*S 
    /* ----------------------------------------------------------------------- */
    static void get_interface_curvature (
               ScalarFieldType F ,
               ScalarFieldType KI       ) {
      ScalarFieldType K("K",NP  );
      Lendl<NX,NY,NZ>::curvature (F,K);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        double r = 1./(K(n)+1e-12);
        double rc = K(n)>0.0 ? r-F(n) : r+F(n);
        KI(n)=1./rc;
      } );
    }

    // Anisotropy in 2D
    static void get_interface_temperature (
             ScalarFieldType F ,
             ScalarFieldType TI,
             ScalarFieldType S ,
             FazeProp A                 ) {
      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      const double delz = param.getfloat("delz");
      VectorFieldType N("N", NP, 3);
      Lendl<NX,NY,NZ>::normal(F,N);
      double mu = A.mu(); 
      double Tm = A.Tm();
      ScalarFieldType KI ("KI", NP); // interface curvature
      get_interface_curvature(F,KI);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        // theta is angle in 2D
        const double theta=atan2(N(n,1),N(n,0));
        const double sigma=A.sigma(theta);
        const double mu   =A.mu_a(theta);
        TI(n)=Tm-sigma*KI(n)-mu*S(n);
      } );
    }

    // No anisotropy
    static void get_interface_temperature (
             ScalarFieldType F ,
             ScalarFieldType TI,
             ScalarFieldType S            ) {
      FazeProp A;
      get_interface_temperature(F,TI,S,A);
    }
    /* ----------------------------------------------------------------------- */
};

#endif
