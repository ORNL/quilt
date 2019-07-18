#ifndef GOTHAM_H
#define GOTHAM_H

#include "GlobalVariables.h"
#include "RunParams.h"
#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "FDM/Dexter.h"
#include "IBM/Draugr.h"

template<int NX, int NY, int NZ>
class Gotham {
  private:
    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    typedef Kokkos::View<bool *>  BoolYNFieldType;
    static const size_t NP=NX*NY*NZ;

  public:
    static void calcRHS ( ScalarFieldType T  , 
                          ScalarFieldType K  ,
                          ScalarFieldType RHS ) {
      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      const double delz = param.getfloat("delz");
      const double scale[3] = {1./delx, 1./dely, 1./delz};
      const double dummy[3] = {1.     , 1.     , 1.     };

      VectorFieldType GN ("GN", NP, 3) ;
      VectorFieldType GP ("GP", NP, 3) ;
      Denim<NX,NY,NZ,Upwind1M>::denimxyz(T,GN,scale) ;
      Denim<NX,NY,NZ,Upwind1P>::denimxyz(T,GP,scale) ;

      VectorFieldType KN ("KN", NP, 3) ;
      VectorFieldType KP ("KP", NP, 3) ;
      Denim<NX,NY,NZ,Average1M>::denimxyz(K, KN, dummy) ;
      Denim<NX,NY,NZ,Average1P>::denimxyz(K, KP, dummy) ;

      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        RHS(n) = ( KP(n,0)*GP(n,0) - KN(n,0)*GN(n,0) )/delx +
                 ( KP(n,1)*GP(n,1) - KN(n,1)*GN(n,1) )/dely +
                 ( KP(n,2)*GP(n,2) - KN(n,2)*GN(n,2) )/delz  ;
      } );
    }

    // Varying interface temperature
    // Liquid region:  F >= 0
    // Solid region:   F <  0
    static void calcRHS ( ScalarFieldType F  , 
                          ScalarFieldType T  , 
                          ScalarFieldType TI , 
                          ScalarFieldType RHS ) {
      {
        ScalarFieldType R_tmp("RHS", NP);
        double kl = param.present("liquid_thermal_conductivity") ? 
                    param.getfloat("liquid_thermal_conductivity") : 1.0 ;
        ScalarFieldType TP ("TP", NP);
        Dexter<NX,NY,NZ>::mask_field(F,0.0,T,TP,false);
        Draugr<NX,NY,NZ>::apply_ibc(TP,F,false,TI);
        calcRHS(TP,kl,R_tmp);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
          if(F(n)>=0.0) RHS(n)=R_tmp(n);
        } );
      }
      {
        ScalarFieldType R_tmp("RHS", NP);
        double ks = param.present("solid_thermal_conductivity") ?
                    param.getfloat("solid_thermal_conductivity") : 1.0 ;
        ScalarFieldType TN ("TN", NP);
        Dexter<NX,NY,NZ>::mask_field(F,0.0,T,TN,true);
        Draugr<NX,NY,NZ>::apply_ibc(TN,F,true,TI);
        calcRHS(TN,ks,R_tmp);
        Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
          if(F(n)< 0.0) RHS(n)=R_tmp(n);
        } );
      }
    }

    // Constant interface temperature
    static void calcRHS ( ScalarFieldType F  , 
                          ScalarFieldType T  , 
                          const double Tm    , 
                          ScalarFieldType RHS ) {
      ScalarFieldType TI("TI", NP);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        TI(n)=Tm;
      } );
      calcRHS(F,T,TI,RHS);
    } 

    // Constant thermal conductivity
    static void calcRHS ( ScalarFieldType T   ,
                          double k            ,
                          ScalarFieldType RHS ) {
      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      const double delz = param.getfloat("delz");
      const double scale[3] = {1./delx/delx, 1./dely/dely, 1./delz/delz};
      VectorFieldType tmp("tmp", NP, 3);
      Denim<NX,NY,NZ,Cent2Derv>::denimxyz(T,tmp,scale);
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t n) {
        RHS(n)= k*( tmp(n,0)+tmp(n,1)+tmp(n,2) ) ;
      } ) ;
    }
      
};

#endif
