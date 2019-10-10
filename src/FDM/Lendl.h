#ifndef LENDL
#define LENDL

#include "RunParams.h"
#include "FDM/Yarn.h"
#include "FDM/Denim.h"
#include "FDM/CentDerv4.h"
#include "FDM/Cent4Derv.h"

template<int NX, int NY, int NZ>
class Lendl {
  private:
    typedef Yarn::ScalarFieldType           ScalarFieldType;
    typedef Yarn::VectorFieldType           VectorFieldType;
    typedef Yarn::StridedScalarFieldType    Field1DVarType;
    static constexpr int NI=NX*NY*NZ;

  public:
    static void modgrad(ScalarFieldType D, ScalarFieldType MG) {
      double scale[3] = {
       1/param.getfloat("delx"),
       1/param.getfloat("dely"),
       1/param.getfloat("delz") };
      VectorFieldType N("N",NI,3);
      Denim<NX,NY,NZ,CentDerv4>::denimxyz(D,N,scale);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) {
        double tmp=0.0;
        for(int m=0; m<3; m++) tmp+=N(n,m)*N(n,m);
        MG(n)=sqrt(tmp);
      } );
    }

    static void grad(ScalarFieldType D, VectorFieldType N) {
      double scale[3] = {
       1/param.getfloat("delx"),
       1/param.getfloat("dely"),
       1/param.getfloat("delz") };
      Denim<NX,NY,NZ,CentDerv4>::denimxyz(D,N,scale);
    }

    static void normal(ScalarFieldType D, VectorFieldType N) {
      double scale[3] = {
       1/param.getfloat("delx"),
       1/param.getfloat("dely"),
       1/param.getfloat("delz") };
      Denim<NX,NY,NZ,CentDerv4>::denimxyz(D,N,scale);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) {
        double mag=1e-12;
        for(int m=0; m<3; m++) mag+=N(n,m)*N(n,m);
        for(int m=0; m<3; m++) N(n,m)/=sqrt(mag);
      } );
    }

    static void curvature(ScalarFieldType FI, ScalarFieldType K) {
      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      const double delz = param.getfloat("delz");
      const double scale[3] = {1/delx, 1/dely, 1/delz};
      const double scale2[3] = {1/delx/delx, 1/dely/dely, 1/delz/delz};
      ScalarFieldType Dx("Dx",NI);
      ScalarFieldType Dy("Dy",NI);
      ScalarFieldType Dz("Dz",NI);
      ScalarFieldType Dxx("Dxx",NI);
      ScalarFieldType Dyy("Dyy",NI);
      ScalarFieldType Dzz("Dzz",NI);
      ScalarFieldType Dxy("Dxy",NI);
      ScalarFieldType Dyz("Dyz",NI);
      ScalarFieldType Dzx("Dzx",NI);
      Denim<NX,NY,NZ,CentDerv4>::denimx(FI,Dx ,scale[0] );
      Denim<NX,NY,NZ,CentDerv4>::denimy(FI,Dy ,scale[1] );
      Denim<NX,NY,NZ,CentDerv4>::denimz(FI,Dz ,scale[2] );
      Denim<NX,NY,NZ,CentDerv4>::denimy(Dx,Dxy,scale[1] );
      Denim<NX,NY,NZ,CentDerv4>::denimz(Dy,Dyz,scale[2] );
      Denim<NX,NY,NZ,CentDerv4>::denimx(Dz,Dzx,scale[0] );
      Denim<NX,NY,NZ,Cent4Derv>::denimx(FI,Dxx,scale2[0]);
      Denim<NX,NY,NZ,Cent4Derv>::denimy(FI,Dyy,scale2[1]);
      Denim<NX,NY,NZ,Cent4Derv>::denimz(FI,Dzz,scale2[2]);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) {
        K(n)=(  Dxx(n)*(Dy(n)*Dy(n)+Dz(n)*Dz(n))
              + Dyy(n)*(Dz(n)*Dz(n)+Dx(n)*Dx(n))
              + Dzz(n)*(Dx(n)*Dx(n)+Dy(n)*Dy(n)) 
              - 2.0*( Dxy(n)*Dx(n)*Dy(n) + Dyz(n)*Dy(n)*Dz(n) + Dzx(n)*Dz(n)*Dx(n) ))
              / ( pow(Dx(n)*Dx(n) + Dy(n)*Dy(n) + Dz(n)*Dz(n),1.5) +1.0e-12 ) ;
      } );
    }

    static void interface_curvature (
                ScalarFieldType F ,
                ScalarFieldType KI       ) {
       ScalarFieldType K("K",NI  );
       Lendl<NX,NY,NZ>::curvature (F,K);
       Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) {
         double r = 1./(K(n)+1e-12);
         double rc = K(n)>0.0 ? r-F(n) : r+F(n);
         KI(n)=1./rc;
       } );
    }
};

#endif
