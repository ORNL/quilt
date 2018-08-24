#ifndef HOPSACK_H
#define HOPSACK_H

#include "FDM/Yarn.h"
#include "GlobalVariables.h"
#include "FDM/CentDerv2.h"
#include "FDM/Cent2Derv.h"
#include "FDM/Upwind1.h"
#include "FDM/Average1.h"

template<int NX, int NY, int NZ>
class Hopsack {
  private:
    static const int NI=NX*NY*NZ;
    static const int NG=(NX+2)*(NY+2)*(NZ+2);

    typedef typename Yarn::ScalarFieldType           ScalarFieldType; 
    typedef typename Yarn::VectorFieldType           VectorFieldType; 
    typedef typename Yarn::StridedScalarFieldType    Field1DVarType;

  public:

    /* ------------------- Functions required for d2fdn2 ----------------------------------- */
    static void get_dF(ScalarFieldType f, ScalarFieldType df, const double scale, const int p) {
        assert(!(p<0 || p>2));
        if(p==0) Denim<NX,NY,NZ,Upwind1P>::denimx(f,df,scale);
        if(p==1) Denim<NX,NY,NZ,Upwind1P>::denimy(f,df,scale);
        if(p==2) Denim<NX,NY,NZ,Upwind1P>::denimz(f,df,scale);
    }

    static void get_cross_avg(ScalarFieldType f, ScalarFieldType df, const int p) {
        assert(!(p<0 || p>2));
        if(p==0) Denim<NX,NY,NZ,Average1P>::denimx(f,df,1.0);
        if(p==1) Denim<NX,NY,NZ,Average1P>::denimy(f,df,1.0);
        if(p==2) Denim<NX,NY,NZ,Average1P>::denimz(f,df,1.0);
    }

    static void get_avg_m(ScalarFieldType f, ScalarFieldType df, const int p) {
        assert(!(p<0 || p>2));
        if(p==0) Denim<NX,NY,NZ,Average1M>::denimx(f,df,1.0);
        if(p==1) Denim<NX,NY,NZ,Average1M>::denimy(f,df,1.0);
        if(p==2) Denim<NX,NY,NZ,Average1M>::denimz(f,df,1.0);
    }

    static void cross_derivative(ScalarFieldType f, const int p, const int q, Field1DVarType ddf, const double scale[3]) {
      Yarn::ScalarFieldType F1("F1",NI);
      Yarn::ScalarFieldType F2("F2",NI);
      get_dF(f,F1,scale[p],p);
      get_dF(f,F2,scale[q],q);
      Yarn::ScalarFieldType F12("F12",NI);
      get_dF(F1,F12,scale[q],q);
      ScalarFieldType F1A("F1A",NI);
      ScalarFieldType F2A("F2A",NI);
      get_cross_avg(F2,F2A,p);
      get_cross_avg(F1,F1A,q);
      ScalarFieldType G("G", NI);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) {
        G(n)=F1A(n)*F2A(n)*F12(n);
      } );
      ScalarFieldType G1("G1",NI);
      ScalarFieldType G12("G12",NI);
      get_avg_m(G ,G1 ,p);
      get_avg_m(G1,G12,q);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { ddf(n)=G12(n); } );
    } ;

    static void secnd_derivative(ScalarFieldType f, const int p, Field1DVarType ddf, const double scale[3]) {
      if(p<0 || p>2) exit(EXIT_FAILURE);
      ScalarFieldType df("df",NI);
      if(p==0) { Denim<NX,NY,NZ,Cent2Derv>::denimx(f ,ddf,scale[0]*scale[0]);
                 Denim<NX,NY,NZ,CentDerv2>::denimx(f ,df ,scale[0]         ); }
      if(p==1) { Denim<NX,NY,NZ,Cent2Derv>::denimy(f ,ddf,scale[1]*scale[1]);
                 Denim<NX,NY,NZ,CentDerv2>::denimy(f ,df ,scale[1]         ); }
      if(p==2) { Denim<NX,NY,NZ,Cent2Derv>::denimz(f ,ddf,scale[2]*scale[2]);
                 Denim<NX,NY,NZ,CentDerv2>::denimz(f ,df ,scale[2]         ); }
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) {
        ddf(n)*=df(n)*df(n);
      } );
    } ;
    /* ------------------------------------------------------------------------------------- */
    /* ------------------------------------------------------------------------------------- */

    
    /* ------------------------------------- Hessian --------------------------------------- */
    static void d2fdn2(ScalarFieldType f, ScalarFieldType ddf) {
      const double delx = param.getfloat("delx");
      const double dely = param.getfloat("dely");
      const double delz = param.getfloat("delz");

      const double scale[3]={ 1./delx, 1./dely, 1./delz };
      Yarn::TensorFieldType T("T", NX*NY*NZ, 3,3);
      Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) { ddf(n)=0.0; } );
      Field1DVarType T1[3][3] = {
        { 
          Kokkos::subview(T,Kokkos::ALL(),0,0),
          Kokkos::subview(T,Kokkos::ALL(),0,1),
          Kokkos::subview(T,Kokkos::ALL(),0,2)
        },
        { 
          Kokkos::subview(T,Kokkos::ALL(),1,0),
          Kokkos::subview(T,Kokkos::ALL(),1,1),
          Kokkos::subview(T,Kokkos::ALL(),1,2)
        },
        { 
          Kokkos::subview(T,Kokkos::ALL(),2,0),
          Kokkos::subview(T,Kokkos::ALL(),2,1),
          Kokkos::subview(T,Kokkos::ALL(),2,2)
        }
      };
      for(int a=0; a<3; a++) {
        for(int b=0; b<3; b++) {
          if(a==b) secnd_derivative(f,a,  T1[a][b],scale);
          if(a!=b) cross_derivative(f,a,b,T1[a][b],scale);
          Kokkos::parallel_for(NI, KOKKOS_LAMBDA(const size_t n) {
            ddf(n)+=T(n,a,b);
          } );
        }
      }
    } ;
    /* ------------------------------------------------------------------------------------- */
    /* ------------------------------------------------------------------------------------- */
};
#endif
