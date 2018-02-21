#ifndef LEGRANDITE_H
#define LEGRANDITE_H

#include "FDM/Inego.h"

template<int NX, int NY, int NZ, int NH=0>//2nd order
class Legrandite {
  public:
    /* ---------------------------------------------------------------------- */
    static void interpolate(Yarn::ScalarFieldType F, Yarn::VectorFieldType loc, Yarn::ScalarFieldType P){
      static const size_t NP=NX*NY*NZ;
      interpolate(NP, F, loc, P);
    }

    /* ---------------------------------------------------------------------- */
    static void interpolate(int NL, Yarn::ScalarFieldType F, Yarn::VectorFieldType loc, Yarn::ScalarFieldType P){
      /* ---------------------------------------------------------------------- */
      assert(  F.dimension_0()==(NX+1+2*NH)*(NY+1+2*NH)*(NZ+1+2*NH));
      assert(loc.dimension_0()==NL);
      assert(  P.dimension_0()==NL);
      Kokkos::parallel_for(NL, KOKKOS_LAMBDA(const size_t& n) {
          int ix=floor(loc(n,0));
          int jy=floor(loc(n,1));
          int kz=floor(loc(n,2));
          double cx[2*NH+2], cy[2*NH+2], cz[2*NH+2];
          double lcv[3];
          for(int m=0; m<3; m++) lcv[m]=loc(n,m);
          polyconstants(ix, jy, kz, lcv, cx, cy, cz);
          P(n)=0.0;
          for(int k=-NH; k<2+NH; k++) {
            for(int j=-NH; j<2+NH; j++) {
              for(int i=-NH; i<2+NH; i++) {
                size_t n1=Inego<NX+1+2*NH, NY+1+2*NH, NZ+1+2*NH, -NH, -NH, -NH>(ix+i, jy+j, kz+k);
                P(n)+=cx[NH+i]*cy[NH+j]*cz[NH+k]*F(n1);
          } } }
      } );
    }
    /* ---------------------------------------------------------------------- */
    static void interpolate(int NV, Yarn::VectorFieldType F, Yarn::VectorFieldType loc, Yarn::VectorFieldType P){
      /* ---------------------------------------------------------------------- */
      static const size_t NP=NX*NY*NZ;
      assert(F.dimension_0()==(NX+1+2*NH)*(NY+1+2*NH)*(NZ+1+2*NH));
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
          int ix=floor(loc(n,0));
          int jy=floor(loc(n,1));
          int kz=floor(loc(n,2));
          double cx[2*NH+2], cy[2*NH+2], cz[2*NH+2];
          double lcv[3];
          for(int m=0; m<3; m++) lcv[m]=loc(n,m);
          polyconstants(ix, jy, kz, lcv, cx, cy, cz);

          for(int l=0; l<NV; l++) {
          P(n,l)=0.0;
          for(int k=-NH; k<2+NH; k++) {
            for(int j=-NH; j<2+NH; j++) {
              for(int i=-NH; i<2+NH; i++) {
                size_t n1=Inego<NX+1+2*NH, NY+1+2*NH, NZ+1+2*NH, -NH, -NH, -NH>(ix+i, jy+j, kz+k);
                P(n,l)+=cx[NH+i]*cy[NH+j]*cz[NH+k]*F(n1,l);
          } } }
          }
      } );
    }
    /* ---------------------------------------------------------------------- */
    KOKKOS_FUNCTION
    static void polyconstants(int ix, int jy, int kz, double* lcv, double* cx, double* cy, double *cz){
      for(int i=-NH; i<2+NH; i++) {
        cx[NH+i]=1.0;
        for(int m=-NH; m<2+NH; m++) {
          if(m!=i) cx[NH+i]*=(lcv[0]-double(ix+m))/double(i-m);
      } }
      for(int j=-NH; j<2+NH; j++) {
        cy[NH+j]=1.0;
        for(int m=-NH; m<2+NH; m++) {
          if(m!=j) cy[NH+j]*=(lcv[1]-double(jy+m))/double(j-m);
      } }
      for(int k=-NH; k<2+NH; k++) {
        cz[NH+k]=1.0;
        for(int m=-NH; m<2+NH; m++) {
          if(m!=k) cz[NH+k]*=(lcv[2]-double(kz+m))/double(k-m);
      } }
    }
};

#endif
