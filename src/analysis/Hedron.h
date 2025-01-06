#ifndef HEDRON_H
#define HEDRON_H

#include <assert.h>
#include "FDM/Yarn.h"
#include "FDM/Inego.h"
#include "GlobalVariables.h"
#include "RunParams.h"
#include "FDM/Corduroy.h"
#include "FDM/Gossamer.h"
#include "analysis/Tricot.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
  #include <thrust/tuple.h>
  namespace TUP=thrust;
#else
  #include <tuple>
  namespace TUP=std;
#endif

// Computes volume of a polyhedron made up of triangulated isosurface and partial cell faces.

template <int NX, int NY, int NZ>
class Hedron {
 private:
    size_t NP=NX*NY*NZ;
    size_t NG=(NX+1)*(NY+1)*(NZ+1);

    typedef Yarn::ScalarFieldType ScalarFieldType;
    typedef Yarn::VectorFieldType VectorFieldType;
    typedef Kokkos::View<int *> IndexType;

 public:
    ScalarFieldType compute_volume(ScalarFieldType FI, double isolevel) {
      ScalarFieldType V("V", NP);
      ScalarFieldType F("F", NG);
      Gossamer<double, NX, NY, NZ, 0, 1, 0, 1, 0, 1>::fill_ghost(FI, F);

      std::vector<int> triT=Tricot<NX, NY, NZ>::triTable();
      std::vector<int> facT=facTable();

      IndexType triTable("triTable", 256*16);
      IndexType facTable("facTable",  16*8 );

      IndexType::HostMirror triTableHost=Kokkos::create_mirror_view(triTable);
      IndexType::HostMirror facTableHost=Kokkos::create_mirror_view(facTable);

      for (int i=0; i<256; i++) {
        for (int m=0; m<16; m++) {
          triTableHost(i*16+m)=triT.at(i*16+m);
        }
      }

      for (int i=0; i<16; i++) {
        for (int m=0; m<8; m++) {
          facTableHost(i*8+m)=facT.at(i*8+m);
        }
      }

      Kokkos::deep_copy(triTable, triTableHost);
      Kokkos::deep_copy(facTable, facTableHost);

      bool x_last = ( cartcomm.x.rank()==cartcomm.x.size()-1 );
      bool y_last = ( cartcomm.y.rank()==cartcomm.y.size()-1 );
      bool z_last = ( cartcomm.z.rank()==cartcomm.z.size()-1 );
      bool periodic_x = param.getbool("periodic_x");
      bool periodic_y = param.getbool("periodic_y");
      bool periodic_z = param.getbool("periodic_z");
      size_t MX=NX+1, MY=NY+1, MZ=NZ+1;
      if (!periodic_x && x_last) MX-=1;
      if (!periodic_y && y_last) MY-=1;
      if (!periodic_z && z_last) MZ-=1;

      double delx=param.getfloat("delx");
      double dely=param.getfloat("dely");
      double delz=param.getfloat("delz");
      double scale = delx*dely*delz;
      Kokkos::parallel_for(NP, KOKKOS_LAMBDA(const size_t& n) {
        V(n) = scale* ( get_tri_volume(n,F,isolevel,triTable)
                      + get_fac_volume(n,F,isolevel,facTable) );
      } );
      return V;
    }

// ---------------------- Compute volume contribution from triangulated surface ---------------------
    KOKKOS_FUNCTION
    static double get_tri_volume(size_t n, ScalarFieldType F, double isolevel, IndexType triTable) {
      size_t iH,jH,kH;
      TUP::tie(iH,jH,kH)=Inego<NX,NY,NZ>(n);
      size_t nTri;
      double P[45];
      get_tri_points(n, F, isolevel, nTri, P, triTable);
      double H[3] = { (double) iH,
                      (double) jH,
                      (double) kH };

      double V=0.0;
      for (int i=0; i<9*nTri; i+=9) {

       // Normal vector of the plane, n = (n1<i> + n2<j> + n3<k>)/nm
       double u[3], v[3];
       u[0]=P[i+3]-P[i  ]; u[1]=P[i+4]-P[i+1]; u[2]=P[i+5]-P[i+2];
       v[0]=P[i+6]-P[i  ]; v[1]=P[i+7]-P[i+1]; v[2]=P[i+8]-P[i+2];

       double n1,n2,n3;
       n1 = u[1]*v[2] - u[2]*v[1];
       n2 = u[2]*v[0] - u[0]*v[2];
       n3 = u[0]*v[1] - u[1]*v[0];
       double nm = sqrt(n1*n1+n2*n2+n3*n3);
       n1/=nm; n2/=nm; n3/=nm;

       if(nm>1e-6) { // To avoid duplicate points
        double a=sqrt( (P[i  ]-P[i+3])*(P[i  ]-P[i+3]) +
                       (P[i+1]-P[i+4])*(P[i+1]-P[i+4]) +
                       (P[i+2]-P[i+5])*(P[i+2]-P[i+5]) );
        double b=sqrt( (P[i+3]-P[i+6])*(P[i+3]-P[i+6]) +
                       (P[i+4]-P[i+7])*(P[i+4]-P[i+7]) +
                       (P[i+5]-P[i+8])*(P[i+5]-P[i+8]) );
        double c=sqrt( (P[i+6]-P[i  ])*(P[i+6]-P[i  ]) +
                       (P[i+7]-P[i+1])*(P[i+7]-P[i+1]) +
                       (P[i+8]-P[i+2])*(P[i+8]-P[i+2]) );

        double s=0.5*(a+b+c);
        double A=sqrt(s*(s-a)*(s-b)*(s-c));

        double d1,d2,d3; // Position vector from H -> P
        d1 = P[i  ]-H[0];
        d2 = P[i+1]-H[1];
        d3 = P[i+2]-H[2];
        double D=d1*n1+d2*n2+d3*n3;

        V+=D*A/3;
       }
      }

      return V;
    }

// ---------------------- Get points on triangulated isosurface ---------------------
    KOKKOS_FUNCTION
    static void get_tri_points(size_t n, ScalarFieldType F, double isolevel, size_t& nTri, double (&P_)[45], IndexType tT) {
      size_t i,j,k;
      TUP::tie(i,j,k)=Inego<NX,NY,NZ>(n);

      size_t nx0y0z0=Inego<NX+1,NY+1,NZ+1>(i  ,j  ,k  );
      size_t nxpy0z0=Inego<NX+1,NY+1,NZ+1>(i+1,j  ,k  );
      size_t nx0ypz0=Inego<NX+1,NY+1,NZ+1>(i  ,j+1,k  );
      size_t nx0y0zp=Inego<NX+1,NY+1,NZ+1>(i  ,j  ,k+1);
      size_t nxpypz0=Inego<NX+1,NY+1,NZ+1>(i+1,j+1,k  );
      size_t nxpy0zp=Inego<NX+1,NY+1,NZ+1>(i+1,j  ,k+1);
      size_t nx0ypzp=Inego<NX+1,NY+1,NZ+1>(i  ,j+1,k+1);
      size_t nxpypzp=Inego<NX+1,NY+1,NZ+1>(i+1,j+1,k+1);

      int nCub=0;
      if (F(nx0y0z0) < isolevel) nCub |= 1;
      if (F(nxpy0z0) < isolevel) nCub |= 2;
      if (F(nxpy0zp) < isolevel) nCub |= 4;
      if (F(nx0y0zp) < isolevel) nCub |= 8;
      if (F(nx0ypz0) < isolevel) nCub |= 16;
      if (F(nxpypz0) < isolevel) nCub |= 32;
      if (F(nxpypzp) < isolevel) nCub |= 64;
      if (F(nx0ypzp) < isolevel) nCub |= 128;

      int nVert=0;
      for (int m=0; m<16; m++) { nVert+=(tT(nCub*16+m)!=-1); }
      int nt=nVert/3;
      nTri=nt;

      int itP=0;
      for (int m=0; m<nVert; m++) {
        size_t L, U;
        switch (tT(nCub*16+m)) {
         case 0:   L=nx0y0z0; U=nxpy0z0; break;
         case 1:   L=nxpy0z0; U=nxpy0zp; break;
         case 2:   L=nxpy0zp; U=nx0y0zp; break;
         case 3:   L=nx0y0zp; U=nx0y0z0; break;
         case 4:   L=nx0ypz0; U=nxpypz0; break;
         case 5:   L=nxpypz0; U=nxpypzp; break;
         case 6:   L=nxpypzp; U=nx0ypzp; break;
         case 7:   L=nx0ypzp; U=nx0ypz0; break;
         case 8:   L=nx0y0z0; U=nx0ypz0; break;
         case 9:   L=nxpy0z0; U=nxpypz0; break;
         case 10:  L=nxpy0zp; U=nxpypzp; break;
         case 11:  L=nx0y0zp; U=nx0ypzp; break;
        }

        size_t il,jl,kl,iu,ju,ku;
        TUP::tie(il,jl,kl)=Inego<NX+1,NY+1,NZ+1>(L);
        TUP::tie(iu,ju,ku)=Inego<NX+1,NY+1,NZ+1>(U);

        double r = ( F(U)-isolevel )/( F(U)-F(L) );

        P_[itP  ]=   il*r + iu*(1-r);
        P_[itP+1]=   jl*r + ju*(1-r);
        P_[itP+2]=   kl*r + ku*(1-r);
        itP+=3;
      }
    }

// ------------- Compute volume contributions from cell faces (no need to triangulate) ----------------
    KOKKOS_FUNCTION
    static double get_fac_volume(size_t n, ScalarFieldType F, double isolevel, IndexType fT) {
     double V=0.0;
     size_t i,j,k;
     TUP::tie(i,j,k)=Inego<NX,NY,NZ>(n);
     for (int ifac=0; ifac<3; ifac++) {
     size_t BL,BR,TL,TR;
     double D;
      switch (ifac) {
       case 0: // Right
        BL=Inego<NX+1,NY+1,NZ+1>(i+1,j  ,k+1);      //         y ^
        BR=Inego<NX+1,NY+1,NZ+1>(i+1,j  ,k  );      //           |
        TL=Inego<NX+1,NY+1,NZ+1>(i+1,j+1,k+1);      //     z     |
        TR=Inego<NX+1,NY+1,NZ+1>(i+1,j+1,k  );      //     < -----
        D=1.0; //delx;
        break;
       case 1: // Top
        BL=Inego<NX+1,NY+1,NZ+1>(i  ,j+1,k+1);      //     ----->
        BR=Inego<NX+1,NY+1,NZ+1>(i+1,j+1,k+1);      //     |    x
        TL=Inego<NX+1,NY+1,NZ+1>(i  ,j+1,k  );      //     |
        TR=Inego<NX+1,NY+1,NZ+1>(i+1,j+1,k  );      //     \/ z
        D=1.0; //dely;
        break;
       case 2: // Front
        BL=Inego<NX+1,NY+1,NZ+1>(i  ,j  ,k+1);      //     ^ y
        BR=Inego<NX+1,NY+1,NZ+1>(i+1,j  ,k+1);      //     |
        TL=Inego<NX+1,NY+1,NZ+1>(i  ,j+1,k+1);      //     |
        TR=Inego<NX+1,NY+1,NZ+1>(i+1,j+1,k+1);      //     -----> x
        D=1.0; //delz;
        break;
      }

      int nFac=0;
      if (F(BL) < isolevel) nFac |= 1;
      if (F(BR) < isolevel) nFac |= 2;
      if (F(TR) < isolevel) nFac |= 4;
      if (F(TL) < isolevel) nFac |= 8;

      if(nFac!=0) {
       int nP=0;
       for (int iV=0; iV<8; iV++) { nP+=fT(nFac*8+iV); } // Number of vertices on the polygon

       double P[24]; 
       int iP=0;
       for (int iV=0; iV<8; iV++) {
         int m=nFac*8+iV;
         double temp[3];
         if(fT(m)) {
           if (iV%2==0) vertex(iV,fT(m),BL,BR,TL,TR,            temp);
           if (iV%2!=0) interp(iV,fT(m),BL,BR,TL,TR,F,isolevel, temp);
           P[iP  ]=temp[0];
           P[iP+1]=temp[1];
           P[iP+2]=temp[2];
           iP+=3;
         }
       }
       double A=get_area(P,nP,ifac);
       V+=A*D/3;
      }
     }
    return V;
    }

// ------------- Get coordinated if vertex of polygon is one of the vertices of the cell face -------------
    KOKKOS_FUNCTION
    static void vertex(int iV, int fill, size_t BL, size_t BR, size_t TL, size_t TR, double (&temp)[3]) {
      size_t n = ( iV==0 && fill ) * BL +
                 ( iV==2 && fill ) * BR +
                 ( iV==4 && fill ) * TR +
                 ( iV==6 && fill ) * TL ;

      size_t i,j,k;
      TUP::tie(i,j,k)=Inego<NX+1,NY+1,NZ+1>(n);

      temp[0]= (double) i;
      temp[1]= (double) j;
      temp[2]= (double) k;
    }

// ----------- Get coordinates if vertex of polygon lies on one of the cell edges -----------------
    KOKKOS_FUNCTION
    static void interp(int iV, int fill, size_t BL, size_t BR, size_t TL, size_t TR, ScalarFieldType F, double isolevel, double (&temp)[3]) {

      size_t il,jl,kl,iu,ju,ku;

      size_t L = ( iV==1 && fill ) * BL +
                 ( iV==3 && fill ) * BR +
                 ( iV==5 && fill ) * TR +
                 ( iV==7 && fill ) * TL ;
      TUP::tie(il,jl,kl)=Inego<NX+1,NY+1,NZ+1>(L);

      size_t U = ( iV==1 && fill ) * BR +
                 ( iV==3 && fill ) * TR +
                 ( iV==5 && fill ) * TL +
                 ( iV==7 && fill ) * BL ;
      TUP::tie(iu,ju,ku)=Inego<NX+1,NY+1,NZ+1>(U);

      double r = ( F(U)-isolevel )/( F(U)-F(L) );

      temp[0]=    il*r + iu*(1-r);
      temp[1]=    jl*r + ju*(1-r);
      temp[2]=    kl*r + ku*(1-r);
    }

// --------------------- Get area of the polygon ------------------------
    KOKKOS_FUNCTION
    static double get_area(double (&P)[24], int nP, int ifac) {
      double A=0.0;
      double x1,y1,z1,x2,y2,z2;

      for (int i=0; i<(nP-1)*3; i+=3) {
        x1=P[i  ]; y1=P[i+1]; z1=P[i+2];
        x2=P[i+3]; y2=P[i+4]; z2=P[i+5];

        A+= ( ifac==2 ) *(x1*y2 - x2*y1) +
            ( ifac==1 ) *(x1*z2 - x2*z1) +
            ( ifac==0 ) *(y1*z2 - y2*z1) ;
      }

        x1=P[nP*3-3]; y1=P[nP*3-2]; z1=P[nP*3-1];
        x2=P[0];      y2=P[1];      z2=P[2];

        A+= ( ifac==2 ) *(x1*y2 - x2*y1) +
            ( ifac==1 ) *(x1*z2 - x2*z1) +
            ( ifac==0 ) *(y1*z2 - y2*z1) ;

      return 0.5*std::fabs(A);
    }

    /* ---------------------------------------------------------------------- */
    std::vector<int> facTable() {
     return std::vector<int> {
        0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 0, 0, 0, 0, 0, 1,
        0, 1, 1, 1, 0, 0, 0, 0,
        1, 0, 1, 1, 0, 0, 0, 1,
        0, 0, 0, 1, 1, 1, 0, 0,
        1, 1, 0, 1, 1, 1, 0, 1,
        0, 1, 1, 0, 1, 1, 0, 0,
        1, 0, 1, 0, 1, 1, 0, 1,
        0, 0, 0, 0, 0, 1, 1, 1,
        1, 1, 0, 0, 0, 1, 1, 0,
        0, 1, 1, 1, 0, 1, 1, 1,
        1, 0, 1, 1, 0, 1, 1, 0,
        0, 0, 0, 1, 1, 0, 1, 1,
        1, 1, 0, 1, 1, 0, 1, 0,
        0, 1, 1, 0, 1, 0, 1, 1,
        1, 0, 1, 0, 1, 0, 1, 0,
     };
    }

};
#endif
